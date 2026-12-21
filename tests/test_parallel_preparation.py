from pathlib import Path
import json
import os
import signal
import subprocess
import sys
import time
import numpy as np
import pytest
from benchmarks.config import BenchmarkConfig
from benchmarks.common import read_json,write_json
from benchmarks.parallel_preparation import PreparationEngine


def jobs(tmp_path,count=10):
    cfg=BenchmarkConfig(profile='screening',source_size=28,expected_degree=3,
        exact_limit=0,reference_solver=dict(backend='scipy_highs'),reference_cache=str(tmp_path/'cache'))
    return [dict(kind='ood',config=cfg.to_dict(),spec=['test','E5',28,'er','expected_degree',i,0]) for i in range(count)]


def test_parallel_equals_single_and_cached_jobs_not_submitted(tmp_path,monkeypatch):
    payloads=jobs(tmp_path)
    with PreparationEngine(tmp_path/'one',dict(protocol=1),1) as engine:
        first=list(engine.map('ood',payloads))
    with PreparationEngine(tmp_path/'two',dict(protocol=1),2) as engine:
        second=list(engine.map('ood',payloads))
    assert first==second  # Shared reference cache freezes solution and solver provenance.
    files=list((tmp_path/'two'/'preparation-state'/'tasks').rglob('*.json'))
    before={str(p):p.stat().st_mtime_ns for p in files}
    from concurrent.futures import ProcessPoolExecutor
    monkeypatch.setattr(ProcessPoolExecutor,'submit',lambda *a,**k:pytest.fail('Completed job resubmitted'))
    with PreparationEngine(tmp_path/'two',dict(protocol=1),3) as engine:
        assert list(engine.map('ood',payloads))==second
        assert engine.completed==0 and engine.reused==len(payloads)
    assert before=={str(p):p.stat().st_mtime_ns for p in files}


def test_corruption_identity_and_process_lock(tmp_path):
    payload=jobs(tmp_path,1)
    with PreparationEngine(tmp_path,dict(protocol=1),1) as engine:
        list(engine.map('ood',payload))
        with pytest.raises(RuntimeError,match='Another process'):
            with PreparationEngine(tmp_path,dict(protocol=1),1):
                pass
    with pytest.raises(ValueError,match='changed'):
        with PreparationEngine(tmp_path,dict(protocol=2),1):
            pass
    path=next((tmp_path/'preparation-state'/'tasks'/'ood').glob('*.json'))
    saved=read_json(path); saved['result']['reference_value']+=1
    write_json(path,saved)
    with PreparationEngine(tmp_path,dict(protocol=1),1) as engine:
        with pytest.raises(ValueError,match='corrupted'):
            list(engine.map('ood',payload))


def test_hard_kill_then_resume_keeps_committed_graphs(tmp_path):
    root=Path(__file__).resolve().parents[1]
    script=tmp_path/'interrupt.py'
    script.write_text('''
import sys
from pathlib import Path
from benchmarks.parallel_preparation import PreparationEngine
from benchmarks.common import read_json
if __name__=='__main__':
    p=Path(sys.argv[1])
    with PreparationEngine(p,dict(protocol=1),2) as engine:
        for result in engine.map('ood',read_json(p/'jobs.json')):
            pass
''',encoding='utf-8')
    write_json(tmp_path/'jobs.json',jobs(tmp_path,200))
    env={**os.environ,'PYTHONPATH':str(root)}
    with (tmp_path/'child.log').open('w') as log:
        child=subprocess.Popen([sys.executable,str(script),str(tmp_path)],cwd=root,env=env,
            stdout=log,stderr=log,start_new_session=os.name!='nt')
        try:
            deadline=time.monotonic()+45
            output=tmp_path/'preparation-state'/'tasks'/'ood'
            while not list(output.glob('*.json')):
                if child.poll() is not None or time.monotonic()>deadline:
                    pytest.fail('Child did not commit a graph: '+(tmp_path/'child.log').read_text())
                time.sleep(.05)
        finally:
            if os.name=='nt':
                subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True)
            elif child.poll() is None:
                os.killpg(child.pid,signal.SIGKILL)
            child.wait(timeout=15)
    committed={str(p):p.stat().st_mtime_ns for p in output.glob('*.json') if not p.name.endswith('.error.json')}
    assert committed
    with PreparationEngine(tmp_path,dict(protocol=1),2) as engine:
        results=list(engine.map('ood',jobs(tmp_path,12)))
        assert len(results)==12 and engine.reused>0
    assert all(Path(p).stat().st_mtime_ns==stamp for p,stamp in committed.items())


def test_full_cli_resume_does_not_reopen_npz_or_recompute(tmp_path,monkeypatch):
    from benchmarks.datasets import generate_graph,make_record
    from scripts.prepare_all_benchmarks import main
    edges=[]; labels=[]
    for i in range(8):
        a,p=generate_graph(12,'er',i+800,3)
        edges.append(np.argwhere(np.triu(a,1)))
        labels.append(make_record(a,'train','er',i,p)['reference'])
    padded=np.zeros((8,max(map(len,edges)),2),np.int32)
    for i,e in enumerate(edges):
        padded[i,:len(e)]=e
    graph=tmp_path/'er_700_800_train_repaired.npz'
    np.savez_compressed(graph,edges=padded,ids=np.arange(8),num_nodes=np.full(8,12))
    np.savez_compressed(tmp_path/'er_700_800_train_repaired_labels.npz',labels=np.asarray(labels))
    out=tmp_path/'prepared'
    args=['--data-dir',str(tmp_path),'--output',str(out),'--source-nodes','10',
          '--train-graphs','2','--validation-graphs','1','--test-graphs','1','--confirmation-graphs','1',
          '--ood-graphs','1','--target-train-graphs','2','--target-validation-graphs','1','--target-test-graphs','1',
          '--test-sizes','10','12','--workers','2']
    main(args)
    old=(out/'all_benchmarks.json').read_bytes()
    monkeypatch.setattr('scripts.prepare_rb_experiment.selected_edge_rows',lambda *a:pytest.fail('NPZ edges reopened'))
    from concurrent.futures import ProcessPoolExecutor
    monkeypatch.setattr(ProcessPoolExecutor,'submit',lambda *a,**k:pytest.fail('Completed work recomputed'))
    args[-1]='3'
    main(args)
    assert (out/'all_benchmarks.json').read_bytes()==old
    progress=read_json(out/'preparation-state'/'progress.json')
    assert progress['completed_this_run']==0 and progress['reused_this_run']>0
    assert progress['stage']=='complete'
    from benchmarks.parallel_preparation import check_prepared_manifest
    check_prepared_manifest(out/'source_and_ood_manifest.json')
    progress['stage']='source'
    write_json(out/'preparation-state'/'progress.json',progress)
    with pytest.raises(ValueError,match='incomplete'):
        check_prepared_manifest(out/'source_and_ood_manifest.json')
    stat=graph.stat(); os.utime(graph,ns=(stat.st_atime_ns,stat.st_mtime_ns+1000000))
    with pytest.raises(ValueError,match='Input file changed'):
        main(args)

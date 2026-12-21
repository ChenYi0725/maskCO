import io
import pytest
from benchmarks.preparation_progress import PreparationProgress
from benchmarks.preparation_compat import compatible_identity
from benchmarks.common import read_json,file_hash,write_json
from pathlib import Path


class Terminal(io.StringIO):
    def isatty(self):
        return True


def test_terminal_single_line_and_eta():
    clock=[0.]
    stream=Terminal()
    bar=PreparationProgress('source',10,stream=stream,clock=lambda:clock[0])
    clock[0]=5
    bar.update(1)
    assert bar.snapshot()['eta_seconds']==45
    assert '1/10' in stream.getvalue() and '10.00%' in stream.getvalue()
    assert 'ETA 00:00:45' in stream.getvalue()
    assert '\n' not in stream.getvalue()
    clock[0]=10; bar.update(10); bar.close()
    assert stream.getvalue().count('\n')==1
    assert '100.00%' in stream.getvalue() and '\r' in stream.getvalue()


def test_redirected_logs_are_throttled_and_cached_prefix_does_not_bias_eta():
    clock=[0.]
    stream=io.StringIO()
    bar=PreparationProgress('source',10000,stream=stream,clock=lambda:clock[0])
    clock[0]=1
    bar.update(9000,reused=9000)
    assert bar.snapshot()['eta_seconds'] is None
    for i in range(9001,10000):
        bar.update(i,reused=9000)
    bar.update(10000,reused=9000)
    assert len(stream.getvalue().splitlines())==2
    assert '\r' not in stream.getvalue()
    assert bar.snapshot()['eta_seconds']==0


def test_resumed_staging_and_interrupt_are_honest():
    clock=[0.]
    stream=Terminal()
    bar=PreparationProgress('staging',100,initial=80,reused=80,stream=stream,clock=lambda:clock[0])
    clock[0]=10; bar.update(90)
    assert bar.snapshot()['eta_seconds']==10
    bar.close()
    assert '[interrupted]' in stream.getvalue()
    assert '100.00%' not in stream.getvalue()


def test_status_write_retries_transient_windows_lock(monkeypatch,tmp_path):
    import os
    if os.name!='nt':
        pytest.skip('Windows file scanner lock behavior')
    from benchmarks.preparation_progress import write_display_progress
    calls=[]
    def writer(path,value):
        calls.append(value)
        if len(calls)==1:
            raise PermissionError('temporarily held')
    monkeypatch.setattr('benchmarks.common.write_json',writer)
    monkeypatch.setattr('benchmarks.preparation_progress.time.sleep',lambda _:None)
    write_display_progress(tmp_path/'progress.json',dict(done=7))
    assert calls==[dict(done=7),dict(done=7)]


def test_display_migration_is_exact_and_rejects_data_changes(tmp_path,monkeypatch):
    from benchmarks.parallel_preparation import PreparationEngine
    path=Path(__file__).resolve().parents[1]
    transitions=read_json(path/'benchmarks/preparation_display_migrations.json')
    transition=next(t for t in transitions if t['to_sha256']==file_hash(path/t['path']))
    current=dict(schema=1,options=dict(seed=42),code={
        transition['path']:file_hash(path/transition['path']),'benchmarks/datasets.py':'unchanged'})
    assert current['code'][transition['path']]==transition['to_sha256']
    previous={**current,'code':{**current['code'],transition['path']:transition['from_sha256']}}
    assert compatible_identity(previous,current)
    assert not compatible_identity(previous,{**current,'options':dict(seed=43)})
    assert not compatible_identity(previous,{**current,'code':{**current['code'],'benchmarks/datasets.py':'changed'}})
    assert not compatible_identity(previous,{**current,'code':{**current['code'],transition['path']:'unknown-future-code'}})
    with PreparationEngine(tmp_path,current,1):
        pass
    write_json(tmp_path/'preparation-state/identity.json',previous)
    with PreparationEngine(tmp_path,current,2):
        pass
    assert read_json(tmp_path/'preparation-state/identity.json')==current

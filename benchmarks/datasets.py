"""Content-addressed graph manifests, exact small references and controlled variants."""
from collections import defaultdict
from pathlib import Path
import math
import time
import numpy as np
from .common import digest, stream_seed, write_json, read_json, MissingReference,Unsupported
from .metrics import feasible


def adjacency(record):
    a = np.zeros((record['N'], record['N']), dtype=bool)
    for i, j in record['edges']:
        a[i, j] = a[j, i] = True
    return a


def edges_of(a):
    return np.argwhere(np.triu(a, 1)).astype(int).tolist()


def greedy(a, rng=None, current=None, min_degree=True):
    a = np.asarray(a, bool)
    x = np.zeros(len(a), bool) if current is None else np.asarray(current, bool).copy()
    if not feasible(a, x):
        raise ValueError('Completion requires feasible context')
    order = np.arange(len(a))
    if rng is not None:
        order = rng.permutation(order)
    if min_degree:
        order = order[np.argsort(a.sum(1)[order], kind='stable')]
    for v in order:
        if not x[v] and not np.any(a[v] & x):
            x[v] = True
    return x


def local_search(a, start=None, seed=0, rounds=20):
    """Fixed deterministic 1-for-2 exchanges, with completion, not a reference oracle."""
    rng = np.random.default_rng(seed)
    best = greedy(a, rng, start)
    for _ in range(rounds):
        improved = False
        for v in rng.permutation(np.flatnonzero(best)):
            candidate = best.copy()
            candidate[v] = False
            candidate = greedy(a, rng, candidate)
            if candidate.sum() > best.sum():
                best, improved = candidate, True
                break
        if not improved:
            break
    return best


def exact_mis(a, retained=None, timeout=5., max_nodes=26):
    n = len(a)
    if n > max_nodes:
        raise MissingReference(f'Exact solver limit {max_nodes}, graph has {n} nodes; provide validated external reference')
    start = time.perf_counter()
    retained = np.zeros(n, bool) if retained is None else np.asarray(retained, bool)
    if not feasible(a, retained):
        raise ValueError('Infeasible retained context')
    best = greedy(a, current=retained)
    neighbors = [sum(1 << int(j) for j in np.flatnonzero(a[i])) for i in range(n)]
    initial = sum(1 << int(i) for i in np.flatnonzero(retained))
    candidates = (1 << n) - 1
    for v in np.flatnonzero(retained):
        candidates &= ~(neighbors[v] | (1 << int(v)))
    best_bits, best_count = sum(1 << int(i) for i in np.flatnonzero(best)), int(best.sum())
    def search(available, chosen):
        nonlocal best_bits, best_count
        if time.perf_counter() - start > timeout:
            raise TimeoutError('Exact MIS reference solver timeout')
        count = chosen.bit_count()
        if count + available.bit_count() <= best_count:
            return
        if not available:
            best_bits, best_count = chosen, count
            return
        vertices = [v for v in range(n) if available & (1 << v)]
        v = max(vertices, key=lambda i: (available & neighbors[i]).bit_count())
        bit = 1 << v
        search(available & ~(neighbors[v] | bit), chosen | bit)
        search(available & ~bit, chosen)
    search(candidates, initial)
    return np.array([bool(best_bits & (1 << i)) for i in range(n)]), time.perf_counter() - start


def graph_stats(a):
    n, degree = len(a), a.sum(1)
    unseen, components = set(range(n)), 0
    while unseen:
        components += 1
        todo = [unseen.pop()]
        while todo:
            v = todo.pop()
            new = unseen.intersection(np.flatnonzero(a[v]))
            unseen -= new
            todo.extend(new)
    clustering = []
    for v in range(n):
        neighbors = np.flatnonzero(a[v])
        d = len(neighbors)
        clustering.append(float(a[np.ix_(neighbors, neighbors)].sum() / (d * (d - 1))) if d > 1 else 0.)
    return dict(mean_degree=float(degree.mean()) if n else 0., degree_variance=float(degree.var()) if n else 0.,
                density=float(a.sum() / (n * (n - 1))) if n > 1 else 0.,
                components=components, clustering=float(np.mean(clustering)) if n else 0.)


def generate_graph(n, family, seed, expected_degree=3., probability=None, pattern='chain', block_size=3, blocks=None):
    rng = np.random.default_rng(seed)
    a = np.zeros((n, n), bool)
    d = min(max(0., expected_degree), max(0, n - 1))
    params = dict(family=family, n=n, seed=seed, expected_degree=expected_degree)
    if family == 'er':
        if probability is None and not 0<=expected_degree<=max(0,n-1):
            raise ValueError('Expected degree is incompatible with N; ER p=d/(N-1) must be legal')
        p = d / max(1, n - 1) if probability is None else probability
        if not 0 <= p <= 1:
            raise ValueError('Illegal ER probability')
        a = np.triu(rng.random((n, n)) < p, 1)
        a |= a.T
        params['p'] = p
    elif family == 'ba':
        m = max(1, min(n - 1, round(d / 2))) if n > 1 else 0
        initial=min(n,m+1)
        for i in range(1,initial):
            a[0,i]=a[i,0]=True
        for i in range(initial, n):
            weights = a[:i].sum(1).astype(float)
            selected = rng.choice(i, m, replace=False, p=weights / weights.sum())
            a[i, selected] = a[selected, i] = True
        params['m'] = m
    elif family in ('ws', 'regular'):
        k = min(n - 1, max(0, int(round(d / 2)) * 2))
        k -= k % 2
        for i in range(n):
            for offset in range(1, k // 2 + 1):
                j = (i + offset) % n
                a[i, j] = a[j, i] = True
        rewiring = .3 if family == 'ws' else 0.
        if rewiring:
            for i, j in edges_of(a):
                if rng.random() < rewiring:
                    options = np.flatnonzero(~a[i] & (np.arange(n) != i))
                    if len(options):
                        v = rng.choice(options)
                        a[i, j] = a[j, i] = False
                        a[i, v] = a[v, i] = True
        else:
            # Edge swaps randomize the ring while preserving exact degree.
            for _ in range(10 * max(1, n)):
                es = edges_of(a)
                if len(es) < 2:
                    break
                (u, v), (x, y) = [es[i] for i in rng.choice(len(es), 2, replace=False)]
                if len({u, v, x, y}) == 4 and not a[u, y] and not a[x, v]:
                    a[u, v] = a[v, u] = a[x, y] = a[y, x] = False
                    a[u, y] = a[y, u] = a[x, v] = a[v, x] = True
        params.update(k=k, rewiring=rewiring, generator='ring_rewiring' if rewiring else 'regular_edge_swaps')
    elif family == 'sbm':
        group = np.arange(n) >= n // 2
        base = d / max(1, n - 1)
        probabilities = np.where(group[:, None] == group[None, :], min(1., base * 1.6), base * .4)
        a = np.triu(rng.random((n, n)) < probabilities, 1)
        a |= a.T
        params.update(groups=2, p_within=min(1., base * 1.6), p_between=base * .4)
    elif family == 'composition':
        blocks = blocks or max(1, n // block_size)
        if blocks * block_size != n:
            raise ValueError('Composition N must equal blocks*block_size')
        motifs = []
        for b in range(blocks):
            kind = rng.choice(['path', 'cycle', 'star', 'clique'])
            motifs.append(str(kind))
            offset = b * block_size
            pairs = [(i, i+1) for i in range(block_size-1)]
            if kind == 'cycle' and block_size > 2:
                pairs += [(block_size - 1, 0)]
            if kind == 'star':
                pairs = [(0, i) for i in range(1, block_size)]
            if kind == 'clique':
                pairs = [(i, j) for i in range(block_size) for j in range(i+1, block_size)]
            for i, j in pairs:
                a[offset+i, offset+j] = a[offset+j, offset+i] = True
        connections = []
        if pattern in ('chain', 'ring'):
            connections = [(i, i+1) for i in range(blocks-1)]
            if pattern == 'ring' and blocks > 2:
                connections += [(blocks-1, 0)]
        elif pattern == 'tree':
            connections = [((i-1)//2, i) for i in range(1, blocks)]
        elif pattern == 'random':
            pairs = [(i,j) for i in range(blocks) for j in range(i+1, blocks)]
            connections = [pairs[i] for i in rng.choice(len(pairs), min(blocks-1, len(pairs)), replace=False)]
        elif pattern != 'disjoint':
            raise ValueError('Unknown composition pattern')
        boundary = []
        for i, j in connections:
            u, v = i * block_size + int(rng.integers(block_size)), j * block_size + int(rng.integers(block_size))
            a[u,v] = a[v,u] = True
            boundary.extend([u,v])
        params.update(pattern=pattern, blocks=blocks, block_size=block_size, motifs=motifs,
                      boundary_nodes=sorted(set(boundary)), cross_edge_count=len(connections))
    else:
        raise ValueError(f'Unsupported graph family: {family}')
    return a, params


def make_record(a, split, family, seed, params, exact_limit=26, timeout=5., parent_id=None, reference=None,
                proven_optimal=False, reference_provenance=None,reference_solver=None,reference_cache=None):
    a = np.asarray(a, bool)
    if not np.array_equal(a, a.T) or np.diag(a).any():
        raise ValueError('Manifest expects simple undirected graph')
    edges = edges_of(a)
    content = digest(dict(n=len(a), edges=edges))
    solver_status, seconds = 'provided', None
    if reference is None:
        if len(a)<=exact_limit:
            reference, seconds = exact_mis(a, timeout=timeout, max_nodes=exact_limit)
            proven_optimal, solver_status, reference_provenance = True, 'optimal', 'exact_branch_and_bound'
        elif reference_solver:
            reference,info=external_reference(a,reference_solver,timeout,reference_cache)
            seconds,proven_optimal=info['seconds'],info['proven_optimal']
            solver_status,reference_provenance=info['status'],info['provenance']
        else:
            raise MissingReference(f'N={len(a)} exceeds exact limit {exact_limit}; supply a validated manifest/reference solver')
    if not feasible(a, reference):
        raise ValueError('Reference solution is infeasible')
    if reference_provenance is None:
        raise ValueError('External reference requires explicit provenance')
    reference = np.asarray(reference, bool)
    return dict(task='mis', graph_id=digest([content, params]), content_hash=content, parent_id=parent_id,
                group_id=parent_id or content, split=split, N=len(a), E=len(edges), family=family,
                seed=int(seed), generator_params=params, edges=edges, reference=reference.astype(int).tolist(),
                reference_value=int(reference.sum()), reference_quality='proven_optimal' if proven_optimal else 'provided_reference',
                reference_provenance=reference_provenance, solver_status=solver_status, proven_optimal=proven_optimal,
                reference_seconds=seconds, **graph_stats(a))


def external_reference(a,solver,timeout,cache_dir=None):
    """Optional user-supplied reference executable; never downloaded automatically.

    command argv templates: {graph}, {output}, {timeout}. No shell interpolation.
    Output JSON: solution, status, proven_optimal, provenance (all required).
    """
    import subprocess
    import tempfile
    from .common import read_json,write_json,file_hash
    command=solver.get('command')
    if not isinstance(command,list) or not command or not solver.get('version'):
        raise ValueError('External reference solver needs command argv list and explicit version')
    identity=digest(dict(edges=edges_of(a),n=len(a),solver=solver,timeout=timeout))
    cache=Path(cache_dir) if cache_dir else Path(tempfile.mkdtemp(prefix='maskco-reference-'))
    work=cache/identity
    work.mkdir(parents=True,exist_ok=True)
    graph_path,output_path=work/'graph.json',work/'result.json'
    if not output_path.exists():
        write_json(graph_path,dict(N=len(a),edges=edges_of(a)))
        arguments=[str(x).format(graph=str(graph_path.resolve()),output=str(output_path.resolve()),timeout=timeout) for x in command]
        started=time.perf_counter()
        try:
            process=subprocess.run(arguments,timeout=timeout,capture_output=True,text=True)
        except subprocess.TimeoutExpired as exc:
            if not output_path.exists():
                raise TimeoutError('External reference solver timed out without incumbent') from exc
            process=None
        elapsed=time.perf_counter()-started
        if not output_path.exists():
            raise MissingReference(f'External solver produced no reference; exit={getattr(process,"returncode",None)}')
        result=read_json(output_path)
        result['measured_seconds']=elapsed
        write_json(output_path,result)
    result=read_json(output_path)
    if not all(k in result for k in ('solution','status','proven_optimal','provenance')):
        raise MissingReference('External solver omitted required provenance/solution/status fields')
    if result['status'] not in ('optimal','feasible','timeout_with_incumbent'):
        raise MissingReference(f'External reference has unusable status {result["status"]}')
    if result['proven_optimal'] and result['status']!='optimal':
        raise ValueError('Inconsistent proven_optimal solver status')
    if not feasible(a,result['solution']):
        raise ValueError('External reference is infeasible')
    return np.asarray(result['solution'],bool),dict(status=result['status'],proven_optimal=result['proven_optimal'],
        provenance=f'{result["provenance"]}; solver_version={solver["version"]}',seconds=result['measured_seconds'])


def validate_manifest(records):
    seen, content_splits, group_splits = set(), {}, {}
    for record in records:
        a=adjacency(record)
        if record['content_hash']!=digest(dict(n=record['N'],edges=edges_of(a))) or record['E']!=len(edges_of(a)):
            raise ValueError('Manifest content hash/edge count mismatch')
        if record['graph_id'] in seen:
            raise ValueError('Duplicate graph_id')
        seen.add(record['graph_id'])
        for mapping, key in ((content_splits, record['content_hash']), (group_splits, record['group_id'])):
            if key in mapping and mapping[key] != record['split']:
                raise ValueError('Split leakage: content or parent/group crosses splits')
            mapping[key] = record['split']
        if not feasible(adjacency(record), record['reference'],record.get('task','mis')):
            raise ValueError('Infeasible reference in manifest')
        if record['reference_value'] != sum(record['reference']):
            raise ValueError('Reference objective mismatch')
        if record.get('parent_id') in seen and record['parent_id'] in group_splits and group_splits[record['parent_id']] != record['split']:
            raise ValueError('Parent split leakage')
    by_id = {r['graph_id']: r for r in records}
    for r in records:
        if r.get('parent_id') in by_id and by_id[r['parent_id']]['split'] != r['split']:
            raise ValueError('Parent split leakage')


def prepare(config, path):
    if config.manifest:
        records = read_json(config.manifest)['graphs']
    elif config.dataset_sources:
        records=[]
        for split,sources in config.dataset_sources.items():
            for source in sources if isinstance(sources,list) else [sources]:
                imported=import_npz(source['graphs'],source['labels'],split,source.get('family','provided'),
                                    source.get('proven_optimal',False),source.get('provenance','provided_unproven_labels'))
                for record in imported:
                    record['generator_params'].update(source.get('generator_params',{}))
                    record['graph_id']=digest([record['content_hash'],record['generator_params']])
                records.extend(imported)
    else:
        if config.profile != 'smoke':
            raise MissingReference('screening/full requires an explicit dataset manifest; no automatic large downloads or synthetic substitution')
        records, contents = [], set()
        for split, count in [('train', config.train_graphs), ('validation', config.validation_graphs),
                             ('test', config.test_graphs), ('confirmation', config.confirmation_graphs)]:
            for i in range(count):
                for attempt in range(100):
                    seed = stream_seed(config.data_seed, split, [i, attempt])
                    a, params = generate_graph(config.source_size, config.source_family, seed, config.expected_degree,
                                               block_size=config.block_size)
                    record = make_record(a, split, config.source_family, seed, params, config.exact_limit, config.reference_timeout)
                    if record['content_hash'] not in contents:
                        contents.add(record['content_hash'])
                        records.append(record)
                        break
                else:
                    raise ValueError('Unable to generate distinct graph content across splits')
    if config.profile=='smoke' and (len(records)>64 or max((r['N'] for r in records),default=0)>20):
        raise ValueError('Smoke manifest exceeds 64 graphs or N=20; choose an explicit bounded screening config')
    validate_manifest(records)
    for split in ('train', 'validation', config.evaluation_split, 'confirmation'):
        if not any(r['split'] == split for r in records):
            raise ValueError(f'Missing required split: {split}')
    payload = dict(schema_version=1, graphs=records, origin='provided' if config.manifest else 'imported_npz' if config.dataset_sources else 'synthetic_smoke_exact')
    # Do not hash nondeterministic solver timing.
    payload['manifest_hash'] = digest([{k:v for k,v in r.items() if k != 'reference_seconds'} for r in records])
    write_json(path, payload)
    return payload


def import_npz(graph_path,label_path,split,family='provided',proven_optimal=False,provenance='provided_unproven_labels'):
    with np.load(graph_path,allow_pickle=False) as f:
        graphs=dict(f)
    with np.load(label_path,allow_pickle=False) as f:
        labels=f['labels']
    ids=graphs.get('ids',np.arange(len(graphs['edges'])))
    if len(ids)!=len(graphs['edges']) or len(ids)!=len(graphs['num_nodes']):
        raise ValueError('NPZ row counts do not match')
    from .common import file_hash
    graph_file_hash=file_hash(graph_path)
    records=[]
    for row,(identity,n,edges) in enumerate(zip(ids,graphs['num_nodes'],graphs['edges'])):
        n=int(n)
        if identity<0 or identity>=len(labels):
            raise ValueError('Original graph ID is outside label array; labels must be indexed by original ID')
        a=np.zeros((n,n),bool)
        for i,j in edges:
            if i==j:
                continue
            if not 0<=i<n or not 0<=j<n:
                raise ValueError('Out-of-range edge in NPZ')
            a[i,j]=a[j,i]=True
        if labels.ndim!=2 or labels.shape[1]<n:
            raise ValueError('Label width is smaller than graph N')
        r=make_record(a,split,family,0,dict(import_graph_file_hash=graph_file_hash,
                                          original_id=int(identity)),reference=labels[int(identity),:n],
                      proven_optimal=proven_optimal,reference_provenance=provenance)
        records.append(r)
    return records


def nested_subsets(records, fractions, seed):
    """Interleave strata after seeded permutations, then use nested prefixes."""
    strata = defaultdict(list)
    for record in records:
        strata[(record['family'], record['N'], int(record['mean_degree']) // 3)].append(record)
    rng = np.random.default_rng(seed)
    groups = [list(rng.permutation(v)) for _, v in sorted(strata.items())]
    ordered = []
    while any(groups):
        for group in groups:
            if group:
                ordered.append(group.pop())
    return {str(f): ordered[:max(1, math.ceil(f * len(ordered)))] for f in sorted(set(fractions))}


def perturb(a, mode, rate, seed, locality='uniform', incumbent=None):
    start = time.perf_counter()
    a, before = np.asarray(a, bool).copy(), int(np.asarray(a).sum() // 2)
    rng = np.random.default_rng(seed)
    count = int(np.floor(before * rate + .5))
    if mode not in ('add', 'delete', 'rewire'):
        if mode in ('add_nodes','remove_nodes','add_node','remove_node'):
            raise Unsupported('Node perturbations are deferred; only edge add/delete/rewire adapters exist')
        raise ValueError('Only edge add/delete/rewire supported; node operations are explicitly unsupported')
    candidates = np.argwhere(np.triu(~a if mode == 'add' else a, 1))
    if locality == 'local' and len(a):
        center = int(rng.integers(len(a)))
        region = a[center].copy()
        region[center] = True
        candidates = candidates[np.any(region[candidates], axis=1)]
    elif locality == 'conflict':
        if mode != 'add' or incumbent is None:
            raise ValueError('Conflict stress requires add mode and a common incumbent')
        candidates = candidates[np.all(np.asarray(incumbent, bool)[candidates], axis=1)]
    elif locality != 'uniform':
        raise ValueError('Invalid perturbation locality')
    chosen = candidates[rng.choice(len(candidates), min(count, len(candidates)), replace=False)] if len(candidates) else []
    for i, j in chosen:
        a[i,j] = a[j,i] = mode == 'add'
    rewired = 0
    if mode == 'rewire':
        options = np.argwhere(np.triu(~a, 1))
        options = np.array([e for e in options if not any(np.array_equal(e, old) for old in chosen)], dtype=int).reshape(-1,2)
        for i,j in options[rng.choice(len(options), min(len(chosen), len(options)), replace=False)]:
            a[i,j] = a[j,i] = True
            rewired += 1
    return a, dict(mode=mode, requested_rate=rate, requested_count=count, actual_count=len(chosen),
                   added_count=len(chosen) if mode == 'add' else rewired, locality=locality,
                   original_edges=before, node_mapping=list(range(len(a))), perturbation_seconds=time.perf_counter()-start)


def repair(a, incumbent, seed=0):
    start = time.perf_counter()
    x = np.asarray(incumbent, bool).copy()
    violations = int(np.triu(a & x[:,None] & x[None,:], 1).sum())
    # Fixed seeded priority removes one endpoint until no conflict remains.
    rank = np.random.default_rng(seed).permutation(len(a))
    for i,j in edges_of(a):
        if x[i] and x[j]:
            x[i if rank[i] > rank[j] else j] = False
    return x, dict(initial_violations=violations, repair_removed=int(np.asarray(incumbent).sum()-x.sum()),
                   repair_seconds=time.perf_counter()-start)


def reference_tier(record, tier, seed):
    r = dict(record)
    x, a = np.asarray(record['reference'], bool), adjacency(record)
    if tier == 'greedy':
        candidate = greedy(a, np.random.default_rng(seed))
        x = candidate
    elif tier.startswith('remove_'):
        rate = float(tier.split('_')[1]) / 100
        ids = np.flatnonzero(x)
        remove = np.random.default_rng(seed).choice(ids, int(np.floor(rate*len(ids)+.5)), replace=False)
        x[remove] = False
    elif tier != 'clean':
        raise ValueError('Unknown reference tier')
    r.update(reference=x.astype(int).tolist(), reference_value=int(x.sum()),
             training_reference_tier=tier, tier_objective_delta=int(x.sum())-record['reference_value'],
             proven_optimal=record['proven_optimal'] if tier == 'clean' else False)
    return r


def export_npz(records, graph_path, label_path):
    """Existing MaskCO format; contiguous row ids avoid legacy original-ID alignment errors."""
    n = max(r['N'] for r in records)
    es = []
    for r in records:
        pairs = r['edges'] + [[j,i] for i,j in r['edges']]
        es.append(np.array(pairs, dtype=np.int32).reshape(-1,2))
    max_edges = max(1, max(map(len, es)))
    edges = np.zeros((len(records), max_edges, 2), np.int32)
    labels = np.zeros((len(records), n), np.int8)
    for i,(e,r) in enumerate(zip(es,records)):
        edges[i,:len(e)] = e
        labels[i,:r['N']] = r['reference']
    Path(graph_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(graph_path, ids=np.arange(len(records)), num_nodes=np.array([r['N'] for r in records]), edges=edges)
    np.savez_compressed(label_path, labels=labels)

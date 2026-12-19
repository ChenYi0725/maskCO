"""Prepare bounded, real RB cohorts from official NPZs without loading all edges."""
import argparse
from collections import Counter
from pathlib import Path
import zipfile

import numpy as np

from benchmarks.common import digest, file_hash, write_json
from benchmarks.datasets import make_record, validate_manifest


def selected_edge_rows(path, rows):
    """Stream C-order NPY rows from compressed NPZ with bounded memory."""
    rows = sorted(set(int(r) for r in rows))
    with zipfile.ZipFile(path) as archive, archive.open('edges.npy') as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f'Unsupported NPY version: {version}')
        if fortran or dtype.hasobject or len(shape) != 3 or shape[-1] != 2:
            raise ValueError('Expected C-order numeric edges array [graphs, padded_edges, 2]')
        width = int(np.prod(shape[1:])) * dtype.itemsize
        position = 0
        for row in rows:
            if not 0 <= row < shape[0]:
                raise ValueError('Selected edge row is out of bounds')
            remaining = (row - position) * width
            while remaining:
                block = stream.read(min(remaining, 1024 * 1024))
                if not block:
                    raise ValueError('Truncated edges array')
                remaining -= len(block)
            data = bytearray()
            while len(data) < width:
                block = stream.read(width - len(data))
                if not block:
                    raise ValueError('Truncated edge row')
                data.extend(block)
            yield row, np.frombuffer(data, dtype=dtype).reshape(shape[1:]).copy()
            position = row + 1


def import_selected(graph_path, label_path, counts, seed, *, family='rb', nodes_limit=None,
                    reference_solver=None, reference_cache=None, timeout=30.):
    with np.load(graph_path, allow_pickle=False) as source:
        sizes = source['num_nodes']
        ids = source['ids'] if 'ids' in source.files else np.arange(len(sizes))
    with np.load(label_path, allow_pickle=False) as source:
        labels = source['labels']
    total = sum(counts.values())
    if min(counts.values()) < 1 or total > len(sizes):
        raise ValueError(f'{graph_path}: requested {total} rows, available {len(sizes)}')
    if len(ids) != len(sizes) or labels.ndim != 2:
        raise ValueError('Invalid IDs, node counts or labels shape')
    order = np.random.default_rng(seed).permutation(len(sizes))[:total]
    assignments, offset = {}, 0
    for split, count in counts.items():
        assignments.update((int(r), split) for r in order[offset:offset + count])
        offset += count
    graph_hash, label_hash = file_hash(graph_path), file_hash(label_path)
    records = []
    for row, edges in selected_edge_rows(graph_path, assignments):
        n, identity = int(sizes[row]), int(ids[row])
        if n < 1 or not 0 <= identity < len(labels) or labels.shape[1] < n:
            raise ValueError(f'Invalid node count or label ID at row {row}')
        edges = edges[edges[:, 0] != edges[:, 1]]
        if np.any(edges < 0) or np.any(edges >= n):
            raise ValueError(f'Invalid edge at row {row}')
        reference = labels[identity, :n]
        if not np.isin(reference, [0, 1]).all():
            raise ValueError('Expected binary reference labels')
        adjacency = np.zeros((n, n), dtype=bool)
        adjacency[edges[:, 0], edges[:, 1]] = True
        adjacency |= adjacency.T.copy()
        params=dict(import_graph_file_hash=graph_hash, import_label_file_hash=label_hash,
                    original_id=identity, original_row=row)
        if nodes_limit is not None and nodes_limit < n:
            from benchmarks.common import stream_seed
            nodes=np.sort(np.random.default_rng(stream_seed(seed,'induced_nodes',row)).choice(n,nodes_limit,replace=False))
            adjacency=adjacency[np.ix_(nodes,nodes)]
            params.update(original_N=n,induced_node_ids=nodes.tolist(),source_protocol='official_ER_induced_subgraph')
            reference=None  # Re-solve the actual induced graph; do not truncate original labels.
            print(f"Solving {family} induced source {len(records)+1}/{total}: N={nodes_limit}",flush=True)
        records.append(make_record(
            adjacency, assignments[row], family, seed, params, reference=reference,
            proven_optimal=False, reference_provenance='Official MaskCO supplied labels; optimality unverified' if reference is not None else None,
            reference_solver=reference_solver,reference_cache=reference_cache,timeout=timeout))
        if len(records) % 100 == 0:
            print(f'{graph_path.name}: prepared {len(records)}/{total}', flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('datasets/rb_initial_manifest.json'))
    parser.add_argument('--config-output', type=Path, default=Path('configs/benchmarks/rb_all.json'))
    parser.add_argument('--train-graphs', type=int, default=1000)
    parser.add_argument('--validation-graphs', type=int, default=100)
    parser.add_argument('--test-graphs', type=int, default=100)
    parser.add_argument('--confirmation-graphs', type=int, default=100)
    parser.add_argument('--seed', type=int, default=1234)
    args = parser.parse_args()
    root = args.data_dir.expanduser().resolve()
    records = []
    for name, counts in [('train', dict(train=args.train_graphs, validation=args.validation_graphs)),
                         ('test', dict(test=args.test_graphs, confirmation=args.confirmation_graphs))]:
        records.extend(import_selected(root / f'rb_200_300_{name}.npz',
                                       root / f'rb_200_300_{name}_labels.npz', counts, args.seed))
    validate_manifest(records)  # Refuse duplicate content crossing splits; never silently leak.
    write_json(args.output, dict(schema_version=1, origin='official_rb_sampled', graphs=records,
                                manifest_hash=digest(records), split_seed=args.seed,
                                counts=dict(Counter(r['split'] for r in records))))
    train = [r for r in records if r['split'] == 'train']
    n = int(np.median([r['N'] for r in train]))
    from benchmarks.config import BenchmarkConfig, EXPERIMENTS, METHODS
    config = BenchmarkConfig(
        profile='screening', backend='real', manifest=str(args.output.resolve()),
        experiments=EXPERIMENTS.copy(), strategies=METHODS.copy(), curriculum=[False, True],
        source_family='rb', source_size=n, train_graphs=args.train_graphs,
        validation_graphs=args.validation_graphs, test_graphs=args.test_graphs,
        confirmation_graphs=args.confirmation_graphs, data_seed=args.seed,
        train_steps=1000, batch_size=4, validation_every=100,
        model=dict(num_layers=[2, 2], embed_dim=64, num_heads=4, dtype='float32'),
        inference_policy='python_maskco', checkpoint_retention='latest', checkpoint_selection='last',
        checkpoint_every_epochs=.1, nfe_budgets=[2, 4, 8], test_sizes=[n, 400],
        reference_solver=dict(backend='scipy_highs', require_optimal=False), reference_timeout=30.,
        reference_cache=str(Path('datasets/reference-cache').resolve()),
        transfer_steps=100, target_validation_every=20, output='results/rb-all')
    write_json(args.config_output, config.to_dict())
    print(f'Manifest: {args.output}\nConfig: {args.config_output}', flush=True)
    print('Real RB data; all jobs scheduled. E5/E6 need additional OOD data; large changed/target graphs '
          'need reference solvers. Missing cells are recorded, not fabricated.', flush=True)


if __name__ == '__main__':
    main()

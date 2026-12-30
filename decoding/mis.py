import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
import tqdm
import threading
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from models import MISModel, MISModelConfig
from training import load_ckpt
from helpers.mis_transform import edges2adj
from lib import MISPartialInsertion, mis_edges2neighbors, MISBatchedNeighbors


def mis_search(
    dataset: dict[str, np.ndarray],
    model: MISModel,
    sampling_steps: int,
    keep_rate: float,
    cycles: int,
    runs: int,
    batch_size: int,
    threads_over_batches: int | None,
    seed: int,
    *,
    progress_every: int = 0,
):
    num_workers = 1

    np.random.seed(seed)

    edges = dataset['edges']
    num_edges = np.any(edges != 0, axis=-1).astype(np.int32).sum(axis=-1)
    num_nodes = dataset['num_nodes']
    del dataset

    num_nodes_padded: int = num_nodes.max().item()
    num_instances = edges.shape[0]
    assert num_instances % (batch_size * threads_over_batches) == 0

    edges_list, num_edges_list, num_nodes_list = tuple(map(
        lambda x: np.split(x, num_instances // batch_size, axis=0),
        (edges, num_edges, num_nodes),
    ))
    del edges, num_edges, num_nodes

    adjmat_list = [
        edges2adj(edges, num_nodes_padded, dtype=jnp.float16)
        for edges in edges_list
    ]
    neighbors_list = [
        mis_edges2neighbors(
            edges, num_nodes, num_edges, tolist=False,
        ) for edges, num_nodes, num_edges in zip(edges_list, num_nodes_list, num_edges_list)
    ]

    @jax.jit
    def encode(
        adjmat: jax.Array,
        key: jax.Array,
    ):
        return model.encode(adjmat, key)

    @jax.jit
    def decode_step(
        features: jax.Array,
        current: jax.Array,
        adjmat: jax.Array,
        num_nodes: jax.Array,
        last_mis_size_pred: jax.Array,
    ):
        timestep = jnp.where(
            current.sum(axis=-1) == 0,
            0,
            current.sum(axis=-1) / last_mis_size_pred,
        )
        sigmoid_logits, softmax_logits = model.decode(features, current, timestep, adjmat, num_nodes)
        mis_size_pred = jax.nn.sigmoid(sigmoid_logits).sum(axis=-1)
        candidates_nodes = jnp.argsort(
            softmax_logits if softmax_logits is not None else sigmoid_logits, axis=-1, stable=False,
            descending=True,
        )
        return candidates_nodes, mis_size_pred
    
    def inference_fn(
        seed: int, num_nodes: np.ndarray,
        adjmat: jax.Array, neighbors: MISBatchedNeighbors,
        *, cycles: int, batch_index: int | None = None,
    ):
        generator = np.random.default_rng(seed)
        features = encode(
            adjmat, 
            generator.integers(0, np.iinfo(np.uint32).max, size=[2], dtype=np.uint32)
        )
        num_nodes_np = num_nodes
        num_nodes = jax.device_put(num_nodes)
        storage: dict[int, np.ndarray] = {}
        def _single_run(r: int):
            started = perf_counter()
            insertion = MISPartialInsertion(
                neighbors, 
                num_nodes_np,
                num_nodes_padded,
                seed=seed + r * 77,
                num_workers=num_workers,
            )
            mis_size_pred = num_nodes   # init as `num_nodes`
            for i in range(sampling_steps):
                candidate_nodes, mis_size_pred = decode_step(
                    features, insertion.solution,
                    adjmat, num_nodes,
                    mis_size_pred,
                )
                candidate_nodes = np.array(candidate_nodes)             
                if i == sampling_steps - 1:
                    target_num_nodes = np.full(mis_size_pred.shape, -1, dtype=np.int32)    # insert as much as it can
                else:
                    target_num_nodes = (((i + 1) / sampling_steps) * np.array(mis_size_pred)).astype(np.int32)
                insertion.insert(candidate_nodes, target_num_nodes)

            sizes = insertion.num_inserted_nodes.copy()

            # searching
            best_sizes = sizes

            for cycle in range(2, cycles + 1):
                insertion.partially_mask(keep_rate)
                for i in range(sampling_steps):
                    candidate_nodes, mis_size_pred = decode_step(
                        features, insertion.solution,
                        adjmat, num_nodes,
                        mis_size_pred,
                    )
                    candidate_nodes = np.array(candidate_nodes)             
                    if i == sampling_steps - 1:
                        target_num_nodes = np.full(mis_size_pred.shape, -1, dtype=np.int32)    # insert as much as it can
                    else:
                        target_num_nodes = (((i + 1) / sampling_steps * (1 - keep_rate) + keep_rate) * np.array(mis_size_pred)).astype(np.int32)
                    insertion.insert(candidate_nodes, target_num_nodes)
                best_sizes = np.maximum(best_sizes, insertion.num_inserted_nodes)
                if progress_every and batch_index is not None and (cycle % progress_every == 0 or cycle == cycles):
                    elapsed = perf_counter() - started
                    eta = elapsed / cycle * (cycles - cycle)
                    tqdm.tqdm.write(
                        f'Batch {batch_index + 1}/{len(num_nodes_list)} run {r + 1}/{runs}: '
                        f'cycle {cycle:,}/{cycles:,}, elapsed {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min'
                    )
            
            storage[r] = best_sizes

        threads = [threading.Thread(target=_single_run, args=[r]) for r in range(runs)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        best_sizes = storage[0]
        for i in range(1, runs):
            this_sizes = storage[i]
            best_sizes = np.maximum(best_sizes, this_sizes)
        return best_sizes
    
    def run_batch(i: int) -> np.ndarray:
        return inference_fn(
            i * 888,
            num_nodes_list[i],
            adjmat_list[i],
            neighbors_list[i],
            cycles=cycles,
            batch_index=i,
        )
    
    # warmup and triton autotune
    inference_fn(
        1234,
        num_nodes_list[0],
        adjmat_list[0],
        neighbors_list[0],
        cycles=5, 
    )
    
    sizes: list[float] = []
    graph_sizes = []
    if threads_over_batches is None or threads_over_batches == 1:
        for i in tqdm.tqdm(range(num_instances // batch_size)):
            batch = run_batch(i)
            batch_cost = batch.mean().item()
            print(f'batch {i} cost mean: {batch_cost:.6f}')
            sizes.append(batch_cost)
            graph_sizes.append(batch)
    else:
        assert num_instances % (batch_size * threads_over_batches) == 0
        with ThreadPoolExecutor(max_workers=threads_over_batches) as pool:
            for j in tqdm.tqdm(range(num_instances // batch_size // threads_over_batches)):
                batch_id_start = j * threads_over_batches
                batch_id_end = batch_id_start + threads_over_batches
                submit_sizes = list(pool.map(run_batch, range(batch_id_start, batch_id_end)))
                for i, batch in enumerate(submit_sizes, start=batch_id_start):
                    batch_mean = batch.mean().item()
                    print(f'batch {i} size mean: {batch_mean:.6f}')
                    sizes.append(batch_mean)
                    graph_sizes.append(batch)

    mean_size = sum(sizes) / len(sizes)
    print(f'Avg Size: {mean_size:.6f}')
    return np.concatenate(graph_sizes)


if __name__ == '__main__':
    import argparse
    import csv
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--sampling_steps', type=int, required=True)
    parser.add_argument('--cycles', type=int, required=True)
    parser.add_argument('--runs', type=int, required=True)
    parser.add_argument('--keep_rate', type=float, required=True)
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--threads_over_batches', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--progress-every', type=int, default=0, help='Report each batch every N cycles (0 disables)')
    parser.add_argument('--reference-labels', type=Path, help='Official test NPZ with binary labels indexed by graph ID')
    parser.add_argument('--results-csv', type=Path, help='Save best sizes per test graph, in original dataset order')

    args = parser.parse_args()
    if args.progress_every < 0:
        parser.error('--progress-every must be nonnegative')

    params, _, _, model_config, _, _ = load_ckpt(args.ckpt)
    model_config: MISModelConfig
    model = model_config.construct_model()
    graphdef = nnx.graphdef(model)
    model = nnx.merge(graphdef, params)
    dataset = dict(np.load(args.data))
    nodes = dataset['num_nodes']
    ids = dataset.get('ids', np.arange(len(nodes)))
    reference_sizes = None
    if args.reference_labels is not None:
        with np.load(args.reference_labels, allow_pickle=False) as reference:
            labels = reference['labels']
        if (labels.ndim != 2 or ids.shape != nodes.shape or not np.issubdtype(ids.dtype, np.integer)
                or np.any(ids < 0) or np.any(ids >= len(labels)) or np.any(nodes > labels.shape[1])):
            parser.error('Reference labels do not match the dataset graph IDs or node counts')
        selected = labels[ids]
        valid = np.arange(labels.shape[1])[None, :] < nodes[:, None]
        if not np.isin(selected[valid], [0, 1]).all():
            parser.error('Expected binary reference labels')
        reference_sizes = np.count_nonzero((selected == 1) & valid, axis=1)
        if np.any(reference_sizes == 0):
            parser.error('A reference solution is empty, so its percentage gap is undefined')

    assert model_config.sigmoid_head or args.sampling_steps == 1

    best_sizes = mis_search(
        dataset, model,
        args.sampling_steps,
        args.keep_rate,
        args.cycles,
        args.runs,
        args.batch_size,
        args.threads_over_batches,
        args.seed,
        progress_every=args.progress_every,
    )
    gaps = None
    if reference_sizes is not None:
        gaps = 100.0 * (reference_sizes - best_sizes) / reference_sizes
        print(f'Mean per-graph reference gap: {gaps.mean():.6f}%')
    if args.results_csv is not None:
        args.results_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.results_csv.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            if gaps is None:
                writer.writerow(['graph_id', 'num_nodes', 'best_size'])
                writer.writerows(zip(ids, nodes, best_sizes))
            else:
                writer.writerow(['graph_id', 'num_nodes', 'best_size', 'reference_size', 'reference_gap_pct'])
                writer.writerows(zip(ids, nodes, best_sizes, reference_sizes, gaps))

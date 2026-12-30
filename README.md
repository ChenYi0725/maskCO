# MaskCO: Masked Generation Drives Effective Representation Learning and Exploiting for Combinatorial Optimization

## Benchmark framework

21 組 MIS 遮蔽排程（全部關閉 M18，僅跑 E1/E2/E3/E4/E8/E9/E10/E11）的
[執行方式與預設參數](docs/mis_mask_schedules.md)。

[目前策略與 E1–E11 進度報告索引](docs/current_experiment_progress_report.md)：目的、設定、程式位置、checkpoint 共用與結果保存位置。

單 seed、12 組方法（全部 11 種策略開啟 M18，僅 M16 額外保留無 M18 對照）、E1–E11，E7 僅 MIS → MaxClique finetune：
[132 項實驗／48 個訓練 run 的設定、Git 同步與 server 指令](docs/m18_clique_long_training.md)。

資料準備支援 `--workers 4 --solver-threads 1` 與自動逐圖斷點恢復；
[Git同步、完整指令與中斷恢復說明](docs/parallel_preparation.md)。

完整多seed長訓練（192k source / 10k target，含matched baseline與E1–E11）：
[長訓練設定與完整執行指令](docs/long_training.md)。

**Server 一次準備並執行 E1–E11（含 E7 MVC／MaxClique／MaxCut）：**
[完整操作說明](docs/server_all_benchmarks.md)。已下載完整 MIS 即不需其他資料集；
新增流程產生受控 OOD、獨立 target 資料與參考解，保留原 RB 與 CLI。

E3／E10 現已支援 SciPy/HiGHS 參考解、持久快取及 conditional gap：[求解器操作說明](docs/reference_solver.md)。

Linux / Conda 使用官方 RB 真實資料：[執行與中斷恢復指令](docs/rb_linux_quickstart.md)。
先執行 `python -m scripts.prepare_rb_experiment --data-dir ~/datasets/MaskCO/mis` 建立資料清單與 RB 設定。

新的一鍵批次入口（預設 19 組方法 × 11 項 E，smoke 規模）：

```sh
python -m pip install -r requirements-benchmark-batch.txt
python -m scripts.run_all_benchmarks --dry-run
python -m scripts.run_all_benchmarks
```

每隔指定 epoch 自動保存訓練進度，重新開機後接續同一 batch：

```sh
python -m scripts.run_all_benchmarks --save-every-epochs 5
python -m scripts.run_all_benchmarks --resume results/batches/<batch-directory>
```

Source 與 E7 target 都保存模型／optimizer／步數與恢復狀態；新檔回讀校驗成功後原子切換，
每個 run 預設只保留最新權重及進度，歷史圖表和數字報告仍保留。
Validation 與訓練結束也會存檔；有效 epoch 定義與檔案位置見上述操作文件。

每個組合都立即保存原始數據、CSV/JSON/Markdown 數字結論與 PNG/SVG/PDF 圖表快照；
新執行建立獨立時間戳目錄，明確重跑也保留先前結果。
完整實作索引、程式行號、存檔結構與 resume 指令見
[實作總覽與批次執行說明](docs/implementation_map_and_batch_runs.md)。

已加入 E1–E11 的統一實驗框架，包含資料 manifest、共用 checkpoint、validation
callback、逐圖指標、失敗狀態、paired CI 與報告。保留既有 train/eval CLI 與 M0 預設行為。
完整操作、各 E 的支援範圍、資料準備與限制見 [Benchmark 操作說明](docs/benchmark_framework.md)。

```sh
# 預檢，完全不執行模型。
python -m benchmarks --config configs/benchmarks/smoke.json --dry-run
# 十二項小圖真實模型 smoke；不啟動完整訓練。
python -m benchmarks --config configs/benchmarks/smoke.json
# 19 組遮蔽方法的 E1/E2 smoke。
python -m benchmarks --config configs/benchmarks/smoke_methods.json
python -m pytest tests -q
```

Smoke 使用明確標示的合成小圖與 exact references。Screening/full 必須自行提供正式資料；
full 需要額外明確啟用。Mock、缺失 reference/checkpoint、native adapter 未支援
的組合均有真實 status/reason，不會冒充完整 Benchmark 結果。此次實際執行結果見
[Benchmark 實作報告](docs/benchmark_implementation_report.md)。


Official JAX implementation of **ICLR 2026** paper "[MaskCO: Masked Generation Drives Effective Representation Learning and Exploiting for Combinatorial Optimization](https://openreview.net/forum?id=psUjNnLhl9)". A PyTorch version will be released soon.

Neural Combinatorial Optimization (NCO) has long been anchored in paradigms such as solution construction or improvement that treat the solution as a monolithic reference, squandering the rich local decision patterns embedded in high-quality solutions. Inspired by the scalability of self-supervised pretraining in language and vision, we propose a shift in perspective: Can combinatorial optimization adopt a fundamental training paradigm to enable scalable representation learning? We introduce MaskCO, a masked generation approach that reframes learning to optimize as self-supervised learning on given reference solutions. By strategically masking portions of optimal solutions and training models to recover the missing content, MaskCO turns a single instance-solution pair into a multitude of local learning signals, forcing the model to internalize fine-grained structural dependencies. At inference time, we employ a mask-and-reconstruct procedure, i.e., a refinement loop that iteratively masks variables and regenerates them to progressively improve solution quality. Our findings show that these learned representations are highly transferable, facilitating effective fine-tuning and boosting the performance of alternative inference approaches. Experimental results demonstrate that MaskCO achieves remarkable performance improvements over previous state-of-the-art neural solvers, reducing the optimality gap by more than 99% and achieving a 10x speedup on problems such as the Travelling Salesman Problem (TSP).

![overview](overview.jpg)

![decoding](decoding.png)

## Setup
```
sh install.sh
cd lib && make
```

## Data
All datasets can be downloaded from [Hugging Face](https://huggingface.co/datasets/Rick242420/MaskCO) or [Baidu Netdisk](https://pan.baidu.com/s/1eyRkLda-y6VLCgpw0Tfsyw?pwd=fd59). For other details, please refer to `data` folder.

## Checkpoints
Checkpoints can be downloaded from [Google Drive](https://drive.google.com/drive/folders/1Y9kN7H5qvlsgbnOKih6hpkpcF2MHUreI?usp=sharing). To evaluate them, run the scripts in the `tsp_scripts/eval`, `cvrp_scripts/eval`, and `mis_scripts/eval` directories.

## Training  
Training scripts are located in `tsp_scripts/train`, `cvrp_scripts/train`, and `mis_scripts/train`.  

- The TSP-100/500 training data is sourced from [ML4TSPBench](https://github.com/Thinklab-SJTU/ML4TSPBench), TSP-1000 training data is sourced from [ML4CO-Bench-101](https://github.com/Thinklab-SJTU/ML4CO-Bench-101).
- The MIS training data is the same as that used in [Fast-T2T](https://github.com/Thinklab-SJTU/Fast-T2T).  
<!-- - The CVRP training data ... -->

## MIS solution masking experiments

The original **M0 remains the default**, including its JAX Bernoulli draw over the
full padded label array. `t` is the **retention probability**, sampled uniformly
per graph. Only selected solution labels (1s) can actually be removed; adjacency,
encoder/decoder, optimizer, objective and inference remain unchanged. Reference
labels must be binary independent sets. The existing losses still include their
original padded-node treatment; this extension does not redefine the objective.

New strategies run sparse graph algorithms on the CPU outside JAX jit, then pass
the partial solution to the existing compiled training step. They currently
support **MIS only**. TSP/CVRP/ATSP keep their edge-based masking flow; the new
masker explicitly rejects other tasks. The input scoring graph is symmetrized,
self loops and padding removed; the adjacency passed to the model is unchanged.

| ID | `--mask_strategy` name | Selection rule |
|---|---|---|
| M0 | `original` | Original independent Bernoulli retention |
| baseline | `random` | Uniform selection conditional on matched budget K |
| M1 | `degree` | High/low/uniform degree scores |
| M2 | `random_khop` | Random seed neighborhoods; nearest selected labels first |
| M3 | `degree_khop` | Degree-weighted seeds, otherwise the same as M2 |
| M4 | `random_heat` | Random seed, sparse Euler heat diffusion |
| M5 | `degree_heat` | Degree-weighted seed, otherwise the same as M4 |
| M6 | `centrality` | PageRank or exact/sampled-source Brandes betweenness |
| M12 | `mis_dependency` | Unique or fractional shared exclusion dependencies |
| M14 | `uncertainty` | Independent inference-only probe entropy |
| M16 | `uncertainty_heat` | Reliable uncertainty seeds followed by shared diffusion |

For new strategies, `budget_mode=original_count` samples
`K ~ Binomial(number_of_valid_selected_nodes, 1-t)` **once per graph**, then
selects exactly K distinct reference 1s. `fixed_budget` instead rounds
`(1-t)*|S|` half up and is a separate experimental condition. Conditioning
continues to use original t, not the realized ratio. M0 must use its legacy path;
use `random` for conditional-budget baseline comparisons. Curriculum warmup's
M0 component is this conditional uniform baseline: same distribution, not a
claim of identical full-array JAX random draws.

### Configuration and commands

Use the existing GPU environment from `install.sh` (JAX already depends on SciPy).
For isolated CPU tests without TensorFlow, Triton or the compiled decoding library:

```sh
python -m venv .venv-masking
# Activate .venv-masking (Windows: .venv-masking\Scripts\Activate.ps1).
python -m pip install -r requirements-masking-test.txt
python -m pytest tests -q
python -m scripts.smoke_mis_masking --steps 2
python -m scripts.smoke_mis_masking --steps 2 --curriculum
```

Each command below runs two actual updates with a tiny model on feasible synthetic
path graphs. `--data`/`--label` are placeholders only when `--smoke_steps` is used.
Use a fresh log directory for each run, as required by the original logger.

```sh
python -m training.train_mis --data unused --label unused --batch_size 2 --num_steps 2 --smoke_steps 2 --logdir logs/smoke-M0 --mask_strategy M0
python -m training.train_mis --data unused --label unused --batch_size 2 --num_steps 2 --smoke_steps 2 --logdir logs/smoke-M1 --mask_strategy M1
python -m training.train_mis --data unused --label unused --batch_size 2 --num_steps 2 --smoke_steps 2 --logdir logs/smoke-M2 --mask_strategy M2
python -m training.train_mis --data unused --label unused --batch_size 2 --num_steps 2 --smoke_steps 2 --logdir logs/smoke-M3 --mask_strategy M3
python -m training.train_mis --data unused --label unused --batch_size 2 --num_steps 2 --smoke_steps 2 --logdir logs/smoke-M4 --mask_strategy M4
python -m training.train_mis --data unused --label unused --batch_size 2 --num_steps 2 --smoke_steps 2 --logdir logs/smoke-M5 --mask_strategy M5
python -m training.train_mis --data unused --label unused --batch_size 2 --num_steps 2 --smoke_steps 2 --logdir logs/smoke-M6 --mask_strategy M6
python -m training.train_mis --data unused --label unused --batch_size 2 --num_steps 2 --smoke_steps 2 --logdir logs/smoke-M12 --mask_strategy M12
python -m training.train_mis --data unused --label unused --batch_size 2 --num_steps 2 --smoke_steps 2 --logdir logs/smoke-M14 --mask_strategy M14
python -m training.train_mis --data unused --label unused --batch_size 2 --num_steps 2 --smoke_steps 2 --logdir logs/smoke-M16 --mask_strategy M16
```

Append `--mask_curriculum` to any **new** strategy to enable M18. To train on your
existing MIS NPZ files, omit `--smoke_steps`, set the desired model/configuration
as in `mis_scripts/train`, and supply actual data paths, for example:

```sh
python -m training.train_mis --data datasets/graphs.npz --label datasets/labels.npz --batch_size 32 --num_steps 1000 --masking_config configs/masking/heat.json --logdir logs/m4 --savedir ckpts/m4 --save_interval 100
python -m training.train_mis --data datasets/graphs.npz --label datasets/labels.npz --batch_size 32 --num_steps 1000 --masking_config configs/masking/m16_curriculum.json --logdir logs/m16-m18 --savedir ckpts/m16-m18 --save_interval 100
# Resume: train_config (including masking) and absolute step come from checkpoint.
RESUME_LOG=true python -m training.train_mis --data datasets/graphs.npz --label datasets/labels.npz --ckpt ckpts/m16-m18/step100.ckpt --logdir logs/m16-m18 --savedir ckpts/m16-m18 --save_interval 100
```

On PowerShell set `$env:RESUME_LOG='true'` before the resume command. Explicit
`--masking_config`, `--mask_strategy`, and `--mask_curriculum` override checkpoint
settings in that order. To disable saved curriculum use a JSON with
`"curriculum": false`. New-strategy training stops at `num_steps`; M0 retains the
historical unbounded loader loop, and `--smoke_steps` bounds either path for tests.

JSON files use the flat fields in `masking/strategies.py:MaskingConfig`; unknown
fields or unsupported algorithms raise errors. Examples are in
[`configs/masking`](configs/masking). Main controls:

| Group | Fields (defaults) |
|---|---|
| Selection | `selection=weighted` or `topk`, `alpha=1`, `epsilon=1e-6`, `uniform_mix=0.9` (10% uniform) |
| Degree | `degree_mode=high` (`low`, `uniform`), `degree_alpha=1`, `seed_alpha=1` |
| Neighborhood | `k=1`, `num_seeds=1`, `max_seeds=null` (all valid nodes) |
| Heat | `tau=1`, `dt_max=0.1`, `heat_alpha=1`, `laplacian=random_walk_column` (`combinatorial`, `symmetric`) |
| Multi-scale heat | `tau_log_uniform=false`, `tau_min=0.1`, `tau_max=3` |
| Centrality | `centrality=pagerank` or `betweenness`, `damping=0.85`, `tol=1e-6`, `max_iter=100`, `exact_threshold=128`, `sampled_sources=32`, `cache_size=128`, `centrality_alpha=1` |
| MIS dependency | `dependency_variant=unique` or `dependency`, `dependency_normalized=false`, `dependency_alpha=1` |
| Probe | `probe_count=1` (1/2/4), `probe_retention=0.5`, `uncertainty_alpha=1`, `warmup_fraction=0.2` |
| M16 | `uncertainty_seed_scope=solution` or `valid`, `soft_source=false`, `eta=1` |
| M18 | `curriculum=false`, `warmup=0.2`, `full_strategy_at=0.8`, `parameter_ramp=false`, `ramp_parameter=tau`, `ramp_start=0.25`, `ramp_end=2` |

`uniform_mix` is the strategy weight in `(1-uniform_mix)*uniform + uniform_mix*normalized_weight`.
The default adds 10% uniform weight to weighted seed and mask selection. Set `uniform_mix=1` for the previous selection rules.
The separate `alpha` parameter is the score exponent multiplier. `alpha=0` produces uniform selection.
For `topk` and the M2/M3 distance ranking, the uniform component selects an entire set of exactly K nodes uniformly without replacement.
Otherwise `topk` breaks ties randomly and M2/M3 expand unused seeds until K is reachable or `max_seeds` is exhausted.
M16's optional soft heat source applies the same mixture to its initial heat distribution over reliable candidates.
M0 keeps its original Bernoulli sampler and M0_matched is already uniform.

Heat uses sparse matrix-vector Euler iterations with stability-limited dt;
no dense matrix exponential is used in training. Random-walk-column and
combinatorial diffusion preserve ordinary mass, symmetric normalization need not.
Betweenness treats nonzero edges as unweighted. Its CPU LRU cache is keyed by graph
content and algorithm parameters, with graph-derived fixed sampling RNG; it is
in-memory, not persistent or shared across processes. Eigenvector, closeness and
k-core centralities are explicitly unsupported in this phase.

M14 uses normalized binary entropy when the sigmoid head exists. Softmax-only
models use the per-node categorical entropy contribution `-p_i log(p_i)/log(n)`;
this is not binary entropy, and comparisons between head types must be reported
separately. Each probe uses a fresh eval-mode model, detached output, and an
independent partial solution. Only hidden, valid, unconstrained scores are used;
others receive the median reliable selected-node score (or uniform fallback).
Probe decisions never enter the training gradient or alter inference. Static
M14/M16 use a 20% conditional-random warmup; set `warmup_fraction=0` for an
immediate static ablation.

M18 computes `progress=global_step/max(1,total_steps-1)` before the update. It
mixes conditional M0 with the requested strategy per graph from progress 0.2 to
0.8. M16 instead mixes M0→M4 over 0.2–0.5, M4→M16 over 0.5–0.8. No budget is
redrawn and probes execute only when the selected strategy needs them. Optional
`parameter_ramp` varies one named parameter independently; leave it off to isolate
strategy mixing. Difficulty-aware scheduling is deferred. Schedules express a
research hypothesis, not a demonstrated easy-to-hard ordering.

New runs derive masking/JAX randomness from `(seed, absolute_step, device)`;
checkpoint NumPy state restores the original loader's sampling stream. Resuming
with the same dataset, total steps and device topology reproduces updates; old
M0 checkpoints retain their historical RNG semantics. Multi-device integration
is implemented but has not been validated here on GPU hardware.

`logdir/masking.jsonl` records requested/actual strategy IDs, progress, t, K,
retention, seed count, k/tau/exponents, score range/mean, fallback/trimming,
reliability/constraints, cache hits, probe calls/time and total mask time. It does
not store full solutions. It writes one row per batch with per-graph summaries;
for large experiments budget for this log volume. Original TensorBoard losses
remain available. Structural masking adds CPU/device synchronization; probes add
encoder/decoder forwards and this reference implementation does not share probe
features. Benchmark overhead before scaling up.

See [the implementation report](docs/masking_implementation_report.md) for actual
validation results and limitations. No inference/evaluation strategy was changed.



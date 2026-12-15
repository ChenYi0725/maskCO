# Benchmark framework 操作說明

本框架實作 `MaskCO_benchmark_codex_handoff.md` 的 E1–E11 與 E13。
E12 feasibility 是每項的共用檢查，不是獨立 job。預設僅執行 bounded smoke；
不下載資料、不自動進行完整訓練，也不把 smoke/mock 數值當模型效能證據。

## 快速開始

在專案根目錄，使用既有 `.venv-masking` 或依 `requirements-masking-test.txt` 建立環境：

```powershell
$py = '.venv-masking/Scripts/python.exe'
& $py -m benchmarks --help
# 不建立資料或執行模型，僅列出 jobs、資料來源、checkpoint 與成本上界。
& $py -m benchmarks --config configs/benchmarks/smoke.json --dry-run
# 十二項實驗，每個實際訓練 cohort 兩次更新；共用 source checkpoints。
& $py -m benchmarks --config configs/benchmarks/smoke.json
# 所有 19 個主要方法的 E1/E2 smoke（M0 + 9 static + 9 M18）。
& $py -m benchmarks --config configs/benchmarks/smoke_methods.json
# 只驗證 runner/資料/指標路徑；所有結果都標記 backend=mock。
& $py -m benchmarks --config configs/benchmarks/smoke.json --backend mock --output .artifacts/benchmark-mock
```

Mock 不產生訓練 checkpoint 或 E2 曲線；E2 會是 unsupported，不能解讀成訓練效率測試通過。
預設 E7 的 MaxCut 也明確標為 unsupported，因此整個 E7 job 是 partial，而非掩蓋子項。
CPU 原生 decoding library 未安裝時，`original_native` 會回報 unsupported。

## 十二項實驗與實際功能

| ID | 功能 | 額外訓練與控制 |
|---|---|---|
| E1 | ID 求解品質、可行性、gap、paired W/T/L、greedy/local-search 基準 | 共用 source checkpoint；固定 inference |
| E2 | 每個 validation checkpoint 實際重新求解；step/epoch/time-to-target、censored history | 可選 train callback，不用 train loss 冒充求解品質 |
| E3 | add/delete/rewire、uniform/local/conflict stress、共同 conflict repair、cold/warm/stream | 權重不更新；新圖重新求 reference；記錄 ID mapping 和實際修改數 |
| E4 | stratified nested subsets、固定 updates 或 epochs、獨立圖數及 reuse | 100% cohort 重用 E1/E2；其他 subset 有各自 checkpoint |
| E5 | expected-degree 與 fixed-p 分開的跨規模 zero-shot | 同一 source checkpoint；大圖必須提供 reference manifest |
| E6 | ER/BA/WS/regular/SBM、degree matching 診斷與圖統計 | 同 N、零樣本、不偷偷 target fine-tune |
| E7 | MVC/MaxClique native-label target adapters；scratch/frozen encoder/full encoder fine-tune；直接歸約基準 | 所有 source 方法共用 target M0、decoder 初始化、target 資料；scratch target checkpoint 跨 source 重用 |
| E8 | NFE、wall time、候選數 budgets、推論 mask ablation、anytime trace | 實際 encoder/decoder/probe 計數，warmup 分離、工作完成後同步檢查 timeout |
| E9 | random-greedy/min-degree/local-search 初解、destroy/reconstruct、best incumbent | 初解不使用 reference；gain、gap closure、Jaccard change |
| E10 | reference tiers 重訓、context retention/集中遮蔽/alternative context | clean checkpoint 共用；小圖 conditional optimum，大圖不冒充有 conditional reference |
| E11 | B 候選、重複與失敗計數、best-of-B、Jaccard/Hamming、多樣性品質門檻 | 相同 temperature adapter，原始候選與 trace 全數保存 |
| E13 | motif/block 組合、disjoint/chain/ring/tree/random wiring、component baseline | exact additivity 檢查；無 composition-trained source 時只稱 structural OOD exploratory |

目前 E3 不支援增刪節點；node mapping 對 edge changes 是 identity。
E3B fine-tuning 的基本元件與 E7 共用，但尚未提供獨立 adaptation-split 排程。
E5 matched-scale scratch 上限為後續額外 cohort，未當作 zero-shot 結果。
E13 不宣稱已完成所有 same-density/matched-degree composition 確認實驗；
目前每個 cell 都保存 intra/cross-edge 與 block 設定，供後續建立嚴格控制組。

單項指令範例（其他 E ID 可直接替換）：

```powershell
& $py -m benchmarks --experiment E1 --strategy M0 M1 --seed 42 --curriculum both --output .artifacts/benchmark-e1
& $py -m benchmarks --experiment E3 --strategy M0 --output .artifacts/benchmark-e3
& $py -m benchmarks --experiment E7 --strategy M0 --output .artifacts/benchmark-e7
& $py -m benchmarks --experiment E11 --strategy M0 --output .artifacts/benchmark-e11
# 各 ID 都可單獨執行；共用 output 才能重用 source/subset/tier checkpoints。
foreach ($id in 'E1','E2','E3','E4','E5','E6','E7','E8','E9','E10','E11','E13') {
    & $py -m benchmarks --config configs/benchmarks/smoke.json --experiment $id --output .artifacts/benchmark-selected
}
```

## 共用控制、資料與 reference

所有設定欄位見 `benchmarks/config.py:BenchmarkConfig`，採 flat JSON。
`--strategy`、`--seed`、`--experiment` 可接受多個值；`--curriculum off/on/both`。
M0 不包覆 M18；`M0_matched` 是額外的 uniform matched-budget 基準，不計入主要 19 組。
`masking` 欄位可以放既有 `MaskingConfig` 的參數；training strategy 與 inference mask 分開。

Source 訓練重用 `training.train_mis.train_mis()`、原 loss/optimizer 與既有 pickle checkpoint
格式，只安裝可選 benchmark callback。舊 CLI 不安裝 callback，M0 的 full-array Bernoulli
與 RNG split 順序不變。benchmark 使用獨立的 deterministic PairedLoader，使各方法的
graph order 不受 mask/probe 消耗 RNG 次數影響。新策略另分離 budget RNG，配對各圖 t/K。
模型初始 seed、optimizer、LR、batch、總步數、validation 頻率及預算均納入 cohort key。

Smoke 使用明確標示的合成小圖，逐圖 exact branch-and-bound 求 reference；沒有正式資料
時不偽裝成原 ER/RB benchmark。`screening/full` 必須提供 manifest 或原 NPZ 的明確來源。
原 MIS 資料不自動拆分，避免不知情地造成同源洩漏；請先建立獨立 train/validation/test/
confirmation。來源 block 與變體透過 parent/group ID 保持同 split。

Manifest schema：

```json
{
  "schema_version": 1,
  "graphs": [
    {
      "task": "mis", "graph_id": "...", "content_hash": "...",
      "parent_id": null, "group_id": "...", "split": "train",
      "N": 8, "E": 10, "family": "er", "seed": 1234,
      "generator_params": {"p": 0.3}, "edges": [[0,1]],
      "reference": [1,0,1,0,0,1,0,0], "reference_value": 3,
      "reference_quality": "provided_reference", "reference_provenance": "solver/version/budget",
      "solver_status": "provided", "proven_optimal": false,
      "reference_seconds": null,
      "mean_degree": 2.5, "degree_variance": 1.0, "density": 0.357,
      "components": 1, "clustering": 0.2
    }
  ]
}
```

這是欄位示意，不能直接作有效圖資料；請用 `make_record()` 或 NPZ importer 計算真實 edges、
hash 與統計。`validate_manifest()` 會檢查內容 hash、reference feasibility、objective、
duplicate ID、跨 split 的 content/group/parent。無法自動辨識未標示親緣的同構圖。

原 NPZ 匯入設定範例為 `configs/benchmarks/import_npz.json`。labels 仍以原始 `ids` 索引，
不得先重新壓縮 labels 再套舊 IDs。每個 split 可以指定一份或多份來源；graph family、
solver provenance/proven_optimal 由使用者提供，不從檔名猜最優性。
E5 提供的測試圖需在 `generator_params.regime` 標記 `expected_degree` 或 `fixed_p`；
E6 按實際 family/N 選取；缺失 cell 會回報 missing_reference，不自動生成大圖替代。

```powershell
& $py -m benchmarks --config configs/benchmarks/import_npz.json --stage prepare
# 接著使用 results/imported/dataset_manifest.json 作固定 manifest。
```

對 large perturbed/composition/target graphs，可指定本機 reference solver：

```json
{
  "reference_solver": {
    "version": "my-kamis-wrapper-v1",
    "command": ["python", "my_reference_wrapper.py", "--graph", "{graph}", "--output", "{output}", "--timeout", "{timeout}"]
  },
  "reference_timeout": 60
}
```

這只是可選協定，不會下載或安裝 KaMIS。輸入 JSON 是 `{N, edges}`；輸出必須有
`solution`（binary vector）、`status`（optimal/feasible/timeout_with_incumbent）、
`proven_optimal`、`provenance`。未提供或不可行的輸出會失敗，不產生假 reference。
cache key 包含圖內容、command/version 與 timeout；wrapper 變更時必須更新 version。
未受信任的 executable 不應放進此設定；命令採 argv 而非 shell 字串執行。

## 階段、checkpoint 與續跑

```powershell
& $py -m benchmarks --config configs/benchmarks/smoke.json --stage prepare
& $py -m benchmarks --config configs/benchmarks/smoke.json --stage train
# evaluate 不會暗中補訓練；先前沒有 checkpoint 就記 missing_checkpoint。
& $py -m benchmarks --config configs/benchmarks/smoke.json --stage evaluate
& $py -m benchmarks --config configs/benchmarks/smoke.json --stage transfer
& $py -m benchmarks --config configs/benchmarks/smoke.json --stage summarize
# 預設 resume + skip completed。可明確停用或啟用 fail-fast。
& $py -m benchmarks --config configs/benchmarks/smoke.json --resume --skip-completed
& $py -m benchmarks --experiment E1 --strategy M0 --checkpoint ckpts/source/step100.ckpt --output results/external
& $py -m benchmarks --experiment E1 --strategy M0 --run-id SOURCE_RUN_ID --output results/existing-registry
```

Job key 包含實驗、相關設定、method、seed、資料 hash、程式 hash 與實際 source checkpoint
hash；cohort 也記錄 runtime versions/device。Checkpoint resolver 驗證檔案 hash，可選 last
或 best_validation，不能依 test 選 checkpoint。Target checkpoint 有 role/task/policy，
不應當作 MIS source 假冒原訓練方法。外部 checkpoint 沒有訓練曲線時 E2 明確 unsupported。

目前預設 `checkpoint_retention=latest`：新檔回讀／SHA256 驗證、進度提交成功後清除舊權重，
每個 run 只留最新模型；報表與數字歷史仍保存。`best_validation` 必須明確設定 retention=all，
避免只有最新權重卻誤稱最佳驗證模型。寫入途中可能暫時並存新舊檔，驗證失敗不刪舊安全檔。

Source callback 保存原格式 checkpoint，另以 resume.pkl 保存 JAX key、NumPy state 經原
checkpoint 保存、累積 training/validation 時間、最後已提交 step。中斷後不重複 metric step。
PairedLoader 由 absolute step 重新建立資料流。預設 CLI 的歷史 M0 resume RNG 語意不改動。
Target subruns 對已完成、hash 正確的 target checkpoint 可重用；未提交完成的 target subrun
現在亦會依 epoch 間隔保存中途 checkpoint，恢復 optimizer 與資料／mask stream。
使用 `--save-every-epochs 5` 或 JSON 的 `checkpoint_every_epochs` 設定，詳見
[自動存檔與續訓](implementation_map_and_batch_runs.md#7-中斷後續跑與再次執行)。

同一資料、相同 code/runtime/config/device topology 才保證 cache/resume 相容。
程式或設定變更會形成新的 cohort，不把不同 revision 的結果混成同一 paired comparison。

## 推論語意與預算

- `python_maskco`：可攜式 adapter，直接使用既有 encoder/decoder、greedy constraint
  insertion、destroy/reconstruct 與 best feasible incumbent；支援 warm start。
  每次 decoder 後做完整 insertion，相當於單步 reconstruction，**不宣稱與原生多步 solver
  bit-identical**。正式確認實驗須固定 adapter，再另外核對 native 差異。
- `original_native`：使用原 `MISPartialInsertion`，單 decoder-step/cycle、原生 partially_mask。
  目前只支援 original cold-start、不支援 warm/context/diversity stochastic adapter；
  無 native library 或未支援的組合明確報 unsupported，不會偷偷 fallback。
- Primary comparisons 固定同 inference mask。額外 `inference_masks` 可在 E8/E9 比較
  M0 與結構策略；只遮蔽 current incumbent，不可存取 test labels。
  Inference M14/M16 尚缺額外 probe-budget adapter，因此明確拒絕。
- `nfe_budgets` 包含 encoder + decoder + probe；單圖至少 2。`time_budgets` 另列；
  `candidate_budgets` 另以總候選數作 E8 控制。逾時後才完成的候選不當作已取得解。
- Warmup 次數固定，另外計時，不放進 measured NFE。CPU/GPU array 都 block_until_ready
  後計算時間。保存 model-only、mask、end-to-end 推論及 warmup 時間；preprocessing/reference
  不混入 inference latency。CPU smoke 時間不可拿來宣稱 GPU 效能。

## 輸出與分析

```text
OUTPUT/
  run_config.json, plan.json, preprocessing.json, dataset_manifest.json
  checkpoints.json                  # shared source/target registry
  training/RUN_ID/                  # source ckpts, durable resume, validation history
  transfer/TARGET_RUN_ID/           # shared target ckpt + task/policy/hash metadata
  references/                      # optional external solver immutable graph cache
  jobs/JOB_ID/
    job.json, instance_results.jsonl, evaluation_graphs.jsonl
    solutions.jsonl, candidates.jsonl, trace.jsonl, unsupported.jsonl
  summary.json, summary.csv, jobs.csv, instance_results.csv, train_metrics.csv
  transfer_train_metrics.csv       # target validation learning curves
  analysis.json, anytime_nfe.csv, method_benchmark_matrix.csv
  report.md, quality.svg
```

逐圖 objective/gap 後作 macro aggregation，包含 coverage、failure/timeout/OOM、median、
p90/p95/std。Quality 明確是「有可行解的條件平均」，不能忽略成功率。只有 proven_optimal
才能叫 optimality gap；其他是 reference gap，允許負值。ref=0 且非同值時 percent gap 為 NA、
保留 absolute difference。失敗／未執行不填 0。

Paired comparisons 以 training_seed/graph_id 交集計算，提供 paired common N、W/T/L、
95% bootstrap CI；多 seed 時先抽 training seed，再抽其 graph。Graph-level smoke CI 不是
多個獨立訓練 seed 的證據。分析另列 transfer gain、negative transfer、refinement、
尺度／分布 degradation、quality-runtime Pareto，沒有把所有 Benchmark 加權成一個排名。
自動候選方法清單只讀 validation，不用正式 test 挑方法。confirmation split 要獨立評估。

SVG 只呈現實際 conditional gap，coverage/CI 在 CSV；正式研究的 publication plots、
同密度組合確認、跨裝置 latency 與統計檢定仍需依正式設計補做。

## Screening/full 預檢

```powershell
& $py -m benchmarks --config configs/benchmarks/screening.json --dry-run
& $py -m benchmarks --config configs/benchmarks/full_plan.json --dry-run
```

Full 設定預設 `full_training=false`；執行必須明確 `--allow-full-training`，本次未執行。
57 個 source cohorts = 19 methods × 3 seeds；其餘 E 優先共用。E4/E10/E7 的額外 cohort
成本會在 plan 列上界；target scratch 實際會重用，MaxCut 未支援也不會訓練。
GPU 小時未知，不能把 CPU smoke latency 任意外推。

`configs/benchmarks/full_plan.json` 是可檢查的研究計畫模板，不是經確認的最佳超參數。
`original_native` 在 E3/E7/E9/E10/E11 的部分模式不支援；要執行這些受控實驗，請顯式選
固定 `python_maskco` adapter 並將其與原生基線分開報告，不會自動改推論控制變數。

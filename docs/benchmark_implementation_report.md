# Benchmark Framework 實作報告

日期：2026-12-15。依完整閱讀的 `MaskCO_masking_codex_handoff.md` 與
`MaskCO_benchmark_codex_handoff.md` 實作。這次交付是 framework 與 smoke validation，
沒有執行完整模型訓練、沒有下載正式資料、沒有 push 或更改既有推論 CLI。

## 架構與相容性

- Repository 未找到 AGENTS.md；已檢查 README、既有 MIS train/model/dataloader、
  masking、decoder、native insertion、checkpoint、optimizer、logger 與 benchmark 規格。
- Source training 重用既有 `train_mis()`，只增加可選 callback／initial_key。
  不安裝 callback 的既有 CLI 仍採原 M0 路徑、原 loss、model 與 optimizer。
- Benchmark 的 PairedLoader 讓 data stream 與 masking/probe stream 分離；新策略可選
  獨立 budget_rng，配對每 step/graph 的 t 與 K。預設舊 masking API 的 RNG 行為不變。
- 原格式 checkpoint 仍由 `save_ckpt/load_ckpt` 處理。Registry 記錄 bytes SHA256、
  run/method/data hash、source/target role 與 validation 資訊，支援 last/best_validation。
- Benchmark 另保存 durable source resume 狀態（JAX key、累積時間、最後提交 step），
  不改寫舊 CLI 的歷史 M0 checkpoint resume 語意。
- 原生 MIS extension 本機沒有編譯完成，因此真實 CPU smoke 使用明確標示的
  `python_maskco` adapter；它重用現有模型，並非假模型，也不宣稱與 native 多步求解
  bit-identical。`original_native` 缺依賴或不支援的模式明確回報 unsupported。

## 11 項狀態

| 實驗 | Framework / 真實 CPU smoke | 限制 |
|---|---|---|
| E1 Solution Quality | 完成：ID、逐圖 objective/gap、可行性、greedy/local search、paired comparison | 未作正式大圖效能實驗 |
| E2 Training Efficiency | 完成：periodic validation 重新求解、step/epoch/time-to-target、censored、cost breakdown | Mock/external checkpoint 無 history 時 unsupported |
| E3 Perturbation Adaptation | 完成主要 E3A：add/delete/rewire、local/uniform/conflict、repair、cold/warm/stream | Node add/remove、E3B adaptation-split 排程尚未提供 |
| E4 Data Efficiency | 完成：nested stratified subsets、固定 updates/epochs、100% 重用 | 固定 wall-time 訓練為後續選項 |
| E5 Scale Generalization | 完成：固定 degree／固定 p、零樣本、同 checkpoint | 正式各 scale 需獨立可靠 reference；matched-scale scratch 上限另規畫 |
| E6 Distribution Generalization | 完成：ER/BA/WS/regular/SBM、degree tolerance、圖統計 | Regular 用 degree-preserving edge swaps，非宣稱均勻分布抽樣 |
| E7 Transfer Learning | 完成 MVC/MaxClique/MaxCut scratch/frozen/fine-tune、native labels、validation curves | MVC/Clique 為 reduction baseline；MaxCut 另列 direct projection baseline |
| E8 Inference Efficiency | 完成：NFE/time/candidate budgets、cold/warm JIT、trace、mask ablation | 無 feature-cache sharing；native 只支援 cold original 單步/cycle |
| E9 Solution Refinement | 完成：共同初解、best incumbent、gain/gap closure/Jaccard | 傳統基準依實際 greedy-pass/local-search-round budget 分列 |
| E10 Robustness | 完成：reference tier cohorts、context retention/alternative、HiGHS conditional reference | 逾時可行解標為 reference gap；只有已證明最優才報 optimality gap |
| E11 Solution Diversity | 完成：重複/失敗計數、best-of-B、quality gate、Jaccard/Hamming | 未枚舉所有最優解，不聲稱 optimal coverage |

E12 的 feasibility checker 已作為所有 instance 的共同驗證；沒有另開 E12 job。
以上「完成」代表框架路徑及 smoke 可執行，並非完成正式研究矩陣或證明改善。

## 實際測試

環境為 Windows、Python 3.12、JAX/jaxlib 0.5.0、Flax 0.10.4、Optax 0.2.4、CPU。
沒有可用 GPU；未宣稱 GPU/native evaluation 通過。

執行命令：

```powershell
.venv-masking/Scripts/python.exe -m pytest tests -q
.venv-masking/Scripts/python.exe -m benchmarks --config configs/benchmarks/smoke.json --output .artifacts/benchmark-suite-release
.venv-masking/Scripts/python.exe -m benchmarks --config configs/benchmarks/smoke_methods.json --output .artifacts/benchmark-methods-final
.venv-masking/Scripts/python.exe -m benchmarks --config configs/benchmarks/smoke.json --backend mock --output .artifacts/benchmark-mock-release
.venv-masking/Scripts/python.exe -m benchmarks --config configs/benchmarks/full_plan.json --dry-run
.venv-masking/Scripts/python.exe -m training.train_mis --help
git diff --check
```

測試套件包含原先的 masking/model regression 與新增 benchmark tests：

- gap 正負／零分母／optimal vs reference、三任務 feasibility、anytime/censoring、
  duplicate/empty/failed diversity、refinement、paired graph/seed bootstrap。
- exact MIS 對照暴力枚舉、conditional optimum、generator、degree regime、
  nested subsets、NPZ original-ID alignment、content/group/parent split isolation。
- edge perturbation、conflict repair、identity mapping、disjoint additivity、MVC/Clique reduction。
- registry SHA256、validation selection、job key、resume/skip、partial/failure/missing states、
  no-download/full-training guards、explicit mock separation。
- 實際 encoder/decoder NFE 計數、timeout 不接受逾時候選、best incumbent 不下降。
- MVC/Clique target frozen encoder hash 不變、scratch 不載 source、B/C decoder 同初始值、
  target validation objective 存在。
- M0 source benchmark 中斷後續訓與不中斷的 params/optimizer arrays 完全一致，
  train_metrics steps 不重複、累積時間不倒退。
- optional external reference executable 協定、cache 與 unproven reference 狀態。

最後一輪完整測試：**165 passed、1 skipped，115.51 秒**。唯一刻意 skip 是舊測試的
M0＋M18 組合，因 M0 是不包覆 curriculum 的 baseline。`compileall`、舊 training CLI
`--help` 與 `git diff --check` 也通過。

CLI 產物的實際狀態：

| 輸出 | 結果 |
|---|---|
| `.artifacts/benchmark-suite-release` | 歷史批次：11 completed、E7 partial（僅 MaxCut 未支援）；114 instance rows |
| Source 重用 | 3 個實際 source training cohorts（clean、50% subset、remove-20 tier），各兩次更新；其他 E 重用 |
| Target training | MVC/MaxClique × scratch/frozen/fine-tune，共 6 個 target checkpoints，各一次更新及 validation |
| `.artifacts/benchmark-methods-final` | 19 個 source cohorts；19 個 E1＋19 個 E2 jobs 全部 completed |
| `.artifacts/benchmark-mock-release` | 10 completed、E7 partial、E2 unsupported；backend 明確標 mock，沒有假訓練曲線 |
| Full plan | 僅 dry-run，未執行任何 full job |

Smoke 的 timing 僅用來檢查記錄與 censoring，不作硬體性能結論；部分驗證程序同時執行。

## 統一產物與分析

- Dataset manifest 保存 graph/content ID、split/parent/group、generator、N/E/statistics、
  validated reference、provenance/status/proven_optimal；輸入原 NPZ 時不推定最優性。
- 每個 job 保存 config/method/data/checkpoint/code/runtime/environment hash、seed、
  started/finished/status/reason，及原始 graph、solution、candidate 與 event trace。
- 報告包含 macro conditional quality、coverage、failure/timeout/OOM、median/p90/p95/std，
  paired common subset、W/T/L、seed/graph bootstrap CI。
- `analysis.json` 分列 transfer gains、negative transfer、refinement、scale/OOD degradation、
  quality-runtime Pareto。候選方法只依 validation 資料整理，不依 test 選 winner。
- `report.md`、CSV、SVG、common-NFE anytime curves 均由真實保存結果產生；缺失值保留 NA。

完整操作、每個 E 的指令與設定欄位見 `docs/benchmark_framework.md`。

## 新增／修改檔案清單

新增 14 個共用模組：

```text
benchmarks/__init__.py
benchmarks/__main__.py
benchmarks/common.py
benchmarks/config.py
benchmarks/datasets.py
benchmarks/checkpoints.py
benchmarks/metrics.py
benchmarks/inference.py
benchmarks/training.py
benchmarks/transfer.py
benchmarks/experiments.py
benchmarks/runner.py
benchmarks/reporting.py
benchmarks/analysis.py
```

新增設定與測試：

```text
configs/benchmarks/smoke.json
configs/benchmarks/smoke_methods.json
configs/benchmarks/import_npz.json
configs/benchmarks/screening.json
configs/benchmarks/full_plan.json
tests/test_benchmark_metrics.py
tests/test_benchmark_data.py
tests/test_benchmark_inference.py
tests/test_benchmark_runner.py
```

修改／新增整合與文件：

```text
training/train_mis.py                 optional callback / exact benchmark M0 resume key
training/mis_masking.py               optional independent budget RNG bridge
masking/strategies.py                 optional independent budget RNG, default unchanged
.gitignore                           benchmark artifacts/results
README.md                            framework entry points
docs/benchmark_framework.md           full operation/configuration/limitations
docs/benchmark_implementation_report.md
```

這次框架相對既有 masking 實作共 30 份程式／設定／測試／文件；未修改兩份使用者交接規格。
工作目錄開始時就已有先前 masking 變更，未清除或 reset 那些修改。

## Full run 規模與資源

`configs/benchmarks/full_plan.json` 是研究計畫模板，不是已驗證最佳參數：

- 19 方法 × 3 seeds = **57 個 source cohorts**。
- 11 項 × 57 = **627 個主要 evaluation jobs**，不是 627 次 source 重訓。
- E4 額外 subset cohorts 上界 228；E10 額外 reference-tier cohorts 上界 228。
- E7 target runs 上界 2565，包含會重用的 scratch，故是保守上界。
- 本模板 source 192000 updates、target 1000 updates；全部條件直接展開的 update 上界
  101061000。分階段執行及 target scratch 共用會減少實際數量。
- Phase 1 僅 source 的更新數是 10944000。其後應先 screening 選 validation 候選，
  不是立即執行所有 subset/tier/target 組合。
- GPU 小時、顯存及正式 solver labeling 時間：**未知**。未以 CPU smoke 任意外推。

## 明確限制與未執行項目

2026-12-19 新增全套 Server 資料準備與 MaxCut adapter：完整回歸 **213 passed、1 skipped**，
最後 MVC trace/bound 修正後另有 **2 passed** 的真實模型／專項覆核。
小圖真實模型 E1–E11 均 completed，與官方全資料或 server GPU 研究結果分開。
新流程見 [Server 全套操作說明](server_all_benchmarks.md)。

先前求解器整合完整回歸為 **201 passed、1 skipped**；包含 N=28 真實小模型的 E3/E10，
兩項均 completed。SciPy/HiGHS、持久快取與 conditional reference 的設定及執行方式見
[參考解操作說明](reference_solver.md)。以下歷史測試數字保留為先前驗證紀錄。

1. 沒有 full training、正式 ER/RB 資料研究結果、GPU 測試或 native solver 效能結論。
2. node add/remove、E3B adaptation 排程等項目如上表；
   不以 placeholder 數值宣稱完成研究。
3. Python inference 是公開的可攜 adapter。正式論文主表若要求原生推論，必須先編譯原
   extension 並固定 native policy；未支援 warm/context/stochastic 模式需明確另列 adapter。
4. 2026-12-16 已新增 target 中途 optimizer resume 與 source/target epoch 存檔：
   暫存檔 fsync／回讀 SHA256 校驗後原子替換；目前預設 latest-only，成功提交才清除舊權重，
   明確設定 all 才保留 previous progress；另有 metric tail recovery。
   Source 與 frozen-encoder target 中斷後恢復已核對 params/optimizer 與連續訓練一致。
   多 device/GPU 框架路徑未在本機正式驗證。
5. Peak memory 目前在無可攜 counter 的環境明確是 null 並附 reason；未填假 0。
6. Large references 需既有 validated manifest 或明確啟用 SciPy/HiGHS backend／本機 external solver；不自動下載。
   Solver proof/provenance 必須真實；無可靠 reference 的 cell 保留 missing_reference。
   初步 CI 也不等於多 seed 的品質證據。

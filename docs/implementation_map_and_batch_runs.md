# MaskCO 實作總覽、程式位置與全策略批次執行

這份文件整理目前實作的遮蔽策略、Benchmark Framework，以及自動逐策略執行全部
Benchmark 的腳本。程式位置以目前版本的函式名稱與行號標示；修改檔案後行號可能移動，
請優先用函式名稱定位。所有路徑相對於專案根目錄。

## 1. 已實作哪些東西

| 層次 | 內容 | 主要位置 |
|---|---|---|
| 原始基準 | M0 full-array Bernoulli 保留，維持原始 t 與 RNG split 語意 | [training/mis_masking.py](../training/mis_masking.py):10，`mask_mis_labels_bernoulli()` |
| 遮蔽策略 | M1、M2、M3、M4、M5、M6、M12、M14、M16 | [masking/strategies.py](../masking/strategies.py):281，`Masker` |
| Curriculum | M18 是 wrapper，不是另一種互斥策略 | 同檔:264，`curriculum_probabilities()` |
| 訓練整合 | 原 MIS train loop、可選 callback、分離 data/mask/budget RNG、續訓 | [training/train_mis.py](../training/train_mis.py):23，`train_mis()` |
| 資料管理 | Manifest、content/group/split 隔離、生成器、reference、NPZ 匯入 | [benchmarks/datasets.py](../benchmarks/datasets.py):313，`prepare()` |
| Checkpoint | 共用 source/target registry、hash 驗證、last/best-validation | [benchmarks/checkpoints.py](../benchmarks/checkpoints.py):5，`CheckpointRegistry` |
| 實驗管理 | 12 項 E、控制條件、失敗狀態、source/subset/tier 重用 | [benchmarks/runner.py](../benchmarks/runner.py):56，`Runner` |
| 指標與分析 | gap、feasibility、paired CI、anytime、多樣性、transfer、Pareto | [benchmarks/metrics.py](../benchmarks/metrics.py):6；[analysis.py](../benchmarks/analysis.py):9 |
| 結果報告 | 原始 CSV/JSONL、summary、report、分析表 | [benchmarks/reporting.py](../benchmarks/reporting.py):22，`summarize()` |
| 新增批次入口 | 每個方法跑每個 E，逐次保存、日誌、resume、版本檢查 | [scripts/run_all_benchmarks.py](../scripts/run_all_benchmarks.py):123，`run_batch()` |
| 新增不可覆寫快照 | 原始輸出副本、數字結論、baseline、SHA256 manifest | [benchmarks/archive.py](../benchmarks/archive.py):80，`export_attempt()` |
| 新增圖表輸出 | 非互動 Matplotlib，PNG／SVG／PDF | [benchmarks/figures.py](../benchmarks/figures.py):25，`render_figures()` |

原始模型、loss 與舊 CLI 仍保留。新策略第一階段只針對 MIS 的 node solution；TSP/CVRP
沒有默默套用 MIS mask。Smoke 不等於正式訓練研究成果，也不能用來宣稱某種 mask 最佳。

## 2. MIS 的資料與原始流程

正式訓練圖與參考解需由使用者下載／準備，再指定 `--data` 與 `--label`；專案不會在
一般訓練時自動下載。原設定主要是 ER 與 RB，並不是涵蓋所有分布。Benchmark 的 smoke
另明確產生小圖與 exact references，僅用來驗證流程。

```text
graph adjacency + binary reference labels
    ↓ 抽每圖 t（保留機率）
遮蔽選中節點，形成 partial solution
    ↓
原 MIS encoder / decoder / loss / optimizer
    ↓
checkpoint → 固定推論 adapter → 每張圖的解與指標
```

Mask 只移除 reference 中的有效 1，不把 0 改成 1、不移除 graph 的節點或邊。
Adjacency attention bias 仍在 [models/MISModel.py](../models/MISModel.py):188、215 傳入；
solution 狀態則透過 decoder 的 `chosen_bias` 加入特徵。兩者是不同的訊號。

## 3. 各遮蔽策略的位置

| 方法 | 意義 | 程式位置 |
|---|---|---|
| M0 | 原始隨機 Bernoulli 保留 | `training/mis_masking.py:10` |
| M0_matched | 條件於共同 K 的均勻 baseline | `masking/strategies.py:288`，策略名稱 `random` |
| M1 | degree high／low／uniform | `masking/strategies.py:376` |
| M2/M3 | random／degree seed 的 k-hop BFS、距離裁切與補齊 | 同檔:404、416 附近的 `endswith('khop')` 分支 |
| M4/M5 | random／degree seed 的 heat diffusion | 同檔:171 `diffuse()`，及:445 附近 heat 分支 |
| M6 | PageRank／exact 或 sampled-source Brandes betweenness | 同檔:220 `centrality_scores()`、:379 |
| M12 | MIS unique／fractional dependency | 同檔:205 `dependency_scores()`、:397 |
| M14 | 獨立 probe 的可靠 hidden-node entropy | 同檔:343、400；`training/mis_masking.py:36` |
| M16 | uncertainty seeds + 共用 heat core | 同檔:407、447 |
| M18 | 每圖隨訓練進度混合策略；M16 為 M0→M4→M16 | 同檔:264 |

共同機制在 `Masker.sample()`：每圖有效移除數 K 只抽一次，支援 original_count 或
fixed_budget、weighted/top-k、不放回抽樣、padding 排除、fallback 與 diagnostics。
`training/mis_masking.py:46` 的 `prepare_mask_batch()` 負責 CPU 圖演算法與 JAX probe 橋接。

M18 關閉與開啟分開比較，因此主要方法共有 **1 + 9×2 = 19 組**；M0 不另外包 M18。
M0_matched 是可選的額外對照，不包含在預設 19 組中。

## 4. 12 項 Benchmark 的位置與支援範圍

| E | 功能 | 主要位置 |
|---|---|---|
| E1 | 求解品質、可行性、reference/optimality gap、greedy/local-search baseline | `benchmarks/experiments.py:16`、`runner.py:312` |
| E2 | 固定 validation 重新求解、訓練效率、達標/censored history | `runner.py:340`、`training.py:38`、原 train callback `training/train_mis.py:160` |
| E3 | edge add/delete/rewire、repair、cold/warm/stream | `experiments.py:20`、`datasets.py:403/439` |
| E4 | nested subsets、固定 updates/epochs、100% checkpoint 重用 | `runner.py:429/461`、`datasets.py:388` |
| E5 | 固定 expected degree／固定 p 的跨規模 zero-shot | `experiments.py:44` |
| E6 | ER/BA/WS/regular/SBM 的跨分布測試 | 同上；`datasets.py:111` |
| E7 | MVC／MaxClique scratch、frozen、fine-tune、直接 reduction 對照 | `runner.py:362`、`transfer.py:109` |
| E8 | NFE/time/candidate budgets、推論 mask ablation、anytime | `experiments.py:63`、`inference.py:30` |
| E9 | 不同可行初解的 refinement、gain、gap closure | `experiments.py:78`、`metrics.py:36` |
| E10 | reference tiers 與 context retention／conditional reference | `runner.py:204/461`、`experiments.py:110`、`datasets.py:452` |
| E11 | B 候選、重複/失敗、多樣性、品質門檻 | `experiments.py:89`、`runner.py:230`、`metrics.py:71` |
| E13 | motifs、block wiring、exact additivity、component baseline | `experiments.py:94`、`runner.py:290` |

E12 feasibility 已是所有 E 的共用指標，不是遺漏。MaxCut 無 adapter，會如實標記
unsupported；E7 因此可能是 partial。Mock 沒有實際訓練歷程，E2 會是 unsupported。
圖表與數字報告仍會保存這些狀態，而不是捏造有效品質。

目前限制仍包含 E3 node operations／E3B adaptation 排程、E13 第二階段嚴格 matched-density
確認組、GPU/native 大規模效能測試等，詳見 [既有實作報告](benchmark_implementation_report.md)。
Python adapter 用於可攜式測試，不宣稱與原生多步 solver 完全相同。

## 5. 新增的一鍵批次腳本

### 安裝執行與畫圖依賴

```powershell
# 在專案根目錄；已存在的隔離環境可直接沿用。
.venv-masking/Scripts/python.exe -m pip install -r requirements-benchmark-batch.txt
```

`requirements-benchmark-batch.txt` 包含既有 CPU 測試依賴及 Matplotlib。
圖表使用 Agg backend，不開啟 GUI；字體 cache 使用暫存目錄，不寫入使用者受保護的 home。

### 一次跑所有策略與所有 Benchmark

```powershell
.venv-masking/Scripts/python.exe -m scripts.run_all_benchmarks
```

也支援直接執行：

```powershell
.venv-masking/Scripts/python.exe scripts/run_all_benchmarks.py
```

**預設是小規模 smoke，不是完整訓練。** 預設展開 19 組方法 × 12 個 E × 1 seed，
共 **228 個 Benchmark 組合**。實際順序為一個方法跑完全部 E，再換下一個方法。
每個 source cohort 會共用 checkpoint；E4 subset、E10 tier、E7 target 需要額外小規模更新。
不是每項 Benchmark 都重新從頭訓練一份模型。

每次新執行會在 `results/batches/時間戳-profile/` 建立新目錄，不覆寫上次實驗。

### 先看計畫，不執行模型

```powershell
.venv-masking/Scripts/python.exe -m scripts.run_all_benchmarks --dry-run --plan-file results/batch-plan.json
```

可核對 jobs、source cohorts、額外 subset/tier/transfer 成本上界；時間成本沒有實測時保留未知。

### 限制策略或 E，進行小測試

```powershell
# 真實模型：兩個策略，各跑 E1/E2，全部輸出 PNG、SVG、PDF。
.venv-masking/Scripts/python.exe -m scripts.run_all_benchmarks --strategy M0 M1 --curriculum off --experiment E1 E2

# 僅驗證完整 12 項批次／存檔路徑。Mock 不代表模型品質結果。
.venv-masking/Scripts/python.exe -m scripts.run_all_benchmarks --backend mock --strategy M0 M1 --curriculum off

# 多個獨立 training seeds；每個 seed 的輸出分開保存。
.venv-masking/Scripts/python.exe -m scripts.run_all_benchmarks --seed 42 43 44 --output results/my-batches

# 只輸出 PNG，減少圖檔數量。
.venv-masking/Scripts/python.exe -m scripts.run_all_benchmarks --plot-formats png
```

`--config` 是基本設定；全新 batch 預設仍展開全部方法與全部 E。
若要限制範圍，請明確指定 `--strategy`、`--experiment`、`--curriculum`。

### 正式資料／完整訓練

```powershell
# 先準備獨立 train/validation/test/confirmation manifest；不會自動下載。
.venv-masking/Scripts/python.exe -m scripts.run_all_benchmarks --config configs/benchmarks/screening.json --dry-run
.venv-masking/Scripts/python.exe -m scripts.run_all_benchmarks --config configs/benchmarks/full_plan.json --dry-run
```

只有明確加上 `--allow-full-training` 才能執行 full profile。現階段沒有代為執行完整訓練。
若需要 warm/refinement/diversity 等原生 adapter 未支援的組合，請在自訂 config 中明確選擇
`python_maskco` 並分開報告；腳本不會偷偷改 adapter，也不會以合成大圖替代缺失 reference。

## 6. 每次執行會保存哪些東西

```text
results/batches/<timestamp>-smoke/
  batch_config.json                  完整生效設定
  batch_plan.json                    全部方法 × E × seeds
  batch_environment.json             Git/code/runtime/device/入口腳本版本
  batch_state.json                   每個組合的最新狀態
  batch_results.jsonl                逐次嘗試紀錄，append，不覆寫歷史
  console.log                        程式標準輸出與錯誤輸出
  source_snapshot/                   當次 Python source 與規格／依賴副本
  dataset_manifest.json              共用資料、split 與 reference
  checkpoints.json                   共用 source/target checkpoint 索引
  training/, transfer/, references/  原框架資料及 checkpoint
  jobs/<job_id>/                     目前 job 原始輸出
  snapshots/
    M1_static/
      E5/
        seed-42/
          <attempt-timestamp>/
            jobs/<short_id>/         原始 job、逐圖結果、解、候選與軌跡副本
            training/, transfer/     相關的訓練／validation 指標副本
            shared_artifacts.json    共用資料與 checkpoint 的位置、hash
            summary.json, summary.csv, instance_results.csv
            conclusions.json         機器可讀的數字結論
            conclusions.csv          各控制條件統計與配對比較
            conclusions.md           可閱讀的數字摘要及失敗原因
            report.md, analysis.json, anytime_nfe.csv
            figures/
              status.png/.svg/.pdf
              gap-mis.png/.svg/.pdf
              anytime-mis.png/.svg/.pdf       有 trace 才產生
              source-validation.*            有訓練 history 才產生
              target-validation.*            有 target history 才產生
              no-results.*                   沒有數值時的狀態說明圖
            figures_manifest.json
            snapshot_manifest.json  所有保存檔案的 SHA256
    M1_M18/...
    M0_static/...
  summary.*, report.md, analysis.json, conclusions.*
  figures/                          整個 batch 的總圖表
```

每個組合完成後立即匯出，不必等全部 228 項完成。Snapshot 會附同 seed 的 M0 baseline，
若有可比較資料才計算 paired common N／差異／95% CI；沒有 baseline 就保留 NA。
Checkpoint binaries 與完整資料只在 shared root 保存一次，不複製數百份；各 attempt 保存
原始結果副本、訓練指標及 checkpoint 路徑／hash。請整個 batch 目錄一起備份。

數字結論分 experiment／condition／task／method，包含 coverage、mean/median/std gap、
paired M0 N、objective difference 與 CI。不同預算與不同 E 不合成一個武斷總排名。
圖表顯示 smoke/mock 標記；histogram 是描述性觀察，控制條件比較應讀詳細表格。

**不保證每項都有品質圖或 learning curve**：未產生有效數值時只畫狀態圖與 no-results 圖，
保存原因；沒有模型 history 就不捏造曲線。逾時、OOM、缺 checkpoint/reference 與 unsupported
都保留，不能當作 gap=0。準備資料失敗時會保存 `preparation_failure.json`，各 planned job
標為 not_started，不假裝已執行 Benchmark。

## 7. 中斷後續跑與再次執行

### 依 epoch 自動儲存進度（2026-12-16 新增）

```powershell
# 每 5 個有效 epoch 儲存 source 與 E7 target 的訓練進度。
.venv-masking/Scripts/python.exe -m scripts.run_all_benchmarks --save-every-epochs 5

# 中斷／重新開機後，仍使用原本 batch 目錄。
.venv-masking/Scripts/python.exe -m scripts.run_all_benchmarks --resume results/batches/<timestamp>-smoke
```

也能在 JSON 設定 `"checkpoint_every_epochs": 5`，或於單獨 benchmark CLI 使用
`python -m benchmarks --save-every-epochs 5 ...`。存檔頻率可以在 resume 時調整；
它不更動模型／資料／masking 設定。

- 有效 epoch = `processed_graphs / 該 cohort 的 unique training pairs`。因 loader 以 replacement
  抽樣，這是資料量等效的 epoch，不表示每張圖剛好看過一次。E4 subset、E7 target 各按自己的資料量計算。
- 跨過間隔的第一個完整 update 會保存；最後一步與 validation checkpoint 也會保存，
  因此可能比設定的 epoch 間隔更頻繁。未設定時保留 source 原本每步保存，E7 target 預設每 epoch 保存。
- 保存模型、optimizer、step/epoch、亂數／資料流恢復所需資訊、訓練時間與設定 fingerprint。
  E7 現在也能從未完成的 target training 中途繼續，不必整段重來。
- 寫入採同目錄暫存檔 → flush/fsync → 回讀 SHA256 校驗 → 原子切換進度；驗證失敗時
  不替換舊的安全進度。切換成功後才刪除舊權重，預設每個 run **只保留最新一份**。
- Source 在 `training/<run_id>/` 保留最新 `stepN.ckpt` 與 `resume.pkl`；target 訓練中保留
  最新 `target-stepN.ckpt` 與 `target_resume.pkl`，完成後只留 `target.ckpt`，進度指標同步指向它。
  預設不再累積 `.previous.pkl` 或早期 step 檔。正在寫入／尚未完成提交時可暫時有新舊兩份。
- 只清理該 run 直接目錄內的編號 checkpoint，不動其他 run、外部 checkpoint 或歷史 CSV／圖表。
  已有舊檔會在下一次成功提交／恢復清理時移除；舊權重刪除後不能再載入早期模型。
- JSON 的 `checkpoint_retention` 預設是 `latest`，checkpoint selection 使用 `last`。
  研究若明確需要 `best_validation`，需設定 `checkpoint_retention: "all"`，否則會拒絕衝突設定；
  不會偷偷將「最佳驗證」改成「最後一步」。`all` 才會保留歷史權重及 previous progress。
- 恢復時會移除尚未提交的 metric rows，並處理最後一行被截斷的 JSONL，避免重複 step。
  中斷後只能回到最近**成功完成**的存檔，之後未存的更新仍須重跑；硬碟實體故障不能靠軟體存檔保證。

程式位置：`common/progress.py`（epoch 邊界、atomic write／回讀校驗、latest retention、metric recovery）、
`training/ckpt_utils.py`（原格式 checkpoint 安全寫入）、`benchmarks/training.py`（source）、
`benchmarks/transfer.py`（E7 中途恢復）、`benchmarks/config.py`（設定）與批次 CLI。

目前完整回歸驗證為 **189 passed、1 skipped**（2026-12-16）。測試包含 epoch 邊界、
source/target 中斷後 params 與 optimizer 完全一致、凍結 encoder 不變、latest-only 實際檔案數、
新檔回讀失敗保留舊檔、大型 PickleBuffer、安全清理範圍、metric 尾端修復與 CLI 設定。
保留歷史／損壞回退的測試明確使用 `checkpoint_retention: "all"`，不代表 latest 模式另留舊副本。
測試只執行小模型更新及模擬中斷，未執行完整模型訓練，也未真的關閉電腦電源。

### 批次結果與明確重跑

```powershell
# 使用先前 console.log 顯示的完整 batch 目錄。
.venv-masking/Scripts/python.exe -m scripts.run_all_benchmarks --resume results/batches/<timestamp>-smoke

# 明確重跑已完成的 evaluation；原本的 snapshot 全部保留，再建立新 attempt。
.venv-masking/Scripts/python.exe -m scripts.run_all_benchmarks --resume results/batches/<timestamp>-smoke --rerun-completed
```

預設續跑會驗證已完成 snapshot 的所有檔案 hash，完整的就跳過；失敗、partial、unsupported
或匯出損壞的會重新嘗試。核心 source checkpoint 仍由原 registry/resume 重用。
同一 logical job 再執行，舊 snapshot 與舊 `batch_results.jsonl` 紀錄不會被覆寫。

程式、runtime、裝置或數值設定變更後，請開新 batch。Resume 會拒絕混用不同控制條件。
圖表格式可以另選；它不改模型數值條件。預設遇到單項失敗會繼續下一組；若加
`--fail-fast`，仍先保存當次狀態／可匯出的結果後才停止。
若已完成的 snapshot 沒有新的圖檔格式，請搭配 `--rerun-completed` 產生新 attempt，
原有圖表仍保留。

匯出途中失敗的目錄有 `.incomplete` 標記檔，manifest status 為 incomplete；原始 job
仍在 `jobs/`，不會刪除。後續可修正依賴後續跑建立完整 snapshot。只有 manifest status
為 exported 才算完成。Windows 快照內使用短 hash，並以小型 manifest 提交完成狀態，
避免長路徑與掃描程式鎖住目錄時無法 rename；完整 job ID 仍保存在 JSON。

## 8. 本次新增與驗證

新增程式／依賴／測試：

- `scripts/run_all_benchmarks.py`：完整批次入口。
- `benchmarks/archive.py`：原始結果快照與數字結論。
- `benchmarks/figures.py`：PNG/SVG/PDF 圖表。
- `requirements-benchmark-batch.txt`：含 Matplotlib 的安裝清單。
- `common/progress.py`、`tests/test_epoch_checkpoints.py`：epoch 自動存檔、安全寫入與中斷續訓驗證。
- `tests/test_benchmark_batch.py`：228 組計畫、圖表／數值保存、baseline pairing、resume、
  舊快照不變、full guard、設定隔離及日誌結束行為。

本次只執行小範圍真實模型及 mock 整合驗證，不執行 228 組完整預設矩陣或 full profile。
完整回歸測試結果為 **170 passed、1 skipped**；Windows 快照提交調整後，另外重跑的
5 項批次專用測試也全部通過。唯一 skip 是原有 M0 不包 M18 的測試組合。

本次保存的整合驗證產物（專案本機路徑）：

| 驗證 | 保存位置 | 結果 |
|---|---|---|
| M0/M1 真實模型，各 E1/E2 | `.artifacts/benchmark-batch-real-safe/20261215T134143.835003Z-smoke/` | 4/4 組完成且快照 hash 正確；PNG/SVG/PDF 各 14 份 |
| M0/M1 mock，各全部 12 項 E | `.artifacts/benchmark-batch-matrix-safe/20261215T134144.371778Z-smoke/` | 24/24 組都有完整匯出；PNG/SVG/PDF 各 74 份 |

第二項 batch 為 partial，是因 mock E2 沒有 training curve、E7 包含未支援 MaxCut，
不是圖表／數字匯出失敗；24 份 snapshot manifest 的全部檔案 hash 均已核對。
檢查各目錄的 `conclusions.md`、`batch_state.json` 與 `snapshots/` 即可。

整個框架的更詳細規格與既有測試紀錄，另見 [Benchmark 操作說明](benchmark_framework.md)、
[Benchmark 實作報告](benchmark_implementation_report.md)、
[遮蔽策略實作報告](masking_implementation_report.md)。

# MaskCO 目前實驗方案與進度報告索引

本文件描述目前預定執行的策略、實驗、設定與產物，不宣稱所有項目已完成，也不預先宣稱任一策略較好。
實際完成狀態以 server 各批次的 `batch_state.json`、`batch_results.jsonl` 與原始結果為準。

## 1. 研究目的與實驗範圍

比較訓練時不同 MIS 解遮蔽方式對求解品質、學習效率、泛化、魯棒性與遷移的影響，
並額外比較 M16 開啟與關閉 M18 的差異。

| 項目 | 目前方案 |
|---|---|
| 來源任務 | Maximum Independent Set（MIS，最大獨立集） |
| 方法 | 11 種策略全部開啟 M18，額外加入 M16 無 M18，共 12 組 |
| 訓練 seed | 僅 42 |
| Benchmark | E1–E11，每個方法均執行 |
| E7 範圍 | 僅 MIS → MaxClique、finetune；無直接歸約／投影基準 |
| 評估工作 | 12 × 1 × 11＝132 項；不是 132 張測試圖 |
| 訓練 run | 36 個來源＋12 個目標微調＝48 個 |
| 更新總量 | 36 × 192,000＋12 × 10,000＝7,032,000 updates |

設定來源：

- [專用預算與方法矩陣](../configs/benchmarks/server_m18_clique_overrides.json)。
- server 產生的完整設定：`configs/benchmarks/server_m18_clique.json`（需依操作文檔產生）。
- 批次真正使用的設定：`<BATCH>/batch_config.json`；報告應以這份為準。
- [Git 同步、啟動與恢復操作](m18_clique_long_training.md)。

## 2. 遮蔽定義與策略

這裡遮蔽的是參考 MIS 解中的已選節點標籤，使模型根據圖與部分解重建完整解；
不直接刪除圖的節點或邊，也不是 transformer 的 attention bias。

M0 保留原始 full-array JAX Bernoulli 抽樣。其餘策略在預設 `original_count` 預算下，
每張圖抽一次 `K ~ Binomial(|S|, 1-t)`，再選出恰好 K 個參考解中的已選節點遮蔽。
因此主要比較遮蔽位置的選擇方式；不能將不同 RNG 路徑誤認為逐次遮蔽完全相同。

策略共用設定定義於 [MaskingConfig](../masking/strategies.py)，主要邏輯為 `Masker.sample`。

| 策略 | 目的與選擇方式 | 目前預設設定 | 程式位置 |
|---|---|---|---|
| M0 | 原始隨機基準；各標籤獨立決定保留 | 原始 Bernoulli；M18 開啟 | [mis_masking.py](../training/mis_masking.py)：`mask_mis_labels_bernoulli`；[train_mis.py](../training/train_mis.py)：`train_mis` |
| M0_matched | 在匹配遮蔽數量分布下提供均勻隨機對照 | strategy=`random`，選 K 個不重複解節點；M18 開啟 | [config.py](../benchmarks/config.py)：`method_config`；[strategies.py](../masking/strategies.py)：`Masker.sample`、`choose` |
| M1 | 依連接數挑選節點，測試度數資訊是否有幫助 | degree_mode=`high`、degree_alpha=1；M18 開啟 | `Masker.sample` 的 `degree` 分支 |
| M2 | 由隨機種子附近形成局部遮蔽 | k=1，優先選近鄰；不足時依實作補足 K；M18 開啟 | `Masker.sample` 的 `random_khop` 分支 |
| M3 | 測試高度數種子引導的局部遮蔽 | 與 M2 同流程，種子依度數加權；M18 開啟 | `Masker.sample` 的 `degree_khop` 分支 |
| M4 | 由隨機種子熱擴散，形成平滑的圖結構遮蔽 | tau=1、dt_max=0.1、random_walk_column、num_seeds=1；M18 開啟 | `Masker.sample` 的 `random_heat` 分支；`diffuse` |
| M5 | 測試度數引導種子與熱擴散的組合 | 與 M4 同擴散，種子依度數加權；M18 開啟 | `degree_heat` 分支；`diffuse` |
| M6 | 測試圖中結構重要性對遮蔽選擇的影響 | centrality=`pagerank`、damping=0.85；M18 開啟 | `centrality_scores`；`centrality` 分支 |
| M12 | 以 MIS 排除依賴挑選有結構影響的已選節點 | dependency_variant=`unique`、不做度數正規化；M18 開啟 | `dependency_scores`；`mis_dependency` 分支 |
| M14 | 優先遮蔽模型較不確定的位置 | probe_count=1、probe_retention=0.5、warmup_fraction=0.2；M18 開啟 | `uncertainty` 分支；[mis_masking.py](../training/mis_masking.py)：`probe_scores`、`uncertainty_from_logits` |
| M16（無 M18 對照） | 由可靠的不確定性分數選種子，再熱擴散 | uncertainty_seed_scope=`solution`、soft_source=false，其餘沿用 probe／heat 預設；M18 關閉 | `uncertainty_heat` 分支；`diffuse`；`probe_scores` |
| M16＋M18 | 避免訓練初期過度依賴尚不穩定的不確定性分數 | curriculum=true、warmup=0.2、full_strategy_at=0.8、parameter_ramp=false | `curriculum_probabilities`；`Masker.sample` |

表中未另附連結的函式都位於 [masking/strategies.py](../masking/strategies.py)。
預設加權抽樣不是保證每次都選最高分；最終有效參數可在 `method_config` 及批次設定核對。

M12 的 `unique` 分數計算：先找出僅被一個已選 MIS 節點相鄰排除的未選節點，再將數量加總到其相鄰已選節點。
熱擴散以稀疏 Euler 更新近似 `exp(-tau L)`；目前不是直接求完整矩陣指數。

### M16＋M18 的階段

| 訓練進度 | 實際混合 |
|---|---|
| 0–20% | 均勻隨機遮蔽 |
| 20–50% | 隨機遮蔽逐步轉為 M4 隨機熱擴散 |
| 50–80% | M4 逐步轉為 M16 不確定性熱擴散 |
| 80–100% | M16 |

M16 無 M18 版本仍保留既有 uncertainty warmup；關閉 M18 不代表關閉所有 warmup。
其他非隨機策略使用 M18 的 random→指定策略混合。M0＋M18 保留原始 Bernoulli 路徑，
M0_matched＋M18 為 random→random，兩者都是退化對照，不引入實質 curriculum 改變。
本方案不含 M0=False；現有報表 paired_vs_M0 尋找無 M18 的 M0，故相關配對欄位為 NA／common_count=0，
不會自動將 M0=True 冒充 M0=False。各方法品質與 coverage 仍照常保存。

## 3. 模型、訓練與資料設定

| 項目 | 設定 |
|---|---|
| 模型 | encoder／decoder layers=[6,12]、embed_dim=256、heads=4、qk_norm=true、softcap=null |
| 運算 dtype／batch size | bfloat16／4 |
| 來源訓練 | 每 run 192,000 updates；AdamW；峰值 LR=2e-5，warmup 2,000，cosine 至 1e-6；weight_decay=1e-4、clip_norm=1 |
| 來源驗證 | 每 2,500 updates，使用 validation split |
| MaxClique 微調 | 每 run 10,000 updates；AdamW 固定 LR=2e-5、weight_decay=1e-4；目標訓練統一 M0 遮蔽 |
| 目標驗證 | 每 500 updates |
| 模型選擇與保存 | last；每 10 個有效 epoch、驗證與最後一步保存，latest-only |
| 推論 | python_maskco；server 指令指定 CUDA 與 XLA attention |

程式位置：[training.py](../benchmarks/training.py) 的 `train_source`；
[transfer.py](../benchmarks/transfer.py) 的 `finetune`；
[MultiHeadAttention.py](../modules/MultiHeadAttention.py) 的 `attention_fn`。

目前資料準備命令對應來源 ER128：10,000 train、128 validation、128 test、128 confirmation。
來源為官方 ER train 檔選取的誘導子圖，再重新求參考解，不直接截斷原圖解。
E5 預設節點數 128／256、兩種 regime、每 cell 每 split 16 張；E6 五種 family、每 family 每 split 16 張，均含 test／confirmation。
MaxClique 目標資料為獨立生成的 1,000 train、64 validation、64 test。
已準備但本方案不使用的 MVC／MaxCut 資料可以保留；confirmation 資料不因存在就自動加入本次 test 評估。

準備程式：[prepare_all_benchmarks.py](../scripts/prepare_all_benchmarks.py)、
[preparation.py](../benchmarks/preparation.py)、[parallel_preparation.py](../benchmarks/parallel_preparation.py)。
資料清單位於 `datasets/all-benchmarks-long/source_and_ood_manifest.json`、`target_manifest.json`，
實際路徑以完整設定的 `manifest`／`transfer_manifest` 為準。

## 4. E1–E11：目的、條件與程式位置

下列條件根據目前準備流程、專用 override 與 BenchmarkConfig 預設整理。
若 server 基礎設定曾自行修改，仍以 `<BATCH>/batch_config.json` 為準。

| 實驗 | 目的 | 目前條件與輸出重點 | checkpoint 與程式位置 |
|---|---|---|---|
| E1：ID 品質 | 比較同分布 MIS 求解品質 | ER128 test；最大 NFE budget；解大小、可行性、gap、與 M0 的配對比較；另有 min-degree greedy／local-search 基準 | 基礎來源模型；`evaluation_cases`、`Runner.run_cases`、`metrics.gap` |
| E2：訓練效率 | 比較學習速度與到達品質門檻的成本 | 每次來源驗證的逐圖結果；預設 target_gap=5%；未達標標記 censored，不當作已達標 | 重用來源訓練驗證歷史，不重訓；`Runner.training_efficiency`；`training_efficiency.json` |
| E3：圖變動 | 測試邊變動後的適應與初解利用 | add/delete、rate=0/0.2、uniform、update_stream=1；cold/warm/stream/greedy_repair；修改圖重新取得參考解 | 基礎來源模型，權重不更新；`evaluation_cases` 的 E3 分支、`Runner.run_cases`、`datasets.perturb/repair` |
| E4：資料效率 | 比較資料減半時的表現 | nested subsets 50%／100%；固定 updates，不固定 epoch；記錄獨立訓練圖數與資料重用 | 100% 重用基礎模型，50% 額外訓練；`nested_subsets`、`Runner.source/execute` |
| E5：跨規模 | 測試對不同圖大小的 zero-shot 泛化 | ER128／ER256；expected_degree／fixed_p 分開；不做大圖微調 | 基礎來源模型；`evaluation_cases` 的 E5 分支；準備流程的 OOD cohorts |
| E6：跨分布 | 測試結構分布轉移 | 同節點數 ER/BA/WS/regular/SBM，匹配平均度數並記錄 degree tolerance；不做目標分布微調 | 基礎來源模型；`evaluation_cases` 的 E6 分支、`preparation.matched_graph` |
| E7：任務遷移 | 測試 MIS 預訓練對 MaxClique 的幫助 | 載入 MIS encoder，重新初始化 MaxClique decoder，兩者共同微調；target fraction=1.0；無 scratch、凍結或直接歸約基準 | 每來源方法額外一個目標模型；`Runner.transfer`、`target_data`、`finetune`、`solve_target` |
| E8：推論預算 | 比較品質與推論成本 | 準備設定 NFE=[2,4,8]、inference_masks=['original']；預設 time_budgets／candidate_budgets 為空，因此不額外跑秒數／候選數 budget cells | 基礎來源模型；`evaluation_cases` 的 E8 分支、`ModelSolver` |
| E9：初解改善 | 測試對啟發式初解的重建能力 | random_greedy／min_degree／local_search 初解；預設 original 推論 mask；記錄 improvement、gap closure、Jaccard change | 基礎來源模型；E9 分支、`Runner.run_cases`、`metrics.refinement` |
| E10：參考解與 context | 分辨訓練標籤品質與推論 context 的影響 | clean／remove_20 分開訓練，後者移除約 20% 已選解節點；clean 模型再測 random/concentrated/alternative context，retention=0.3/0.7；保存 context 並計算有條件參考值 | clean 共用，remove_20 額外一個模型；`reference_tier`、`Runner.execute/run_cases`、`context_cases`、`conditional_reference` |
| E11：多候選 | 衡量 best-of-B、重複率與解多樣性 | 預設 B=3、temperature=1；保存每個候選、失敗、best-of-B、Jaccard/Hamming、多樣性；quality_threshold=5 | 基礎來源模型；E11 分支、`Runner.run_cases`、`metrics.diversity` |

程式連結：

- [experiments.py](../benchmarks/experiments.py)：`evaluation_records`、`evaluation_cases`、`context_cases`。
- [runner.py](../benchmarks/runner.py)：訓練共用、實驗派送、結果紀錄。
- [datasets.py](../benchmarks/datasets.py)：資料切分、圖操作、reference tier 與圖生成。
- [inference.py](../benchmarks/inference.py)：模型推論與計算預算。
- [metrics.py](../benchmarks/metrics.py)：品質、可行性、改善量、多樣性。
- [reference_solver.py](../benchmarks/reference_solver.py)：求解器與 conditional reference。
- [transfer.py](../benchmarks/transfer.py)：跨任務資料與微調。

E3 本方案不包含節點增刪或 E3B 額外微調；update_stream=1 也不構成長序列測試。
E10 的 concentrated context 目前按節點 ID 排序截取，不能宣稱是以圖距離構成的局部集中區域。

## 5. 哪些模型共用

每個方法／seed 都有一個 100% clean 基礎來源模型，供 E1/E2/E3/E5/E6/E8/E9/E11 使用，
也供 E4 的 100%、E10 的 clean、E7 的來源 encoder 使用。
每方法另有 E4 的 50% 模型、E10 的 remove_20 模型、E7 的 MaxClique 微調模型。
所以 12 方法 × 4＝48 個訓練 run，不是每個實驗都從頭訓練。

來源 identity 包含資料、模型、遮蔽、seed、超參數、程式與環境；目標 identity 包含來源權重 hash。
更換資料或設定不能只改結果標籤來假裝是同一組實驗。

## 6. 結果與 checkpoint 保存位置

`<BATCH>` 指日誌開頭 `Batch output:` 顯示的目錄，例如：
`results/m18-clique-long/<時間戳>-full/`。不要將外部 nohup 日誌檔名當成批次路徑。

| 位置（相對 `<BATCH>`） | 用途 |
|---|---|
| `batch_config.json`、`batch_plan.json` | 本次實際設定與 132 項工作清單 |
| `batch_environment.json`、`source_snapshot/` | 執行環境與程式快照 |
| `batch_state.json` | 整批狀態與每個組合最新紀錄 |
| `batch_results.jsonl`、`console.log` | 各次執行狀態與批次日誌 |
| `conclusions.md`、`conclusions.csv/json` | 可閱讀結論與數字彙整；不是不分條件的總冠軍排名 |
| `summary.csv/json` | 依方法、實驗、條件分組的品質、coverage、配對統計 |
| `jobs.csv`、`instance_results.csv` | 工作狀態與逐圖結果 |
| `train_metrics.csv`、`transfer_train_metrics.csv` | 匯總來源／目標訓練指標 |
| `figures/`、`figures_manifest.json` | PNG／SVG／PDF 圖表與檔案清單 |
| `snapshots/<方法_static或M18>/<E編號>/seed-42/<時間戳>/` | 每項工作完成或失敗後的獨立結果、數字與圖表快照 |
| `jobs/<job_id>/job.json` | 單項工作設定、狀態、失敗原因；此目錄也可能是 TRAIN 工作 |
| `jobs/<job_id>/instance_results.jsonl` | 單項逐圖條件與指標 |
| `jobs/<job_id>/solutions.jsonl`、`trace.jsonl` | 解與推論過程 |
| `jobs/<job_id>/candidates.jsonl` | 多候選的原始結果，主要用於 E11 |
| `jobs/<job_id>/evaluation_graphs.jsonl` | 評估圖紀錄 |
| `jobs/<job_id>/training_efficiency.json` | E2 效率與是否達到品質門檻 |
| `training/<run_id>/step<N>.ckpt`、`resume.pkl` | 來源模型最新有效 checkpoint 與恢復狀態 |
| `training/<run_id>/train_metrics.jsonl`、`tensorboard/` | 來源訓練歷史與訓練日誌 |
| `transfer/<run_id>/target-step<N>.ckpt`、`target_resume.pkl` | 目標微調途中存檔與恢復狀態 |
| `transfer/<run_id>/target.ckpt`、`target.json` | 目標微調完成後的權重與 metadata |
| `transfer/<run_id>/transfer_train_metrics.jsonl` | 目標訓練歷史 |
| `checkpoints.json` | checkpoint registry，對應 run_id、權重 hash、任務等 metadata |

並非每項工作都會產生所有檔案；應依狀態與實驗類型判讀。
latest-only 會移除被取代的舊權重檔；歷史指標仍保留，不保證任意歷史 step 都可載回。
快照共用模型與資料，不重複複製所有 checkpoint；不要只下載 snapshots 就刪除整個批次。

每項完成會先匯出 snapshot；整批結束或 fail-fast 提早停止時，再嘗試匯出總表與圖表。
總表尚未存在不一定代表前面的工作沒有保存。失敗也可能 export=exported，匯出成功不等於實驗成功。

圖表目前包含 status、gap-mis／gap-maxclique、anytime-mis／anytime-maxclique、
source-validation、target-validation（依實際有無資料產生）。
總體 histogram 可能混合條件，只適合描述；正式比較應用條件分組數字或單項 snapshot。
圖表匯出程式：[figures.py](../benchmarks/figures.py)；
數字與配對統計：[reporting.py](../benchmarks/reporting.py)；
快照與結論：[archive.py](../benchmarks/archive.py)。

## 7. 報告進度的建議格式與限制

建議每次報告列出：實際批次路徑、設定版本、已完成／失敗項目數、目前方法與實驗、
訓練 step／預算、最後 checkpoint 時間，以及一張依同條件分組的結果表。
報告方法效果時優先比較 M0、M0_matched 與各策略；M18 的效果以 M16 無 M18／有 M18 配對比較。

- 132 項的完成比例不是耗時比例，不同實驗訓練與推論成本差異很大。
- 單 seed 結果只能先觀察趨勢，無法量化跨訓練 seed 的變異。
- 求解器 timeout 可能只提供可行參考解；未證明最優時應使用 reference gap，不宣稱 optimality gap。
- 準備的 OOD／目標資料與來源 train 隔離；這是 ER128 受控研究，不是原論文全部任務的重現。
- 本次方案尚不因文檔存在就代表完成；完成判據為 `Batch completed: 132/132 combinations recorded.`，並檢查工作狀態與有效結果 coverage。
- 舊批次資料可沿用；變更方案須開新批次，目前不自動匯入跨版本舊 checkpoint。新批次自己中斷可在設定、資料、程式與環境不變時恢復。

實作驗證：框架上一輪曾通過 138 個不同測試；目前方法矩陣的驗證請見操作文檔；上一版修訂曾通過 10 個 preset／long-training 測試。
包含矩陣、預算、CLI dry-run、資料綁定與 E7 條件隔離；不等同 server GPU 全模型長訓練完成。

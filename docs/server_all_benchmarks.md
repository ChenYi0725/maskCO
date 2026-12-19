# Server：準備及執行 E1–E11 與 E7 三種任務

本流程補齊現行所有 Benchmark 的必要資料與 task adapter，預設比較 19 組方法 × 11 項 = 209 工作。
包括 E7 的 MVC、MaxClique、MaxCut，及 scratch / frozen_encoder / finetune。
M0_matched 是可另行加入的額外對照組。此範圍不含 TSP/CVRP/TSPTW。

## 已有完整 MIS：不用再下載其他資料集

完整套件使用官方 `mis/er_700_800_train_repaired.npz` 及對應 `_labels.npz`。
原始檔案放在 `~/datasets/MaskCO/mis/`。RB 四份與 ER 官方 test 保留供原流程及後續獨立研究使用。
此套件不冒充使用了官方 test：train/validation/test/confirmation 是官方 ER train 內的四份不重疊 holdout。
來源 graph IDs、檔案 SHA256、切分 seed、誘導節點 IDs 都會保存。

選 ER 作 source，是為了讓 E5 在相同 ER family 內比較規模，E6 在相同 N 與近似平均 degree 下比較分布。
原 RB 流程仍可執行；下載完整 MIS 不會自動產生這些受控測試圖。

## 環境與 GPU 檢查

本地修改不會自動部署到 server。若 server 出現 `No module named scripts.check_benchmark_environment`，
先確認位於專案根目錄，且新增的 scripts/benchmarks 檔案已同步。
Git pull 只能取得已提交並推送的檔案；未追蹤檔案不會傳到 server。
可在本地專案執行 `python -m scripts.export_server_bundle` 建立 `.artifacts/benchmark-server-update.zip`，
其包含目前追蹤與新增的原始碼，但不包含資料集、結果、Checkpoint、環境與 Git metadata。
將更新包傳至 server 後以 `unzip -o 更新包.zip -d ~/work_space/MaskCO` 同步，保留既有實驗資料。
若 server 有另外修改程式，先備份這些修改再覆蓋。

先將本次程式同步到 server，使用原本已可執行 JAX CUDA 的 Conda 環境：

```bash
conda activate maskco
cd ~/work_space/MaskCO
python -m pip install -r requirements-benchmark-batch.txt
JAX_PLATFORMS=cuda python -m scripts.check_benchmark_environment --require-gpu
```

檢查會真正執行小型 Attention 前向與反向 kernel，不進行模型訓練。
須看到 GPU device 與 `attention_forward_backward: passed`。
專案固定 JAX 0.5.0；GPU Triton 路徑亦需 torch/triton。
既有環境已成功時不必重裝；若缺套件，使用先前配套的 `torch==2.4.1`、`triton==3.0.0`，
CUDA 支援使用 `jax[cuda12]==0.5.0` / `jaxlib==0.5.0`，再執行 `python -m pip check` 及上述實際檢查。
未在本機驗證 server 的 GPU/driver 組合，不能以 CPU 測試取代此步。

## 一次準備所有資料與參考解

```bash
python -u -m scripts.prepare_all_benchmarks \
  --data-dir ~/datasets/MaskCO/mis \
  --output datasets/all-benchmarks \
  --reference-timeout 30
```

此階段只有資料與 CPU 求解，不訓練模型。官方 ER 壓縮檔約 12 GB；隨機選取分散 rows 需要串流解壓，
所以即使只抽部分圖，第一次讀取仍可能很久，但不會一次載入全部 edges 陣列。
參考解快取原子保存，準備中斷後可以用相同指令重跑，共用已完成的求解結果。
輸出設定只會在 coverage 與 dynamic-reference 檢查完成後寫入。

預設是可負擔的真實資料 screening，而非論文完整模型規模：

| 項目 | 預設 |
|---|---|
| Source | 每張官方 ER 圖隨機抽取 128 節點的誘導子圖，重新求解，不截斷舊標籤冒充答案 |
| Source split | train 256 / validation 32 / test 32 / confirmation 32 |
| E5 | N=128/256；固定 expected degree 與固定 p；各 cell、各 held-out split 4 圖 |
| E6 | ER/BA/WS/regular/SBM；同 N=128、degree tolerance 檢查；各 cell、各 split 4 圖 |
| E7 | 三種任務各 train 32 / validation 8 / test 8，獨立於 source/OOD |
| 模型 | encoder 2 + decoder 2 層、dim 64、4 heads、float32 |
| 更新 | source 1000 steps / target 100 steps；batch 4 |
| 求解器 | HiGHS，單一 MILP 時限 30 秒，快取共用 |

可調整例如 `--train-graphs 1000 --validation-graphs 100 --test-graphs 100`。
要保留原始 ER 700–800 節點，指定 `--source-nodes 0 --test-sizes 750 1000`；
這顯著增加 CPU 求解、記憶體與運算成本，應先確認 server 資源。
`--source-nodes 128` 的來源分布是 ER 的誘導子圖，不聲稱是原始 750 節點實驗。

E3 擾動圖與 E10 conditional reference 也在準備時檢查並預熱快取。
references 只用於訓練標籤或評估，測試新圖 reference 不會成為模型推論的輸入。
時限內未證明最優時保留可行參考解並記錄 reference gap；嚴格要求最優可加 `--require-optimal`，
但這可能因逾時而無法完成準備。不能同時保證所有難圖一定證明最優與固定執行時限。

輸出包含：

```text
datasets/all-benchmarks/
  all_benchmarks.json
  source_and_ood_manifest.json
  target_manifest.json
  preparation_report.json
  reference-cache/
```

所有 generated OOD 圖明確記錄 family、大小、seed、regime、degree 與 reference provenance。
E5/E6 的圖不會混入 E1/E3/E4/E8/E9/E10/E11 的 ID 評估或 source validation。

## 全部策略 × 全部實驗

```bash
JAX_PLATFORMS=cuda python -u -m scripts.run_all_benchmarks \
  --config datasets/all-benchmarks/all_benchmarks.json \
  --curriculum both --seed 42 \
  --save-every-epochs 0.1 \
  --output results/all-benchmarks
```

省略 `--strategy` / `--experiment` 會展開全部主要方法與現行實驗。
這裡的「全部」指本設定列出的 protocol，不表示執行每一個可選超參數或原論文所有任務。
若希望第一個 runtime 錯誤即停止，可加 `--fail-fast`；正常的 censored target、未證明最優等資訊仍如實記錄。
獨立 E7 參數、E4 subset 與 E10 tier 有額外訓練；不是 209 次完全獨立 source 重訓。

## 關機、中斷恢復與結果

```bash
JAX_PLATFORMS=cuda python -u -m scripts.run_all_benchmarks \
  --resume results/all-benchmarks/實際批次資料夾
```

保持程式、環境、設定與資料不變。新功能版本須建立新批次，保留舊資料，勿繞過版本檢查。
每個 run 保留最新安全 checkpoint（含 optimizer/RNG/step）；約 0.1 epoch、validation、final 保存。
突然關機恢復至最後成功提交點，尚未保存的 updates 需重跑。
結果 JSONL、CSV、結論與 PNG/SVG/PDF 照原批次框架逐項匯出，歷史結果不隨 latest-only 權重清除。

## E7 MaxCut 語意

MaxCut 標籤為 binary bipartition；objective 是跨分割的無向邊數，不能使用選中節點數。
MILP 使用 edge XOR 變數，固定第一個節點為 0 消除互補對稱；逾時可用 deterministic local-search fallback。
target 使用既有 encoder 與 binary decoder、canonical partition supervision，按既有三種政策訓練。
解碼先由分數建立 partition，再作嚴格增益 vertex-flip 改善。
MIS decoder 的零樣本切割投影是 `direct_projection_baseline`，不是 MIS→MaxCut 等價歸約。
MVC/MaxClique 維持原有正確的等價歸約基準。

## 仍然存在的研究限制

- 小規模執行成功不保證策略收斂或改善。
- E3 目前測 edge updates；node operations / 獨立 E3B adaptation 不包含在本 protocol。
- 推論 M14/M16 的 probe-budget adapter 尚未實作；主要比較固定 original inference mask。
- E8 預設 NFE budgets；額外 wall-time budgets 可設定，逾時會如實記錄。
- E11 不宣稱枚舉了所有最優解；degree-matched generator 也不宣稱均勻抽樣所有同度數圖。
- 完整 server GPU 訓練與多 seed 研究結果須由實際執行取得。

## 本次本地驗證（2026-12-19）

- 新增完整準備流程與 MaxCut 的測試：12 passed，包含 small NPZ fixture 匯入、重新求解、
  scope 隔離、degree 控制、MaxCut 對照枚舉，以及真實小模型 E1–E11 全部 completed。
- 完整回歸：213 passed、1 skipped，415.08 秒；skip 為原有 M0 不包 M18 組合。
- 最後修改 MVC bound/anytime trace 轉換後，真實模型端到端及專項覆核另為 2 passed。
- Attention forward/backward 檢查在本機 CPU 通過；未在本機執行 server GPU 或完整訓練。
- 這些測試使用合成小圖與 NPZ fixtures，不冒充官方 ER 全資料訓練結果。

主要新增位置為 `benchmarks/preparation.py`、`scripts/prepare_all_benchmarks.py`、
`scripts/check_benchmark_environment.py`、`tests/test_complete_suite.py`。
MaxCut 位於 `benchmarks/reference_solver.py`、`transfer.py`、`metrics.py`；
E5/E6 scope 控制位於 `benchmarks/experiments.py`，共用 source/target 結果仍由原 runner 管理。

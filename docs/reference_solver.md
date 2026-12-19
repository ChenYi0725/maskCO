# E3 / E10 參考解操作說明

目前實驗範圍為 E1–E11，單一 seed 共 19 組方法 × 11 項 = 209 個排程工作。
只有 RB 資料時，E5/E6 的跨大小/分布測試資料仍需另外準備。
完整 MIS 的 ER 資料可用新的一鍵準備流程補齊，MaxCut adapter 亦已加入，見 [Server 操作說明](server_all_benchmarks.md)。

## 求解器

使用現有 SciPy 的 `scipy.optimize.milp` / HiGHS，不必下載 KaMIS、不需額外資料集。
MIS 編碼為最大化選中節點數、每邊滿足 `x_u + x_v <= 1`、所有變數為 0/1。
求解器在 CPU 執行，模型仍可用 JAX CUDA 訓練。每張圖的 MILP `time_limit` 預設 30 秒；
資料建構、presolve 與檔案處理可能增加牆鐘時間，不是整個批次只有 30 秒。

```json
{
  "reference_solver": {"backend": "scipy_highs", "require_optimal": false},
  "reference_timeout": 30,
  "reference_cache": "datasets/reference-cache"
}
```

HiGHS status 0 且整數解可行才認定最優；status 1 使用最好可行解。
若逾時未取得 MILP incumbent，保留 deterministic min-degree greedy 可行解，明確標為未證明最優。
記錄 status、proven_optimal、完整 solution、provenance、時間、可用的 upper bound 與 MILP gap。
參考解較弱時模型可超越它，負 reference gap 會原樣保留；不可把它寫成 optimality gap。
設定 `require_optimal=true` 時，未證明最優會回報 missing_reference，不悄悄降級。

快取以圖內容、SciPy 版本、求解設定、時限、介面版本編碼；同一新圖跨方法共用。
每次讀取均驗證 identity、可行性及狀態一致性；以 atomic write + fsync 保存。
調高時限會建立新快取；舊快取不會被當作更長時限的計算結果。
快取與模型 checkpoint 分開，latest-only 模型保留策略不會刪除參考解。

## 既有 RB 設定升級與執行

先將修改同步至 Linux，保持 Conda 環境與 GPU 依賴可用。
若已有 RB manifest，不必重新抽樣或下載資料：

```bash
conda activate maskco
cd ~/work_space/MaskCO
python -m scripts.prepare_reference_experiments \
  --rb-config configs/benchmarks/rb_all.json \
  --rb-output configs/benchmarks/rb_references.json \
  --cache datasets/reference-cache --timeout 30

JAX_PLATFORMS=cuda python -u -m scripts.run_all_benchmarks \
  --config configs/benchmarks/rb_references.json \
  --experiment E1 E2 E3 E4 E8 E9 E10 E11 \
  --curriculum both --seed 42 --save-every-epochs 0.1 \
  --output results/rb-references
```

此指令排程 19×8=152 個工作；若要排程全部現行實驗，省略 `--experiment`。
升級腳本會移除舊版已停用的設定欄位與實驗 ID；未啟動訓練，也不修改輸入設定。
可加 `--require-optimal` 要求證明，但較難圖可能無法在預算內取得參考解。
新程式碼及實驗範圍已改變，請建立新批次；舊批次與結果保留，不繞過 resume 的版本檢查。
同一新批次中斷後用 `--resume 實際批次目錄` 恢復。

## E3

0% 或實際未改變的圖沿用原始參考解，不提高其 optimality 宣稱。
有改變的圖重新求解；固定擾動 seed，所有方法共用修改圖與快取參考解。
參考解只用於評分，不會餵給模型作新圖初解。
新圖紀錄含 `reference_solver_info`，以及原本的 solver status、provenance 與時間。
目前支援邊變動；增刪節點與獨立 fine-tuning adaptation 排程仍不在本次範圍。

## E10

給定固定保留的可行集合 R，先移除 R 及其鄰居，求剩餘誘導子圖的 MIS，再與 R 合併。
這保證 conditional reference 包含 R；大圖可用 HiGHS，小圖保留內建精確求解。
固定節點約束不會藉由刪除 R 放寬。每個條件以 `conditional_reference_info` 保存完整解、
節點數、status、proven_optimal 與求解資訊，並輸出 `conditional_gap_type`。
剩餘問題的 upper bound 會加上 |R| 轉成完整 conditional bound；原始 bound 另列。
E10A 的 reference tiers 重訓與原始 M0 遮蔽流程維持原行為。

## 程式位置與驗證

- `benchmarks/reference_solver.py`：MILP、快取、conditional reference。
- `benchmarks/datasets.py`：solver dispatch、參考解來源及求解資訊。
- `benchmarks/experiments.py`：E3 及 E10 context 接線。
- `benchmarks/runner.py`：conditional gap 與 provenance 保存。
- `scripts/prepare_reference_experiments.py`：既有設定升級。
- `tests/test_reference_solver.py`：精確解交叉驗證、逾時、快取、conditional 約束及真實模型整合測試。

本機只跑單元及小規模 CPU 真實模型測試，未執行完整 RB 訓練或驗證使用者 Linux GPU 效能。

本次完整回歸：`python -m pytest -q`，**201 passed、1 skipped**（182.85 秒）。
跳過的是既有 M0 不搭配 M18 的組合；真實模型 E3/E10 在 N=28、超過內建精確上限的測試中均完成。

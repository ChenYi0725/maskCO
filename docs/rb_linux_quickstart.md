# Linux / Conda：官方 RB 實際資料實驗

將四份官方 `rb_200_300_{train,test}{,_labels}.npz` 放在 `~/datasets/MaskCO/mis`。
在專案根目錄執行（先將本次新增的腳本同步到 Linux）：

```bash
conda activate maskco
python -m scripts.prepare_rb_experiment --data-dir ~/datasets/MaskCO/mis
JAX_PLATFORMS=cuda python -u -m scripts.run_all_benchmarks \
  --config configs/benchmarks/rb_all.json \
  --curriculum both --seed 42 --save-every-epochs 0.1 \
  --output results/rb-all
```

這是實際資料的 screening，不是 smoke。預設抽取 train 1000 / validation 100 / test 100 /
confirmation 100，固定 seed 1234；前兩者來自官方 train，後兩者來自官方 test。
抽樣在載入邊之前完成，壓縮邊資料串流讀取；不修改來源檔。
以原始 ID 索引 labels；檢查參考解可行性、內容與群組跨 split 洩漏。
標籤記為 supplied reference，不宣稱已證明最優。若檢查失敗會停止，不悄悄跳過。

新產生的 RB 設定已啟用 SciPy/HiGHS 求解器，供 E3 新圖與 E10 conditional reference 使用；
每圖 MILP 時限預設 30 秒，快取保存在 `datasets/reference-cache`。
只有明確證明最優時才標記 optimality gap；逾時可行解（必要時使用 greedy fallback）標記 reference gap。
舊版已產生的設定可單獨升級，不必再次匯入資料：

```bash
python -m scripts.prepare_reference_experiments \
  --rb-config configs/benchmarks/rb_all.json \
  --rb-output configs/benchmarks/rb_references.json \
  --timeout 30
```

接著以 `--config configs/benchmarks/rb_references.json` 建立新批次。
只跑目前資料可用的項目可指定 `--experiment E1 E2 E3 E4 E8 E9 E10 E11`。
詳細求解器設定與記錄見 [參考解操作說明](reference_solver.md)。

`scripts/prepare_rb_experiment.py` 產生資料 manifest 與完整 BenchmarkConfig；
預設 1000 updates、batch 4、64 維 encoder 2 / decoder 2 層，float32，target 100 updates。
這是初步研究預算，並非原論文模型規模或收斂保證。抽樣量可由 `--help` 所列選項修改。
請勿在開始批次後重建其來源 manifest 或變更程式與環境。

全部 10 策略加 M18 開關共 19 組方法，11 Benchmark，共 209 工作（單一 seed）。
只有 RB 不足以填滿所有實驗：E5/E6 要額外跨規模/分布資料；大型擾動圖與 target 圖需要參考解；
MVC／MaxClique／MaxCut 均已支援；使用 [完整 Server 準備流程](server_all_benchmarks.md) 可另外建立所有必要資料。
框架仍記錄 missing_reference/unsupported/partial，不能把排程當作全部成功。
計算失敗也會記錄狀態；有效結果輸出數值與圖表。

每個 run 預設 latest-only；每約 0.1 epoch、驗證點及最終點保存。
新檔同步磁碟並驗證後才替換安全進度、清除舊 checkpoint；包含 optimizer 與恢復狀態。
突然關機恢復至最後成功保存點，未落盤更新可能重跑；無法防止磁碟故障。

```bash
JAX_PLATFORMS=cuda python -u -m scripts.run_all_benchmarks \
  --resume results/rb-all/實際批次資料夾
```

使用相同程式、環境與設定恢復；已驗證的完成工作跳過，其餘自最近安全進度恢復。

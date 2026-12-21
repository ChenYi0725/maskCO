# ER128 長訓練：全部策略與 E1–E11

此協定以較大模型、長更新預算及三 seeds 執行所有現行 Benchmark。
它是預先指定的研究預算，不保證收斂，不是原論文 ER 700–800 節點重現。
資料大小、節點數與參考解品質必須按 manifest 如實報告；長時間重複小資料不會增加獨立樣本數。
保留既有初步設定；所有新模型從新批次開始，不能續跑舊步數／舊模型批次。

## 預設訓練協定

`configs/benchmarks/server_long_overrides.json` 是覆蓋參數，不是可直接執行的完整 config。
必須用下面的 binding script 合併已準備的 manifest。

| 項目 | 設定 |
|---|---|
| Source | 每個 clean/subset/reference-tier cohort 192,000 updates |
| E7 target | 每個 scratch/frozen/finetune cohort 10,000 updates |
| 方法 | 原定 19 組，另加入 M0_matched，共20組；兩個 random baseline 不包 M18 |
| seeds | 42、43、44 |
| 模型 | encoder6 / decoder12，dim256，heads4，qk_norm，softcap=None，bfloat16 |
| batch | 4；不是原 full_plan 模板的256 |
| Source optimizer | AdamW，peak LR 2e-5，warmup2000，cosine至1e-6，clip norm1，weight decay1e-4 |
| Target optimizer | 沿用固定 LR 2e-5 的 AdamW；source 的 warmup/cosine/clip 不套用至 target |
| validation | source每2500 updates，target每500 updates，final亦驗證 |
| checkpoint | 每10 effective epochs、validation、final；每run只留最新安全權重 |
| inference | python_maskco，保留完整 task adapter；solver LRU cache最多2個模型 |

模型刻意保留 encoder，支援 E7 encoder transfer。16GB GPU 是否可容納仍須在 server 實際確認，
不能把配置檢查當作已測量 peak memory。

## 1. 同步新程式

本地執行 `python -m scripts.export_server_bundle --output .artifacts/benchmark-server-long-training.zip`
可打包含新檔的更新；傳到 server 後解壓至專案根目錄。
也可自行提交／推送完整修改再更新 server；單獨 git pull 不會取得尚未提交的新檔。

## 2. 建議擴充獨立資料量

你已下載完整 MIS，不需再下載其他資料集。仍採 ER128 誘導子圖並重新求解。
官方 train 內保留獨立 holdout，官方 ER test 不用於這個 protocol。
不要只把既有256張source、32張target的 steps 加大就宣稱資料規模提升。

```bash
conda activate maskco
cd ~/work_space/MaskCO

python -u -m scripts.prepare_all_benchmarks \
  --data-dir ~/datasets/MaskCO/mis \
  --output datasets/all-benchmarks-long \
  --source-nodes 128 \
  --train-graphs 10000 \
  --validation-graphs 128 \
  --test-graphs 128 \
  --confirmation-graphs 128 \
  --ood-graphs 16 \
  --target-train-graphs 1000 \
  --target-validation-graphs 64 \
  --target-test-graphs 64 \
  --training-seeds 42 43 44 \
  --reference-cache datasets/all-benchmarks/reference-cache \
  --reference-timeout 30
```

會復用相容的既有 reference cache。增加圖數需新的求解與串流讀取，不能跳過這項 CPU 成本。
10,000 source圖下192k steps約76.8 effective epochs；1000 target圖下10k steps約40 epochs。
若需要原始700–800節點，可另建立資料協定，但大資料量的 Python graph records 與 loader
會顯著增加系統 RAM，不能直接宣稱同一16GB GPU/未知系統RAM配置已驗證可跑。

若你明確只要現有小資料上的長訓練，可跳過本節，下一節 `--base-config` 改成
`datasets/all-benchmarks/all_benchmarks.json`。此時source約3000 epochs、target約1250 epochs；
binding report 會印出小資料提醒，沒有新增獨立資料。

## 3. 產生完整長訓練設定與成本報告

```bash
python -m scripts.configure_long_training \
  --base-config datasets/all-benchmarks-long/all_benchmarks.json \
  --output configs/benchmarks/server_long.json

JAX_PLATFORMS=cuda python -m scripts.check_benchmark_environment \
  --require-gpu --config configs/benchmarks/server_long.json

python -m scripts.run_all_benchmarks \
  --config configs/benchmarks/server_long.json \
  --dry-run --plan-file results/server-long-plan.json
```

binding 不訓練模型、不修改原 config 或資料；它會核對 E1/E5/E6 與三種 target split 的存在。
`.report.json` 保存原設定／manifest SHA256、實際圖數、effective epochs、工作計畫及限制。
GPU 檢查除了原 Triton 路徑，也測配置的 head size / dtype / sequence length 前後向。
它不是全模型 optimizer 記憶體測試。

在預設 E4 [.5,1]、E10 [clean,remove_20]、E7 fraction[1] 下：

- 20方法×3seeds×11E = **660 E工作**。
- Source clean/subset/tier共180 cohorts，**34,560,000 updates**。
- E7 scratch跨source方法共用；9 scratch加360 frozen/finetune，共369 cohorts，**3,690,000 updates**。
- 合計約 **38,250,000** 模型更新；plan保守上界 **39,960,000**，另有大量驗證／推論。
- Source每cohort有77次validation；128 validation圖時合計約177萬次圖求解，還有warmup與test。

因此不能沿用先前小規模設定的1–3天估計。速度需在實際server測量，不能僅憑GPU型號給保證天數。
改變 base config 的 subset/tier/fraction grids 會改變以上工作量，請以新 report/plan 為準。
未增加 E3 的 node operations／獨立 adaptation，也不宣稱新增 inference M14/M16 probe adapter。

## 4. 背景啟動全部長訓練

```bash
mkdir -p results
RUN_LOG="results/server-long-$(date +%Y%m%d-%H%M%S).log"

nohup env JAX_PLATFORMS=cuda \
  python -u -m scripts.run_all_benchmarks \
  --config configs/benchmarks/server_long.json \
  --curriculum both --seed 42 43 44 \
  --save-every-epochs 10 \
  --allow-full-training \
  --output results/all-benchmarks-long \
  --fail-fast \
  > "$RUN_LOG" 2>&1 < /dev/null &

echo "PID: $!"
echo "Log: $RUN_LOG"
tail -f "$RUN_LOG"
```

不要帶原本的 `--save-every-epochs 0.1`，否則會覆蓋長訓練存檔間隔。
`full_training=false` 是執行 opt-in；上述 `--allow-full-training` 已明確啟用。
`--fail-fast` 遇實際錯誤停止；未達validation目標只會記為censored，非偽造達標。

## 5. 恢復

```bash
JAX_PLATFORMS=cuda python -u -m scripts.run_all_benchmarks \
  --resume "results/all-benchmarks-long/實際批次資料夾" \
  --allow-full-training --fail-fast
```

同一批次保持code/runtime/config/data不變。關機後恢復至最後成功保存點；未落盤更新會重跑。
數值歷程、圖表、結果快照與 reference cache 不會因 latest-only 模型保留策略而刪除。

## 本次驗證

長訓練 binding、660工作展開、成本上界、資料量提醒、LRU權重快取、配置 Attention 檢查及相關測試共29項通過。
完整回歸為 **219 passed、1 skipped**，230.25秒；skip是M0不搭配M18。
只跑小規模模型整合測試與設定驗證，未啟動本協定的192k/10k訓練，亦未在本機驗證server GPU容量。

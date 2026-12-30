# MIS 遮蔽排程實驗

此批次固定 seed 42，包含 21 組方法。每組執行 E1、E2、E3、E4、E8、E9、E10、E11，共 168 項評估。
E4 與 E10 各增加一份來源訓練配置，所以共有 63 組訓練配置。每組依長訓練 preset 執行 192,000 updates，合計 12,096,000 updates。

| 方法 | 均勻成分 \(\alpha\) | 範圍 |
|---|---:|---|
| `M0_matched` | 均勻抽樣 | 全部參考解節點 |
| `M1` | 10% | 度數遮蔽 |
| `M1_uniform_down` | 1 → 0 | 度數遮蔽 |
| `M1_uniform_up` | 0 → 1 | 度數遮蔽 |
| `M2` | 10% | \(k=1\) |
| `M2_k_up` | 10% | \(k=2\to4\) |
| `M3` | 10% | \(k=1\) |
| `M3_uniform_down` | 1 → 0 | \(k=1\) |
| `M3_uniform_up` | 0 → 1 | \(k=1\) |
| `M3_k_up` | 10% | \(k=2\to4\) |
| `M3_uniform_down_k_up` | 1 → 0 | \(k=2\to4\) |
| `M3_uniform_05` | 0.5 | \(k=1\) |
| `M3_uniform_03` | 0.3 | \(k=1\) |
| `M14` | 10% | 預測熵遮蔽 |
| `M14_uniform_down` | 1 → 0 | 預測熵遮蔽 |
| `M14_uniform_up` | 0 → 1 | 預測熵遮蔽 |
| `M16` | 10% | \(\tau=1\) |
| `M16_uniform_down` | 1 → 0 | \(\tau=1\) |
| `M16_uniform_up` | 0 → 1 | \(\tau=1\) |
| `M16_tau_up` | 10% | \(\tau=0.25\to2.0\) |
| `M16_uniform_down_tau_up` | 1 → 0 | \(\tau=0.25\to2.0\) |

端點可在 `scripts/run_mis_schedule_benchmarks.py` 修改。令 \(T\) 為總更新數，\(s\) 為從 0 開始的更新索引，進度為 \(p=s/(T-1)\)。
均勻比例隨每次更新線性變化。下降組取 \(\alpha(p)=1-p\)，上升組取 \(\alpha(p)=p\)。固定組使用表中的常數。
熱擴散排程取 \(\tau(p)=0.25+1.75p\)。k-hop 排程取 \(k(p)=\lfloor 2+2p+0.5\rfloor\)，所以前 25% 為 2-hop，25% 至未滿 75% 為 3-hop，75% 起為 4-hop。以 192,000 updates 為例，切換發生在從 0 起算的更新索引 48,000 與 144,000。
種子與最終遮蔽使用同一個當下比例。M2/M3 的均勻分支整組抽取 \(K\) 點，距離分支仍使用 k-hop 排序。
大寫 \(K\) 是本次遮蔽點數。每張圖先抽保留率 \(t\sim U(0,1)\)，再抽 \(K\mid t\sim\operatorname{Binomial}(|S|,1-t)\)，\(S\) 是參考解的已選節點。調整範圍和 α 會改變選取位置，\(K\) 仍按這套預算抽樣。
\(\alpha\) 是均勻成分的比例，\(\alpha=1\) 為均勻，\(\alpha=0\) 關閉均勻混合。程式欄位 `uniform_mix` 存的是 \(1-\alpha\)。
所有方法的 M18 均關閉。此批次的 M14 和 M16 也統一停用原本前 20% 的隨機遮蔽 warmup，讓上升與下降排程都能從指定的 \(\alpha\) 起點開始，且固定組使用相同的 warmup 條件。

## 評估範圍

| 實驗 | 比較內容 |
|---|---|
| E1 | 同分布 MIS 求解品質 |
| E2 | 訓練期間的驗證品質與達標效率 |
| E3 | 增邊或刪邊後的求解表現 |
| E4 | 同樣更新次數下比較 50% 與 100% 訓練資料 |
| E8 | 不同 NFE 預算下的品質與推論成本。沿用資料設定，標準準備流程為 2、4、8 |
| E9 | 改善啟發式初解的能力 |
| E10 | 比較原始與退化訓練標籤，以及推論時給定不同部分解的影響 |
| E11 | 三個候選解的最佳品質與多樣性 |

這批只執行 MIS。E5 跨規模、E6 跨分布與 E7 跨任務不在批次內。E4 的 100% 與 E10 的 `clean` 共用基本模型，E4 的 50% 與 E10 的 `remove_20` 各自訓練。

## 同步程式與準備資料

在本機提交這次實驗所用檔案並推送到 `main` 後，於 server 執行下列指令。如果程式已經同步，可從確認資料開始。

```powershell
git add README.md benchmarks/config.py masking/strategies.py scripts/run_mis_schedule_benchmarks.py tests/test_masking.py tests/test_mis_schedule_benchmarks.py docs/mis_mask_schedules.md docs/masking_probabilities_and_coverage.md
git commit -m "Add 21 MIS masking schedule variants"
git push origin main
```

```bash
cd ~/work_space/MaskCO
conda activate maskco
git pull --ff-only origin main
```

已有 `datasets/all-benchmarks-er64/all_benchmarks.json` 且資料準備已完成時，直接進入下一節。第一次準備 ER64 時，沿用官方 ER 圖檔，以 CPU 建立 64 節點誘導子圖與參考解。以下指令建立 10,000 張訓練圖，並為 validation、test、confirmation 各建立 128 張。通用準備工具也會生成額外測試資料，這個批次只使用前述八個 MIS 實驗需要的資料。

```bash
python -u -m scripts.prepare_all_benchmarks \
  --data-dir ~/datasets/MaskCO/mis \
  --output datasets/all-benchmarks-er64 \
  --source-nodes 64 \
  --train-graphs 10000 --validation-graphs 128 \
  --test-graphs 128 --confirmation-graphs 128 \
  --ood-graphs 16 \
  --target-train-graphs 1000 --target-validation-graphs 64 --target-test-graphs 64 \
  --training-seeds 42 \
  --reference-cache datasets/all-benchmarks/reference-cache \
  --reference-timeout 30 --workers 4 --solver-threads 1
```

## 預覽與啟動

下面設定使用 ER64。若想重用已準備的 ER128，將 `BASE_CONFIG` 設為 `datasets/all-benchmarks-long/all_benchmarks.json`。兩個指令應使用同一份設定。

```bash
BASE_CONFIG=datasets/all-benchmarks-er64/all_benchmarks.json
python -m scripts.run_mis_schedule_benchmarks \
  --base-config "$BASE_CONFIG" --dry-run
```

預覽應顯示 `evaluation_jobs` 為 **168**、`transfer_runs_upper_bound` 為 **0**，並列出每組 α、k、τ 的設定。正式執行使用 batch size 4，每個模型 192,000 updates。10,000 張圖約是 76.8 個有效 epoch，E4 的 5,000 張圖約是 153.6 個。Checkpoint 設定為每 10 個有效 epoch、驗證及最後一步保存，保留最新權重。

確認預覽後，在同一終端機用 GPU 1 背景執行。

```bash
mkdir -p results/mis-mask-schedules
RUN_LOG="results/mis-mask-schedules/server-$(date +%Y%m%d-%H%M%S).log"

nohup env CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cuda \
  MASKCO_ATTENTION_BACKEND=xla XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python -u -m scripts.run_mis_schedule_benchmarks \
  --base-config "$BASE_CONFIG" --allow-full-training \
  > "$RUN_LOG" 2>&1 < /dev/null &
echo "PID: $!"
echo "Log: $RUN_LOG"
tail -f "$RUN_LOG"
```

日誌開頭的 `Batch output:` 會顯示批次目錄。Ctrl+C 可退出 `tail -f`，背景訓練會繼續。

## 中斷後續跑

用 `Batch output:` 顯示的完整目錄重啟同一批次，保留相同程式版本、資料、Conda 環境與 GPU 設定。確認舊程序已結束，再執行下列指令。提示出現時貼上原批次目錄。

```bash
read -r -p '請貼上原批次的 Batch output 路徑: ' BATCH_DIR
if [ -f "$BATCH_DIR/batch_config.json" ]; then
  RUN_LOG="results/mis-mask-schedules/resume-$(date +%Y%m%d-%H%M%S).log"
  nohup env CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cuda \
    MASKCO_ATTENTION_BACKEND=xla XLA_PYTHON_CLIENT_PREALLOCATE=false \
    python -u -m scripts.run_all_benchmarks \
    --resume "$BATCH_DIR" --allow-full-training --fail-fast \
    > "$RUN_LOG" 2>&1 < /dev/null &
  echo "PID: $!"
  tail -f "$RUN_LOG"
else
  echo "找不到批次設定：$BATCH_DIR/batch_config.json" >&2
fi
```

## 驗收與比較

批次目錄位於 `results/mis-mask-schedules/<時間戳>-full/`。整批成功後，日誌會印出 `Batch completed: 168/168 combinations recorded.`。若為 `Batch partial`，查看 `batch_state.json` 和各工作存檔的失敗原因。

| 檔案或目錄 | 用途 |
|---|---|
| `batch_config.json`、`batch_plan.json` | 核對方法、排程端點與 168 項評估清單 |
| `batch_state.json`、`batch_results.jsonl`、`console.log` | 查看進度、工作狀態與錯誤 |
| `training/` | 各訓練配置的數值紀錄、最新 checkpoint 與恢復狀態 |
| `snapshots/` | 各項工作匯出的結果與圖表，可在整批結束前查看 |
| `summary.csv`、`conclusions.md`、`figures/` | 全批彙整數字、結論與圖表 |

訓練的 `masking.jsonl` 含每張圖的 `uniform_fraction`、`k`、`tau` 和 `K`。快照目錄名的 `_static` 表示 M18 關閉，方法本身仍可有 α 或範圍排程。
在 `summary.csv` 固定相同實驗與條件，再比較 `M0_matched`、同家族固定組與各排程組。這批沒有 M0，現有 `paired_vs_M0` 欄位不能用作相對 `M0_matched` 的比較。單一 seed 的差異可用於初步比較。

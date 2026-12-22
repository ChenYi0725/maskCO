# 單 seed、全部使用 M18 與 M16 無 M18 對照的 MaxClique 長訓練

使用 `configs/benchmarks/server_m18_clique_overrides.json`，保留原多 seed preset 不變。
資料沿用已完成的 `datasets/all-benchmarks-long`，無需重跑資料準備或下載新資料。

## 實驗矩陣與預算

- seed 42；E1–E11 全部執行。
- M0、M0_matched、M1、M2、M3、M4、M5、M6、M12、M14、M16 全部開啟 M18，共 11 組。
- 額外加入 M16 無 M18 對照，共 12 組；只有 M16 有 curriculum=false。
- E7 只使用 MIS → MaxClique、`finetune`，不執行 scratch、frozen_encoder、直接歸約或投影基準。
- E4 資料比例固定 0.5、1.0；E10 reference tiers 固定 clean、remove_20；固定 updates 預算。
- 132 個評估工作；36 個來源訓練 run（基礎、E4 子集、E10 參考解變體各 12），12 個目標微調 run，共 48。
- 每個來源 192,000 updates、目標 10,000 updates，共 7,032,000 updates。
- 保留每 10 個有效 epoch、驗證與結束時存檔，latest-only checkpoint 與歷史指標紀錄。

M16＋M18 依訓練進度使用 random → random heat diffusion（M4）→ uncertainty heat diffusion（M16）。
M16 無 M18 仍保留既有 uncertainty warmup 行為；「關閉 M18」不代表移除策略內建 warmup。
兩組使用相同資料、模型與訓練預算，評估漸進策略混合是否有幫助。
M0＋M18 保留原始 Bernoulli 路徑，M0_matched＋M18 為 random→random，兩者為退化對照。
本方案沒有 M0=False；目前 paired_vs_M0 報表以 M0=False 為基準，故相關欄位為 NA／配對數 0，其他數字照常保存。

## Git 同步

先在本地檢查並提交本次修改，再推送目前使用的分支，例如 main：

```powershell
git diff --check
git add .gitignore benchmarks/config.py benchmarks/runner.py masking/strategies.py scripts/run_all_benchmarks.py configs/benchmarks/server_m18_clique_overrides.json tests/test_m18_clique_preset.py tests/test_mis_training.py tests/test_long_training.py README.md docs/m18_clique_long_training.md
git commit -m "Enable M18 for all strategies and retain M16 unwrapped control"
git push origin main
```

## Server 新批次

先確認舊訓練程序已停止，再執行：

```bash
cd ~/work_space/MaskCO
conda activate maskco
git pull --ff-only origin main

python -m scripts.configure_long_training \
  --base-config datasets/all-benchmarks-long/all_benchmarks.json \
  --overrides configs/benchmarks/server_m18_clique_overrides.json \
  --output configs/benchmarks/server_m18_clique.json

JAX_PLATFORMS=cuda MASKCO_ATTENTION_BACKEND=xla \
python -m scripts.check_benchmark_environment \
  --require-gpu --config configs/benchmarks/server_m18_clique.json

python -m scripts.run_all_benchmarks \
  --config configs/benchmarks/server_m18_clique.json --dry-run \
  --plan-file results/m18-clique-plan.json
```

設定報告應顯示 Jobs: 132，update upper bound: 7,032,000。
dry-run 的 jobs 應所有策略都有 curriculum=true，只有 M16 出現 curriculum=false。
第一筆應是 `[1/132] M0 M18=True seed=42 E1`。
檢查通過後啟動；不要再附加 `--curriculum both/on/off`，以免覆蓋 preset 的逐策略矩陣。

```bash
mkdir -p results
RUN_LOG="results/m18-clique-long-$(date +%Y%m%d-%H%M%S).log"
nohup env JAX_PLATFORMS=cuda MASKCO_ATTENTION_BACKEND=xla JAX_TRACEBACK_FILTERING=off \
  python -u -m scripts.run_all_benchmarks \
  --config configs/benchmarks/server_m18_clique.json \
  --save-every-epochs 10 --allow-full-training \
  --output results/m18-clique-long --fail-fast \
  > "$RUN_LOG" 2>&1 < /dev/null &
echo "PID: $!"
echo "Log: $RUN_LOG"
tail -f "$RUN_LOG"
```

記下 `Batch output:` 的實際路徑。結果包含 conclusions.md、summary.csv、figures/、snapshots/。
Ctrl+C 結束 tail 不會停止背景訓練。

## 舊紀錄與中斷恢復

已準備的資料與求解器快取可直接沿用，舊結果保留在舊目錄，不會覆寫。
本次程式與實驗設定已改變，不能對舊批次使用 `--resume`：批次會檢查設定、程式及環境；
來源 run 身分亦包含 code hash，且 registry 位於各自批次內。
即使先前已使用另一個 12 組設定，新矩陣仍須開新批次，不可覆蓋舊批次設定繼續跑。
目前沒有經過驗證的跨版本 checkpoint 匯入工具，因此本次新批次會重新訓練，
不會自動沿用舊模型、optimizer 或舊評估紀錄。勿複製舊 registry 或改寫 hash 繞過檢查。
若未來要遷移，需要另外驗證逐模型資料、設定、權重、optimizer、RNG 與歷史指標的相容性。

新方案本身中斷後，只要程式、環境、設定與資料不變，即可接續其自己的 checkpoint：

```bash
JAX_PLATFORMS=cuda MASKCO_ATTENTION_BACKEND=xla \
python -u -m scripts.run_all_benchmarks \
  --resume results/m18-clique-long/實際批次名稱 \
  --allow-full-training --fail-fast
```

## 程式位置

- `benchmarks/config.py`：`method_curriculum` 明確逐策略開關；舊設定維持原展開規則。
- `masking/strategies.py`：允許 M0 的退化 M18 對照；仍禁止改變原始 budget 與 parameter ramp。
- `benchmarks/runner.py`：`transfer_direct_baselines` 控制 E7 額外基準，舊設定預設 true。
- `scripts/run_all_benchmarks.py`：保留明確方法矩陣；顯式 CLI curriculum 仍能覆蓋為舊模式。
- `tests/test_m18_clique_preset.py`：矩陣、預算、CLI dry-run、E7 政策隔離與舊設定相容性。
- `tests/test_mis_training.py`：M0＋M18 真實小模型前向、反向與 checkpoint 驗證。

不執行正式長訓練；本地 CPU 測試不代表 server GPU 全模型顯存或速度驗證。

先前框架驗證：preset、long-training binding、MIS 小模型訓練、batch 與 masking 測試，
共 138 個不同測試通過。小模型測試包含實際前向、反向與 checkpoint 載入。
本次全部策略開啟 M18、M16 額外關閉的設定修訂，重新執行 preset 與 long-training 測試，10 個通過；
包含精確方法集合、CLI dry-run、資料綁定、預算與 E7 條件隔離。
E7 條件隔離使用 mock 整合測試，不宣稱完成 GPU 長訓練。

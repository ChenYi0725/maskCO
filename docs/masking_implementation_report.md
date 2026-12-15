# MIS Masking 與 M18 實作報告

日期：2026-12-12。依據完整閱讀的 `MaskCO_masking_codex_handoff.md` v1.0 實作。
未執行完整模型訓練、未下載研究資料集、未修改推論策略、未建立額外可訓練模型。

## 1. 現有架構與原始流程分析

- Repository 內未找到 `AGENTS.md`。已讀取 README、MIS training/model/dataloader、
  checkpoint/optimizer/logger、MIS decoding，以及 TSP/CVRP mask 與 attention 呼叫路徑。
- `training/train_mis.py` 在每個 batch 先 split JAX key、抽每圖 uniform t，再 split
  key，以 t 為 Bernoulli **保留**機率；對整個 padded label array 抽 mask。
  `where(mask, labels.float32, 0)` 只有對 reference 1s 才有有效移除。
- MIS 的 current state 由 `MISModel.decode()` 乘上 `chosen_bias` 加入節點特徵。
  graph adjacency 另作 attention bias，並不因 solution masking 改變。
- `MISDataloader` 使用全域 NumPy RNG 抽樣資料；`num_nodes` 定義有效前綴，
  `num_nodes_padded` 是資料集最大節點數。
- 原有 loss 為 sigmoid BCE，另可啟用 reference-label-normalized softmax CE；
  padding 的 loss 處理維持原樣。沒有改成只對 masked nodes 計算。
- 原 checkpoint 保存 params、optimizer state、NumPy RNG state、model/train config、
  step，沒有保存原訓練迴圈內持續使用的 JAX key。因此舊 M0 的中途續訓原本就不能
  保證重現不中斷的後續 JAX stream；本次沒有改動其歷史行為。
- 原 MIS 訓練呼叫不存在的 `init_opimizer()`，已改為現有 `init_optimizer()`。
  原 attention 僅 GPU，可選 CPU 參考實作是本次實際 forward/backward 驗證所需。

## 2. 完成的策略與共同介面

`masking/strategies.py` 提供 validated `MaskingConfig`、registry 與 `Masker.sample()`。
輸入可為單圖或 batch；輸出 boolean remove mask、partial solution、逐圖 diagnostics。
只接受 MIS binary independent reference solution；其他任務明確拒絕。

| 策略 | 實作 |
|---|---|
| M0 | 原 JAX Bernoulli helper，預設 training path 不變 |
| matched baseline | `random`，按共同 K 均勻不放回抽樣 |
| M1 | high / low / uniform degree，獨立 degree exponent |
| M2 | random seed BFS、初始多 seed、依距離裁切、繼續擴展、均勻補齊 |
| M3 | 共用 M2，seed 改 degree 加權不放回抽樣 |
| M4 | random seed，三種 Laplacian、穩定 Euler sparse matvec、固定／log-uniform tau |
| M5 | 共用 M4，seed 改 degree 加權不放回抽樣 |
| M6 | PageRank dangling-mass 分配與收斂警告；exact／sampled-source Brandes betweenness |
| M12 | unique／fractional dependency，兩次 adjacency matvec；可選 degree normalization |
| M14 | 1/2/4 次獨立 probe、hidden/reliable/constraint 篩選、中位數中性分數、uniform fallback |
| M16 | 可靠 uncertainty seeds／soft source、共用 M4 diffusion、可選 heat/uncertainty mixing |
| M18 | 每圖固定 schedule strategy mixing；M16 的 M0→M4→M16；可選單參數 ramp |

共同選擇支援 weighted without replacement（Gumbel ranking）、randomized-tie top-k、
epsilon、alpha=0 uniform、uniform mixing。M6 使用 rank-normalized scores。
有效候選永遠是 valid reference 1s，K=0／全移除／空集合／isolated／disconnected／
不同 batch size 與 padding 都有測試。

`original_count` 每圖只抽一次 Binomial(|S|,1-t)；`fixed_budget` 採 half-up rounding，
明確屬另一個分布。M18 不重抽 K。Warmup 中的 M0 component 是給定 K 的均勻條件
分布，與原始機制同分布，但不宣稱與 legacy full-array JAX draw 相同 RNG bitstream。
真正 M0 始終走原 helper；`Masker.sample(original)` 明確要求改用該 helper。

Probe 用 fresh merged model 的 eval mode；輸出 `stop_gradient` 後才轉 CPU scores。
原有模型狀態不變，沒有 reference label 或 uncertainty 額外輸入 final decoder。
Sigmoid head 存在時用 normalized binary entropy；softmax-only 用
`-p_i log(p_i)/log(n_valid)` 的 categorical entropy contribution，不混用 binary entropy。
受已顯示鄰居限制的分數另計 forced_count，不當作模型自信。

## 3. 設定、訓練與 checkpoint

- `TrainConfig.masking=None` 為預設；舊 pickle 缺欄位時也回到 M0。
- CLI 新增 `--masking_config`（flat JSON）、`--mask_strategy`、`--mask_curriculum`。
  所有策略參數可由 JSON 設定；未支援的名稱與非法參數會拒絕。
- `--smoke_steps N` 使用小模型及可行的合成 path independent set，執行 N 次實際更新。
  不依賴原有 `--fake_data` 的隨機非可行 labels。
- 新策略的 t 仍由原 split 次序抽樣；training step 使用同一原始 t 作 conditioning。
  Encoder、decoder、loss、optimizer、NPZ 格式、推論與 evaluation 不變。
- 新策略 RNG 使用 `(train seed, absolute step, device)`，資料抽樣仍採 checkpoint 的
  NumPy state。相同資料、總步數及 device topology 的續訓可重現下一步更新。
- 新策略於 `num_steps` 停止，供 curriculum 正確界定進度；M0 保留原先無限 loader
  迴圈。兩者均可由 smoke_steps 限制。
- `masking.jsonl` 每 batch 記錄逐圖 requested/actual strategy、progress、t、K、
  retention、seed 數、k/tau/alpha、score statistics、fallback/cropped、可靠與受限數、
  cache、probe 次數與耗時、mask 耗時。保留原 TensorBoard losses。

## 4. 修改檔案清單

| 檔案 | 用途 |
|---|---|
| `masking/__init__.py` | 公開 masking 介面 |
| `masking/strategies.py` | 九種新策略、共同預算／抽樣、M18、CPU cache |
| `training/mis_masking.py` | M0 baseline、detached probe 與 CPU/JAX bridge |
| `training/train_mis.py` | 策略整合、CLI、diagnostics、smoke、續訓 RNG、optimizer typo 修正 |
| `training/TrainConfig.py` | 相容的 masking 設定欄位 |
| `modules/MultiHeadAttention.py` | CPU attention 參考路徑；GPU Triton 改 lazy import |
| `data/__init__.py` | task loader lazy import，避免 MIS 強制載入 TensorFlow/native decoding |
| `data/MISDataloader.py` | 移除未使用的 TensorFlow import |
| `tests/test_masking.py` | 預算、結構、數值、probe、curriculum 單元測試 |
| `tests/test_mis_training.py` | M0 回歸、真實更新、checkpoint、無梯度、續訓測試 |
| `scripts/smoke_mis_masking.py` | 全策略真實 CLI 短訓練 runner |
| `configs/masking/heat.json` | M4 範例 |
| `configs/masking/m16_curriculum.json` | M16＋M18 範例 |
| `configs/masking/degree_low_fixed.json` | low degree／fixed budget 消融 |
| `configs/masking/betweenness.json` | centrality 近似／cache 範例 |
| `configs/masking/dependency.json` | fractional dependency 範例 |
| `requirements-masking-test.txt` | 可重現 CPU 測試依賴 |
| `.gitignore` | 排除本次 venv、pytest cache、測試 artifacts |
| `README.md` | 完整方法、設定、各策略命令、smoke、resume、限制 |
| `docs/masking_implementation_report.md` | 本報告 |

使用者提供的 `MaskCO_masking_codex_handoff.md` 原檔保留，沒有修改。

## 5. 實際驗證結果

環境：Windows、Python 3.12、JAX/jaxlib 0.5.0、Flax 0.10.4、Optax 0.2.4。
`jax.devices()` 僅回報 CPU。依賴裝在專案隔離 `.venv-masking`。

| 驗證 | 實際結果 |
|---|---|
| `.venv-masking/Scripts/python.exe -m pytest tests -q` | **122 passed, 1 skipped，39.91 秒** |
| `python -m scripts.smoke_mis_masking --steps 2` | M0＋九種新策略，每策略兩次更新與 checkpoint，全數 exit 0 |
| `python -m scripts.smoke_mis_masking --steps 2 --curriculum` | M0 baseline＋九種 M18 wrapper，每策略兩次更新與 checkpoint，全數 exit 0 |
| 兩個虛擬 CPU device 的 M16＋M18 smoke | 兩次 pmap 更新及 checkpoint 成功；最後階段實際執行 uncertainty probe |
| checkpoint 中斷／不中斷比較 | 後續參數與 optimizer arrays 完全一致；diagnostics 排除時間後相同 |
| `git diff --check` | 通過 |

唯一 skip 是「M0＋M18」：M0 是不包覆 curriculum 的歷史基準，並非未通過的策略。
真實模型單元 smoke 在 absolute step=3/total=4 執行，確保不確定性策略與 full
curriculum 會真正被測到，不只是 warmup。測試確認 loss 有限、參數有更新、optimizer
可讀回。CLI runner 另覆蓋從 progress=0 到 1 的原始 logging/checkpoint 流程。

數值測試以 SciPy `expm` 作小圖 oracle：三種 Laplacian 在 dt_max=0.005 時
`atol=0.003`，並確認誤差小於 dt_max=0.1；另測 nonnegative、mass conservation
（僅 combinatorial/random-walk）、tau=0、isolated／disconnected。其他驗證包括
degree 統計偏好、k=0/1/2 距離裁切、centrality ranking/cache/nonconvergence、
dependency 手算、hidden/reliable/forced 過濾、probe 對 params 梯度為 0、M18 邊界及
每圖只抽一次 K。M4/M5 固定相同 seed 與 M4/M16 等可靠分數的 shared-core 一致。

CLI smoke artifacts（本機暫存；可依指令重建）：

- static：`C:/Users/eason/AppData/Local/Temp/maskco-smoke-lndebjia`
- curriculum：`C:/Users/eason/AppData/Local/Temp/maskco-smoke-u75rwj6l`
- multi-CPU：`.artifacts/masking/multi-cpu-m16` 與對應 `-ckpts` 目錄

## 6. 各策略指令

README 已逐一列出 M0/M1/M2/M3/M4/M5/M6/M12/M14/M16 的完整短訓練命令。
以下 PowerShell 可一次對每個策略建立獨立目錄，執行相同兩步測試：

```powershell
$py = '.venv-masking/Scripts/python.exe'
$run = Get-Date -Format 'yyyyMMdd-HHmmss'
foreach ($strategy in 'M0','M1','M2','M3','M4','M5','M6','M12','M14','M16') {
    & $py -m training.train_mis --data unused --label unused --batch_size 2 --num_steps 2 --smoke_steps 2 --mask_strategy $strategy --logdir "logs/$run-$strategy"
}
# 所有新策略的 M18 wrapper
& $py -m scripts.smoke_mis_masking --steps 2 --curriculum
# 自訂設定的單獨測試
& $py -m training.train_mis --data unused --label unused --batch_size 2 --num_steps 2 --smoke_steps 2 --masking_config configs/masking/m16_curriculum.json --logdir "logs/$run-m16-custom"
# 重現本次兩個 CPU device 測試（在啟動 Python 前設定）
$env:XLA_FLAGS='--xla_force_host_platform_device_count=2'
& $py -m training.train_mis --data unused --label unused --batch_size 2 --num_steps 2 --smoke_steps 2 --mask_strategy M16 --mask_curriculum --logdir "logs/$run-m16-2cpu"
Remove-Item Env:XLA_FLAGS
```

真實資料指令與 resume 例子見 README；以實際 NPZ 路徑替換示例路徑即可。

## 7. 成本、限制與後續

- 本階段是可驗證的 sparse CPU reference implementation，不是大規模 GPU masker。
  每 batch 有 host/device synchronization；逐圖 probe 還會新增 encoder/decoder
  forward，沒有共享 encoder features。首次 probe 可能包括 JIT 編譯耗時。
- M6 是 bounded in-memory CPU LRU，非持久化離線磁碟 cache。Brandes 大圖用固定
  graph-derived RNG 的 sampled sources；weighted shortest-path betweenness 不在範圍。
- 僅實作 PageRank 與 betweenness；其他 centrality 明確拒絕。Difficulty-aware
  curriculum 按文件列為後續，不使用 test 資料調排程。
- GPU/CUDA、真實資料集、大圖效能、solution quality、跨規模泛化及 native MIS
  inference 本次均未測試。未宣稱品質改善或特定策略較困難。
- 多 CPU device 已驗證，但不等同已驗證多 GPU。續訓一致性以相同 device topology
  與總步數為前提；更改資料、設定或 total steps 是新的實驗條件。
- 原 loss 沒有改動；若 softmax head 的 reference independent set 為空，既有
  `labels/labels.sum()` 仍需由資料集避免。Masker 本身支援空解，不擅改 objective。
- JSONL 逐圖摘要可能隨大型訓練增長；需要在正式實驗前評估儲存與 probe 成本。
- 沒有額外執行完整訓練、沒有 push、也沒有改動使用者的交接文件。

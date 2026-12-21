# 多核心資料準備與逐圖斷點恢復

`scripts.prepare_all_benchmarks` 預設4個 spawn worker、每個worker的HiGHS使用1個thread。
原有參數與最終manifest格式保留，沒有啟動模型訓練。
全部階段（source、E5/E6、E7三任務、E3、E10）均使用有界工作佇列。
worker完成後直接atomic write + fsync完整結果並回讀校驗，不必等parent收取結果才保存。
結果按原始工作順序合併；碰到跨split重複圖會以原有seed/attempt規則重試，不靠完成先後挑資料。

## Git同步

本地檢查並提交新增檔案與修改，然後推送；server再拉取：

```bash
# 本地專案
git status
git add -A
git commit -m "Add parallel resumable dataset preparation"
git push origin main

# Server
cd ~/work_space/MaskCO
git pull --ff-only origin main
conda activate maskco
```

不需ZIP、不需重新下載完整MIS。不要在同一準備或訓練批次執行期間更新程式。
資料集、preparation-state、reference cache、結果都在Git忽略的datasets/results內。

## 長訓練資料準備指令

Ryzen 5 9600X可先用4 workers、每個1 thread；觀察RAM與CPU後可改6 workers。
避免 `workers × solver-threads` 超過可用CPU核心，記憶體也需容納各worker的圖及MILP。

```bash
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
  --reference-timeout 30 \
  --workers 4 \
  --solver-threads 1
```

中斷後**重跑同一指令**，不必增加resume旗標。
允許改workers/solver-threads，例如4改6；其餘資料規格、seed、solver時限、路徑、程式及NumPy/SciPy版本
必須相同。不同協定應選新output目錄，仍可共用相容reference cache。
資料輸入預設檢查絕對路徑、size、mtime；第一次完整SHA256會保存。
若需重啟時再次完整重讀原檔校驗，增加 `--verify-inputs`。相同size/mtime的人工竄改只有完整校驗能發現。

## 真正恢復的內容

```text
datasets/all-benchmarks-long/preparation-state/
  identity.json                 資料/參數/相關程式與版本指紋
  input-fingerprints.json       原始NPZ的stat與SHA256
  source-index.json             固定的抽樣row / original label ID / split
  inputs/                      已抽取、清理及誘導化的source圖，附checksum
  tasks/source/                完整source圖與參考解
  tasks/ood/                   E5/E6圖與參考解
  tasks/target-*/               target圖、native labels、參考解來源
  tasks/E3/                    每張base圖的擾動圖與參考解產物
  tasks/E10/                   每張base圖/seed的contexts及conditional references
  progress.json                當次完成/重用數、目前stage與worker設定
  complete.json                最終產物checksum與完成標記
```

已完成工作的完整圖紀錄直接讀取，不再進worker重新生成、清理、算圖統計或求解。
中斷當時的未完成工作會重做；即使parent來不及寫progress，只要worker已成功提交結果，就能恢復。
被中斷的atomic暫存檔不會被當成完成結果；checksum不符直接拒絕，不能悄悄混用。
最终合併仍需讀取結果、檢查split/可行性並輸出manifest，這不等於重做求解。
`complete.json`與progress未標記完成時，正式訓練／長訓練binding會拒絕讀取半成品。

## NPZ第一次暫存的限制

標準壓縮NPZ的edges陣列不支援廉價任意seek，因此會先抽取所選rows並保存成較小的逐圖輸入，
完成這個staging後才開始平行source求解。對ER128，不會保存全部700–800節點的未壓縮大矩陣。
staging完成後，重啟不再打開edges陣列，也不需重新解壓12GB原檔。
**若在最初staging尚未完成時中斷**，已保存圖不重做，但讀取剩餘rows仍可能重新解碼壓縮前綴；
這是NPZ格式限制，不能宣稱首次讀檔也能完全從壓縮byte位置接續。
初始hash未完成時中斷，也需要重新完成hash。

舊版尚未保存過逐圖產物：第一次使用新版本仍需做一次staging及建立圖工作紀錄，
只會重用舊reference cache中實際存在的解，不能恢復舊版未曾落盤的圖處理工作。

## 多進程與中斷安全

- 使用spawn，準備workers不載入模型、不佔用JAX GPU。
- BLAS/OMP與HiGHS每worker限thread，避免多進程內又各自開滿CPU。
- 同一output只允許一個準備主程序；鎖由OS管理，程序死亡即釋放，不靠刪除stale PID檔。
- 各工作與各reference亦有跨進程鎖；重複圖/seed不會同時重跑同一份MILP。
- Ctrl+C後目前在跑的worker可能先完成手上的有時限工作並提交；硬關機則只保證已完成提交的檔案。
- 不刪除lock檔判斷進度；lock檔存在不代表仍有程序持有鎖。

## 觀察進度

目前各階段以進度條輸出，例如：

```text
source staging [##########----------] 5192/10384  50.00% elapsed 00:01:20 ETA 00:01:20 reused=0
source [####----------------] 2077/10384  20.00% elapsed 00:12:00 ETA 00:48:00 reused=0
```

終端機每約0.5秒更新同一行，不再逐張印 `Staged source row ...`。
重導至檔案（含nohup）時，僅開始、每約30秒與結束輸出摘要，不寫入大量回車控制字元。
百分比與ETA是**目前階段**，不同階段會重新計數。E3/E10以base圖工作為單位，內含多個條件。
ETA按本次新工作耗時估算，不用快速讀快取的速度推估尚未求解的圖；樣本不足顯示 `--:--:--`。
工作難度不同時ETA會變動，不能當作保證完成時間。

本次顯示更新附上精確source SHA256相容遷移（涵蓋Git的LF/CRLF差異）。
先停止舊程序，再本地commit/push、server pull，使用原指令與原output即可恢復既有逐圖產物。
僅允許已核對的純顯示版本轉換；資料、參數、求解程式改動仍會拒絕混用。

```bash
watch -n 2 'cat datasets/all-benchmarks-long/preparation-state/progress.json'
```

`completed_this_run`是這次新完成工作，`reused_this_run`是讀取已完成產物；一個E3/E10工作
會包含同一base圖下的多個條件，所以不等於reference cache JSON檔數。
改多核心不保證線性加速；I/O、圖合併、worker RAM及部分困難MILP仍會限制速度。
本功能不改變最優/未證明最優的標記規則，也不把GPU當成MILP加速器。

## 驗證

新增4項測試通過：單／多worker一致性、完整CLI恢復且不重開NPZ或重送已完成工作、
實際強制終止子程序後恢復、checksum／設定變更／排他鎖拒絕。
完整回歸 **223 passed、1 skipped**（228.25秒）。未啟動完整資料準備或長訓練。

進度條更新：相關14項測試通過，最後顯示順序／LF與CRLF遷移校驗後再覆核9項通過。
包含終端機單行更新、非TTY日誌限流、快取不誤導ETA、中斷不顯示假100%、
精確版本遷移及既有逐圖續跑測試。上述223項為先前平行準備版完整回歸紀錄。

主要程式：`benchmarks/parallel_preparation.py`、`common/file_lock.py`；
整合入口：`scripts/prepare_all_benchmarks.py`、`benchmarks/preparation.py`；
跨worker求解器鎖與threads：`benchmarks/reference_solver.py`；測試：`tests/test_parallel_preparation.py`。

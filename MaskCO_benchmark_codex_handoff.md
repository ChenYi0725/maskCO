# MaskCO Benchmark Suite — 實驗實作規格（Codex Handoff）
版本 1.0｜2026-12-15

## 1. 研究目的與範圍

以 MaskCO 為基礎，建立可重現、可切換、共用資料與 checkpoint 的 Benchmark Suite，系統性比較不同 Masking Strategy 對 Neural Combinatorial Optimization (NCO) 的影響，找出值得作為碩論主要研究問題的能力。

本文件延續 MaskCO_masking_codex_handoff.md（遮蔽策略規格），不取代原文件、不重新設計模型。實驗組包含：
- M0：原始 Random Masking，必須保留原有行為。
- M1、M2、M3、M4、M5、M6、M12、M14、M16。
- M18：Curriculum Wrapper，每個新策略均比較 static 與 curriculum；M18 不是新的互斥 masker。
- M12 僅適用 MIS；其他任務需確認 masking 語意及支援狀態。

本次實作 E1、E2、E3、E4、E5、E6、E7、E8、E9、E10、E11、E13，共 12 項。E12 Feasibility 不另設獨立實驗，但必須成為每一項的共用驗證指標；E14/E15 不另開實驗，仍記錄變異、失敗及資源消耗。第一階段以 MIS 為主，E7 延伸其他任務。所有建議超參數與實驗規模可配置，並非已確認能提升效能的設定。

## 2. Codex 實作要求

1. 閱讀 repository 的 AGENTS.md、README、既有 train/eval/inference、資料格式與 masking 實作。找出實際 CLI、模型 API、checkpoint、decoder 行為、依賴與可用資料。優先重用現有 API，不假設本文的示意檔名/命令已存在。
2. 保留原版 M0、訓練目標、模型架構、原有 CLI；benchmark 可獨立執行。不得為使某個策略勝出而改變其他控制變數。
3. 建立共用 dataset manifest、metric registry、checkpoint resolver、benchmark runner、result aggregator 和 report generator；實驗間共用模型及結果，避免每項測試重訓。
4. 支援 dry-run（列出預計執行的 jobs、成本、資料、checkpoint）、smoke、screening、full，支援單項 ID、指定策略/seed、resume、skip completed、fail-fast 可配置。預設僅實作及執行小規模測試，不自動啟動全量訓練或大量外部下載。
5. 遇到未支援的任務、缺失 checkpoint、無法取得可靠參考解、GPU OOM 等，明確標記 status/reason；不能產生假資料偽裝成實驗結果。
6. 依 repository 風格建立必要的程式、設定、測試、README、實作報告；不得無關重構或主動 push。

## 3. 共用公平比較規格

### 3.1 方法與實驗組
- M0_original：完全原始基準；M0_matched（可選）：同新策略的 K 採樣與工具鏈，但 uniform 選擇，用來隔離不同實作或預算差異。
- 新策略固定參數（M18 off）、新策略 + M18（on）。共 19 個主要訓練組（1 + 9×2）；M0_matched 另計，M6 多種 centrality 視為子設定。
- M18 預設沿用原文件：0–20% M0 warmup，20–80% 線性過渡，80–100% 目標策略；M16 按 M0→M4→M16；parameter ramp 預設關閉。不同資料量的 M18 調度依各組總更新步數正規化，且記錄實際策略使用比例。
- Training strategy 與 Inference strategy 分開欄位。主要比較皆固定原始 inference；E3/E8/E9 可另做 inference strategy ablation，禁止推論使用 reference label。
- 固定模型初始權重、optimizer、batch size（或相同有效 batch）、LR schedule、訓練資料、data order、seed、有效遮蔽數 K 分布、t 語意及 checkpoint 選擇規則。
- 不必強制不同策略消耗相同 RNG 次數；將 data、mask、inference、perturbation 隨機來源分離，保留可重現性。對新策略盡量配對每圖/step 的 t 與 K，且不破壞原始 M0 路徑。
- 訓練預算（gradient updates、processed graphs、wall time）和推論預算（NFE、生成候選數、wall time）分開記錄。特別記錄 M14/M16 probe forward 與 M4/M5 熱擴散時間。
- 固定裝置、precision、batch policy、early-stop、求解器配置及各組資料。若有 preprocessing/caching，分別報告 cold/warm、preprocessing、train/inference 及端到端總時間。
- M18 不可依 test 表現調整排程。預先定義 validation checkpoint selection、超參數搜尋 budget。正式 test 不參與選擇最好的方法；保留獨立 confirmation test（或新 seed / graph family）確認探索結果。

### 3.2 資料與參考解
- 預設優先沿用 MaskCO 原始 MIS 訓練資料；若 repository 資料分布與示意不同，記錄並適配，不自動改寫原始資料。
- 每圖唯一 graph_id（包含生成參數與內容 hash；同源/變體以 parent_id 或 group_id 關聯）；train/validation/test/confirmation 完全分離；同源衍生圖不跨 split。
- 建立持久化 manifest：task, graph_id, parent_id, split, N, E, graph family, seed, generator params, reference solution, reference quality/provenance, solver status, proven_optimal, bound（可選）。
- 小圖使用可證明最優的 exact solver（現有求解器優先；必要時可選 MILP/CP-SAT，需標示 timeout 與依賴）；大圖用固定、可重現、有明確時間預算的 high-quality reference solver，所有策略共用 reference。保留原始 reference，即使新模型超越它也不回寫到某個策略的訓練資料。
- 嚴禁 test reference 在模型推論、mask 選擇、checkpoint 選擇中使用。所有 reference 需驗證 feasibility。
- 建議初始設定（依資料/硬體調整）：訓練 N=100，test N=100/200/500/1000，至少 3 個獨立訓練 seed，正式研究以 5 個為佳；每測試 cell 建議 100–500 張圖，screening 使用較小固定子集。
- 動態變圖與模組組合需從對應 split 生成，記錄父圖與變化；避免在不同組使用不同圖。

### 3.3 共用評估指標
- MIS：objective=|S|；檢查每條邊不能同時有兩端點被選。其他 task 使用對應 objective 與獨立 feasibility checker。
- Maximization gap(%) = 100*(z_ref-z)/max(|z_ref|, epsilon)；minimization 反向。z_ref=0 時另報絕對差值；相同空解定義 gap=0。只有 proven_optimal 才稱 optimality gap，否則稱 reference gap，可為負（超越參考解），不得 clamp 以隱藏改善。必要時另報基於已證明 bound 的 gap。
- 每圖計算後做 macro mean（避免大圖支配），另報 median、p90/p95、std、feasibility rate、failure rate、timeout/OOM。不可只報成功圖而隱藏失敗；報告 conditional quality 與成功覆蓋率。若不同方法覆蓋不一，要顯示 paired common subset 及其大小。
- 所有成對比較使用相同 test graph_id 與 paired seeds，報平均差、95% CI（按訓練 seed、graph 層次或至少 graph-level paired bootstrap；不要把同一模型的多次推論當獨立訓練 seed）。探索性比較與獨立確認分開標示。
- 推論只計 feasible incumbent；NFE 為實際模型 forward 次數，分列 encoder/decoder/probe；wall time 使用單調時計，CUDA synchronization，固定 warmup，分離 I/O、reference solver 時間，benchmark 報端到端與 model-only。時間測試同硬體且無其他 GPU 負載。
- Time-to-target：target gap/品質預先用 validation 決定，所有方法共用；未達標記 censored，報達標率、達標時間與固定 timeout 下的品質，不得移除失敗樣本。
- Anytime curve：不同 checkpoint/時間點的 best feasible objective。固定共同時間格或 NFE 格，以最後已取得的 incumbent 保持，並記錄首次可行解時間；無可行解不偽造 objective。可額外使用有明確缺失處理規則的 gap-time integral（固定 horizon，無解區間單獨標示或使用預先指定 penalty）。
- 保存原始 objective、solution、event log，不只保存平均值。

## 4. Benchmark 規格

### E1 — Solution Quality（求解品質）
研究問題：相同訓練與推論預算時，不同 mask 能否產生更好的可行解？
- 使用固定 in-distribution test set，從空解或原始 MaskCO 預設初態求解。
- 同訓練更新數下比較 checkpoint；固定 NFE、固定 wall-time 分開評估；另提供較大預算模式，不將不同預算的結果直接混為一談。
- baseline：M0 + 原始 inference，另列傳統 greedy/min-degree MIS、現有 local-search solver 及 reference（若可用，且明確時間限制）。
- 指標：objective、gap、feasibility、win/tie/loss（對 M0 逐圖配對），另報 runtime 與 peak memory。
- 產物：各策略×M18×seed 的 summary table，objective/gap distribution、配對差異圖。
- 驗收：手工小圖可核對 objective、gap、可行性及 tie；同模型+seed 重跑一致（容許 GPU 數值差異）。

### E2 — Training Efficiency（訓練效率）
研究問題：能否用更少更新步數或時間達到共同品質？
- 插入週期性 validation callback，固定 validation graph、inference 及預算；每個 checkpoint 當下的模型重新求解，不依訓練 loss 判斷唯一收斂點。
- 記錄 global_step、epoch、processed_graphs、training_seconds、validation_seconds、mask_seconds、probe_seconds、peak_memory、train_loss、validation objective/gap。
- 對 M18 記錄 schedule progress 與實際 masker；所有組用同一最大步數和 validation 頻率。
- 指標：Steps/Epochs/Seconds-to-target、達標率、固定 step/time gap、final gap、curve integral（共同區間）。
- 如使用早停，所有組同規則；正式收斂比較保留足夠 checkpoint，避免不同停止政策混淆。
- 產物：gap vs update、gap vs training wall-time、training breakdown、達標統計表。
- 驗收：未達標需 censored；probe 和 mask 開銷有計入；resume 不造成 step/time 重複。

### E3 — Perturbation Adaptation（微變化後的解答修復／模型適應）
研究問題：原圖或條件變化後，是否能有效利用先前的解答？
A. Dynamic solution reoptimization（主要，模型權重不更新）
- 從 held-out G 與共同的可行初始解 S 出發（參考解或共同 baseline solver 生成，僅將既有解 S 當 warm start；不可用新圖 G' 的 reference 作為輸入）。
- 產生 G'：add edges、delete edges、rewire edges、add/remove nodes；第一階段必做邊新增/刪除，其他可分階段實作。比例 1/5/10/20%，以原始 edge count 為分母、記錄實際修改數，對空圖/不足 non-edge 定義特殊行為；禁止 self-loop、重邊；局部擾動和均勻擾動分開。另測刻意新增連結舊解兩個已選節點的 conflict stress test，與隨機測試分開。
- 保留節點 ID mapping；節點刪除時同步刪除對應解變數。若舊解違反新的 MIS constraints，用所有方法共用的 deterministic seeded conflict repair（依固定規則移除衝突端點），產生可行 S_repaired。記錄 initial violation、移除數與 repair 時間。
- 比較：cold start MaskCO、warm start 原始 Random Masking、warm start 各策略修復、greedy repair/local search。原始 inference 若不接受 warm start，新增 adapter 並測試，不改原預設；只用 G'、S_repaired 和現有模型預測。
- 主要評估固定 total time 或 NFE、修復後品質、對 G' reference 的 gap、time-to-target、首次可行時間、解變動量（共同節點 symmetric difference/Jaccard；新增刪除節點另報）、恢復 objective gain。舊圖 objective 不等於新圖最優值。
- 支援 single update 與連續 update stream（如 10 次），每次沿用上一個可行解；另測每次從頭求解。初始解品質固定的主實驗與各模型自行生成初解的端到端補充實驗分開。
B. Model adaptation（次要，更新權重）
- 在同類擾動的獨立 train-adaptation/validation/test split 上 fine-tune；比較 M0/各策略 pretrained vs scratch，固定 target data、updates/time。共用 E7 fine-tune runner。
- 產物：gap vs perturbation rate、repair quality/time curve、連續更新軌跡、adaptation curve。
- 驗收：0% 擾動、已選端點邊新增、節點 ID mapping、無衝突舊解、不可能達標/缺 reference 均正確處理；固定 G' 與 warm start。

### E4 — Data Efficiency（資料效率）
研究問題：能否用較少獨立 graph-reference pairs 達到相同求解品質？
- 用同一訓練全集，在每個 seed 建立 nested subsets 5/10/25/50/100%，抽樣層次與 graph family/N/degree distribution 相容；不改 test/validation。
- 主實驗固定 gradient updates（小 subset 可循環使用），同有效 batch size；補充固定 epochs（更新數會隨資料量變）；另可固定 wall time。
- 資料量以 unique graph-reference pairs 計數，而非 mask variants/processed graphs。不重複生成新的圖冒充同一小資料組；同步記錄 reuse 次數與真實 reference labeling cost。
- 比較各策略與 M0 在相同資料量下品質，以及達到 validation 預定目標所需最少 unique pairs；只報實測比例，不任意外推。
- 產物：gap vs unique pairs（log x 可選）、data-to-target、固定資料量的 training curves。
- 驗收：nested subsets 真正包含關係、無 data leakage、相同 subset ID/steps；100% 可直接重用 E1/E2 checkpoint。

### E5 — Scale Generalization（跨規模泛化）
研究問題：在小圖訓練後，能否不更新權重直接求解大圖？
- 以同一 source checkpoint，測試 N_train=100 → N_test=100/200/500/1000（可配置）。使用以下兩組 ER graph 生成規則：
  1. 固定 expected degree d：p=d/(N-1)，確保合法 p。
  2. 固定 edge probability p：規模增加時 degree 也增加。
- 優先匹配實際 source 資料的圖分布與 expected degree；其他 family 使用其對應生成參數並記錄 realized degree/density。
- 比較 zero-shot M0/各策略、各 N 的 from-scratch matched-scale model（資源許可的補充上限），以及 E7 同 task 多尺度 fine-tune（另列，不混作 zero-shot）。
- 指標：各規模 gap、相對 ID 的 gap degradation（percentage points）、quality vs time/NFE、memory、OOM/timeout。若不同 N reference quality 不同，明確標註，不對不具可比性的 gap degradation 作強結論。
- 產物：scale curves、兩種 graph generation regime 分開的 summary。
- 驗收：同權重 hash，不誤 fine-tune；N 與 degree 控制正確；超出模型 tensor shape/position embedding 限制記 unsupported。

### E6 — Distribution Generalization（跨分布泛化）
研究問題：能否將在某種圖結構學到的策略應用到未見圖分布？
- 固定 N（預設 N_train），以 source distribution（例如 ER）訓練，測試 ER、BA、WS、Random Regular、SBM（至少 ER+BA+WS；其他可配置）。若原始訓練資料不是 ER，依實際情況定義 source，不修改原 M0。
- 設計 matched expected/realized average degree 的比較（合理容忍範圍、記錄實際值），另做 density shift（不同 degree）作補充。不排除高低 degree 或 disconnected graph，除非預先宣告。
- 零樣本測試、禁止 target fine-tune；若要測 few-shot/tuning，交由 E7。
- 指標：各 distribution 的 gap、OOD degradation、worst-family gap、feasibility、runtime；另記 clustering coefficient、degree variance、components 等，以解釋失敗。
- 產物：train distribution×test distribution 矩陣、OOD degradation、graph statistics。
- 驗收：圖生成器參數、不同 split seed、同族統計；確認固定大小不是把 scale shift 混進 OOD。

### E7 — Transfer Learning（遷移學習）
研究問題：不同遮蔽策略是否學得可遷移的求解表徵，減少新任務/規模的訓練成本？
- 來源：E1/E2 完成的 MIS checkpoint。主要 target：MVC、MaxClique；MaxCut 為較非直接歸約的延伸（若 repo 支援）；另支援 MIS 小→大與 ER→BA 等同任務 transfer。
- 先確認 target objective、label、constraint、encoder interface、decoder 相容性。最少提供：
  A. Target scratch：隨機初始化 target encoder/decoder。
  B. Pretrained encoder frozen + 新 target decoder。
  C. Pretrained encoder + target decoder full fine-tune。
  D. 若 decoder 語意及 shape 相容，full pretrained fine-tune（選用，不能拿錯 decoder）。
- B/C 共用同樣 target decoder 初始化與資料，明確列 trainable/total parameters。所有 source 策略使用相同 target training masking、optimizer、steps、data budget、inference；預設 target M0，隔離 source masking 的表徵貢獻。另可測 target masking 策略（獨立因素）。
- Target data fractions 建議 1/5/10/25/100%，固定 target train/val/test、配對 seed、update/time。target reference 獨立生成且不讓同源圖進 source train、target test。
- MIS→MVC：V\\S 是 vertex cover，且 max MIS 與 min MVC 等價；MIS→MaxClique：補圖映射。加入直接 reduction baseline（同圖 complement/label transform + MIS inference），不能將等價轉換誤認為可遷移表徵。MaxCut 並無這種直接解對應。
- 指標：Transfer Gain = gap_scratch - gap_pretrained（同 task/資料/預算），相對 M0 pretrained 的改善、steps/time-to-target、data-to-target、negative transfer、training parameter count。
- 產物：target learning curves、source strategy×target task×freeze policy 表、low-data transfer curves。
- 驗收：freeze 檢查梯度/權重 hash、scratch 沒載入 source weights、target decoder 正確、reduction correctness、source/target split 無同源洩漏。

### E8 — Inference Efficiency（推論效率）
研究問題：能否更快找到相同品質，或在相同推論預算得到更好品質？
- 使用 E1/E2 checkpoint，模型固定 eval/no_grad；共用 initial state、圖、seed、推論 policy，先比較不同 training masking 的效果。
- 評估 NFE budget（例如 1/2/4/8/16/32/64，依原 solver 可行範圍調整）、固定時間 budget（依 validation latency 選擇）和固定候選數。記錄實際終止原因，未完整執行的 GPU 工作不可算作已取得解答。
- 另做 training_mask × inference_mask 的小型 factorial 實驗（M0 與候選最佳方法），所有可用 mask 不得使用 test ground truth；計入 mask generation、re-encoding、candidate selection、repair。
- 指標：best feasible gap vs time/NFE、time/NFE-to-target、success rate、gap-time integral、吞吐量、peak memory；cold vs warm encoder/cache 分開。
- 產物：anytime curves、quality-runtime/NFE Pareto frontier、timing breakdown。
- 驗收：NFE 計數與實際呼叫一致、CUDA sync、incumbent monotonic、timeout 正確。

### E9 — Solution Refinement（既有解答改善能力）
研究問題：從品質較差但可行的解開始，能否有效找到更好的解？
- 與 E3 不同：圖 G 不改變，只改初始解。固定每張圖的共同初始解（由 random greedy、min-degree greedy、local search 生成不同品質層），不直接用參考解當作初始解。另可對 high-quality incumbent 做局部破壞，明確標示為補充。
- 使用固定 destroy/reconstruct schedule、K、NFE/time budget。主實驗所有訓練策略同 inference masking；補充比較 inference mask，M0/候選方法交叉。
- 記錄每輪 x_current、x_candidate、x_best；保留可行的最佳 incumbent，不強制所有候選單調改善。採原有接受規則並記錄；額外的 greedy acceptance 作獨立對照。
- 指標：absolute gain = z_best-z_initial（MIS max）；relative gain = gain/max(|z_initial|,eps)（初始=0 時另報）；gap-closure=(z_best-z_initial)/(z_ref-z_initial)（分母>0 才報，可>1），improvement hit rate、time-to-improvement、cycles-to-target、stagnation。
- baseline：初始解本身、greedy completion、傳統 local search、原始 MaskCO refinement；所有時間預算一致。
- 產物：initial-quality strata×mask 的改善表、refinement curve、improvement histogram。
- 驗收：初始解相同且可行、incumbent 不退步、零分母正確、無改善如實記錄。

### E10 — Robustness（對低品質參考解／不完整上下文的穩健性）
研究問題：模型能否在訓練 reference 不完美、推論 partial solution 不理想時保持能力？
A. Reference quality robustness（主要的重新訓練實驗）
- 同一 graph set 建立不同品質 reference tier：原始高品質、由 greedy/有限 budget solver 得到的可行解、從高品質解移除 5/10/20% 選中元素形成低品質可行解（後者非 maximal，單獨報告），可另做 mixed-quality dataset。
- 不能把 infeasible label 當可行 reference；所有方法用同一個 tier、相同獨立圖量/steps/K 分布規則。若較低品質解導致 |S| 改變，同時記錄絕對與相對 mask budget；不可假裝有效 K 完全相同。
- 在同一 clean held-out test 與可靠 reference 評估。報相對 clean-trained checkpoint 的 performance drop、low-quality tier 下對 reference 的超越率、quality gap。
B. Context robustness（不重訓的推論實驗）
- 同一圖、同一初始可行解，按 10/30/50/70% retention 隨機或集中移除已選節點；比較復原品質及 gap drop。另測「非 reference 子集合」的可行 partial start（greedy/alternative solution 產生），視是否可解除既有決策限制。
- 對固定 partial solution 的 completion，記錄與全域 optimum 的差及與 conditional optimum 的差（小圖可精確求解 subject to retained nodes）；如果固定已選節點使全域最優不再可達，不把差距全部歸因模型。
- 如果測不合法 context，統一先 repair 並另列 stress test，不混入合法 context。
- 產物：reference degradation curve、retention-vs-gap、robustness table；E9 是實際改善低品質完整解，E10B 重點是不同殘缺程度的穩健復原。
- 驗收：tier 順序按實際 objective 核對、同 graph_id、reference 可行、conditional optimum 評估無誤。

### E11 — Solution Diversity（高品質解的多樣性）
研究問題：是否能在同樣的生成預算下，產生多個彼此不同且品質良好的解？
- 對同一 test graph 與模型，生成 B=8/16/32/64 候選（可配置）；使用現有 stochastic decoding、random restarts 或不同 mask seeds；如果原模型完全 deterministic，明確記錄，另設統一 stochastic adapter（固定 temperature 等，不只替單一策略特製）。
- 使用相同候選數與 NFE/time budget 各做比較；保留重複候選與失敗的計數，不得把生成失敗移除後聲稱同樣成本。
- MIS 解用 canonical selected-node set/hash 去重；相同 objective 不代表相同解。其他 task 做解的等價表示正規化（例如 MaxCut complementary partitions）。
- 指標：Unique Feasible Count、uniqueness ratio = unique_feasible/B、feasibility rate、best-of-B gap、mean gap、品質門檻內 unique count（z_ref 為已知最佳值/最優值時，以預先指定 relative gap ≤1/5%）、pairwise Jaccard distance d(A,B)=1-|A∩B|/|A∪B|（兩者同空定義 0），另報 normalized Hamming。main diversity 用所有有效候選中的配對（重複距離 0）；另報去重後的品質門檻內 diversity；候選不足兩個時 NA 並報 count，避免以低品質解換取多樣性。
- 小圖可枚舉多個最優解，額外測 optimal-solution coverage（僅已完整枚舉時）；大圖不聲稱已覆蓋所有最優解。
- 產物：best-of-B curve、quality-diversity scatter、unique count 與高品質 diversity。
- 驗收：手工重複集、同 objective 不同解、空集、無可行解、單一解、對稱等價情況。

### E13 — Compositional Generalization（組合式／結構泛化）
研究問題：模型能否將訓練時見過的局部決策模式組合成未見過的全域圖結構？
- 與 E5/E6 區分：不只是圖變大或 family 不同；要明確控制局部 motif/block 的分布，改變其組合或連接方式。
- 建立生成器：固定 block pool 的規格（path、cycle、star、clique 或從 ER/BA sampling 的小子圖；符合原 train 分布的 block 另測），訓練 graph 由固定數 block、已知 connection pattern 組合；測試：
  A. 相同 N/blocks 數，未見的 block connection pattern（chain/ring/tree/bridge topology）。
  B. 相同 block distribution，更多 blocks（組合 + 規模 shift，另列）。
  C. 原子 motif 數量及 N 相近，但連接改為 randomized/matched-degree control。
- Source 訓練組必須明確暴露於個別 block 類型；若原始 checkpoint 無此保證，原版測試只能稱 structural OOD exploratory，不宣稱已證明 compositional generalization。
- Phase 1：使用小圖可證明 optimum，並使用 disjoint union 作 sanity check：MIS optimum(graph union)=各 independent component optimum 之和。比較逐 component 求解合併、整圖 MaskCO、greedy、M0。加入 cross-block edges 後一般不再可直接加總；重新以 exact/高品質 reference 求解。
- Phase 2：相同 N、block count、intra-block density、cross-edge count，改變 block wiring；訓練/test 使用不同 block instances 與未見 composition pattern（共享生成規則而非相同 subgraph ID）；記錄 degree/density/local motif stats、跨區域邊界節點。
- 指標：global optimum/reference gap、same-size ID vs unseen composition degradation、per-component decomposition gap（僅 disjoint union）、boundary conflict rate（raw output 如可取得）、feasibility、runtime；有正確 conditional reference 時可另測 block-level recovery。
- 產物：composition pattern×mask matrix、block count curves、graph statistics/control summary。
- 驗收：小圖 disjoint union exact additivity、加入 cross-block edge 後 reference 重算、來源 block split、防止 scale/density 混淆；不可將 graph partition 本身當作模型已學習可組合表徵的證據。

## 5. 實作架構與執行配置（建議，依 repo 適配）

建立一組 runner 可統一處理以下生命週期：
- prepare：資料/label/reference/split manifest
- train：source checkpoint registry、E2 periodic validation
- evaluate：E1/3/5/6/8/9/10B/11/13（有 composition-trained checkpoints 時）
- retrain/subset：E4/E10A，E13 專門訓練
- transfer：E7/E3B
- summarize：統計、表格、曲線、候選方法挑選報告

示意配置（非現有 CLI；需實作或對應現有參數）：

```yaml
benchmark:
  experiments: [E1, E2, E3, E4, E5, E6, E7, E8, E9, E10, E11, E13]
  profile: smoke
  task: mis
  strategies: [M0, M1, M2, M3, M4, M5, M6, M12, M14, M16]
  curriculum: [false, true]  # M0 僅 false
  seeds: [42, 43, 44]
  source_size: 100
  inference_strategy: original
  data_fractions: [0.05, 0.10, 0.25, 0.50, 1.0]
  test_sizes: [100, 200, 500, 1000]
  perturbation_rates: [0.01, 0.05, 0.10, 0.20]
  context_retention: [0.10, 0.30, 0.50, 0.70]
  transfer_targets: [mvc, maxclique, maxcut]
  diversity_candidates: [8, 16, 32, 64]
  resume: true
  full_training: false
```

- CLI 必須支援單項 benchmark、checkpoint path/run_id、策略、profile、seed、output dir 與 dry-run。預設 smoke 限制圖大小、batch、step、推論次數；full 必須顯式啟用。
- 產出 run manifest：experiment_id、method_config_hash、source checkpoint hash、split/data manifest hash、git commit/dirty status、環境版本、裝置、seed、預算、started/finished、status、failure_reason。job key 包含所有會影響結果的參數，不應因 resume 誤用不同設定。
- 建議輸出 CSV/JSONL：train_metrics（step-level）、instance_results（graph-level）、trace（time/NFE-level）、summary（aggregate）、jobs（run-level）。欄位至少 experiment_id, run_id, graph_id, parent_id, strategy_id, curriculum, training_seed, inference_seed, task, N, E, distribution, budget_type, budget, objective, reference_value, proven_optimal, gap, feasible, nfe, runtime_seconds, status。
- 各 benchmark 額外欄位（perturbation/initial solution/data_fraction/transfer policy/block pattern/diversity count 等）不得塞成無法解析的文字；solution 可分離儲存以供稽核。大型資料可用 parquet 或壓縮 JSONL。
- 統一繪圖：一致軸單位、基線、error bars、樣本數、seed 數、缺失值與失敗率；未跑出來的結果不填 0。可用 matplotlib/現有工具輸出 PNG/PDF；使用真實結果產生 Markdown/CSV 報告。

## 6. 分階段實驗計畫（避免組合爆炸）

| Phase | 實驗 | 執行方式 |
|---|---|---|
| 0 | smoke | 小圖，M0 與每個新 strategy 靜態/M18，所有 E 項的最小流程、CPU/GPU 可用時測試 |
| 1 | E1/E2 | 19 組訓練，固定資料與 inference，保存共用 checkpoint/validation curves |
| 2 | E3A/E5/E6/E8/E9/E10B/E11/E13 exploratory | 優先重用 Phase 1 checkpoint，不重新訓練；小規模 screening |
| 3 | E4/E7/E10A/E13 confirmatory | M0 + 每項驗證指標最有潛力的 2–3 個策略（static/M18 分開）；需額外訓練，以受控子集先跑 |
| 4 | Confirmation | 針對最有價值的研究問題做全量實驗、獨立 test/多 seed、必要的強 baseline 與 ablation |

不同方向的最佳策略可能不同，不以單一 weighted score 直接排名。產出 method × benchmark 矩陣，包含效應量、CI、成本、相對 M0 改善與失敗率，找出 Pareto 候選。篩選需用 validation/screening set；正式 confirmation 才用未見資料。優先考慮改良幅度、可重現性、額外計算成本、研究問題是否具有明確機制及與現有文獻差異。不要預先假定 Heat Diffusion 或 M18 一定勝出。

## 7. 測試與交付驗收

- 單元測試：metric 公式、最優/參考值區分、負 gap、0 分母、feasibility、time-to-target censored、best-of-K、Jaccard、transfer freeze、graph generator、perturbation、split isolation、compositional additivity、job key/resume。
- 整合測試：至少用小圖跑 E1–E11（不含 E12）與 E13 各一個 smoke case，對應指定方法可使用 mock solver 僅驗證 runner，但須再以實際可用模型完成至少一個端到端 smoke；清楚分列 mock vs real。E7 若 target adapter 尚未存在，補上可行的最小 adapter 或註明 blocker，不產生假結果。
- M0 regression：原有 train/eval CLI 及 checkpoint 能運作；新 benchmark 不能改預設行為。
- 結果完整性：每個 job 有真實 status；summarize 能處理部分失敗；未執行不標 passed；不可把 smoke 結果當作模型效能證據。
- README：所有 benchmark ID、控制變數、可執行命令、配置範例、資料準備、如何 resume、結果位置及指標解釋。
- 最終報告：改動檔案、各 E 實作狀態、實際測試指令、通過/失敗及原因、預估 full run 數量與資源（若無實測時間，標估計/未知）、未支援項目。
- 交付不包含完整訓練結果；使用者會決定何時在實驗機啟動全量 jobs。

## 8. 相關文獻（背景，非預設必須重現的 baseline）
- MaskCO (ICLR 2026): https://openreview.net/pdf?id=psUjNnLhl9
- Finding Maximum Independent Sets in Dynamic Graphs using Unsupervised Learning (2025 preprint): https://arxiv.org/abs/2505.13754 （E3）
- Can Computational Reducibility Lead to Transferable Models for Graph Combinatorial Optimization? (ICML 2026): https://proceedings.mlr.press/v306/canturk26a.html （E7）
- Measuring the impact of primal heuristics (2013): https://www.sciencedirect.com/science/article/pii/S0167637713001181 （E8，primal integral 概念）

以上實驗為研究計畫，並非實際已證明的結果；請勿捏造數值或宣稱某種 mask 已取得 SOTA。

# MaskCO 遮蔽策略實作規格（Codex Handoff）
版本：1.0｜2026-12-12

## 1. 任務與範圍
在現有 MaskCO repository 新增九種遮蔽策略：M1、M2、M3、M4、M5、M6、M12（僅 MIS）、M14、M16，並將 M18 Curriculum Masking 設計成共用、可選擇的訓練排程，適用於所有新策略。M0 必須保留原始行為。第一階段以 MIS 的 node-based solution 驗證；其他 node-based 任務僅在確認資料與解答語意相容後啟用。TSP/ATSP 等 edge-based 任務不應默默套用節點 mask，保留原始流程並明確報告未支援。

研究目標：比較遮蔽位置、結構範圍、模型不確定性對求解品質與跨規模泛化的影響。以下預期學習能力是待驗證假設，不是已知結果。

## 2. Codex 操作指示
1. 先讀取 repository 的 AGENTS.md、README、訓練及推論程式；找出原始 mask 產生、t 採樣、padding、loss、checkpoint、seed、evaluation 的實際實作。
2. 確認原有 MIS label 語意與 decoder 輸入。下文假設參考解 x 為二元向量、1 表示已選節點，mask 將 1 改為 0；若實際程式不同，調整介面並記錄差異，不得擅改目標函數。
3. 只新增必要模組、設定、測試及文件。保持原有 encoder、decoder、loss、optimizer、資料格式與 M0 預設行為。不要引入額外可訓練模型。
4. 先完成 M1–M6，再 M12、M14、M16，最後整合 M18。可分成小型 commit；不主動 push 或啟動昂貴的完整訓練。
5. 最後執行可用的單元測試及小規模 CPU/GPU smoke test，列出改動檔案、執行指令、結果、限制、未完成項目。

## 3. 共用核心規格

### 3.1 輸入、輸出及預算
- 輸入：單圖或 batch 的 adjacency、reference solution x、valid-node mask、原始 t、隨機數生成器，以及可選的 epoch/step、model scores。
- S = {i | x_i = 1 且 i 有效}。圖上分數、seed、擴散可涉及所有有效節點，但最後實際移除只能從 S 選取。
- 每圖有效遮蔽數 K。公平比較預設：先用原始 Bernoulli 保留機制（若原始 t 是保留機率）抽出 K ~ Binomial(|S|, 1-t)，再由策略選 K 個不同的已選節點。另一個可選模式 fixed_budget：K = round((1-t)|S|)，需標明與原始分布不同。M0 不更動其原有 RNG 行為；baseline matched-budget 另設實驗。
- 若原始 t 定義不是保留機率，改用實際原始機制。預設維持原始 t 語意，不自行改成實際保留率；若另做 actual_ratio conditioning，所有比較組必須一致並獨立標記。
- 輸出：boolean remove_mask、partial_solution = x * (1-remove_mask)、diagnostics；不修改原圖、x 或 padding。
- K=0、K=|S|、空集合、孤立節點、非連通圖、batch 中不同大小均須處理。以 torch.Generator 或 repository 原有 RNG 實現可重現性。
- MIS 部分解必須仍為 independent set；遮蔽區域的 0 不會改變輸入，不應計入有效遮蔽數。
- 以下策略先計算分數/區域，再從 S 選擇；不得為了取得 K 而修改 x 中的 0 為 1。

### 3.2 遮蔽選擇共用方法
給定非負分數 s，預設以權重 w=(s+epsilon)^alpha 進行不放回加權抽樣；epsilon=1e-6、alpha=1。alpha=0 定義為均勻抽樣。另提供 topk 模式，平分時用可重現隨機順序。分數正規化可使用 rank percentile 或 min-max；常數分數退化為均勻抽樣。所有數值均為建議起始設定。
- 局部策略可用 strict preference：先從候選區域選擇，再以原策略補充區域不足的 K；記錄 fallback 數量。
- 任何策略皆須精確達到 K。不要把 padded node 或 invalid node 當候選。
- 可選 uniform mixing：w=(1-lambda)*uniform + lambda*normalized(w)，lambda ∈ [0,1]，避免永遠遮蔽同一批節點。

### 3.3 建議介面（依 repo 風格調整，不強制檔名）
```python
mask, diagnostics = masker.sample(
    adjacency=adj, solution=x, valid_nodes=valid,
    t=t, rng=rng, progress=progress, model_scores=scores
)
```
建議策略 registry：random、degree、random_khop、degree_khop、random_heat、degree_heat、centrality、mis_dependency、uncertainty、uncertainty_heat。M18 為 wrapper，不是互斥策略。
所有配置需可經現有 CLI/config 設定；預設 M0、curriculum 關閉、推論維持原樣。

## 4. 策略詳細規格

### M1 — High-degree Masking
- 算法：d_i = sum_j A_ij（無向圖、排除 self-loop 與 padding）；對 S 以 (d_i+epsilon)^alpha 加權不放回抽 K 個。
- 提供 high / low / uniform 對照，其中 low 可用 1/(d_i+1)；避免直接假設高 degree 一定困難，尤其 MIS 參考解可能偏好低 degree。
- 參數：degree_alpha=1、selection=weighted。
- 預期：學習高限制影響範圍的決策。
- M18：逐步提高 alpha 或結構策略混合比例；不要同時改 K，除非獨立實驗。

### M2 — Random k-hop Masking
- 從所有有效節點均勻抽 seed（可以是 0 或 1）；BFS 取得距 seed <= k 的節點（包含 seed）。
- 多個 seed 的鄰域取聯集，與 S 取交集；不足 K 時按未使用 seed 順序繼續擴展，若仍不足則均勻從其餘 S 補齊。超過 K 時優先距離近的節點，同距離隨機；記錄裁切/補齊數。固定預算模式下並非保證完整遮蔽所有 k-hop 節點。
- 參數：k=1、num_seeds=1（初始數）、max_seeds 可設為有效節點數。
- 預期：局部子圖聯合求解。
- M18：k 從 1 逐步到 2 或 3；或提高結構策略混合比例。k 越大不必然越難。

### M3 — High-degree k-hop Masking
- 完全共用 M2 的 BFS、預算及裁切規則；唯一變動為 seed 按 degree 權重不放回抽樣。
- 參數：k=1、num_seeds=1、seed_alpha=1。
- 預期：高連接區域的聯合限制建模。
- M18：逐步提高 seed_alpha 或 k，預設一次只調一項以方便解釋。

### M4 — Random Seed Heat Diffusion
- 隨機 seed；h0 為 one-hot，多 seed 時均分總初始熱量。
- 在完整有效圖建立 W=A（無向非負權重），D=diag(W1)，L=D-W。預設提供尺度較穩定的 mass-preserving normalized diffusion：P=D^{-1}W（孤立點 P_ii=1），使用 column vector h，L_rw_col=I-P^T。另提供 combinatorial Laplacian 與 symmetric normalized Laplacian（孤立點行列為 0）作消融；後者不保證普通總熱量守恆。
- h(tau)=exp(-tau L)h0。tau 與 MaskCO 的 t 分開。
- 生產實作不建立 dense matrix exponential：採 sparse matvec 或 Euler iteration h <- h - dt*Lh；對 combinatorial L，dt <= 1/max_degree；對 normalized random walk，dt <= 1；對 symmetric normalized L 使用 dt<=1，建議保守 dt<=0.1。全孤立圖直接返回 h0。steps=max(1,ceil(tau/dt_max))、dt=tau/steps；tau=0 直接返回初始熱量。小圖可用 matrix_exp 當數值 oracle；可選 Krylov/Chebyshev 後續優化。
- 從 S 選 heat top-K 或 weighted（預設 weighted，保留多樣性）；Top-K 若跨連通元件出現零熱度，均勻補選並記錄。weighted 允許 epsilon 探索。非負數值誤差容忍後 clamp 到 0，NaN/inf 必須報錯。
- 參數：tau=1.0、num_seeds=1、laplacian=random_walk_column、selection=weighted、heat_alpha=1、dt_max=0.1。
- 預期：學習多重路徑所形成的結構依賴；固定 K 下 tau 增加不保證 mask 範圍單調增加。
- M18：tau 由 0.25 → 2.0，或按驗證難度調整；避免過度平滑。另可隨機抽 log-uniform tau 作為多尺度消融，固定範圍 0.1–3.0。

### M5 — High-degree Heat Diffusion
- 共用 M4 的全部擴散與選擇實作；seed 改用 degree 加權不放回抽樣。
- 參數：同 M4，另 seed_alpha=1。
- 預期：重要中心及周邊結構的聯合決策。
- M18：逐步增加 seed_alpha 或 tau，預設調整 tau，另測 seed_alpha。

### M6 — Centrality-based Masking
- 提供 centrality={pagerank, betweenness, eigenvector, closeness, kcore}，至少完成前兩者。
- PageRank：damping=0.85、dangling mass 均勻重分配、tol=1e-6、max_iter=100。非收斂記錄警告並使用最後有限值。
- Betweenness：小圖精確；大型圖使用固定 RNG 的 sampled-source Brandes 近似。離線 CPU cache 優先，以 graph ID/內容與參數為 key；不可跨圖誤用 cache。其他 centrality 若未實作明確標示，不可假裝支援。
- 在所有有效節點計算，再對 S 以 rank-normalized score 加權抽取 K。
- 預期：全域結構重要性，尤其低 degree 但跨區域關鍵節點。
- M18：centrality_alpha 或混合比例從 0 到 1；不同 centrality 分開對照。

### M12 — MIS Solution Dependency Masking（僅 MIS）
- 給定獨立集 S，b_j = sum_{i in S} A_ji。對每個 i in S 定義 unique(i)=sum_{j in N(i), j not in S} 1[b_j=1]；即移除 i 後直接解禁的節點數。
- 實作加權版本 dependency(i)=sum_{j in N(i), j not in S} 1/max(b_j,1)，反映共同排斥。用 adjacency matvec 計算 b，再 matvec 計算 score，避免逐節點暴力重算。
- 提供 variant=unique/dependency，預設 unique；可選 normalized by degree 作獨立消融。
- 從 S 加權抽取 K。全分數零時回到均勻抽樣。
- 預期：學習解答對候選節點的排斥關係。解禁數不等於可增加 MIS size，不能直接當 objective improvement。
- M18：由均勻逐步提高 dependency_alpha 或 mixture；保留均勻探索。
- 非 MIS 明確拒絕該策略；不可將 MIS 公式套用到 MVC 等任務。

### M14 — Uncertainty-aware Masking
- 每圖用獨立 probe mask 生成部分解（預設均勻隨機、probe retention=0.5），在 no_grad 下呼叫現有 decoder；保留 encoder feature 共用的可能性，但不得新增 gradient 路徑。
- 從真正的 logits/probabilities 取得 p_i。若是 binary sigmoid，p=sigmoid(logits)；若 decoder 是 categorical/softmax，使用實際語意的選擇分布，不得誤用 binary entropy，須在實作回報寫清楚 entropy 定義與比較方式（可採多次 probe 的候選選擇分數方差）。
- Binary entropy H_i=-p_i*log(p_i)-(1-p_i)*log(1-p_i)，clamp p 至 [epsilon,1-epsilon]，可除 log(2) 正規化。
- 只使用 probe 中確實隱藏、可供模型判斷的節點預測；不可將已顯示解答的節點分數當作不確定性。預設對 S 取隱藏者的 entropy；未取得可靠分數者給中性值（可靠分數中位數，無可靠分數則 uniform）。被 constraints 強制遮蔽的候選須標明、不將其視為模型有信心。可設定 probe_count=1/2/4，以多次 probe 平均有效分數。
- probe 與最終訓練 mask 分開；不將 uncertainty score 或 reference label 額外輸入 decoder。probe 的模型模式須確保不污染 BatchNorm 等 running stats，恢復原模式；若有 dropout，預設 eval 模式。
- 從 S 加權抽 K。對推論只允許使用當前 partial/current solution，不能依賴 ground truth。第一階段不改推論。
- 參數：probe_count=1、probe_retention=0.5、uncertainty_alpha=1、warmup_fraction=0.2。
- 預期：多練習模型目前不確定的決策。高 entropy 可能反映多個等價解而非錯誤。
- M18：warmup 用 M0，之後增加 uncertainty mixture。可每 N steps 更新一次，但不能把其他圖的逐點 score 用到本圖；若無可靠 probe 則明確回退 uniform。

### M16 — Uncertainty-guided Heat Diffusion
- 共用 M14 的 probe score 與 M4 的 diffusion。預設從 S 中具有可靠 uncertainty 的節點按 entropy 抽 seed；無可靠分數則從有效節點均勻抽 seed。可選全圖有效且有可靠 score 的候選，但須獨立設定。
- h0 為抽中 seed one-hot/multi-hot；另提供 soft source（h0 為正規化 uncertainty 分布，僅可靠項；無可靠項回退 random seed）作選用消融。
- h=exp(-tau L)h0，從 S 依熱度選 K。可選 score_mix=eta*normalized(h)+(1-eta)*normalized(H)，預設 eta=1。
- 參數：同 M14/M4，num_seeds=1、tau=1、eta=1。
- 預期：不只學習不確定節點，還學習其周圍結構相依性。
- M18：先 M0，接著 M4，最後 M16。預設以階段混合過渡，不更動 mask budget；tau 調度獨立啟用。

## 5. M18 — 共用 Curriculum Wrapper（所有策略可用）
### 5.1 目的
M18 不另建一個互斥的 masker，而是包覆任一 strategy，按訓練進度調整選擇機率/參數。所有策略均可關閉 M18，作靜態對照。

### 5.2 預設排程（固定有效遮蔽數）
以 progress = global_step / max(1,total_steps-1)，clamp [0,1]；resume 由 checkpoint 恢復進度與 RNG。
- p<0.2：M0（warmup）。
- 0.2<=p<0.8：以 lambda=(p-0.2)/0.6 的機率對每圖使用指定結構策略，否則 M0。
- p>=0.8：lambda=1，使用指定策略。
- M16 特例：0–0.2 M0；0.2–0.5 M0→M4 線性混合；0.5–0.8 M4→M16 線性混合；0.8–1 M16。每圖獨立選擇策略，K 只抽一次；probe 只在需要時執行。
- 可選 parameter_ramp：按同樣進度插值 alpha/k/tau，整數 k 四捨五入。預設關閉，避免同時改變多個因素。M18 的目標為逐漸引入新策略，不宣稱必然 easy-to-hard。
- 可選 difficulty_aware：先用等 K 的 probe loss 衡量不同 mask 的實際難度，僅在 validation/訓練 probe 指標有可靠證據時調整排程；不使用 test 資料。第一階段只要求固定 schedule，difficulty-aware 標為後續選項。
- 在 validation/evaluation 與推論預設關閉 curriculum，使用既有推論策略，另可獨立啟用對照。

### 5.3 建議配置（示意，適配實際 repo）
```yaml
masking:
  strategy: random_heat
  budget_mode: original_count
  selection: weighted
  seed: 42
  alpha: 1.0
  khop: {k: 1, num_seeds: 1}
  heat: {tau: 1.0, laplacian: random_walk_column, dt_max: 0.1}
  centrality: {method: pagerank, damping: 0.85}
  mis_dependency: {variant: unique}
  uncertainty: {probe_count: 1, probe_retention: 0.5}
  curriculum:
    enabled: true
    mode: strategy_mix
    warmup: 0.2
    full_strategy_at: 0.8
    parameter_ramp: false
  inference_strategy: original
```

## 6. 測試及驗收
- M0 regression：同 seed、同輸入、同 RNG 路徑保持原始輸出；原有 checkpoint/CLI 不需指定新參數即可運行。
- 每個策略：有效移除數恰為 K、無重複、無 padding、x 不被原地修改、partial 是 reference set 子集合、MIS 可行性不被破壞。
- M1：star graph 中權重偏高的 seed/候選具可重現統計偏好，另測高 degree 不在 S 的情況。
- M2/M3：手工 path graph 的 k-hop 鄰域正確，包括 k=0、重疊鄰域、鄰域不足、孤立點。
- M4/M5：小圖以矩陣指數為 oracle 比較近似，容忍誤差需寫明並測隨 dt 縮小收斂；tau=0 初始向量不變；combinatorial/random-walk column 熱量守恆，symmetric normalized 不做普通守恆斷言；非負、孤立點、非連通圖、seed 相同時策略一致。不可要求 heat ranking 永遠等於 hop ranking。
- M6：path/star 檢驗 betweenness、PageRank 有限值與中心相對排名；斷連圖與 dangling nodes。
- M12：手工圖獨立集案例，測 unique 與 fractional dependency、全零退化、非 MIS 拒絕。
- M14：p=0.5 entropy 大於 0.01/0.99；可靠分數過濾、probe 無梯度、原模型狀態恢復、fallback。
- M16：固定相同 seed、tau、預算時與 M4 共用核心一致；高 uncertainty seed 統計偏好。
- M18：進度 0、0.2、0.5、0.8、1 的排程與 M16 過渡；resume 正確；K 不可因混合策略額外重抽。
- 執行短訓練：每個策略至少一個 batch forward/backward；可用時 CPU/GPU 各測一次。不得宣稱未跑的測試通過。
- Log：strategy ID、實際策略、progress、t、K、實際保留比例、seed 數、k、tau、alpha、mask score 統計、fallback、probe 次數及額外耗時。避免記錄完整解答及巨量矩陣。

## 7. 建議實驗矩陣
固定資料、模型、loss、optimizer、訓練步數、測試推論、隨機 seed 集合、有效遮蔽數分布。
1. 原始 M0。
2. 九種新策略各自 static（M18 off）。
3. 九種新策略各自 curriculum（M18 on）。
4. M1 high vs low degree；M2 vs M3、M4 vs M5、M4 vs M16、M14 vs M16；M4 M5 的 k-hop 對照。
5. 對最佳策略作 train strategy × inference strategy 的對照（original vs 選定策略），所有組固定推論預算及時間比較。
6. 比較原訓練規模、較大圖、不同圖分布；至少三個 seed（資源許可時）。
7. 指標：MIS objective/solution size、optimality gap（有可靠參考最優解時）、feasibility、訓練 loss、求解時間、mask 生成時間、probe 開銷，以及泛化差值。若參考解不是最優解，明確稱 reference gap。
8. 增加遮蔽統計：有效遮蔽比例、區域連通性、平均節點距離、mask 的 degree 分布與選中解答覆蓋率。比較時不可把重建 loss 直接等同求解品質。

## 8. 交付清單
- [ ] 9 種 masker 及 M18 wrapper，配置可切換。
- [ ] M0 regression、單元測試、smoke test。
- [ ] 配置範例與實際執行命令（以 repo 實際 CLI 為準）。
- [ ] README 更新：方法、參數、適用任務、預算與 t 語意。
- [ ] 實作報告：改動檔案、測試結果、效能成本、假設與限制。
- [ ] 不需要完整訓練；提供可重現的實驗命令。

## 9. 相關研究與定位
- MaskCO（ICLR 2026）：https://openreview.net/pdf?id=psUjNnLhl9
- Self-supervised Masked Graph Autoencoder via Structure-aware Curriculum（ICML 2025）：https://proceedings.mlr.press/v267/li25ct.html
- CL-MAE（WACV 2024）：https://openaccess.thecvf.com/content/WACV2024/papers/Madan_CL-MAE_Curriculum-Learned_Masked_Autoencoders_WACV_2024_paper.pdf
- 此規格是對 MaskCO 的研究實作提案，不聲稱 Heat Diffusion、Curriculum Masking 或其組合為文獻首創。先驗假設、參數及難度順序均待驗證。

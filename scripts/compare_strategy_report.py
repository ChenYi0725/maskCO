"""Compare rounded, saved Markdown aggregates; never load models or infer significance."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


def parse_report(path):
    rows = []
    method = experiment = None
    seen = set()
    for number, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        header = re.match(r'^## (M\w+)（M18 (啟用|停用|未啟用|關閉)）', line)
        if header:
            method = header[1] + ('' if header[2] == '啟用' else '_no_M18')
            experiment = None
            continue
        heading = re.match(r'^### (E\d+)：', line)
        if heading:
            experiment = heading[1]
            continue
        if not method or not experiment or not line.startswith('| '):
            continue
        cells = [s.strip() for s in line.strip().strip('|').split('|')]
        if len(cells) != 10 or not re.fullmatch(r'\d+/\d+', cells[1]):
            continue
        success, attempted = map(int, cells[1].split('/'))
        condition = dict(item.split('=', 1) for item in cells[0].split(', '))
        key = (method, experiment, tuple(sorted(condition.items())))
        if key in seen:
            raise ValueError(f'Duplicate aggregate at line {number}: {key}')
        seen.add(key)
        rows.append(dict(method=method, experiment=experiment, condition=condition,
            condition_text=cells[0], successful=success, attempted=attempted,
            objective=Decimal(cells[2]), feasibility=Decimal(cells[3]),
            gap=Decimal(cells[4]), seconds=Decimal(cells[5]), source_line=number,
            supplementary=cells[6:]))
    if not rows:
        raise ValueError('No aggregate data found')
    return rows


def outcome(candidate, baseline, lower=True):
    difference = candidate - baseline
    return 'tie' if difference == 0 else ('win' if (difference < 0) == lower else 'loss')


def model_test(row):
    return (row['experiment'] != 'E2' and 'baseline' not in row['condition']
            and row['condition'].get('start') != 'greedy_repair')


def classify(counts):
    if not counts['loss'] and counts['win']:
        return 'all_strict_win' if not counts['tie'] else 'nonworse_with_win'
    if not counts['win'] and counts['loss']:
        return 'all_strict_loss' if not counts['tie'] else 'nonbetter_with_loss'
    return 'all_tie' if not counts['win'] and not counts['loss'] else 'mixed'


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_cross_strategy_report(rows, totals, experiments, output):
    """Put identical evaluation conditions on rows and methods on columns."""
    methods = list(dict.fromkeys(r['method'] for r in rows))
    labels = {m: ('M16（無 M18）' if m == 'M16_no_M18' else m) for m in methods}
    directory = output / 'by_experiment'
    directory.mkdir(exist_ok=True)
    lines = ['# result_1223：不同策略橫向比較', '',
        '## Strategy Names', '',
        '| Strategy ID | English Name |',
        '|---|---|',
        '| M0 | Original Random Masking |',
        '| M0_matched | Budget-matched Random Masking |',
        '| M1 | Degree-based Masking |',
        '| M2 | Random k-hop Masking |',
        '| M3 | Degree-guided k-hop Masking |',
        '| M4 | Random Heat Diffusion Masking |',
        '| M5 | Degree-guided Heat Diffusion Masking |',
        '| M6 | Centrality-based Masking |',
        '| M12 | Solution Dependency Masking |',
        '| M14 | Uncertainty-aware Masking |',
        '| M16 | Uncertainty-guided Heat Diffusion Masking |',
        '| M18 | Curriculum Wrapper |', '',
        'M18 is a wrapper, not a standalone masking strategy. All 11 masking strategies use M18; M16 also has a no-M18 control.', '',
        '同一列固定實驗與條件，每欄為不同策略。除 M16（無 M18）外，所有方法皆開啟 M18；訓練 seed=42。',
        '來源為 strategy_metrics_zh_tw.md 的 1,476 列彙總；保留原檔。數字已四捨五入，沒有逐圖資料或多 seed 統計。',
        '**目前沒有策略在所有條件的平均 gap 上全面優於 M0 或 M0_matched。**', '',
        '## 先看各策略勝過基準多少條件', '',
        '以同條件平均 gap 較低為勝；下表為「勝／平／負」。主表排除 E2 歷程及與模型無關的 heuristic，',
        '共 40 個條件，並非 40 個獨立 benchmark。E3 warm/stream 等有重複或相關條件，不據此建立總冠軍排名。', '',
        '**本表指標：Gap 勝／平／負條件數，以及全條件嚴格勝出的實驗數；單位：項；勝負依平均 Gap 越低越好判定。**', '',
        '| 策略 | 對 M0（40 條件） | 對 M0_matched（40 條件） | 全條件嚴格勝的 E 數：M0／matched |',
        '|---|---:|---:|---:|']
    for m in methods:
        a, b = [next(r for r in totals if r['method']==m and r['baseline']==base) for base in ('M0','M0_matched')]
        lines.append(f"| {labels[m]} | {a['wins']}/{a['ties']}/{a['losses']} | {b['wins']}/{b['ties']}/{b['losses']} | {a['strict_win_experiments']}／{b['strict_win_experiments']} |")
    lines += ['', '只有某 E 的全部測試條件都較低才算該 E 全勝；E2 不列入這 10 項測試。',
        'M1 對 M0 的條件勝場最多（21/40）；M14 對 M0 的 E5 四個條件都勝；M5 在 E7 同時勝兩基準。',
        '這些都是描述性結果，不等於統計顯著，亦不代表時間、多樣性與所有品質指標均勝出。', '',
        '## 閱讀方式', '',
        '- Gap 單位為 %，越低越好；Objective 為解大小，越大越好；時間單位為秒，越低越快。',
        '- Gap／Objective 表的粗體是該列顯示值最佳，可能並列，不代表差異有統計顯著性。',
        '- 時間表不標冠軍，因單次短推論時間容易受執行環境影響；這也不是完整訓練成本。',
        '- 只比較同一列；不混合不同圖規模、任務、reference 類型或推論預算。',
        '- E5 N=256 使用 reference gap，不能宣稱是已證最優解差距。',
        '- E2 是 validation，不是 test；E7 缺少 scratch，因此不能宣稱測得預訓練收益。',
        '- 沒有 M0=False，原始 paired_vs_M0 欄位無配對數；本報告自行對照目前 M0=True、M0_matched=True 的彙總。', '',
        '策略名稱與程式設定可參考專案 docs/current_experiment_progress_report.md。', '']

    def table(experiment_rows, field, title, direction=None, supplement=None):
        lookup = {(r['method'], r['condition_text']):r for r in experiment_rows}
        conditions = list(dict.fromkeys(r['condition_text'] for r in experiment_rows))
        def value(row):
            if supplement is None:
                return row[field]
            raw = row['supplementary'][supplement]
            return Decimal(raw.split()[0]) if raw != '—' else None
        wide = []
        objective_name = '平均 Clique 大小' if experiment_rows[0]['experiment']=='E7' else '平均 MIS 解大小'
        metric_labels = {
            'gap': ('Validation Gap' if experiment_rows[0]['experiment']=='E2' else '平均 Gap', '%', '越低越好', 'Gap % ↓'),
            'objective': (objective_name, '節點', '越大越好', 'Objective ↑'),
            'seconds': ('平均推論時間', '秒', '越低越快', 'Time (s) ↓'),
            'jaccard_change': ('初解到最終解的平均 Jaccard Distance', '無單位，0–1', '越大表示節點組成改變越多，不直接代表品質較好', 'Jaccard Distance'),
            'conditional_gap': ('平均 Conditional Gap', '%', '在必須保留 context 的限制下，越低越好', 'Conditional Gap % ↓'),
            'best_of_three': ('平均 Best-of-3 解大小', '節點', '三個候選中最佳可行解的平均大小，越大越好', 'Best-of-3 ↑'),
            'candidate_mean_objective': ('候選平均解大小（Mean Objective）', '節點', '每圖可行候選解大小的平均再彙總，越大越好', 'Mean Objective ↑'),
        }
        name, unit, interpretation, short = metric_labels[field]
        rendered = [f'### {title}', '',
                    f'**本表指標：{name}；單位：{unit}；判讀：{interpretation}。**', '',
                    f'| 條件（{short}） | '+' | '.join(labels[m] for m in methods)+' |',
                    '|---|'+'---:|'*len(methods)]
        for condition in conditions:
            vals = {m:value(lookup[m,condition]) if (m,condition) in lookup else None for m in methods}
            available = [v for v in vals.values() if v is not None]
            best = (min(available) if direction=='lower' else max(available)) if available and direction else None
            display = []
            record = dict(condition=condition)
            for m in methods:
                v = vals[m]
                record[m] = v if v is not None else ''
                text = str(v) if v is not None else '—'
                display.append(f'**{text}**' if best is not None and v==best else text)
            wide.append(record)
            rendered.append('| '+condition+' | '+' | '.join(display)+' |')
        filename = f'{experiment_rows[0]["experiment"]}_{field}.csv'
        write_csv(directory/filename, wide)
        rendered += ['', f'[下載此表 CSV](by_experiment/{filename})', '']
        return rendered

    purposes = {
        'E1':'同分布品質：phase=quality 才是各策略模型的結果；啟發式基準另列。',
        'E2':'訓練效率：以下為固定步數的 validation gap，並非訓練時間或 test 排名。',
        'E3':'圖變動適應：新增／刪除邊，rate=0/0.2；warm/stream 在本批單次更新中相關。',
        'E4':'資料效率：50% 模型另訓練，100% 重用基礎模型，均固定 updates。',
        'E5':'跨規模：N=128/256，expected_degree 與 fixed_p 分開讀取。',
        'E6':'跨分布：BA／ER／regular／SBM／WS，同節點數與平均度數控制。',
        'E7':'MIS → MaxClique：僅 finetune，不包含 scratch／frozen encoder／直接歸約。',
        'E8':'推論效率：NFE budget=2/4/8，同一模型在不同預算下比較。',
        'E9':'初解改善：三種啟發式初解；此處比較最終品質，Jaccard 只表示組成變化。',
        'E10':'魯棒性：clean/remove_20 訓練模型，以及 clean 模型的六種固定 context 條件。',
        'E11':'解多樣性：每圖三個候選；Objective/Gap 為最佳候選，另列候選平均品質。'}
    for experiment in sorted(purposes, key=lambda e:int(e[1:])):
        all_rows = [r for r in rows if r['experiment']==experiment]
        if not all_rows:
            continue
        lines += [f'## {experiment}', '', purposes[experiment], '']
        if experiment=='E2':
            # Export every checkpoint but keep the report short and prespecified.
            lookup = {(r['method'],int(r['condition']['step'])):r for r in all_rows}
            steps = sorted({key[1] for key in lookup})
            write_csv(directory/'E2_validation_gap_all_steps.csv', [dict(step=s, **{m:lookup[m,s]['gap'] for m in methods}) for s in steps])
            selected = {steps[0], steps[-1]} | {s for s in steps if s%50000==0}
            subset = [r for r in all_rows if int(r['condition']['step']) in selected]
            lines += table(subset, 'gap', '固定步數 validation gap（越低越好）', 'lower')
            lines += ['[全部 checkpoint CSV](by_experiment/E2_validation_gap_all_steps.csv)', '',
                '最後 step=192000：M0_matched 為 8.891、M0 為 9.017；其他策略最後 validation gap 都較高。',
                '這不等於完整效率勝負；目前檔案未包含各策略完整訓練時間與達標成本。', '']
            continue
        model_rows = [r for r in all_rows if model_test(r)]
        if not model_rows:
            continue
        coverage = sorted({f"{r['successful']}/{r['attempted']}" for r in model_rows})
        feasibility = sorted({str(r['feasibility']) for r in model_rows})
        lines += [f"成功／嘗試：{', '.join(coverage)}；可行率：{', '.join(feasibility)}（涵蓋此 E 全部方法與條件）。", '']
        lines += table(model_rows, 'gap', 'Gap %（越低越好）', 'lower')
        lines += table(model_rows, 'objective', 'Objective（越大越好）', 'higher')
        lines += table(model_rows, 'seconds', '平均推論時間（秒）')
        for index, field, title, direction in [
            (0,'jaccard_change','初解到最終解的 Jaccard distance（變化程度）',None),
            (1,'conditional_gap','Conditional gap %（越低越好）','lower'),
            (2,'best_of_three','Best-of-3（越大越好）','higher'),
            (3,'candidate_mean_objective','候選 Mean Objective（越大越好）','higher')]:
            if any(r['supplementary'][index]!='—' for r in model_rows):
                lines += table(model_rows, field, title, direction, supplement=index)
        if experiment=='E1':
            lines += ['### 不使用模型的 E1 基準', '',
                '**本表指標：Objective（平均 MIS 解大小，節點，越大越好）與平均 Gap（%，越低越好）。**', '',
                '| 基準 | Objective（節點）↑ | Gap % ↓ |', '|---|---:|---:|']
            for r in all_rows:
                if r['method']=='M0' and 'baseline' in r['condition']:
                    lines.append(f"| {r['condition']['baseline']} | {r['objective']} | {r['gap']} |")
            lines += ['', '這些結果在各策略表中重複，不是各策略訓練結果，不計入策略勝場。', '']
        if experiment=='E11':
            lines += ['目前提供的 Markdown 沒有候選間 Jaccard／Hamming、unique count 等數值，不能從本地兩張曲線圖推算。',
                '本節的 best-of-3 與候選均值只比較品質，不應宣稱完整多樣性更好。', '']
    lines += ['## 各 E 全條件勝出清單', '',
        '**本表指標：全部測試條件的平均 Gap 都嚴格較低之實驗清單；單位：E 編號；不是實驗平均排名。**', '',
        '| 策略 | 全條件勝過 M0 | 全條件勝過 M0_matched |', '|---|---|---|']
    for m in methods:
        lists = [', '.join(r['experiment'] for r in experiments if r['method']==m and r['baseline']==b and r['category']=='all_strict_win') or '無' for b in ('M0','M0_matched')]
        lines.append(f'| {labels[m]} | {lists[0]} | {lists[1]} |')
    lines += ['', '詳細逐條件勝平負：[condition_comparisons.csv](condition_comparisons.csv)。',
        '判定方法與限制：[比較稽核報告](comparison_zh_tw.md)。',
        '來源行號、資料 hash 與解析結果保存在同目錄，所有結果均可追溯；原始報告未覆寫。', '']
    (output/'strategy_comparison_zh_tw.md').write_text('\n'.join(lines), encoding='utf-8')


def analyze(source, output):
    source, output = Path(source), Path(output)
    rows = parse_report(source)
    output.mkdir(parents=True, exist_ok=True)
    methods = list(dict.fromkeys(r['method'] for r in rows))
    lookup = {(r['method'], r['experiment'], tuple(sorted(r['condition'].items()))): r for r in rows}
    details, totals, experiments, validation = [], [], [], []
    for baseline in ('M0', 'M0_matched'):
        if baseline not in methods:
            raise ValueError(f'Missing baseline: {baseline}')
        for method in methods:
            pairs = []
            for r in rows:
                if r['method'] != method or not model_test(r):
                    continue
                key = (baseline, r['experiment'], tuple(sorted(r['condition'].items())))
                if key not in lookup:
                    raise ValueError(f'Missing matched condition {key}')
                b = lookup[key]
                if not (r['successful'] == r['attempted'] == b['successful'] == b['attempted']):
                    raise ValueError('Incomplete or mismatched coverage; cannot compare conditional means safely')
                quality = outcome(r['gap'], b['gap'])
                objective = outcome(r['objective'], b['objective'], lower=False)
                speed = outcome(r['seconds'], b['seconds'])
                record = dict(baseline=baseline, method=method, experiment=r['experiment'],
                    condition=r['condition_text'], coverage=f"{r['successful']}/{r['attempted']}",
                    gap=r['gap'], baseline_gap=b['gap'], gap_improvement_pp=b['gap']-r['gap'],
                    gap_result=quality, objective=r['objective'], baseline_objective=b['objective'],
                    objective_result=objective, seconds=r['seconds'], baseline_seconds=b['seconds'],
                    speed_result=speed,
                    quality_and_time_nonworse=(quality != 'loss' and objective != 'loss' and speed != 'loss'),
                    source_line=r['source_line'], baseline_line=b['source_line'])
                details.append(record)
                pairs.append(record)
            c = Counter(r['gap_result'] for r in pairs)
            experiment_groups = defaultdict(list)
            for r in pairs:
                experiment_groups[r['experiment']].append(r)
            experiment_counts = Counter()
            for e, group in sorted(experiment_groups.items(), key=lambda item: int(item[0][1:])):
                ec = Counter(r['gap_result'] for r in group)
                category = classify(ec)
                experiment_counts[category] += 1
                experiments.append(dict(baseline=baseline, method=method, experiment=e,
                    conditions=len(group), wins=ec['win'], ties=ec['tie'], losses=ec['loss'], category=category))
            totals.append(dict(baseline=baseline, method=method, conditions=len(pairs),
                wins=c['win'], ties=c['tie'], losses=c['loss'], all_strict_win=c['win']==len(pairs),
                globally_nonworse_with_win=bool(c['win'] and not c['loss']),
                strict_win_experiments=experiment_counts['all_strict_win'],
                nonworse_experiments=experiment_counts['all_strict_win']+experiment_counts['nonworse_with_win'],
                objective_wins=sum(r['objective_result']=='win' for r in pairs),
                gap_win_and_not_slower=sum(r['gap_result']=='win' and r['speed_result']!='loss' for r in pairs)))
            checkpoints = [r for r in rows if r['method']==method and r['experiment']=='E2']
            if checkpoints:
                final = max(checkpoints, key=lambda r: int(r['condition']['step']))
                b = lookup[(baseline, 'E2', tuple(sorted(final['condition'].items())))]
                validation.append(dict(baseline=baseline, method=method, step=final['condition']['step'],
                    final_validation_gap=final['gap'], baseline_gap=b['gap'],
                    result=outcome(final['gap'], b['gap'])))
    write_csv(output/'condition_comparisons.csv', details)
    write_csv(output/'strategy_win_counts.csv', totals)
    write_csv(output/'experiment_comparisons.csv', experiments)
    write_csv(output/'e2_final_validation.csv', validation)
    # Preserve all observed rounded values, including diagnostic/supplementary fields.
    (output/'parsed_aggregates.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=str)+'\n', encoding='utf-8')
    audit = dict(source=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        aggregate_rows=len(rows), methods=methods,
        source_counts={m:dict(Counter(r['experiment'] for r in rows if r['method']==m)) for m in methods},
        quality_conditions_per_method=dict(Counter(r['experiment'] for r in rows if r['method']=='M0' and model_test(r))),
        input_precision='gap/objective: 3 decimals; time: 6 decimals; single seed; no raw instances supplied',
        strict_all_conditions_winners={b:[r['method'] for r in totals if r['baseline']==b and r['all_strict_win']] for b in ('M0','M0_matched')})
    (output/'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    report = [
        '# result_1223：相對 M0／M0_matched 的比較', '',
        '## E1 三種條件', '',
        '- `baseline=min_degree_greedy`：不使用模型的低度數優先 greedy 對照。',
        '- `baseline=local_search`：不使用模型的 greedy 加局部搜尋對照。',
        '- `phase=quality`：該策略訓練出的模型，在固定推論設定下的真正品質結果。',
        '前兩者在每個策略表重複列示，不是策略學出的結果，不應算成該策略的勝場。', '',
        '## 資料與判定', '',
        f'來源 `{source.as_posix()}`：{len(rows)} 列、{len(methods)} 組方法；各方法筆數見 audit.json。',
        '本地僅有三位小數彙總 Markdown 與兩張圖，沒有 summary.csv、逐圖結果或完整訓練歷史。',
        '主表以相同實驗與完整條件的平均 gap 比較：較低為勝、顯示值相同為平、較高為負。',
        '所有比較條件均檢查雙方成功／嘗試數相同且完整；仍無法驗證逐圖 ID 相同或每圖都勝。',
        '排除 E1 兩個 heuristic baseline、E3 greedy_repair；E2 的 77 個 checkpoint 單列，避免壓過測試結果。',
        '每方法主表共 40 個條件：E1=1、E3=12、E4=2、E5=4、E6=5、E7=1、E8=3、E9=3、E10=8、E11=1。',
        '條件勝場不是獨立樣本或 40 個獨立 benchmark：E3 warm/stream、rate=0，E1/E4=1/E8=8/E10=clean 有重複或關聯。',
        'E5 不同規模/reference 類型各自對照，不平均混排。E10 context 主表使用普通 gap，conditional gap 留在原表。',
        'E9 此處只統計最終 gap；E11 只統計最佳候選 gap，不代表較大多樣性或更有效率。', '',
        '「全條件嚴格勝」要求 40 個 gap 全部更低；「非劣且有勝」要求無負且至少一勝。',
        '這些都是顯示精度下的描述性比較，不代表統計顯著，也不代表時間、objective、多樣性等全部指標嚴格更好。', '',
        '## 主表：各策略勝／平／負', '',
        '**本表指標：平均 Gap 的勝／平／負條件數；單位：項；Gap 越低越好。**', '',
        '| 方法 | 對 M0 勝/平/負（40） | 對 M0_matched 勝/平/負（40） | 同時勝兩基準的條件數 |',
        '|---|---:|---:|---:|',
    ]
    for m in methods:
        a,b = [next(r for r in totals if r['baseline']==baseline and r['method']==m) for baseline in ('M0','M0_matched')]
        wins = [{(r['experiment'],r['condition']) for r in details if r['baseline']==base and r['method']==m and r['gap_result']=='win'} for base in ('M0','M0_matched')]
        report.append(f"| {m} | {a['wins']}/{a['ties']}/{a['losses']} | {b['wins']}/{b['ties']}/{b['losses']} | {len(wins[0]&wins[1])} |")
    report += ['', '## E1 真正模型品質（phase=quality）', '',
        '**本表指標：Objective（節點，越大越好）、平均 Gap（%，越低越好）、平均推論時間（秒，越低越快）。**', '',
        '| 方法 | Objective | Gap % | 推論秒數 |', '|---|---:|---:|---:|']
    for m in methods:
        row = next((r for r in rows if r['method']==m and r['experiment']=='E1' and r['condition']=={'phase':'quality'}), None)
        if row:
            report.append(f"| {m} | {row['objective']} | {row['gap']} | {row['seconds']} |")
    report += ['', '## 實驗層級：哪些 E 的所有條件都比較好', '',
        '不以條件平均掩蓋退步；只有該 E 所有條件都勝，才列為「全部嚴格勝」。E2 不在此 10 項中。', '',
        '**本表指標：全部條件平均 Gap 嚴格較低的實驗清單；單位：E 編號。**', '',
        '| 方法 | 對 M0 全部嚴格勝的 E | 對 M0_matched 全部嚴格勝的 E |', '|---|---|---|']
    for m in methods:
        lists = [','.join(r['experiment'] for r in experiments if r['baseline']==b and r['method']==m and r['category']=='all_strict_win') or '無' for b in ('M0','M0_matched')]
        report.append(f'| {m} | {lists[0]} | {lists[1]} |')
    report += ['', '## E2：最後一步驗證品質（不等於訓練效率排名）', '',
        '**本表指標：最後一步 Validation Gap；單位：%；越低越好；win/tie/loss 依此判定。**', '',
        '| 方法 | 最後 validation gap % | 對 M0 | 對 M0_matched |', '|---|---:|---|---|']
    for m in methods:
        v = [r for r in validation if r['method']==m]
        if v:
            report.append(f"| {m} | {v[0]['final_validation_gap']} | {v[0]['result']} | {v[1]['result']} |")
    report += ['', '## 全面優勢檢查', '']
    for baseline in ('M0','M0_matched'):
        strict = [r['method'] for r in totals if r['baseline']==baseline and r['all_strict_win']]
        weak = [r['method'] for r in totals if r['baseline']==baseline and r['globally_nonworse_with_win']]
        report.append(f"- 相對 {baseline}：40 條件全部嚴格勝＝{strict or '無'}；無負且至少一勝＝{weak or '無'}。")
    report += ['', '## 其他指標與保存檔案', '',
        '`condition_comparisons.csv` 同時保存 objective、時間、兩種勝負、差距改善百分點與原始行號。',
        '`strategy_win_counts.csv` 保存品質勝場、objective 勝場與 gap 勝且不較慢的條件數。',
        '`experiment_comparisons.csv` 保存逐 E 勝平負與全勝／混合分類；`e2_final_validation.csv` 為 E2 最後 checkpoint。',
        '`parsed_aggregates.json` 保留全部可見數字，包括 conditional gap、Jaccard 與候選品質補充欄位；`audit.json` 保存來源 hash 與筆數。',
        '不要將 Jaccard 越大直接視為品質越好，也不要把重複出現的候選均值當作獨立品質測試。',
        '若要逐圖勝平負、CI 或顯著性，需補上原批次 instance_results.csv／jobs/*/instance_results.jsonl；',
        '若要嚴格比較訓練效率，另需 train_metrics／training_efficiency.json 的達標步數、時間與成本。',
        '目前只有 seed 42；即使有圖級 bootstrap，也不能代替多訓練 seed 的變異驗證。', '']
    (output/'comparison_zh_tw.md').write_text('\n'.join(report), encoding='utf-8')
    write_cross_strategy_report(rows, totals, experiments, output)
    return audit, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=Path('results/result_1223/strategy_metrics_zh_tw.md'))
    parser.add_argument('--output', type=Path, default=Path('results/result_1223/comparison'))
    args = parser.parse_args()
    audit, totals = analyze(args.report, args.output)
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    for r in totals:
        print(f"{r['baseline']:12} {r['method']:12} W/T/L={r['wins']}/{r['ties']}/{r['losses']} strict_E={r['strict_win_experiments']}")


if __name__ == '__main__':
    main()

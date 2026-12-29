import csv
from decimal import Decimal
import pytest
from scripts.compare_strategy_report import analyze, outcome, parse_report


def report_text():
    sections = []
    for method, active, gap in [('M0', True, '10.000'), ('M0_matched', True, '9.000'),
                                ('M1', True, '8.000'), ('M16', False, '11.000')]:
        sections += [f"## {method}（M18 {'啟用' if active else '未啟用'}）", '### E1：Quality',
            '| baseline=local_search | 2/2 | 5.000 | 1.000 | 50.000 | 0.000100 | — | — | — | — |',
            f'| phase=quality | 2/2 | 9.000 | 1.000 | {gap} | 0.001000 | — | — | — | — |',
            '### E2：Efficiency',
            f'| step=192000 | 2/2 | 9.000 | 1.000 | {gap} | 0.001000 | — | — | — | — |']
    return '\n'.join(sections)


def test_direction_and_display_precision():
    assert outcome(Decimal('8.000'), Decimal('9.000')) == 'win'
    assert outcome(Decimal('9.000'), Decimal('9.000')) == 'tie'
    assert outcome(Decimal('10.000'), Decimal('9.000')) == 'loss'
    assert outcome(Decimal('10'), Decimal('9'), lower=False) == 'win'


def test_comparison_excludes_baselines_and_validation(tmp_path):
    source = tmp_path / 'report.md'
    source.write_text(report_text(), encoding='utf-8')
    rows = parse_report(source)
    assert len(rows) == 12
    assert {r['method'] for r in rows} == {'M0', 'M0_matched', 'M1', 'M16_no_M18'}
    audit, totals = analyze(source, tmp_path / 'output')
    for baseline in ('M0', 'M0_matched'):
        result = next(r for r in totals if r['baseline']==baseline and r['method']=='M1')
        assert (result['wins'], result['ties'], result['losses']) == (1, 0, 0)
        assert result['all_strict_win'] and result['strict_win_experiments'] == 1
    with (tmp_path/'output'/'condition_comparisons.csv').open(encoding='utf-8-sig', newline='') as f:
        assert all(r['experiment']=='E1' and r['condition']=='phase=quality' for r in csv.DictReader(f))
    with (tmp_path/'output'/'by_experiment'/'E1_gap.csv').open(encoding='utf-8-sig', newline='') as f:
        wide = list(csv.DictReader(f))
    assert len(wide) == 1 and wide[0]['condition'] == 'phase=quality'
    assert wide[0]['M0'] == '10.000' and wide[0]['M1'] == '8.000'
    report = (tmp_path/'output'/'strategy_comparison_zh_tw.md').read_text(encoding='utf-8')
    assert '| 條件（Gap % ↓） | M0 | M0_matched | M1 | M16（無 M18） |' in report


def test_duplicate_and_incomplete_coverage_rejected(tmp_path):
    source = tmp_path / 'report.md'
    text = report_text()
    duplicate = '| phase=quality | 2/2 | 9.000 | 1.000 | 10.000 | 0.001000 | — | — | — | — |'
    source.write_text(text.replace(duplicate, duplicate+'\n'+duplicate), encoding='utf-8')
    with pytest.raises(ValueError, match='Duplicate aggregate'):
        parse_report(source)
    source.write_text(text.replace(
        '| phase=quality | 2/2 | 9.000 | 1.000 | 8.000',
        '| phase=quality | 1/2 | 9.000 | 1.000 | 8.000'), encoding='utf-8')
    with pytest.raises(ValueError, match='coverage'):
        analyze(source, tmp_path/'bad')

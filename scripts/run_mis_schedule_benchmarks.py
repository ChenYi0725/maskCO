"""Run 21 MIS masking variants against an already prepared dataset."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.common import read_json, write_json
from benchmarks.config import BenchmarkConfig
from benchmarks.parallel_preparation import check_prepared_manifest
from benchmarks.runner import plan
from scripts.run_all_benchmarks import main as run_all_benchmarks


EXPERIMENTS = ['E1', 'E2', 'E3', 'E4', 'E8', 'E9', 'E10', 'E11']


def build_schedule_config(base_path):
    base = read_json(base_path)
    if not base.get('manifest') or base.get('task', 'mis') != 'mis':
        raise ValueError('Provide a prepared MIS all_benchmarks.json or a config that points to its source manifest')
    if not Path(base['manifest']).is_file():
        raise FileNotFoundError(f"Source manifest is missing: {base['manifest']}")
    check_prepared_manifest(base['manifest'])

    preset = Path(__file__).resolve().parents[1] / 'configs/benchmarks/server_m18_clique_overrides.json'
    alpha_down = {'uniform_alpha_schedule': [1.0, 0.0]}
    alpha_up = {'uniform_alpha_schedule': [0.0, 1.0]}
    hop_growth = dict(parameter_ramp=True, ramp_parameter='k', ramp_start=1, ramp_end=3,
                      warmup=0, full_strategy_at=1)
    heat_growth = dict(parameter_ramp=True, ramp_parameter='tau', ramp_start=0.25, ramp_end=2.0,
                       warmup=0, full_strategy_at=1)
    variants = {
        'M0_matched': {},
        'M1': {},
        'M1_uniform_down': dict(strategy='M1', **alpha_down),
        'M1_uniform_up': dict(strategy='M1', **alpha_up),
        'M2': {},
        'M2_k_up': dict(strategy='M2', **hop_growth),
        'M3': {},
        'M3_uniform_down': dict(strategy='M3', **alpha_down),
        'M3_uniform_up': dict(strategy='M3', **alpha_up),
        'M3_k_up': dict(strategy='M3', **hop_growth),
        'M3_uniform_down_k_up': dict(strategy='M3', **alpha_down, **hop_growth),
        'M3_uniform_05': dict(strategy='M3', uniform_mix=0.5),
        'M3_uniform_03': dict(strategy='M3', uniform_mix=0.7),
        'M14': {},
        'M14_uniform_down': dict(strategy='M14', **alpha_down),
        'M14_uniform_up': dict(strategy='M14', **alpha_up),
        'M16': {},
        'M16_uniform_down': dict(strategy='M16', **alpha_down),
        'M16_uniform_up': dict(strategy='M16', **alpha_up),
        'M16_tau_up': dict(strategy='M16', **heat_growth),
        'M16_uniform_down_tau_up': dict(strategy='M16', **alpha_down, **heat_growth),
    }
    methods = list(variants)
    config = BenchmarkConfig(**{**base, **read_json(preset), **dict(
        strategies=methods, experiments=EXPERIMENTS.copy(), seeds=[42], curriculum=[False],
        method_curriculum={method: [False] for method in methods}, method_masking=variants,
        # Apply alpha from step zero, including the unscheduled M14/M16 controls.
        masking={'uniform_mix': 0.9, 'warmup_fraction': 0.0}, checkpoint=None, checkpoint_run_id=None,
        transfer_targets=[], transfer_policies=[], transfer_manifest=None,
    )})
    for method, curriculum, _ in config.methods():
        config.method_config(method, curriculum)
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-config', type=Path, default=Path('datasets/all-benchmarks-er64/all_benchmarks.json'))
    parser.add_argument('--output', type=Path, default=Path('results/mis-mask-schedules'))
    parser.add_argument('--dry-run', action='store_true', help='Print the experiment plan without training')
    parser.add_argument('--allow-full-training', action='store_true')
    args = parser.parse_args(argv)
    if not (args.dry_run or args.allow_full_training):
        parser.error('Pass --dry-run to inspect the plan or --allow-full-training to start training')

    config = build_schedule_config(args.base_config)
    config.output = str(args.output)
    if args.dry_run:
        print(json.dumps({**plan(config), 'masking': config.masking, 'method_masking': config.method_masking}, indent=2))
        return 0

    # The batch runner saves the resolved config to its own timestamped directory.
    with TemporaryDirectory(prefix='maskco-mis-schedules-') as directory:
        config_path = Path(directory) / 'schedule_config.json'
        write_json(config_path, config.to_dict())
        return run_all_benchmarks([
            '--config', str(config_path), '--output', str(args.output),
            '--allow-full-training', '--fail-fast',
        ])


if __name__ == '__main__':
    raise SystemExit(main())

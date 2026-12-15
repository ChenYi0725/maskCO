"""Run the real tiny MIS training CLI for each strategy; no dataset downloads.

Usage: python -m scripts.smoke_mis_masking [--curriculum] [--steps 2]
Each run gets its own temporary log directory; ordinary training is untouched.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path
from masking import STRATEGIES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--curriculum', action='store_true')
    parser.add_argument('--steps', type=int, default=2)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    root = Path(tempfile.mkdtemp(prefix='maskco-smoke-'))
    for strategy in STRATEGIES:
        command = [sys.executable, '-m', 'training.train_mis', '--data', 'unused', '--label', 'unused',
                   '--batch_size', '2', '--num_steps', str(args.steps), '--smoke_steps', str(args.steps),
                   '--mask_strategy', strategy, '--logdir', str(root / strategy),
                   '--save_interval', '1', '--savedir', str(root / f'{strategy}-ckpts')]
        if args.curriculum and strategy != 'M0':
            command.append('--mask_curriculum')
        subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[1])
        print(f'{strategy}: {args.steps} updates OK', flush=True)
    print(f'Logs and checkpoints: {root}')


if __name__ == '__main__':
    main()

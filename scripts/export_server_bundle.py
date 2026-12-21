"""Package tracked and new source files for a server without changing Git state."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile


EXCLUDED = {'.git', '.artifacts', '.venv-masking', '.pytest_cache', 'datasets',
            'results', 'logs', 'ckpts', '__pycache__', 'node_modules'}
EXTENSIONS = {'.py', '.pyx', '.pxd', '.cpp', '.cc', '.c', '.h', '.hpp', '.cu',
              '.json', '.md', '.txt', '.sh', '.toml', '.cfg', '.ini', '.yml', '.yaml'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('.artifacts/benchmark-server-update.zip'))
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    command = ['git', '-c', f'safe.directory={root.as_posix()}']
    inventory = subprocess.check_output(command + ['ls-files', '-z', '--cached', '--others', '--exclude-standard'], cwd=root)
    files = {}
    for name in sorted(set(inventory.decode('utf-8').split('\0')) - {''}):
        relative = Path(name)
        if (set(relative.parts) & EXCLUDED or
                any(part.startswith('.') for part in relative.parts[:-1]) or
                (relative.suffix.lower() not in EXTENSIONS and relative.name not in
                 {'Makefile', '.gitignore', '.gitattributes'})):
            continue
        path = root / relative
        if not path.is_file() or path.is_symlink():
            continue
        if not path.resolve().is_relative_to(root):
            raise ValueError(f'Source path escapes project: {relative}')
        files[relative.as_posix()] = path
    required = {'scripts/__init__.py', 'scripts/check_benchmark_environment.py',
                'scripts/prepare_all_benchmarks.py', 'benchmarks/preparation.py',
                'benchmarks/reference_solver.py', 'benchmarks/runner.py',
                'scripts/configure_long_training.py', 'configs/benchmarks/server_long_overrides.json'}
    if required - files.keys():
        raise RuntimeError(f'Bundle missing required files: {required - files.keys()}')
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in files.items():
            content = path.read_bytes()
            archive.writestr(name, content)
            manifest[name] = hashlib.sha256(content).hexdigest()
        archive.writestr('SERVER_UPDATE_MANIFEST.json', json.dumps(dict(files=manifest), indent=2))
        archive.writestr('SERVER_UPDATE_README.txt',
                        'Extract into the MaskCO project root before running.\n'
                        'Contains source/config/docs, including new uncommitted files.\n'
                        'Datasets, results, checkpoints, environments and Git metadata are excluded.\n'
                        'Run: python -m scripts.check_benchmark_environment --help\n'
                        'Then follow docs/server_all_benchmarks.md.\n')
    # Read the archive back and validate every member against its recorded hash.
    with zipfile.ZipFile(output) as archive:
        for name, expected in manifest.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise RuntimeError(f'Archive verification failed: {name}')
    print(json.dumps(dict(path=str(output), source_files=len(files), bytes=output.stat().st_size,
                          sha256=hashlib.sha256(output.read_bytes()).hexdigest(), verified=True), indent=2))


if __name__ == '__main__':
    main()

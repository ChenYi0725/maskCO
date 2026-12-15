"""Small persistence primitives shared by jobs, datasets and checkpoints."""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime, timezone


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(canonical(value) + '\n')


def read_jsonl(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()] if path.exists() else []


def stream_seed(seed, namespace, identity=''):
    return int(digest([seed, namespace, identity])[:8], 16)


def now():
    return datetime.now(timezone.utc).isoformat()


def environment():
    from importlib.metadata import version,PackageNotFoundError
    root = Path(__file__).resolve().parents[1]
    def git(*args):
        p = subprocess.run(['git', '-c', f'safe.directory={root.as_posix()}', *args], cwd=root,
                           capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None
    packages={}
    for name in ('jax','jaxlib','flax','optax','numpy','scipy'):
        try:
            packages[name]=version(name)
        except PackageNotFoundError:
            packages[name]=None
    import jax
    return dict(python=sys.version, platform=platform.platform(),packages=packages,devices=[str(d) for d in jax.devices()],git_commit=git('rev-parse', 'HEAD'),
                git_dirty=bool(git('status', '--porcelain')), code_hash=digest([
                    (str(p.relative_to(root)), file_hash(p))
                    for folder in ('benchmarks', 'masking', 'training', 'models', 'modules')
                    for p in sorted((root / folder).rglob('*.py'))]))


class Unsupported(RuntimeError):
    pass


class MissingReference(RuntimeError):
    pass

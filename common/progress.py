"""Dependency-free durable writes and epoch boundaries for source/target training."""
import math
import json
import os
from pathlib import Path
import pickle
import tempfile
import warnings
import hashlib
import re


def sync_directory(path):
    """Persist rename metadata where the OS supports directory fsync."""
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    except OSError:
        return  # Windows does not expose directory fsync through os.open.
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def atomic_write(path, writer, binary=True, verify=None):
    """Never truncate the last good destination; flush before same-dir replace."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb' if binary else 'w',
                encoding=None if binary else 'utf-8', dir=path.parent,
                prefix=path.name + '.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        if verify is not None:
            verify(temporary)
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def atomic_pickle(path, value, validator=None):
    expected = hashlib.sha256()
    def write(stream):
        class HashedWriter:
            def write(self, data):
                buffer = data.raw() if isinstance(data, pickle.PickleBuffer) else memoryview(data)
                count = stream.write(buffer)
                if count != buffer.nbytes:
                    raise OSError('Incomplete checkpoint write')
                expected.update(buffer)
                return count
        pickle.dump(value, HashedWriter(), protocol=pickle.HIGHEST_PROTOCOL)
    def verify(candidate):
        actual = hashlib.sha256()
        with candidate.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                actual.update(block)
        if actual.digest() != expected.digest():
            raise ValueError('Checkpoint read-back SHA256 verification failed')
        if validator is not None:
            with candidate.open('rb') as stream:
                validator(pickle.load(stream))
    atomic_write(path, write, verify=verify)


def previous_path(path):
    path = Path(path)
    return path.with_name(path.stem + '.previous' + path.suffix)


def save_progress(path, state, validator=None, *, keep_previous=False):
    """Verify the replacement before promotion; latest-only is the default."""
    path = Path(path)
    if validator:
        validator(state)
    if keep_previous and path.exists():
        try:
            with path.open('rb') as stream:
                old = pickle.load(stream)
            if not isinstance(old, dict):
                raise ValueError('Progress must be a dictionary')
            if validator:
                validator(old)
        except (OSError, ValueError, EOFError, pickle.UnpicklingError):
            # Do not overwrite a valid backup with an interrupted/corrupt pointer.
            pass
        else:
            atomic_pickle(previous_path(path), old)
    atomic_pickle(path, state, validator=validator)
    if not keep_previous and previous_path(path).exists():
        previous_path(path).unlink()
        sync_directory(path.parent)


def prune_checkpoints(directory, keep, *, target=False):
    """Delete only numbered checkpoints directly inside an explicitly owned run directory."""
    root = Path(directory).resolve()
    keep = Path(keep).resolve()
    if keep.parent != root or not keep.is_file():
        raise ValueError('Retention target must be an existing checkpoint inside the run directory')
    pattern = re.compile(r'target-step\d+\.ckpt' if target else r'step\d+\.ckpt')
    for candidate in root.iterdir():
        if candidate.is_file() and pattern.fullmatch(candidate.name) and candidate.resolve() != keep:
            if candidate.resolve().parent != root:
                raise ValueError('Refusing to delete a checkpoint outside the owned run directory')
            candidate.unlink()
    sync_directory(root)


def load_progress(path, validator=None):
    path = Path(path)
    errors = []
    for candidate in (path, previous_path(path)):
        if not candidate.exists():
            continue
        try:
            with candidate.open('rb') as stream:
                state = pickle.load(stream)
            if not isinstance(state, dict):
                raise ValueError('Progress must be a dictionary')
            if validator:
                validator(state)
        except (OSError, ValueError, EOFError, pickle.UnpicklingError) as exc:
            errors.append(f'{candidate.name}: {exc}')
            continue
        if candidate != path:
            warnings.warn(f'Recovered previous progress from {candidate.name}', RuntimeWarning)
        return state
    if errors:
        raise ValueError('No valid recovery checkpoint: ' + '; '.join(errors))
    return None


def epoch_checkpoint_due(step, num_records, batch_size, every_epochs, final_step=None):
    """Epoch means processed graphs / unique training pairs (loader samples with replacement)."""
    if min(num_records, batch_size) < 1 or step < 1:
        raise ValueError('Positive data/batch sizes and step are required')
    if final_step is not None and step >= final_step:
        return True
    if every_epochs is None:
        return True  # Keep the historical source per-update saving default.
    if not math.isfinite(every_epochs) or every_epochs <= 0:
        raise ValueError('Checkpoint epoch interval must be finite and positive')
    period = num_records * every_epochs
    return math.floor(step * batch_size / period + 1e-12) > math.floor((step-1) * batch_size / period + 1e-12)


def sync_file(path):
    # Windows FlushFileBuffers requires a writable handle.
    with Path(path).open('r+b') as stream:
        stream.flush()
        os.fsync(stream.fileno())


def restore_metrics(path, through_step):
    """Drop uncommitted rows and an interrupted last JSONL write on recovery."""
    path = Path(path)
    rows = []
    if path.exists():
        lines = path.read_text(encoding='utf-8').splitlines()
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if index != len(lines)-1:
                    raise ValueError(f'Corrupt metric history before final row: {path}')
                warnings.warn(f'Discarded interrupted metric tail in {path.name}', RuntimeWarning)
                break
            if row['step'] <= through_step:
                rows.append(row)
    def write(stream):
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
    atomic_write(path, write, binary=False)
    return rows

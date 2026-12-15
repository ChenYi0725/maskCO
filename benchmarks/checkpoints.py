from pathlib import Path
from .common import read_json, write_json, file_hash, Unsupported


class CheckpointRegistry:
    def __init__(self, root):
        self.path = Path(root) / 'checkpoints.json'

    def entries(self):
        return read_json(self.path) if self.path.exists() else []

    def retain_latest(self, run_id, step):
        write_json(self.path, [r for r in self.entries() if r['run_id'] != run_id or r['step'] == step])

    def register(self, run_id, path, step, data_hash, method_hash, validation_gap=None, **metadata):
        row = dict(run_id=run_id, path=str(Path(path).resolve()), sha256=file_hash(path), step=step,
                   data_hash=data_hash, method_hash=method_hash, validation_gap=validation_gap, **metadata)
        rows = [r for r in self.entries() if (r['run_id'],r['step']) != (run_id,step)] + [row]
        write_json(self.path, rows)
        return row

    def resolve(self, run_id=None, path=None, selection='last', expected_data_hash=None):
        if path:
            if not Path(path).is_file():
                raise FileNotFoundError(f'Missing checkpoint: {path}')
            return dict(path=str(Path(path).resolve()), sha256=file_hash(path), run_id='external')
        candidates = [r for r in self.entries() if r['run_id'] == run_id]
        if expected_data_hash:
            candidates = [r for r in candidates if r['data_hash'] == expected_data_hash]
        if not candidates:
            raise FileNotFoundError(f'No checkpoint registered for {run_id}')
        if selection == 'best_validation':
            candidates = [r for r in candidates if r.get('validation_gap') is not None]
            if not candidates:
                raise FileNotFoundError('No validation-selected checkpoint; test cannot select checkpoint')
            row = min(candidates,key=lambda r:(r['validation_gap'],r['step']))
        elif selection == 'last':
            row = max(candidates,key=lambda r:r['step'])
        else:
            raise ValueError('Invalid selection rule')
        if not Path(row['path']).is_file():
            raise FileNotFoundError(row['path'])
        if file_hash(row['path']) != row['sha256']:
            raise ValueError('Checkpoint hash mismatch')
        return row

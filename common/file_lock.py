"""OS-owned advisory locks; released automatically after process death."""
from contextlib import contextmanager
from pathlib import Path
import os
import time


@contextmanager
def file_lock(path, blocking=True):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as stream:
        if os.name=='nt':
            import msvcrt
            stream.seek(0,2)
            if not stream.tell():
                stream.write(b'0'); stream.flush()
            while True:
                try:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
                    break
                except OSError:
                    if not blocking:
                        raise RuntimeError(f'Another process holds {path}')
                    time.sleep(.1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            try:
                fcntl.flock(stream,fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            except BlockingIOError as exc:
                raise RuntimeError(f'Another process holds {path}') from exc
            try:
                yield
            finally:
                fcntl.flock(stream,fcntl.LOCK_UN)

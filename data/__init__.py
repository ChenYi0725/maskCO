"""Load task-specific optional dependencies only when that loader is requested."""
from importlib import import_module

__all__ = ['TSPDataloader', 'CVRPDataloader', 'MISDataloader']


def __getattr__(name):
    if name in __all__:
        cls = getattr(import_module(f'.{name}', __name__), name)
        globals()[name] = cls
        return cls
    raise AttributeError(name)

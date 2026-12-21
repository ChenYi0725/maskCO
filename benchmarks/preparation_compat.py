"""Allow only reviewed, exact display-only source transitions for preparation resume."""
from pathlib import Path
from .common import read_json


def compatible_identity(old,current):
    if old==current:
        return True
    if {k:v for k,v in old.items() if k!='code'}!={k:v for k,v in current.items() if k!='code'}:
        return False
    registry=Path(__file__).with_name('preparation_display_migrations.json')
    transitions=read_json(registry) if registry.exists() else []
    previous=old.get('code',{})
    latest=current.get('code',{})
    if set(previous)!=set(latest):
        return False
    for path,before in previous.items():
        after=latest[path]
        reachable={before}
        while True:
            following={t['to_sha256'] for t in transitions if t['path']==path and t['from_sha256'] in reachable}
            if following<=reachable:
                break
            reachable|=following
        if after not in reachable:
            return False
    return True

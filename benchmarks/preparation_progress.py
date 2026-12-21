"""Dependency-free phase progress: live terminals and rate-limited log summaries."""
import sys
import time
import os


def write_display_progress(path,value):
    # Windows file scanners can momentarily hold the frequently replaced status file.
    from .common import write_json
    for attempt in range(21):
        try:
            write_json(path,value)
            return
        except PermissionError:
            if os.name!='nt' or attempt==20:
                raise
            time.sleep(.05)


def duration(seconds):
    if seconds is None:
        return '--:--:--'
    seconds=max(0,int(seconds))
    return f'{seconds//3600:02d}:{seconds//60%60:02d}:{seconds%60:02d}'


class PreparationProgress:
    def __init__(self,label,total,initial=0,reused=0,*,stream=None,clock=None,enabled=True):
        self.label=label; self.total=total; self.initial=initial
        self.done=initial; self.reused=reused; self.initial_reused=reused
        self.stream=sys.stdout if stream is None else stream
        self.clock=time.monotonic if clock is None else clock
        self.started=self.clock(); self.last_emit=None; self.width=0; self.closed=False
        self.interactive=bool(getattr(self.stream,'isatty',lambda:False)())
        self.interval=.5 if self.interactive else 30.
        self.enabled=enabled
        self.update(initial,reused=reused,force=True)

    def snapshot(self):
        elapsed=max(0.,self.clock()-self.started)
        new_work=self.done-self.initial-max(0,self.reused-self.initial_reused)
        remaining=max(0,self.total-self.done)
        eta=0. if not remaining else remaining*elapsed/new_work if new_work>0 and elapsed>0 else None
        return dict(stage_completed=self.done,stage_total=self.total,
                    stage_percent=100*self.done/self.total if self.total else 100.,eta_seconds=eta)

    def update(self,done,reused=None,force=False):
        self.done=min(self.total,max(0,done))
        if reused is not None:
            self.reused=reused
        if self.closed or not self.enabled:
            return
        now=self.clock()
        complete=self.done==self.total
        if not force and not complete and self.last_emit is not None and now-self.last_emit<self.interval:
            return
        self.emit(complete=complete)

    def emit(self,complete=False,interrupted=False):
        info=self.snapshot()
        filled=int(info['stage_percent']*20/100)
        text=(f'{self.label} [{"#"*filled}{"-"*(20-filled)}] '
              f'{self.done}/{self.total} {info["stage_percent"]:6.2f}% '
              f'elapsed {duration(self.clock()-self.started)} ETA {duration(info["eta_seconds"])} '
              f'reused={self.reused}')
        if interrupted:
            text+=' [interrupted]'
        if self.interactive:
            self.stream.write('\r'+text.ljust(self.width))
            self.width=max(self.width,len(text))
            if complete or interrupted:
                self.stream.write('\n')
        else:
            self.stream.write(text+'\n')
        self.stream.flush(); self.last_emit=self.clock()
        if complete or interrupted:
            self.closed=True

    def close(self):
        if not self.closed and self.enabled:
            self.emit(complete=self.done==self.total,interrupted=self.done<self.total)

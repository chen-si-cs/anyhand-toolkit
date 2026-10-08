"""Terminal progress shared by the parent and isolated archive workers."""

import json
import os
from pathlib import Path
import time
from tqdm import tqdm


class StageBars:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.bars = {}

    def update(self, phase, done, total, unit="B"):
        if phase not in self.bars:
            self.bars[phase] = tqdm(total=total, desc=phase, unit=unit,
                                    unit_scale=unit == "B", unit_divisor=1024,
                                    position=len(self.bars), dynamic_ncols=True,
                                    disable=None if self.enabled else True)
        bar = self.bars[phase]
        if done < bar.n or total != bar.total:
            bar.reset(total=total)
        bar.update(done - bar.n)

    def worker_event(self, phase, done, total, unit):
        self.update(phase, done, total, unit)

    def begin(self, phases):
        for phase in phases:
            if phase in self.bars:
                self.bars[phase].reset()

    def close(self):
        for bar in reversed(list(self.bars.values())):
            bar.close()


class WorkerProgress:
    """Small atomic snapshots; credentials and sample contents never enter IPC."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.values = {}
        self.last_write = 0

    def __call__(self, phase, done, total, unit="B"):
        if self.path is None:
            return
        new_phase = phase not in self.values
        self.values[phase] = [done, total, unit]
        now = time.monotonic()
        if not new_phase and done != total and now - self.last_write < .1:
            return
        temporary = self.path.with_suffix(".tmp")
        # Windows may briefly deny replacement while the parent reads the old
        # snapshot. Progress I/O must never turn a valid shard into quarantine.
        for attempt in range(3):
            try:
                temporary.write_text(json.dumps(self.values), encoding="utf-8")
                os.replace(temporary, self.path)
                self.last_write = now
                return
            except OSError:
                if done != total:
                    return
                if attempt < 2:
                    time.sleep(.01)

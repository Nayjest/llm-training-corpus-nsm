"""Count real e10 batch shapes on CPU. Stop before training."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from training import train, data, common


class Counted(Exception):
    pass


def count():
    schedule = data.BookSchedule

    def inspect(*args, **kwargs):
        src = schedule(*args, **kwargs)
        hist = Counter()
        shapes = Counter()
        for epoch in range(len(src.rows)):
            groups = Counter(i//32 for i in src.long_rows(epoch))
            total = src.count(epoch)
            for i in range(0, total, 32):
                size = min(total-i, 32)
                long = groups[i//32]
                assert long % 4 == 0
                hist[f"{size-long} short, {long//4} long"] += 1
                if size > long and (long or size == 32):
                    shapes[f"{size-long}x512"] += 1
                if long:
                    shapes[f"{long//4}x2048"] += 1
        report = dict(dataset=common.stats()["version"], epochs=len(src.rows), steps=sum(hist.values()),
                      batches=hist, compiled_shapes=shapes)
        print(report, flush=True)
        Path(__file__).with_name("schedule.json").write_text(json.dumps(report, indent=2)+"\n")
        raise Counted()

    argv = ["collect", "training/configs/s-c-e10.toml", "--cpu"]
    with tempfile.TemporaryDirectory() as tmp, patch.object(train, "RUNS", Path(tmp)/"runs"), \
            patch.object(train, "CHECKPOINTS", Path(tmp)/"checkpoints"), \
            patch.object(data, "BookSchedule", inspect), patch.object(sys, "argv", argv):
        try:
            train.main()
        except Counted:
            return
        raise RuntimeError("no mixed rows")


if __name__ == "__main__":
    count()

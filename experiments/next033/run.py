"""One GEGLU ablation per tag, followed by the same CUDA evaluation as the control."""
import subprocess
import sys
from pathlib import Path

from experiments.decoder033.full import evaluate, cases
from training import common
from .loss import two_token_loss

ARMS = ("mtp", "repeat", "rope50", "rope75")


def main():
    from training import train
    config = Path(sys.argv[1]).stem
    tag = sys.argv[sys.argv.index("--tag")+1]
    if config not in {f"qwen3-{s}-c-e10" for s in "sml"} or tag not in {a+"x033" for a in ARMS}:
        raise ValueError("unexpected study run")
    arm = tag.removesuffix("x033")
    pattern = f"*_{config}-*-vg2-{tag}_d0.33.0_s0"
    cases()
    runs = list(common.RUNS.glob(pattern))
    if len(runs)>1:
        raise RuntimeError("ambiguous run id")
    if not runs or common.read_json(runs[0] / "run.json")["status"] != "done":
        if arm == "mtp":
            train.text_loss = two_token_loss
        train.main()
    run, = common.RUNS.glob(pattern)
    meta = common.read_json(common.CHECKPOINTS / run.name / "final/config.json")
    if meta["study_arm"] != arm or meta["ffn_activation"] != "gelu":
        raise RuntimeError("unexpected export")
    evaluate(run)
    if arm == "mtp" and config == "qwen3-s-c-e10":
        out = run/"eval/d0.33.0/speed.json"
        if not out.exists():
            import torch
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            try:
                subprocess.run([sys.executable, "-u", "-m", "experiments.next033.speed", "--out", str(out)],
                               check=True, timeout=165)
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                print("Separate speed check failed:", exc, flush=True)
                (out.parent/"speed_error.txt").write_text(str(exc)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()

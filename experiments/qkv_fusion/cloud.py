"""Send just the timing harness and its exact, pre-packed input to a GPU."""
from training.cloud import __main__, control, ship


def package(langs, out, runs=()):
    tracked = ship.tracked

    def files(*paths, **options):
        names = tracked(*paths, **options)
        if "experiments/qkv_fusion" in paths:
            names.append("training/checkpoints/qkv-input.npy")
        return names

    ship.EXTRA = ("experiments/qkv_fusion", "experiments/arch028/conv.py",
                  "experiments/arch028/run.py", "experiments/arch028/mixing.py",
                  "experiments/confirm_sat/run.py")
    ship.tracked = files
    try:
        return ship.package(set(), out, runs)
    finally:
        ship.tracked = tracked


if __name__ == "__main__":
    control.package = package
    __main__.main()

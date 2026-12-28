"""Include benchmark cases, tokenizer and the production selection of licensed books."""

from training.cloud import __main__, control, ship


def package(langs, out, runs=()):
    # Command jobs do not declare a training TOML. Use the same input selection as
    # a real C recipe without placing an extra training job on the queue.
    return ship.package(langs, out, [*runs, {"config": "training/configs/qwen3-s-c-e10.toml"}])


if __name__ == "__main__":
    ship.EXTRA = ("experiments/arch028", "experiments/confirm_sat/run.py", "bench/run.py", "bench/cases")
    control.package = package
    __main__.main()

"""Run training.cloud with the local benchmark included in the remote archive."""

from training.cloud import __main__, ship

if __name__ == "__main__":
    ship.EXTRA += ("bench/run.py", "bench/cases")
    __main__.main()

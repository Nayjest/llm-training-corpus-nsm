"""Include benchmark cases and scoring code when shipping the full comparison."""

from training.cloud import __main__, ship

if __name__ == "__main__":
    ship.EXTRA += ("bench/run.py", "bench/cases")
    __main__.main()

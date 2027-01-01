"""Rebuild inputs while preserving the original Windows run's byte-level manifest."""
import numpy as np

from worlds import HERE, generate, signatures, read


if __name__ == "__main__":
    data = generate()
    assert signatures(data) == read("worlds.json")["arrays"]
    np.savez_compressed(HERE/"worlds.npz", **data)

"""Repeat a complete trajectory for each format on the same local CUDA device."""
import json
import time

import numpy as np
import release
import train as t
from train import torch
from worlds import HERE, STEPS, read, sha, signatures, write


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    data = dict(np.load(HERE/"worlds.npz"))
    assert signatures(data) == read("worlds.json")["arrays"]
    assert t.manifest() == read("manifest.json")
    started = time.monotonic()
    expected = read("results.json")["scores"]["E43"][0]
    net, row = t.fit(data, 11, "E43", t.treatment("E43"), STEPS)
    # JSON stringifies integer class IDs in label histograms.
    for key, value in json.loads(json.dumps(row)).items():
        assert expected[key] == value, key
    weights = HERE/"_weights"/"E43-11.safetensors"
    assert sha(weights) == expected["weights"]
    saved = t.load_file(str(weights))
    assert all(torch.equal(value.cpu(), saved[key]) for key, value in net.state_dict().items())
    print("E43-11 identical weights", flush=True)
    full = dict(np.load(HERE/"release.npz"))
    assert signatures(full) == read("release_manifest.json")["arrays"]
    original = read("release_results.json")["scores"]["E45"][0]
    assert json.loads(json.dumps(release.fit(full, 11, "E45"))) == original
    print("E45-11 full text, identical losses and predictions", flush=True)
    write("repeat.json", dict(seed=11, canonical="E43", weights=expected["weights"],
                             full_text="E45", identical_predictions_and_losses=True,
                             seconds=time.monotonic()-started, torch=str(torch.__version__),
                             device=torch.cuda.get_device_name()))


if __name__ == "__main__":
    main()

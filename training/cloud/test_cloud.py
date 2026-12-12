"""The launcher's choices, without renting anything: python -m unittest training.cloud.test_cloud"""

from __future__ import annotations

import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from training.cloud import config as cloud_config
from training.cloud.control import onstart
from training.cloud.ship import endpoint, package


def cfg(**over) -> dict:
    return {**cloud_config.DEFAULTS, "gpus": {"RTX 3090": 1.0, "RTX 4090": 1.6}, "price_slack": 0.0, **over}


class Offers(unittest.TestCase):
    def test_cheapest_per_unit_of_work_first(self):
        offers = [{"id": 1, "gpu_name": "RTX 3090", "min_bid": 0.10, "dph_total": 0.2, "reliability2": 0.99},
                  {"id": 2, "gpu_name": "RTX 4090", "min_bid": 0.15, "dph_total": 0.3, "reliability2": 0.99},
                  {"id": 3, "gpu_name": "RTX 3090", "min_bid": 0.08, "dph_total": 0.2, "reliability2": 0.98}]
        ranked = cloud_config.choose(offers, cfg(interruptible=True, bid=1.0))
        # 4090: 0.151 / 1.6 = 0.094 a unit of work, the 3090s 0.081 and 0.101
        self.assertEqual([o["id"] for _, o in ranked], [3, 2, 1])

    def test_price_limit_and_skips(self):
        offers = [{"id": 1, "gpu_name": "RTX 3090", "min_bid": 0.5, "dph_total": 0.6},
                  {"id": 2, "gpu_name": "RTX 3090", "min_bid": 0.1, "dph_total": 0.2},
                  {"id": 3, "gpu_name": "A100", "min_bid": 0.01, "dph_total": 0.1}]
        self.assertEqual([o["id"] for _, o in cloud_config.choose(offers, cfg(interruptible=True, max_price=0.3))], [2])
        self.assertEqual(cloud_config.choose(offers, cfg(interruptible=True, max_price=0.3), skip={2}), [])

    def test_a_faster_link_wins_within_the_slack(self):
        offers = [{"id": 1, "gpu_name": "RTX 3090", "dph_total": 0.195, "inet_down": 893},
                  {"id": 2, "gpu_name": "RTX 3090", "dph_total": 0.196, "inet_down": 5041},
                  {"id": 3, "gpu_name": "RTX 3090", "dph_total": 0.290, "inet_down": 9000}]
        self.assertEqual([o["id"] for _, o in cloud_config.choose(offers, cfg(price_slack=0.15))], [2, 1, 3])
        self.assertEqual([o["id"] for _, o in cloud_config.choose(offers, cfg(price_slack=0.0))], [1, 2, 3])

    def test_excluded_countries(self):
        offers = [{"id": 1, "gpu_name": "RTX 3090", "dph_total": 0.1, "geolocation": "China, CN"},
                  {"id": 2, "gpu_name": "RTX 3090", "dph_total": 0.2, "geolocation": "Czechia, CZ"}]
        self.assertEqual([o["id"] for _, o in cloud_config.choose(offers, cfg(exclude_countries=["CN"]))], [2])

    def test_on_demand_pays_the_list_price(self):
        offer = {"id": 1, "gpu_name": "RTX 3090", "min_bid": 0.1, "dph_total": 0.25}
        self.assertEqual(cloud_config.price_of(offer, cfg(interruptible=False)), 0.25)
        self.assertAlmostEqual(cloud_config.price_of(offer, cfg(interruptible=True, bid=1.2)), 0.121)

    def test_filters_name_the_gpus(self):
        f = cloud_config.filters(cfg())
        self.assertEqual(f["gpu_name"], {"in": ["RTX 3090", "RTX 4090"]})
        self.assertEqual(f["num_gpus"], {"eq": 1})


class Runs(unittest.TestCase):
    def test_expand_and_share(self):
        runs = cloud_config.expand([{"config": "training/configs/qwen3-m.toml", "seeds": [0]},
                                    {"config": "training/configs/qwen3-s.toml", "seeds": [0, 1]},
                                    {"config": "training/configs/qwen3-2xs.toml", "seeds": [0], "smoke": True}])
        self.assertEqual([r["key"] for r in runs], ["qwen3-m_s0", "qwen3-s_s0", "qwen3-s_s1", "qwen3-2xs_s0_smoke"])
        queues = cloud_config.share(runs, 2)
        self.assertEqual(queues[0][0]["key"], "qwen3-m_s0")      # the longest goes first, alone
        self.assertEqual(sorted(r["key"] for q in queues for r in q), sorted(r["key"] for r in runs))
        self.assertEqual(len(cloud_config.share(runs[:1], 5)), 1)     # no idle machine is rented

    def test_a_run_twice_is_refused(self):
        with self.assertRaises(SystemExit):
            cloud_config.expand([{"config": "training/configs/qwen3-s.toml", "seeds": [0, 0]}])

    def test_the_yml_in_the_repository_loads(self):
        loaded = cloud_config.load()
        self.assertTrue(loaded["runs"])
        self.assertTrue(set(loaded["gpus"]) <= {"RTX 3090", "RTX 4090"})


class Machine(unittest.TestCase):
    def test_onstart_fits_and_does_each_thing_once(self):
        script = onstart(cloud_config.load()["pip"])
        self.assertLess(len(script), 4000)          # vast.ai's limit is 4048 characters
        self.assertIn("if [ ! -f pip.done ]", script)
        self.assertIn("training.cloud.agent", script)
        self.assertIn("-c /tmp/pins.txt", script)   # torch stays the image's
        self.assertIn("method='DELETE'", script)    # a machine never given its code destroys itself
        self.assertNotIn(" torch", script.replace("import torch", ""))   # never installed

    def test_one_machine_rents_at_a_time_on_distinct_hosts(self):
        from unittest import mock
        from training.cloud.control import Launch
        offers = [{"id": i, "machine_id": 100 + i, "gpu_name": "RTX 3090", "dph_total": 0.2, "inet_down": 1000}
                  for i in (1, 2, 3)]
        vast = mock.Mock(offers=mock.Mock(return_value=offers), create=mock.Mock(side_effect=[11, 12, 13]))
        launch = Launch.__new__(Launch)
        import threading
        launch.vast, launch.renting = vast, threading.Lock()
        launch.cfg = cfg(gpus={"RTX 3090": 1.0})
        launch.state = {"name": "t", "cost": 0.0, "machines": [
            {"name": f"m{i}", "instance": None, "instances": [], "events": [], "state": "renting"} for i in (1, 2, 3)]}
        launch.event = lambda m, text: None
        with mock.patch("training.cloud.control.bad_hosts", return_value={}):
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(launch.rent, launch.state["machines"]))
        hosts = [m["instances"][-1]["machine_id"] for m in launch.state["machines"]]
        self.assertEqual(sorted(hosts), [101, 102, 103])

    def test_endpoint_prefers_a_direct_port(self):
        proxy = {"ssh_host": "ssh4.vast.ai", "ssh_port": 12345}
        self.assertEqual(endpoint(proxy), ("ssh4.vast.ai", 12345))
        direct = {**proxy, "public_ipaddr": "1.2.3.4\n", "ports": {"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "40022"}]}}
        self.assertEqual(endpoint(direct), ("1.2.3.4", 40022))
        self.assertIsNone(endpoint({}))

    def test_package_holds_code_data_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = package({"en"}, Path(tmp) / "code.tar.gz")
            with tarfile.open(out) as tar:
                names = set(tar.getnames())
                git = json.load(tar.extractfile("git.json"))
        self.assertIn("training/train.py", names)
        self.assertIn("training/cloud/agent.py", names)
        self.assertIn("nsm/chat.py", names)
        self.assertIn("datasets/stats.json", names)
        self.assertIn("datasets/en/train.txt", names)
        self.assertNotIn("datasets/uk/train.txt", names)
        self.assertFalse(any(n.startswith(("training/runs/", "training/checkpoints/")) for n in names))
        self.assertIn("commit", git)


if __name__ == "__main__":
    unittest.main()

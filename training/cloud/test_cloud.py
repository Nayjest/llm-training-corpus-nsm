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


BOUNDARY = {"command": "python -m experiments.skill_unlock.sweep --tag boundary --arms trace --seeds 0",
            "name": "boundary-s0", "results": "experiments/skill_unlock/results/boundary/"}


def command_launch(*runs: dict, home: Path | None = None):
    """A launch of one machine with these runs, and an ssh whose fetch is recorded."""
    import threading
    from unittest import mock
    from training.cloud.control import Launch
    launch = Launch.__new__(Launch)
    launch.lock, launch.cfg, launch.folder = threading.Lock(), cfg(), home
    launch.state = {"name": "t", "cost": 0.0, "machines": []}
    launch.event = lambda m, text: None
    launch.fetch_logs = lambda m, ssh: None
    m = {"name": "m1", "queue": list(runs), "runs": {}, "events": [], "instances": [], "instance": None}
    return launch, m, mock.Mock(fetch=mock.Mock(return_value=1 << 20))


class CommandRuns(unittest.TestCase):
    def test_expand_keeps_the_command_its_name_and_results(self):
        runs = cloud_config.expand([{"config": "training/configs/qwen3-s.toml", "seeds": [0]}, BOUNDARY,
                                    {"command": "python -c 'print(1)'", "name": "plain", "weight": 3,
                                     "languages": "en"}])
        self.assertEqual([r["key"] for r in runs], ["qwen3-s_s0", "boundary-s0", "plain"])
        boundary, plain = runs[1], runs[2]
        self.assertEqual(boundary["command"], BOUNDARY["command"])
        self.assertEqual(boundary["results"], "experiments/skill_unlock/results/boundary")
        self.assertEqual((boundary["weight"], boundary["languages"]), (1.0, []))
        self.assertEqual((plain["results"], plain["weight"], plain["languages"]), (None, 3.0, ["en"]))
        self.assertNotIn("config", boundary)

    def test_command_runs_are_shared_out_by_weight(self):
        runs = cloud_config.expand([{**BOUNDARY, "name": f"r{i}", "weight": w} for i, w in enumerate([3, 1, 1, 1])])
        queues = cloud_config.share(runs, 2)
        self.assertEqual([[r["key"] for r in q] for q in queues], [["r0"], ["r1", "r2", "r3"]])

    def test_a_bad_command_run_is_refused(self):
        bad = [{"command": "true"},                                   # no name
               {"command": "true", "name": "a b"},                    # a name that is no file name
               {"command": " ", "name": "a"},                         # no command
               {"command": "true", "name": "a", "results": "../elsewhere"},
               {"command": "true", "name": "a", "results": "/workspace"},
               {"command": "true", "name": "a", "results": "."},     # the whole code folder
               {"command": "true", "name": "a", "seeds": [0, 1]},    # config keys mean nothing here
               {"command": "true", "name": "a", "weight": 0},
               {"command": "true", "name": "a", "config": "training/configs/qwen3-s.toml"}]
        for row in bad:
            with self.subTest(row=row), self.assertRaises(SystemExit):
                cloud_config.expand([row])
        with self.assertRaises(SystemExit):
            cloud_config.expand([BOUNDARY, BOUNDARY])

    def test_languages_of_command_runs(self):
        from training.cloud.control import languages
        runs = cloud_config.expand([BOUNDARY, {"command": "true", "name": "b", "languages": ["uk", "en"]}])
        self.assertEqual(languages(runs), {"en", "uk"})

    def test_package_sends_experiments_only_with_a_command_run(self):
        import os
        import shutil
        from training.common import REPO
        top = REPO / "experiments"
        made = not top.exists()
        probe = top / f"_cloud_test_{os.getpid()}" / "probe.py"
        probe.parent.mkdir(parents=True)
        try:
            probe.write_text("print('probe')\n", encoding="utf-8")
            name = probe.relative_to(REPO).as_posix()
            with tempfile.TemporaryDirectory() as tmp:
                runs = cloud_config.expand([BOUNDARY])
                with tarfile.open(package(set(), Path(tmp) / "a.tar.gz", runs)) as tar:
                    with_command = set(tar.getnames())
                with tarfile.open(package(set(), Path(tmp) / "b.tar.gz")) as tar:
                    without = set(tar.getnames())
        finally:
            shutil.rmtree(top if made else probe.parent)
        self.assertIn(name, with_command)
        self.assertIn("training/cloud/agent.py", with_command)
        self.assertFalse(any(n.startswith("datasets/en/") for n in with_command))   # no languages asked for
        self.assertFalse(any(n.startswith("experiments/") for n in without))

    def test_results_come_home_when_the_run_ends(self):
        from training.common import REPO
        plain = {**BOUNDARY, "name": "plain", "results": None}
        runs = cloud_config.expand([BOUNDARY, plain])
        launch, m, ssh = command_launch(*runs)
        launch.pull_run(m, ssh, runs[0], {"state": "done"})
        ssh.fetch.assert_called_once_with(["experiments/skill_unlock/results/boundary"], REPO)
        launch.pull_run(m, ssh, runs[1], {"state": "failed"})       # nothing to take but the logs
        self.assertEqual(ssh.fetch.call_count, 1)
        self.assertTrue(m["runs"]["boundary-s0"]["pulled"] and m["runs"]["plain"]["pulled"])

    def test_results_of_a_running_command_come_home_every_pull(self):
        from training.common import REPO
        runs = cloud_config.expand([BOUNDARY, {**BOUNDARY, "name": "later", "results": "experiments/later"}])
        launch, m, ssh = command_launch(*runs)
        m["runs"] = {"boundary-s0": {"state": "running", "started": 1.0}, "later": {"state": "queued"}}
        launch.pull_progress(m, ssh)
        ssh.fetch.assert_called_once_with(["experiments/skill_unlock/results/boundary"], REPO)

    def test_a_new_machine_gets_the_results_already_home(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "experiments/skill_unlock/results/boundary").mkdir(parents=True)
            (home / "experiments/skill_unlock/results/boundary/trace_s0.json").write_text("{}", encoding="utf-8")
            runs = cloud_config.expand([BOUNDARY])
            launch, m, _ = command_launch(*runs, home=home)
            with mock.patch("training.cloud.control.REPO", home):
                self.assertIsNone(launch.carry(m, runs))                # it never began: the code has them
                m["runs"]["boundary-s0"] = {"state": "running", "started": 1.0}
                with tarfile.open(launch.carry(m, runs)) as tar:
                    names = tar.getnames()
        self.assertIn("experiments/skill_unlock/results/boundary/trace_s0.json", names)

    def test_the_agent_runs_a_command_in_bash_and_a_config_as_before(self):
        import sys
        from training.cloud import agent
        queue = {"save_minutes": 10}
        argv, env = agent.command_of(cloud_config.expand([BOUNDARY])[0], queue)
        self.assertEqual(argv, ["bash", "-c", BOUNDARY["command"]])
        self.assertEqual(env["PYTHONPATH"], str(agent.CODE))
        config = cloud_config.expand([{"config": "training/configs/qwen3-2xs.toml", "smoke": True}])[0]
        argv, env = agent.command_of(config, queue)
        self.assertEqual(argv, [sys.executable, "-u", "-m", "training.train", "training/configs/qwen3-2xs.toml",
                                "--seed", "0", "--resume", "--save-minutes", "10", "--smoke"])
        self.assertNotIn("PYTHONUNBUFFERED", env)

    def test_python_in_a_command_is_the_agents_own(self):
        import sys
        from unittest import mock
        from training.cloud import agent
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(agent, "BIN", Path(tmp) / "bin"):
            folder = agent.python_bin()
            agent.python_bin()                                       # again, on a restart: the same
            scripts = {p.name: p.read_text(encoding="utf-8") for p in folder.iterdir()}
        self.assertEqual(set(scripts), {"python", "python3"})
        self.assertIn(sys.executable, scripts["python"])
        self.assertTrue(scripts["python"].startswith("#!/bin/sh\nexec "))   # a script: a venv stays a venv

    def test_the_agent_reports_a_command_runs_files_and_last_line(self):
        import os
        from unittest import mock
        from training.cloud import agent
        with tempfile.TemporaryDirectory() as tmp:
            code, logs = Path(tmp) / "nsm", Path(tmp) / "logs"
            results = code / "experiments/skill_unlock/results/boundary"
            results.mkdir(parents=True)
            logs.mkdir()
            (results / "old.json").write_text("{}", encoding="utf-8")
            os.utime(results / "old.json", (1000.0, 1000.0))      # sent with the code, as tar keeps times
            (results / "trace_s0.json").write_text("{}", encoding="utf-8")
            (logs / "boundary-s0.log").write_text("skip old.json\n  step 250 acc 0.41\r  step 500 acc 0.62\n\n",
                                                  encoding="utf-8")
            with mock.patch.object(agent, "CODE", code), mock.patch.object(agent, "LOGS", logs):
                found = agent.progress(cloud_config.expand([BOUNDARY])[0], since=2000.0)
        self.assertEqual(found, {"files": 2, "new": 1, "line": "step 500 acc 0.62"})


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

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
from training.cloud.ship import Ssh, endpoints, package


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
        self.assertNotIn("cpu_ram", f)

    def test_filters_ask_for_memory_when_told(self):
        c = cfg()
        c["offer"] = {**c["offer"], "cpu_ram": 48}
        self.assertEqual(cloud_config.filters(c)["cpu_ram"], {"gte": 48000})


class Runs(unittest.TestCase):
    def test_expand_and_share(self):
        runs = cloud_config.expand([{"config": "training/configs/m.toml", "seeds": [0]},
                                    {"config": "training/configs/s-plain.toml", "seeds": [0, 1]},
                                    {"config": "training/configs/2xs.toml", "seeds": [0], "smoke": True}])
        self.assertEqual([r["key"] for r in runs],
                         ["m-families-mixed-full1-q0.5-inplace0.5-vg8.1_s0",
                          "s-plain-families-mixed-full1-q0.5-inplace0.5-vg8.1_s0",
                          "s-plain-families-mixed-full1-q0.5-inplace0.5-vg8.1_s1",
                          "2xs-families-mixed-q0.5-inplace0.5-vg8.1_s0_smoke"])
        queues = cloud_config.share(runs, 2)
        self.assertEqual(queues[0][0]["key"], "m-families-mixed-full1-q0.5-inplace0.5-vg8.1_s0")      # the longest goes first, alone
        self.assertEqual(sorted(r["key"] for q in queues for r in q), sorted(r["key"] for r in runs))
        self.assertEqual(len(cloud_config.share(runs[:1], 5)), 1)     # no idle machine is rented

    def test_a_config_run_may_weigh_more_than_its_epochs(self):
        plain, heavy = cloud_config.expand([{"config": "training/configs/s-plain.toml", "seeds": [0]},
                                            {"config": "training/configs/archive/skills-over-text/s-r128k.toml", "seeds": [0],
                                             "weight": 3.68}])
        self.assertAlmostEqual(heavy["weight"] / plain["weight"], 3.68)

    def test_the_skills_over_text_launches_load(self):
        for name in ("cloud-skills-over-text.yml", "cloud-skills-over-text-r512k.yml",
                     "cloud-skills-over-text-r128k-scr.yml", "cloud-skills-over-text-chat.yml"):
            runs = cloud_config.load(cloud_config.REPO / "training" / name)["runs"]
            self.assertTrue(runs and all((cloud_config.REPO / r["config"]).exists() for r in runs), name)

    def test_a_run_twice_is_refused(self):
        with self.assertRaises(SystemExit):
            cloud_config.expand([{"config": "training/configs/s.toml", "seeds": [0, 0]}])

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
        runs = cloud_config.expand([{"config": "training/configs/s.toml", "seeds": [0]}, BOUNDARY,
                                    {"command": "python -c 'print(1)'", "name": "plain", "weight": 3,
                                     "languages": "en"}])
        self.assertEqual([r["key"] for r in runs], ["s-families-mixed-full1-q0.5-inplace0.5-vg8.1_s0", "boundary-s0", "plain"])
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
               {"command": "true", "name": "a", "config": "training/configs/s.toml"}]
        for row in bad:
            with self.subTest(row=row), self.assertRaises(SystemExit):
                cloud_config.expand([row])
        with self.assertRaises(SystemExit):
            cloud_config.expand([BOUNDARY, BOUNDARY])

    def test_languages_of_command_runs(self):
        from training.cloud.control import languages
        runs = cloud_config.expand([BOUNDARY, {"command": "true", "name": "b", "languages": ["uk", "en"]}])
        self.assertEqual(languages(runs), {"en", "uk"})

    def test_package_makes_the_tokenizer_of_each_run_s_decoder(self):
        """A vg8.1 run reads the whole-word tokenizer; a legacy row keeps the one of its version."""
        from unittest import mock
        from training import common, tokenizer

        class Asked(Exception):
            pass
        asked = []

        def chosen(cfg, version):
            asked.append(common.whole_words(cfg))
            raise Asked
        rows = (({}, True), ({"legacy_vg4": True}, True), ({"legacy_vg31": True}, True), ({"legacy_vg3": True}, False), ({"legacy_vg21": True}, False),
                ({"legacy_qwen3": True}, False))
        for row, whole in rows:
            runs = cloud_config.expand([{"config": "training/configs/4xs.toml", **row}])
            with self.subTest(row=row), mock.patch.object(tokenizer, "for_config", side_effect=chosen), \
                    self.assertRaises(Asked):
                package(set(), Path("unused.tar.gz"), runs)
        self.assertEqual(asked, [whole for _, whole in rows])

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
        config = cloud_config.expand([{"config": "training/configs/2xs.toml", "smoke": True}])[0]
        argv, env = agent.command_of(config, queue)
        self.assertEqual(argv, [sys.executable, "-u", "-m", "training.train", "training/configs/2xs.toml",
                                "--seed", "0", "--resume", "--save-minutes", "10", "--smoke"])
        self.assertNotIn("PYTHONUNBUFFERED", env)

    def test_bench_asks_on_the_machine_and_ships_the_cases(self):
        from training.cloud import agent
        run, = cloud_config.expand([{"config": "training/configs/qwen3-4xs.toml", "bench": True}])
        argv, _ = agent.command_of(run, {"save_minutes": 10})
        self.assertEqual(argv[-1], "--bench")
        plain, = cloud_config.expand([{"config": "training/configs/qwen3-4xs.toml"}])
        self.assertNotIn("--bench", agent.command_of(plain, {"save_minutes": 10})[0])
        with self.assertRaisesRegex(ValueError, "bench must be a boolean"):
            cloud_config.expand([{"config": "training/configs/qwen3-4xs.toml", "bench": "yes"}])
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(package({"en"}, Path(tmp) / "a.tar.gz", [run])) as tar:
                names = set(tar.getnames())
        self.assertTrue({"bench/run.py", "bench/versions.json", "bench/cases/uk.yaml"} <= names)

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

    def test_an_old_config_path_still_launches_and_its_run_is_found(self):
        """A launch file of before 2026-12-31 names qwen3-2xs.toml: it trains 2xs.toml under the new
        name. A launch begun then keeps the old path and run names in launch.json, and the run it
        resumes (training.train --resume) keeps its old name: the agent reports it either way."""
        from unittest import mock
        from training import common
        from training.cloud import agent
        old, = cloud_config.expand([{"config": "training/configs/qwen3-2xs.toml", "seeds": [1]}])
        new, = cloud_config.expand([{"config": "training/configs/2xs.toml", "seeds": [1]}])
        self.assertEqual(old, new)
        self.assertEqual((new["config"], new["name"][:4]), ("training/configs/2xs.toml", "2xs-"))
        begun = {**new, "config": "training/configs/qwen3-2xs.toml", "name": "qwen3-" + new["name"]}
        for run, folder in ((new, "qwen3-" + new["name"]), (begun, "qwen3-" + new["name"]), (new, new["name"])):
            with self.subTest(run=run["name"], folder=folder), tempfile.TemporaryDirectory() as tmp:
                common.write_json(Path(tmp) / f"2026-12-30_{folder}_d0.30.0_s1" / "run.json",
                                  {"id": f"2026-12-30_{folder}_d0.30.0_s1", "status": "running", "steps": 10})
                with mock.patch.object(agent, "RUNS", Path(tmp)):
                    self.assertEqual(agent.progress(run)["run_id"], f"2026-12-30_{folder}_d0.30.0_s1")


def run_json(started: str, arch: str, status: str = "done") -> dict:
    return {"id": "x", "status": status, "started": started, "config_file": "training/configs/qwen3-l-c-e10.toml",
            "config": {"name": "qwen3-l-c-e10-instructions0.5", "model": {"arch": arch}}}


F43 = run_json("2026-12-28T16:50:24", "qwen3")                      # the Qwen3 run at home
F44 = run_json("2026-12-28T18:34:10", "value_gated", "running")     # the run of the same id on the machine


class RunIds(unittest.TestCase):
    """Launch 2026-12-28: a Value + Gated Attention run got the id of a Qwen3 run at home, and
    its saved state and results were copied into that run's folders (training/README.md#run-ids)."""

    def setUp(self):
        from unittest import mock
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        for target, value in (("REPO", self.home), ("RUNS", self.home / "training/runs"),
                              ("CHECKPOINTS", self.home / "training/checkpoints"),
                              ("HOME", self.home / "training/checkpoints/_cloud")):
            patcher = mock.patch(f"training.cloud.control.{target}", value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        self.run_ = cloud_config.expand([{"config": "training/configs/l-c-e10.toml", "seeds": [0]}])[0]
        self.id = f"2026-12-28_{self.run_['name']}_d0.25.0_s0"
        self.remote = F44

    def launch(self, state: str = "running"):
        from unittest import mock
        from training.cloud.control import Launch
        launch = Launch.__new__(Launch)
        launch.cfg, launch.folder = cfg(), self.home / "training/checkpoints/_cloud/t"
        launch.folder.mkdir(parents=True, exist_ok=True)
        launch.state = {"name": "t", "state": "running", "cost": 0.0, "machines": []}
        self.said = []
        launch.event = lambda m, text: self.said.append(text)
        launch.fetch_logs = lambda m, ssh: None
        m = {"name": "m1", "queue": [self.run_], "runs": {self.run_["key"]: {"state": state, "run_id": self.id}},
             "events": [], "instances": [], "instance": None}
        ssh = mock.Mock()
        ssh.run.side_effect = self.answer
        ssh.fetch.side_effect = self.fetch
        return launch, m, ssh

    def answer(self, command: str, **kw) -> str:
        if command.endswith(f"{self.id}/run.json"):
            return json.dumps(self.remote)
        if "index.jsonl" in command:
            return json.dumps({"id": self.id, "arch": decoder(self.remote)}) + "\n"
        return ""

    def fetch(self, paths: list[str], into: Path, **kw) -> int:
        """The machine's files of the run, unpacked under `into` as ssh.fetch does."""
        for path in paths:
            if path.startswith("training/runs/"):
                (into / path).mkdir(parents=True, exist_ok=True)
                (into / path / "run.json").write_text(json.dumps(self.remote), encoding="utf-8")
                (into / path / "metrics.jsonl").write_text('{"step": 1}\n', encoding="utf-8")
            elif path.endswith("last.pt"):
                (into / path).parent.mkdir(parents=True, exist_ok=True)
                (into / path).write_bytes(b"value_gated")
        return 1 << 20

    def at(self, root: Path, *parts: str) -> Path:
        return root.joinpath("training/runs", self.id, *parts)

    def with_f43_at_home(self) -> None:
        from training import common
        common.write_json(self.at(self.home, "run.json"), F43)
        common.write_json(self.at(self.home, "eval/d0.25.0/summary.json"), {"arch": "qwen3"})
        (self.home / "training/checkpoints" / self.id / "final").mkdir(parents=True)
        (self.home / "training/checkpoints" / self.id / "last.pt").write_bytes(b"qwen3")
        common.append_jsonl(self.home / "training/runs/index.jsonl", {"id": self.id, "arch": "qwen3"})

    def test_results_never_come_home_into_another_runs_folder(self):
        from training import common
        self.with_f43_at_home()
        launch, m, ssh = self.launch(state="done")
        launch.pull_run(m, ssh, self.run_, m["runs"][self.run_["key"]])
        side = launch.folder / "collided"
        self.assertEqual(ssh.fetch.call_args.args[1], side)
        self.assertEqual(common.read_json(self.at(self.home, "run.json"))["started"], F43["started"])   # untouched
        self.assertFalse(self.at(self.home, "metrics.jsonl").exists())
        self.assertTrue(self.at(self.home, "eval/d0.25.0/summary.json").exists())
        self.assertEqual(common.read_json(self.at(side, "run.json"))["started"], F44["started"])
        self.assertEqual([r["arch"] for r in common.read_jsonl(self.home / "training/runs/index.jsonl")], ["qwen3"])
        self.assertEqual([r["arch"] for r in common.read_jsonl(side / "training/runs/index.jsonl")], ["value_gated"])
        said = "\n".join(self.said)
        self.assertIn("holds another run (started 2026-12-28T16:50:24, qwen3", said)
        self.assertIn("decoder qwen3 v1, this one value_gated v1", said)
        self.assertIn("a tag in the yml", said)
        self.assertIn("taken to", said)

    def test_saved_state_goes_aside_and_only_that_goes_to_the_next_machine(self):
        self.with_f43_at_home()
        launch, m, ssh = self.launch()
        launch.pull_progress(m, ssh)
        side = launch.folder / "collided"
        self.assertEqual(ssh.fetch.call_args.args[1], side)
        self.assertEqual((self.home / "training/checkpoints" / self.id / "last.pt").read_bytes(), b"qwen3")
        launch.pull_progress(m, ssh)                                   # decided once: no new look at home
        self.assertEqual(sum("holds another run" in s for s in self.said), 1)
        with tarfile.open(launch.carry(m, [self.run_])) as tar:
            sent = {n: tar.extractfile(n).read() for n in tar.getnames() if tar.getmember(n).isfile()}
        self.assertEqual(sent[f"training/checkpoints/{self.id}/last.pt"], b"value_gated")
        self.assertEqual(json.loads(sent[f"training/runs/{self.id}/run.json"])["started"], F44["started"])

    def test_a_new_machine_is_never_given_another_runs_state(self):
        """F43's finished run, with its last.pt, is at home; the machine of the new run of the id
        is lost before its first copy came home: the next machine starts the run anew."""
        self.with_f43_at_home()
        launch, m, _ = self.launch()
        self.assertIsNone(launch.carry(m, [self.run_]))

    def test_the_launchs_own_run_comes_home_and_goes_on(self):
        from training import common
        launch, m, ssh = self.launch()
        launch.pull_progress(m, ssh)                                   # nothing at home: it comes home
        self.assertEqual(ssh.fetch.call_args.args[1], self.home)
        self.assertEqual(m["runs"][self.run_["key"]]["run_started"], F44["started"])
        self.remote = {**F44, "resumed": [{"step": 500}]}               # on the next machine, resumed
        launch.pull_progress(m, ssh)
        self.assertEqual(ssh.fetch.call_args.args[1], self.home)
        self.assertFalse(any("another run" in s for s in self.said))
        self.assertIsNotNone(launch.carry(m, [self.run_]))
        common.write_json(self.at(self.home, "run.json"), F43)         # something else wrote there since
        self.assertIsNone(launch.carry(m, [self.run_]))

    def test_up_refuses_ids_that_other_runs_have(self):
        from unittest import mock
        from training import common
        from training.cloud import control
        from training.cloud.__main__ import ids_taken
        runs = cloud_config.expand([{"config": "training/configs/4xs.toml", "seeds": [0, 1, 2, 3, 4, 5]},
                                    {"config": "training/configs/4xs.toml", "seeds": [0], "smoke": True},
                                    {"config": "training/configs/4xs.toml", "seeds": [0], "tag": "vg"}])
        other = self.home / "other-checkout"
        launches = self.home / "training/checkpoints/_cloud"
        with mock.patch.object(control.common, "stats", return_value={"version": "0.25.0"}):
            ids = {}
            for run, run_id in control.planned_ids(runs):
                ids.setdefault(run["key"], run_id)
            s0, s1, s2, s3, s4, s5, smoke, tagged = (ids[r["key"]] for r in runs)
            common.write_json(self.home / "training/runs" / s0 / "run.json", F43)
            common.write_json(other / "training/runs" / s1 / "run.json", F43)
            common.write_json(other / "training/runs/_smoke" / smoke / "run.json", F43)   # never meets this one's
            common.write_json(launches / "l/launch.json", {"name": "l", "state": "running", "ids": [], "machines": [
                {"queue": [runs[3]], "runs": {runs[3]["key"]: {"run_id": s3}}}]})          # one its machine began
            common.write_json(launches / "p/launch.json", {"name": "p", "state": "running", "ids": [s5],
                                                           "machines": []})              # one it will begin
            common.write_json(launches / "s/launch.json", {"name": "s", "state": "running",
                                                           "ids": [f"_smoke/{s4}"], "machines": []})
            common.write_json(launches / "d/launch.json", {"name": "d", "state": "done", "ids": [s4], "machines": []})
            self.assertEqual(tagged, s0.replace("_d0.25.0", "-vg_d0.25.0"))
            with mock.patch.object(control, "worktrees", return_value=[other]), \
                    mock.patch.object(control, "on_main", return_value={s2}), \
                    mock.patch.object(control, "held_on_main", return_value=(f"training/runs/{s2}", "holds a run (...)")):
                found = "\n".join(control.taken(runs))
                said = ids_taken(runs)
        for run_id in (s0, s1, s2, s3, s5):
            self.assertIn(run_id, found)
        self.assertNotIn(s4, found)                 # a smoke run of a running launch, a launch that ended
        self.assertNotIn(runs[6]["key"], found)                     # the smoke run's id is s0's, in _smoke/
        self.assertNotIn(tagged, found)
        self.assertIn(f"holds a run (started 2026-12-28T16:50:24, qwen3 v1, training/configs/qwen3-l-c-e10.toml, "
                      f"done): {other.as_posix()}", found)
        self.assertIn("launch l is training a run of this id: this checkout", found)
        self.assertIn("launch p is training a run of this id: this checkout", found)
        self.assertIn("tag: <word>", said)
        common.write_json(self.home / "training/runs/_smoke" / smoke / "run.json", F43)
        with mock.patch.object(control.common, "stats", return_value={"version": "0.25.0"}), \
                mock.patch.object(control, "worktrees", return_value=[]), \
                mock.patch.object(control, "on_main", return_value=set()):
            self.assertIn(runs[6]["key"], "\n".join(control.taken(runs)))   # a smoke run meets this checkout's

    def test_a_tag_reaches_the_trainer(self):
        from training.cloud import agent
        run, = cloud_config.expand([{"config": "training/configs/4xs.toml", "tag": "vg"}])
        self.assertTrue(run["key"].endswith("-vg8.1-vg_s0") and run["name"].endswith("-vg8.1-vg"))
        argv, _ = agent.command_of(run, {"save_minutes": 10})
        self.assertEqual(argv[argv.index("--tag") + 1], "vg")
        with self.assertRaisesRegex(ValueError, "tag 'v_g'"):          # as another bad row
            cloud_config.expand([{"config": "training/configs/4xs.toml", "tag": "v_g"}])


def decoder(info: dict) -> str:
    return info["config"]["model"]["arch"]


class Machine(unittest.TestCase):
    def test_onstart_fits_and_does_each_thing_once(self):
        script = onstart(cloud_config.load()["pip"])
        self.assertLess(len(script), 4000)          # vast.ai's limit is 4048 characters
        self.assertIn("if [ ! -f pip.done ]", script)
        self.assertIn("training.cloud.agent", script)
        self.assertIn("-c /tmp/pins.txt", script)   # torch stays the image's
        self.assertIn("method='DELETE'", script)    # a machine never given its code destroys itself
        self.assertNotIn(" torch", script.replace("import torch", ""))   # never installed

    def test_onstart_skips_pip_without_packages(self):
        script = onstart([])                        # the default: pip would fail with nothing to install
        self.assertNotIn("pip install", script)
        self.assertIn("date +%s.%N > pip.done", script)
        script = onstart(["PyYAML==6.0.3"])
        self.assertIn("pip install -q --no-cache-dir -c /tmp/pins.txt PyYAML==6.0.3 ", script)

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

    def test_no_credit_marks_no_offer_bad(self):
        import threading
        from unittest import mock
        from training.cloud.control import Launch
        from training.cloud.vast import VastError
        offers = [{"id": i, "machine_id": 100 + i, "gpu_name": "RTX 3090", "dph_total": 0.2, "inet_down": 1000}
                  for i in (1, 2)]
        no_credit = VastError('PUT /v0/asks/1/: 400 {"error":"insufficient_credit"}')
        vast = mock.Mock(offers=mock.Mock(return_value=offers), create=mock.Mock(side_effect=[no_credit, 11]))
        launch = Launch.__new__(Launch)
        launch.vast, launch.renting = vast, threading.Lock()
        launch.cfg = cfg(gpus={"RTX 3090": 1.0})
        m = {"name": "m1", "instance": None, "instances": [], "events": [], "state": "renting"}
        launch.state = {"name": "t", "cost": 0.0, "machines": [m]}
        said = []
        launch.event = lambda m, text: said.append(text)
        with mock.patch("training.cloud.control.bad_hosts", return_value={}):
            launch.rent(m)                          # the first offer fails for the account: none other is tried
            self.assertEqual((m["instance"], vast.create.call_count), (None, 1))
            self.assertEqual(launch.state["bad_offers"], [])
            launch.rent(m)                          # credit added: the same offer is rented
        self.assertEqual(m["instance"], 11)
        self.assertEqual(sum("no credit" in s for s in said), 1)
        self.assertNotIn("no_credit_said", m)

    def test_a_connection_cut_while_reading_is_tried_again(self):
        from unittest import mock
        from training.cloud.vast import Vast

        class Answer:
            def __init__(self, cut):
                self.cut = cut

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                if self.cut:   # what ended a watch: the reset comes from read, not urlopen
                    raise ConnectionResetError(10054, "forcibly closed by the remote host")
                return b'{"instances": []}'

        with mock.patch("urllib.request.urlopen", side_effect=[Answer(True), Answer(False)]), \
                mock.patch("time.sleep"):
            self.assertEqual(Vast("k").call("GET", "/v1/instances/"), {"instances": []})

    def test_a_launch_needs_credit_for_its_budget_and_the_running_ones(self):
        from training.cloud.__main__ import credit_short
        self.assertEqual(credit_short(10.0, 8.0, 0.0), "")
        self.assertEqual(credit_short(None, 8.0, 0.0), "")    # balance unknown: no check
        self.assertIn("$1.97, below this launch's budget of $8.00", credit_short(1.97, 8.0, 0.0))
        self.assertIn("$6.68 that running launches", credit_short(10.0, 5.0, 6.68))   # two launches, one balance

    def test_endpoints_the_own_port_first_then_the_proxy(self):
        proxy = {"ssh_host": "ssh4.vast.ai", "ssh_port": 12345}
        self.assertEqual(endpoints(proxy), [("ssh4.vast.ai", 12345)])
        direct = {**proxy, "public_ipaddr": "1.2.3.4\n", "ports": {"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "40022"}]}}
        self.assertEqual(endpoints(direct), [("1.2.3.4", 40022), ("ssh4.vast.ai", 12345)])
        # a route that brought a transfer home before goes first
        self.assertEqual(endpoints(direct, first="ssh4.vast.ai:12345"), [("ssh4.vast.ai", 12345), ("1.2.3.4", 40022)])
        self.assertEqual(endpoints(direct, first="9.9.9.9:22"), [("1.2.3.4", 40022), ("ssh4.vast.ai", 12345)])
        self.assertEqual(endpoints({}), [])

    def test_ssh_keeps_host_keys_in_a_file_of_the_launch(self):
        import os
        known = Path("C:/launches/a b/known_hosts")
        ssh = Ssh([("1.2.3.4", 40022), ("ssh4.vast.ai", 12345)], "~/.ssh/id_ed25519", known)
        for route in ssh.routes:
            args = ssh.args(route)
            self.assertEqual((args[args.index("-p") + 1], args[-1]), (str(route[1]), f"root@{route[0]}"))
            self.assertIn('UserKnownHostsFile="C:/launches/a b/known_hosts"', args)   # quoted: a space is kept
            self.assertFalse(any(os.devnull in a or a.lower().endswith("=nul") for a in args))
        self.assertEqual((ssh.host, ssh.port), ("1.2.3.4", 40022))
        plain = Ssh([("1.2.3.4", 40022)], "k", Path("C:/launches/x/known_hosts")).args(("1.2.3.4", 40022))
        self.assertIn("UserKnownHostsFile=C:/launches/x/known_hosts", plain)   # no quotes: Git's ssh refuses them

    @unittest.skipUnless(__import__("shutil").which("ssh"), "no ssh here")
    def test_this_computers_ssh_reads_the_options(self):
        import subprocess
        for folder in ("launch", "a launch"):
            known = Path(tempfile.gettempdir()) / folder / "known_hosts"
            args = Ssh([("example.com", 40022)], "k", known).args(("example.com", 40022))
            done = subprocess.run([args[0], "-G", *args[1:]], capture_output=True, text=True, timeout=30)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn(f"userknownhostsfile {known.as_posix()}", done.stdout.replace('"', ""))

    def test_a_fetch_goes_every_route_then_one_part_at_a_time(self):
        ssh = Ssh([("1.2.3.4", 40022), ("ssh4.vast.ai", 12345)], "k", Path("known_hosts"))
        d, p = ssh.routes
        self.assertEqual(ssh.rungs(8), [(d, 8), (p, 8), (p, 1)])
        self.assertEqual(ssh.rungs(1), [(d, 1), (p, 1)])

    def test_a_command_goes_the_other_way_only_when_the_connection_fails(self):
        import subprocess
        from unittest import mock
        ssh = Ssh([("1.2.3.4", 40022), ("ssh4.vast.ai", 12345)], "k", Path("known_hosts"))
        tried = []

        def fake(argv, **kw):
            tried.append(argv[-2])
            lost = argv[-2] == "root@1.2.3.4"
            return subprocess.CompletedProcess(argv, 255 if lost else 0, b"" if lost else b"ok\n",
                                               b"kex_exchange_identification: read: Connection reset by peer")
        with mock.patch("training.cloud.ship.subprocess.run", side_effect=fake):
            self.assertTrue(ssh.ok())
        self.assertEqual(tried, ["root@1.2.3.4", "root@ssh4.vast.ai"])
        tried.clear()
        failed = lambda argv, **kw: tried.append(argv[-2]) or subprocess.CompletedProcess(argv, 1, b"", b"no file")
        with mock.patch("training.cloud.ship.subprocess.run", side_effect=failed), self.assertRaises(OSError):
            ssh.run("cat /nothing")
        self.assertEqual(tried, ["root@1.2.3.4"])           # the command failed: the proxy would fail it too

    def test_a_fetch_the_own_port_drops_comes_home_through_the_proxy(self):
        """Launch 2026-12-17_123242, m2: its own port closed every transfer, the proxy did not."""
        import os
        import re
        import subprocess
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src" / "training" / "checkpoints" / "run" / "final"
            src.mkdir(parents=True)
            payload = os.urandom(3 * (1 << 20) + 1234)
            (src / "model.safetensors").write_bytes(payload)
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w") as tar:
                tar.add(Path(tmp) / "src" / "training", arcname="training")
            blob = buf.getvalue()
            parts_by = {"root@1.2.3.4": 0, "root@ssh4.vast.ai": 0}

            def fake(argv, **kw):
                who, command = argv[-2], argv[-1]
                if command.startswith("cd "):
                    return subprocess.CompletedProcess(argv, 0, f"{len(blob)}\n".encode(), b"")
                if command.startswith("rm "):
                    return subprocess.CompletedProcess(argv, 0, b"", b"")
                start, length = map(int, re.match(r"tail -c \+(\d+) \S+ \| head -c (\d+)", command).groups())
                parts_by[who] += 1
                if who == "root@1.2.3.4":
                    return subprocess.CompletedProcess(argv, 255, b"", b"Connection to 1.2.3.4 closed by remote host.")
                return subprocess.CompletedProcess(argv, 0, blob[start - 1:start - 1 + length], b"")

            said = []
            ssh = Ssh([("1.2.3.4", 40022), ("ssh4.vast.ai", 12345)], "k", Path(tmp) / "known_hosts",
                      say=said.append)
            home = Path(tmp) / "home"
            with mock.patch("training.cloud.ship.subprocess.run", side_effect=fake), \
                    mock.patch("training.cloud.ship.time.sleep"):
                n = ssh.fetch(["training/checkpoints/run/final"], home)
            got = (home / "training/checkpoints/run/final/model.safetensors").read_bytes()
        self.assertEqual((n, got), (len(blob), payload))
        self.assertEqual(parts_by["root@1.2.3.4"], 3 * 3)    # three parts, each tried three times
        self.assertEqual(parts_by["root@ssh4.vast.ai"], 3)
        self.assertEqual(ssh.routes[0], ("ssh4.vast.ai", 12345))   # the next fetch goes there first
        self.assertEqual(len(said), 1)
        self.assertIn("closed by remote host", said[0])

    def test_a_fetch_that_fails_every_way_says_so(self):
        import subprocess
        from unittest import mock
        ssh = Ssh([("ssh4.vast.ai", 12345)], "k", Path("known_hosts"))

        def fake(argv, **kw):
            if argv[-1].startswith("cd "):
                return subprocess.CompletedProcess(argv, 0, b"5000000\n", b"")
            return subprocess.CompletedProcess(argv, 255, b"", b"Connection closed")
        with mock.patch("training.cloud.ship.subprocess.run", side_effect=fake), \
                mock.patch("training.cloud.ship.time.sleep"), self.assertRaises(OSError) as caught:
            ssh.fetch(["x"], Path("unused"))
        self.assertIn("4 of 4 parts did not come", str(caught.exception))

    def test_a_machine_that_cannot_be_emptied_is_stopped_and_said(self):
        import time
        from unittest import mock
        from training.cloud.control import Launch
        run = cloud_config.expand([{"config": "training/configs/2xs.toml", "smoke": True}])[0]
        now = time.time()
        inst = {"id": 7, "actual_status": "running", "public_ipaddr": "38.34.175.110",
                "ports": {"22/tcp": [{"HostPort": "14604"}]}, "ssh_host": "ssh9.vast.ai", "ssh_port": 18930}
        agent = {"state": "finished", "heartbeat": now, "times": {},
                 "runs": {run["key"]: {"state": "done", "run_id": "2026-12-17_qwen3-2xs_s0"}}}
        ssh = mock.Mock(routes=endpoints(inst), host="38.34.175.110", port=14604)
        ssh.ok.return_value = True
        ssh.run.side_effect = lambda command, **kw: json.dumps(agent) if "status.json" in command else ""
        ssh.fetch.side_effect = OSError("fetch: 3 of 3 parts did not come, every way tried")
        with tempfile.TemporaryDirectory() as tmp:
            launch = Launch.__new__(Launch)
            launch.cfg, launch.folder, launch.vast = cfg(), Path(tmp), mock.Mock()
            launch.state = {"name": "t", "state": "running", "cost": 0.0, "machines": []}
            said = []
            launch.event = lambda m, text: said.append(text)
            m = {"name": "m2", "queue": [run], "runs": {}, "events": [], "state": "training", "instance": 7,
                 "instances": [{"id": 7, "rented": now - 3600, "shipped": now - 3500, "start": {}}]}
            with mock.patch("training.cloud.control.Ssh", return_value=ssh) as made:
                launch._step(m, {7: inst})
                self.assertEqual(made.call_args.args[0], [("38.34.175.110", 14604), ("ssh9.vast.ai", 18930)])
                self.assertEqual(made.call_args.args[2], Path(tmp) / "known_hosts")
                self.assertIn("0 min of failures", said[-1])
                launch.vast.set_state.assert_not_called()        # it has just begun to fail
                m["instances"][-1]["failing"] -= 61 * 60          # linger_minutes is 60
                launch._step(m, {7: inst})
        launch.vast.set_state.assert_called_once_with(7, "stopped")
        launch.vast.destroy.assert_not_called()                   # its results are on its disk
        self.assertEqual((m["state"], m["instance"]), ("failed", 7))
        self.assertIn("results not taken home in 61 min", said[-1])
        launch.transfer_failed(m, OSError("x"), idle=False)       # a machine still training is never given up
        launch.vast.set_state.assert_called_once()

    def test_the_route_a_fetch_found_is_kept_for_the_machine(self):
        import time
        from unittest import mock
        from training.cloud.control import Launch
        now = time.time()
        inst = {"id": 7, "actual_status": "running", "public_ipaddr": "38.34.175.110",
                "ports": {"22/tcp": [{"HostPort": "14604"}]}, "ssh_host": "ssh9.vast.ai", "ssh_port": 18930}
        agent = {"state": "training", "heartbeat": now, "times": {}, "runs": {}}
        ssh = mock.Mock(routes=endpoints(inst))
        ssh.ok.return_value = True
        ssh.run.side_effect = lambda command, **kw: json.dumps(agent) if "status.json" in command else ""

        def moved(*a, **kw):
            ssh.routes = ssh.routes[::-1]
            ssh.host, ssh.port = ssh.routes[0]
            return 1 << 20
        ssh.fetch.side_effect = moved
        launch = Launch.__new__(Launch)
        launch.cfg, launch.folder, launch.vast = cfg(), Path("unused"), mock.Mock()
        launch.state = {"name": "t", "state": "running", "cost": 0.0, "machines": []}
        launch.event = lambda m, text: None
        run = cloud_config.expand([{"config": "training/configs/2xs.toml", "smoke": True}])[0]
        m = {"name": "m2", "queue": [run], "runs": {run["key"]: {"run_id": "r"}}, "events": [], "state": "training",
             "instance": 7, "instances": [{"id": 7, "rented": now - 3600, "shipped": now - 3500, "start": {},
                                           "failing": now - 600}]}
        with mock.patch("training.cloud.control.Ssh", return_value=ssh):
            launch._step(m, {7: inst})                         # pull_minutes have passed: last.pt is copied
        rec = m["instances"][-1]
        self.assertEqual(rec["via"], "ssh9.vast.ai:18930")
        self.assertNotIn("failing", rec)                       # a transfer came home
        self.assertEqual(endpoints(inst, first=rec["via"])[0], ("ssh9.vast.ai", 18930))

    def watching(self, tmp: str, machines: list[dict], **over):
        import threading
        from unittest import mock
        from training.cloud.control import Launch
        launch = Launch.__new__(Launch)
        launch.folder, launch.path = Path(tmp), Path(tmp) / "launch.json"
        launch.cfg = cfg(**over)
        launch.state = {"name": "t", "state": "running", "cost": 0.0, "machines": machines}
        launch.vast = mock.Mock()
        launch.vast.balance.return_value = 10.0
        launch.vast.instances.return_value = [{"id": m["instance"], "actual_status": "running"} for m in machines]
        launch.lock, launch.balance_checked, launch.steps, launch.packing = threading.Lock(), 0.0, {}, None
        return launch

    def test_a_slow_machine_holds_up_neither_the_others_nor_the_budget(self):
        import threading
        from unittest import mock
        machines = [{"name": name, "state": "training", "instance": i, "instances": [{"price": price}],
                     "cost": 0.0, "events": []} for i, (name, price) in enumerate([("m1", 3600.0), ("m2", 0.0)], 1)]
        steps, home = {"m1": 0, "m2": 0}, threading.Event()

        def step(m, instances):
            steps[m["name"]] += 1
            if m["name"] == "m1":
                home.wait(10)                          # its results come home through the slow proxy

        def until():
            if launch.state["state"] == "over budget":    # $1 a second: the budget of $0.2 is spent
                home.set()
                return True
            return False
        with tempfile.TemporaryDirectory() as tmp:
            launch = self.watching(tmp, machines, budget=0.2)
            launch._step = step
            with mock.patch("training.cloud.control.TICK", 0.01), \
                    mock.patch("training.cloud.control.FAST_TICK", 0.01):
                launch.watch(until=until)
            saved = json.loads((Path(tmp) / "launch.json").read_text(encoding="utf-8"))
        self.assertEqual(steps["m1"], 1)                      # one step, still under way at every look
        self.assertGreater(steps["m2"], 3)                    # the other machine was looked at all along
        self.assertGreaterEqual(launch.state["cost"], 0.2)    # and the budget was checked
        self.assertEqual(saved["state"], "over budget")

    def test_one_look_waits_for_every_step(self):
        import time
        machines = [{"name": "m1", "state": "training", "instance": 1, "instances": [{"price": 0.0}],
                     "cost": 0.0, "events": []}]

        def step(m, instances):
            time.sleep(0.2)
            m["state"] = "done"
        with tempfile.TemporaryDirectory() as tmp:
            launch = self.watching(tmp, machines)
            launch._step = step
            launch.watch(once=True)                           # as `down` does, before it destroys
            saved = json.loads((Path(tmp) / "launch.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["machines"][0]["state"], "done")

    def test_a_state_changed_while_it_is_saved_is_saved_again(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            launch = self.watching(tmp, [])
            with mock.patch("training.cloud.control.common.write_json",
                            side_effect=[RuntimeError("dictionary changed size during iteration"), None]) as write:
                launch.save()
        self.assertEqual(write.call_count, 2)

    def test_package_holds_code_data_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = package({"en"}, Path(tmp) / "code.tar.gz")
            with tarfile.open(out) as tar:
                names = set(tar.getnames())
                git = json.load(tar.extractfile("git.json"))
        self.assertIn("training/train.py", names)
        self.assertIn("training/cloud/agent.py", names)
        for stem in ("en", "es", "de", "fr", "pl", "uk", "sources", "landmarks", "instructions"):
            self.assertIn(f"bench/books/{stem}.tsv", names)
        self.assertIn("bench/run.py", names)                  # training.bench reads its cases with it
        self.assertIn("bench/cases/uk.yaml", names)
        self.assertIn("nsm/chat.py", names)
        self.assertIn("datasets/stats.json", names)
        self.assertIn("datasets/en/train.txt", names)
        self.assertNotIn("datasets/uk/train.txt", names)
        self.assertFalse(any(n.startswith(("training/runs/", "training/checkpoints/")) for n in names))
        self.assertIn("commit", git)


if __name__ == "__main__":
    unittest.main()

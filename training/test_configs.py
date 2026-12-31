"""The configs' folders and names (training/configs/README.md): python -m unittest training.test_configs

The standard library alone, so the light check runs it on every pull request that
changes training/. Until 2026-12-31 every config was `training/configs/qwen3-<x>.toml`;
renamed.tsv maps each old name to the file that holds the config now.
"""

from __future__ import annotations

import subprocess
import tomllib
import unittest
from pathlib import Path

from training import common

README = common.CONFIGS / "README.md"


def parsed(text: str) -> dict:
    cfg = tomllib.loads(text)
    cfg.pop("name", None)
    return cfg


def git(*args: str) -> str | None:
    try:
        done = subprocess.run(["git", *args], cwd=common.REPO, capture_output=True, text=True, encoding="utf-8")
    except OSError:
        return None
    return done.stdout if done.returncode == 0 else None


class Names(unittest.TestCase):
    def test_no_config_is_named_qwen3(self):
        """The decoder is in a run's name already (`-vg3`, common.DECODERS); the prefix said nothing."""
        found = [p.relative_to(common.REPO).as_posix() for p in common.config_files() if p.stem.startswith("qwen3-")]
        self.assertFalse(found, f"{', '.join(found)}: a config's name no longer begins with `qwen3-`. Name it "
                                f"without the prefix (qwen3-s-c-fast-x3-det.toml is s-c-fast-x3-det.toml, "
                                f"name = \"s-c-fast-x3-det\"), put an experiment's arms in "
                                f"training/configs/experiments/<experiment>/, and give it a line in "
                                f"training/configs/README.md")

    def test_a_name_is_its_files_stem_and_unique(self):
        seen: dict[str, str] = {}
        for path in common.config_files():
            where = path.relative_to(common.CONFIGS).as_posix()
            with self.subTest(config=where):
                self.assertEqual(tomllib.loads(path.read_text(encoding="utf-8")).get("name"), path.stem,
                                 "a run id names the config by `name`: make it the file's stem")
                self.assertNotIn(path.stem, seen, f"{where} and {seen.get(path.stem)}: a run id would not tell them apart")
                seen[path.stem] = where

    def test_configs_are_where_the_readme_says(self):
        """Recipes at the top; an experiment's arms in experiments/<experiment>/; finished ones in archive/."""
        for path in common.config_files():
            parts = path.relative_to(common.CONFIGS).parts
            with self.subTest(config="/".join(parts)):
                self.assertTrue(len(parts) == 1 or parts[0] == "archive" and len(parts) in (2, 3)
                                or parts[0] == "experiments" and len(parts) == 3, parts)

    def test_the_readme_lists_every_config(self):
        text = README.read_text(encoding="utf-8")
        for path in common.config_files():
            where = path.relative_to(common.CONFIGS).as_posix()
            with self.subTest(config=where):
                self.assertIn(f"]({where})", text, f"training/configs/README.md: a row for {where}")


class OldNames(unittest.TestCase):
    def test_every_old_name_is_a_config(self):
        self.assertTrue(common.renamed())
        for old, new in common.renamed().items():
            with self.subTest(old=old):
                path = common.CONFIGS / new
                self.assertTrue(path.is_file(), f"renamed.tsv: {old} -> {new}, which is not a config")
                self.assertIsNone(next(common.CONFIGS.rglob(f"{old}.toml"), None), "an old name is no file's name")
                self.assertEqual(common.config_path(f"training/configs/{old}.toml").resolve(), path.resolve())
                self.assertEqual(common.config_path(old).resolve(), path.resolve())
                self.assertEqual(common.config_path(common.REPO / "training" / "configs" / f"{old}.toml").resolve(),
                                 path.resolve())
                self.assertEqual(common.config_names(old)[0], path.stem)
                self.assertEqual(common.config_names(path.stem)[0], path.stem)
                self.assertIn(old, common.config_names(path.stem))

    def test_a_present_name_and_a_path_resolve_as_well(self):
        for path in common.config_files():
            with self.subTest(config=path.stem):
                self.assertEqual(common.config_path(path.stem).resolve(), path.resolve())
                self.assertEqual(common.config_path(path).resolve(), path.resolve())
        self.assertEqual(common.config_path("training/configs/nothing.toml"), Path("training/configs/nothing.toml"))

    def test_an_old_name_holds_the_config_it_held(self):
        """Each moved file is the old one but for its `name` (and comments): read from git,
        the commit that added the file at its present path against that commit's parent.
        A checkout without the history (CI's) skips it."""
        if git("rev-parse", "--is-shallow-repository") != "false\n":
            self.skipTest("a shallow checkout, or no git")
        added: dict[str, str] = {}                  # a path -> the first commit that added it
        commit = ""
        for line in (git("log", "--no-renames", "--diff-filter=A", "--format=%x00%H", "--name-only", "--",
                         "training/configs") or "").splitlines():
            if line.startswith("\0"):
                commit = line[1:]
            elif line:
                added[line] = commit                # the log runs newest first: the oldest stays
        pairs = {old: (f"training/configs/{new}", added.get(f"training/configs/{new}"))
                 for old, new in common.renamed().items()}
        if not all(c for _, c in pairs.values()):
            self.skipTest("a moved config is not committed yet")
        wanted = [f"{c}^:training/configs/{old}.toml\n{c}:{path}" for old, (path, c) in pairs.items()]
        done = subprocess.run(["git", "cat-file", "--batch"], cwd=common.REPO, input="\n".join(wanted) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        blobs, out = [], done.stdout
        while out:
            head, _, out = out.partition("\n")
            if head.endswith(" missing"):
                blobs.append(None)
                continue
            size = int(head.split()[2])
            body = out.encode("utf-8")[:size].decode("utf-8")
            blobs.append(body)
            out = out[len(body) + 1:]
        self.assertEqual(len(blobs), len(wanted) * 2, done.stderr)
        self.assertTrue(any(blobs[::2]), "no old config was found in git: nothing was compared")
        for i, (old, (path, _)) in enumerate(pairs.items()):
            before, now = blobs[2 * i], blobs[2 * i + 1]
            with self.subTest(old=old):
                if before is None:
                    continue        # moved again since: the move before it held the old file
                self.assertEqual(parsed(now), parsed(before), f"{old} -> {path} changed the config")
                self.assertEqual(tomllib.loads(before)["name"], old)

    def test_a_runs_names_follow_its_configs(self):
        self.assertEqual(common.run_names("s-c-families-mixed-full1-vg3", "training/configs/s-c.toml"),
                         ["s-c-families-mixed-full1-vg3", "qwen3-s-c-families-mixed-full1-vg3"])
        # a launch begun before the rename keeps its old path and run names in launch.json
        self.assertEqual(common.run_names("qwen3-m-families-vg2", "training/configs/qwen3-m.toml"),
                         ["qwen3-m-families-vg2", "m-families-vg2"])
        self.assertEqual(common.run_names("s", "s"), ["s", "qwen3-s"])
        self.assertEqual(common.run_names("fast-s", "anything.toml"), ["fast-s"])          # no other name


class Docs(unittest.TestCase):
    def test_links_to_configs_lead_to_one(self):
        """A link in a tracked document to a config leads to a file (the run folders keep their names)."""
        import re
        link = re.compile(r"\]\(([^)\s]*?configs/[^)\s#]+\.toml)\)")
        tracked = (git("ls-files", "--", "*.md") or "").split()
        if not tracked:
            self.skipTest("no git")
        broken = []
        for doc in tracked:
            path = common.REPO / doc
            if not path.is_file():
                continue
            for target in link.findall(path.read_text(encoding="utf-8")):
                if not (path.parent / target).is_file():
                    broken.append(f"{doc} -> {target}")
        self.assertFalse(broken, "\n".join(broken))


if __name__ == "__main__":
    unittest.main()

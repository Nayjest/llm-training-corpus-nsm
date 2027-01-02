"""The code sent to a machine, and ssh to it: commands, and files both ways as tar streams.

The repository is private, so a machine does not clone it: it gets the
working tree's own files (what git tracks under nsm/ and training/, the
tokenizers, fresh pools and datasets, plus the tracked book collection
for a book config and experiments/ for a command), with git.json saying
which commit and diff they are, as run.json records at home.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from training import common
from training.common import REPO

REMOTE = "/workspace/nsm"           # the code's folder on a machine
SKIP = ("training/runs/", "training/paper/", "training/checkpoints/")
EXTRA = ("experiments",)            # sent too when a launch has a command run
BENCH = ("bench/run.py", "bench/versions.json", "bench/cases/*.yaml")   # training.bench's cases and grader


def tracked(*paths: str, include_new: bool = True) -> list[str]:
    """Git's files, optionally with new files it would keep."""
    extra = ["--others", "--exclude-standard"] if include_new else []
    out = subprocess.run(["git", "ls-files", "-z", "--cached", *extra, "--", *paths],
                         cwd=REPO, capture_output=True,
                         check=True).stdout.decode()
    return [p for p in out.split("\0") if p and not p.startswith(SKIP) and (REPO / p).is_file()]


def package(langs: set[str], out: Path, runs: list[dict] = ()) -> Path:
    """code.tar.gz: the files a run needs, as they are in the working tree. The runs'
    tokenizers are made here first if they are missing, so a machine never trains one
    and a run there reads exactly the tokenizer a run here would; so are the fresh
    pools a run reads (`[data] pool`), which take minutes to draw and are not in git."""
    import tomllib
    from training import access_pool, pool, tokenizer
    version = common.stats()["version"]
    book_files = set()
    pools = set()
    access = set()
    for run in runs:
        if run.get("command"):
            continue
        cfg = tomllib.loads((REPO / run["config"]).read_text(encoding="utf-8"))
        # the tokenizer of the decoder the run trains: a legacy flag keeps its version's (common.whole_words)
        model = cfg.setdefault("model", {})
        if run.get("legacy_qwen3"):
            model["arch"] = "qwen3"
        model.setdefault("arch_version", common.arch_version(
            model.get("arch", "qwen3"), legacy_vg2=run.get("legacy_vg2", False),
            legacy_vg21=run.get("legacy_vg21", False), legacy_vg3=run.get("legacy_vg3", False),
            legacy_vg31=run.get("legacy_vg31", False), legacy_vg4=run.get("legacy_vg4", False),
            legacy_vg41=run.get("legacy_vg41", False), legacy_vg5=run.get("legacy_vg5", False),
            legacy_vg51=run.get("legacy_vg51", False), legacy_vg6=run.get("legacy_vg6", False),
            legacy_vg61=run.get("legacy_vg61", False), legacy_vg7=run.get("legacy_vg7", False),
            legacy_vg8=run.get("legacy_vg8", False), legacy_vg81=run.get("legacy_vg81", False)))
        tokenizer.for_config(cfg, version)
        if "book_min_passes" in run:
            cfg.setdefault("books", {})["min_passes"] = run["book_min_passes"]
        books = common.book_config(cfg, disable=run.get("no_books", False), smoke=run.get("smoke", False))
        if books.get("enabled"):
            # Ship the exact selected manifests and credits. Historical and
            # study texts remain in the checkout, outside the cloud archive.
            root = REPO / "civilization_books"
            wanted = {"NOTICE.md", "quality/attribution.tsv", "quality/source_notes.tsv",
                      "logs/chemistry-notice.txt"}
            if books.get("reading_index"):
                wanted.add(books["reading_index"])
            for name in [*common.training_manifests(root, books), books["held_manifest"]]:
                if not (root / name).resolve().is_relative_to(root.resolve()):
                    raise ValueError(f"book manifest outside collection: {name}")
                wanted.add(name)
                for row in common.read_jsonl(root / name):
                    wanted.add(row["clean_path"])
                    wanted.update(row.get("notices", []))
                    credit = f"partners/pl/notices/{row['document_id']}.txt"
                    if (root / credit).is_file():
                        wanted.add(credit)
            book_files.update("civilization_books/" + path for path in wanted)
        d = cfg["data"]
        for code, pin in access_pool.pins(d).items():
            access.add(access_pool.ensure(code, pin).relative_to(REPO).as_posix())
        if d.get("pool"):
            pool.ensure(d["languages"], int(d["pool"]), levels=books.get("schedule") in ("ordered", "levels"),
                        fresh=bool(d.get("fresh")))
            pools.add((int(d["pool"]), bool(d.get("fresh"))))
    files = tracked("nsm", "training")
    files.extend(sorted(access))
    files.extend(tracked("bench/books/*.tsv"))    # final cognition checks, including no-books runs
    files.extend(tracked(*BENCH))    # the cases training.bench asks, here or on the machine (`bench`)
    if book_files:
        missing = book_files.difference(tracked("civilization_books", include_new=False))
        if missing:
            raise ValueError(f"book files missing from Git: {sorted(missing)[:3]}")
        files.extend(sorted(book_files))
    if any(run.get("command") for run in runs):
        files += tracked(*EXTRA)                 # what a command run may start, and the results it skips
    files += [p.relative_to(REPO).as_posix() for p in (REPO / "training" / "tokenizers").rglob("*")
              if p.is_file()]                    # a tokenizer made here but not yet committed too
    files += [p.relative_to(REPO).as_posix() for k, fresh in sorted(pools) for p in pool.folder(version, k, fresh).rglob("*")
              if p.is_file()]                    # a pool, drawn here once, so a machine never draws one
    files += ["datasets/stats.json"]
    files += [p for p in tracked("datasets") if p.split("/")[1] in langs and not p.endswith("sample.yaml")]
    git = common.git()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz", compresslevel=6) as tar:
        for name in sorted(set(files)):
            tar.add(REPO / name, arcname=name, recursive=False)
        blob = json.dumps(git, ensure_ascii=False).encode()
        info = tarfile.TarInfo("git.json")
        info.size, info.mtime = len(blob), int(time.time())
        tar.addfile(info, io.BytesIO(blob))
    return out


Route = tuple[str, int]
LOST = 255                          # ssh's exit code when the connection, not the command, failed


class Ssh:
    """One machine's ssh: `run` a command, `send` a file or a tar, `fetch` paths as a tar.

    It knows the machine's routes, best first (`endpoints`): its own port 22, then
    vast.ai's proxy. A command whose connection fails is tried the next way. A fetch
    that one way keeps dropping goes on the next way from where it stopped, and that
    way becomes the first; `say` is told. The hosts' keys go to `known_hosts`, a file
    of the launch: os.devnull is no such file on Windows, where ssh writes `nul` into
    the working directory instead."""

    def __init__(self, routes: list[Route], key: str, known_hosts: Path, say=None):
        if not routes:
            raise ValueError("no route to the machine")
        self.routes = [(host, int(port)) for host, port in routes]
        self.key = os.path.expanduser(key)
        self.known_hosts = Path(known_hosts)
        self.say = say or (lambda text: None)

    @property
    def host(self) -> str:
        return self.routes[0][0]

    @property
    def port(self) -> int:
        return self.routes[0][1]

    def args(self, route: Route) -> list[str]:
        """The ssh command for one route, without the remote command."""
        host, port = route
        # Quoted only when it must be: Windows passes the quotes of an argument without a space
        # escaped (\"), and Git's ssh then stops at "invalid quotes" before it connects.
        known = self.known_hosts.as_posix()
        known = f'"{known}"' if any(c.isspace() for c in known) else known
        return ["ssh", "-p", str(port), "-i", self.key,
                "-o", "StrictHostKeyChecking=no", "-o", f"UserKnownHostsFile={known}",
                "-o", "LogLevel=ERROR", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4", f"root@{host}"]

    def run(self, command: str, timeout: float = 60, data: bytes | None = None) -> str:
        errors = []
        for host, port in list(self.routes):
            done = subprocess.run([*self.args((host, port)), command], input=data, capture_output=True,
                                  timeout=timeout)
            if done.returncode == 0:
                return done.stdout.decode(errors="replace")
            errors.append(f"{host}:{port}: {done.stderr.decode(errors='replace').strip()[-300:]}")
            if done.returncode != LOST:
                break                              # the command failed: another way would fail it too
        raise OSError(f"ssh `{command[:60]}`: " + "; ".join(errors))

    def ok(self) -> bool:
        try:
            return self.run("echo ok", timeout=25).strip() == "ok"
        except (OSError, subprocess.TimeoutExpired):
            return False

    def send_tar(self, archive: Path, into: str = REMOTE, timeout: float = 900, streams: int = 8) -> None:
        """Unpack a .tar.gz on the machine. It travels as `streams` parts at once: one ssh
        stream to a far host crawls (30 MB took over ten minutes to Japan, eleven seconds
        to Czechia), and several streams share the link as one cannot."""
        blob = archive.read_bytes()
        n = max(1, min(streams, len(blob) // (1 << 20)))
        size = -(-len(blob) // n)
        tmp = f"/workspace/.up-{archive.stem.replace('.', '-')}"
        self.run(f"rm -rf {tmp} && mkdir -p {tmp} {into}")

        def part(i: int) -> None:
            for attempt in range(3):
                try:
                    self.run(f"cat > {tmp}/{i:03d}", timeout=timeout, data=blob[i * size:(i + 1) * size])
                    return
                except (OSError, subprocess.TimeoutExpired):
                    if attempt == 2:
                        raise
                    time.sleep(1 + 2 * attempt)    # sshd turns away too many new connections at once
        with ThreadPoolExecutor(n) as pool:
            list(pool.map(part, range(n)))
        self.run(f"cat {tmp}/* | tar xzf - -C {into} && rm -rf {tmp}", timeout=timeout)

    def rungs(self, n: int) -> list[tuple[Route, int]]:
        """The ways a fetch of `n` parts tries in turn, with how many parts travel at once:
        every route with all of them, then the last route one part at a time."""
        ways = [(route, n) for route in self.routes]
        return (ways + [(self.routes[-1], 1)]) if n > 1 else ways

    def fetch(self, paths: list[str], into: Path, base: str = REMOTE, timeout: float = 1800,
              streams: int = 8) -> int:
        """The paths (relative to `base`, those that exist) unpacked under `into`; bytes read.
        The machine packs them into one tar first, which then comes in `streams` byte ranges
        at once. The ranges that did not come are asked for again the next way (`rungs`):
        launch 2026-12-17_123242 had a machine whose own port dropped every transfer for
        40 minutes while vast.ai's proxy brought the same files in one stream."""
        quoted = " ".join(f"'{p}'" for p in paths)
        tmp = "/workspace/.down.tar"
        size = int(self.run(f"cd {base} && tar cf {tmp} $(for p in {quoted}; do [ -e \"$p\" ] && echo \"$p\"; done) "
                            f"2>/dev/null; stat -c %s {tmp} 2>/dev/null || echo 0", timeout=timeout).strip() or 0)
        if size == 0:                              # nothing there: tar made no file
            self.run(f"rm -f {tmp}")
            return 0
        n = max(1, min(streams, size // (1 << 20)))
        chunk = -(-size // n)
        parts: dict[int, bytes] = {}
        errors: dict[int, str] = {}

        def part(route: Route, i: int) -> None:
            command = f"tail -c +{i * chunk + 1} {tmp} | head -c {chunk}"
            for attempt in range(3):
                try:
                    done = subprocess.run([*self.args(route), command], capture_output=True, timeout=timeout)
                except subprocess.TimeoutExpired:
                    errors[i] = f"no part in {timeout:.0f} s"
                    continue
                if done.returncode == 0 and len(done.stdout) == min(chunk, size - i * chunk):
                    parts[i] = done.stdout
                    return
                errors[i] = done.stderr.decode(errors="replace").strip()[-300:] or f"exit {done.returncode}"
                time.sleep(1 + 2 * attempt)

        first, why = self.routes[0], ""
        for route, width in self.rungs(n):
            missing = [i for i in range(n) if i not in parts]
            with ThreadPoolExecutor(width) as pool:
                list(pool.map(lambda i: part(route, i), missing))
            if len(parts) == n:
                break
            why = why or next(errors[i] for i in range(n) if i not in parts)
        else:
            raise OSError(f"fetch: {n - len(parts)} of {n} parts did not come, every way tried: "
                          + "; ".join(f"part {i}: {e}" for i, e in sorted(errors.items()) if i not in parts))
        if route != first:                         # the next fetches, and commands, go this way first
            self.routes = [route, *(r for r in self.routes if r != route)]
            self.say(f"ssh {first[0]}:{first[1]} dropped the transfer ({why[:120]}): "
                     f"through {route[0]}:{route[1]} from now on")
        blob = b"".join(parts[i] for i in range(n))
        self.run(f"rm -f {tmp}")
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:") as tar:
            for member in tar:
                if member.isfile() or member.isdir():
                    tar.extract(member, into, filter="data")
        return size


def endpoints(instance: dict, first: str | None = None) -> list[Route]:
    """Where ssh reaches an instance, best first: its own port 22 when it has one, then
    vast's proxy, which is slower but took files home when the own port dropped them.
    `first` ("host:port"), a route that worked before, goes first."""
    found: list[Route] = []
    direct = (instance.get("ports") or {}).get("22/tcp")
    if direct and instance.get("public_ipaddr"):
        found.append((instance["public_ipaddr"].strip(), int(direct[0]["HostPort"])))
    if instance.get("ssh_host") and instance.get("ssh_port"):
        proxy = (instance["ssh_host"].strip(), int(instance["ssh_port"]))
        if proxy not in found:
            found.append(proxy)
    found.sort(key=lambda r: f"{r[0]}:{r[1]}" != first)
    return found

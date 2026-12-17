"""The code sent to a machine, and ssh to it: commands, and files both ways as tar streams.

The repository is private, so a machine does not clone it: it gets the
working tree's own files (what git tracks under nsm/ and training/, the
tokenizers and the dataset files the runs read; experiments/ too when a
run is a command), with git.json saying which commit and diff they are,
as run.json records at home.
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


def tracked(*paths: str) -> list[str]:
    """The files git keeps, or would keep (new files not yet added, not those it ignores)."""
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *paths],
                         cwd=REPO, capture_output=True,
                         check=True).stdout.decode()
    return [p for p in out.split("\0") if p and not p.startswith(SKIP) and (REPO / p).is_file()]


def package(langs: set[str], out: Path, runs: list[dict] = ()) -> Path:
    """code.tar.gz: the files a run needs, as they are in the working tree. The runs'
    tokenizers are made here first if they are missing, so a machine never trains one
    and a run there reads exactly the tokenizer a run here would."""
    import tomllib
    from training import tokenizer
    version = common.stats()["version"]
    for run in runs:
        if run.get("command"):
            continue
        d = tomllib.loads((REPO / run["config"]).read_text(encoding="utf-8"))["data"]
        tokenizer.ensure(d["vocab"], version, d.get("names", True))
    files = tracked("nsm", "training")
    if any(run.get("command") for run in runs):
        files += tracked(*EXTRA)                 # what a command run may start, and the results it skips
    files += [p.relative_to(REPO).as_posix() for p in (REPO / "training" / "tokenizers").rglob("*")
              if p.is_file()]                    # a tokenizer made here but not yet committed too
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


class Ssh:
    """One machine's ssh: `run` a command, `send` a file or a tar, `fetch` paths as a tar."""

    def __init__(self, host: str, port: int, key: str):
        self.host, self.port = host, port
        self.base = ["ssh", "-p", str(port), "-i", os.path.expanduser(key),
                     "-o", "StrictHostKeyChecking=no", "-o", f"UserKnownHostsFile={os.devnull}",
                     "-o", "LogLevel=ERROR", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                     "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4", f"root@{host}"]

    def run(self, command: str, timeout: float = 60, data: bytes | None = None) -> str:
        done = subprocess.run([*self.base, command], input=data, capture_output=True, timeout=timeout)
        if done.returncode != 0:
            raise OSError(f"ssh {self.host}:{self.port} `{command[:60]}`: "
                          f"{done.stderr.decode(errors='replace').strip()[-300:]}")
        return done.stdout.decode(errors="replace")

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

    def fetch(self, paths: list[str], into: Path, base: str = REMOTE, timeout: float = 1800,
              streams: int = 8) -> int:
        """The paths (relative to `base`, those that exist) unpacked under `into`; bytes read.
        The machine packs them into one tar first, which then comes in `streams` byte ranges at once."""
        quoted = " ".join(f"'{p}'" for p in paths)
        tmp = "/workspace/.down.tar"
        size = int(self.run(f"cd {base} && tar cf {tmp} $(for p in {quoted}; do [ -e \"$p\" ] && echo \"$p\"; done) "
                            f"2>/dev/null; stat -c %s {tmp} 2>/dev/null || echo 0", timeout=timeout).strip() or 0)
        if size == 0:                              # nothing there: tar made no file
            self.run(f"rm -f {tmp}")
            return 0
        n = max(1, min(streams, size // (1 << 20)))
        chunk = -(-size // n)

        def part(i: int) -> bytes:
            command = f"tail -c +{i * chunk + 1} {tmp} | head -c {chunk}"
            for attempt in range(3):
                done = subprocess.run([*self.base, command], capture_output=True, timeout=timeout)
                if done.returncode == 0 and len(done.stdout) == min(chunk, size - i * chunk):
                    return done.stdout
                time.sleep(1 + 2 * attempt)
            raise OSError(f"fetch part {i}: {done.stderr.decode(errors='replace')[-300:]}")
        with ThreadPoolExecutor(n) as pool:
            blob = b"".join(pool.map(part, range(n)))
        self.run(f"rm -f {tmp}")
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:") as tar:
            for member in tar:
                if member.isfile() or member.isdir():
                    tar.extract(member, into, filter="data")
        return size


def endpoint(instance: dict) -> tuple[str, int] | None:
    """Where ssh reaches an instance: its own port 22 when it has one, else vast's proxy."""
    ports = instance.get("ports") or {}
    direct = ports.get("22/tcp")
    if direct and instance.get("public_ipaddr"):
        return instance["public_ipaddr"].strip(), int(direct[0]["HostPort"])
    if instance.get("ssh_host") and instance.get("ssh_port"):
        return instance["ssh_host"], int(instance["ssh_port"])
    return None

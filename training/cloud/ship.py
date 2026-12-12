"""The code sent to a machine, and ssh to it: commands, and files both ways as tar streams.

The repository is private, so a machine does not clone it: it gets the
working tree's own files (what git tracks under nsm/ and training/, the
tokenizers and the dataset files the runs read), with git.json saying
which commit and diff they are, as run.json records at home.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path

from training import common
from training.common import REPO

REMOTE = "/workspace/nsm"           # the code's folder on a machine
SKIP = ("training/runs/", "training/paper/", "training/checkpoints/")


def tracked(*paths: str) -> list[str]:
    """The files git keeps, or would keep (new files not yet added, not those it ignores)."""
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *paths],
                         cwd=REPO, capture_output=True,
                         check=True).stdout.decode()
    return [p for p in out.split("\0") if p and not p.startswith(SKIP) and (REPO / p).is_file()]


def package(langs: set[str], out: Path) -> Path:
    """code.tar.gz: the files a run needs, as they are in the working tree."""
    files = tracked("nsm", "training")
    files += [p.relative_to(REPO).as_posix() for p in (REPO / "training" / "tokenizers").rglob("*")
              if p.is_file()]                    # a tokenizer made here but not yet committed too
    files += ["datasets/stats.json"]
    files += [p for p in tracked("datasets") if p.split("/")[1] in langs]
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

    def send_tar(self, archive: Path, into: str = REMOTE, timeout: float = 900) -> None:
        with archive.open("rb") as f:
            done = subprocess.run([*self.base, f"mkdir -p {into} && tar xzf - -C {into}"],
                                  stdin=f, capture_output=True, timeout=timeout)
        if done.returncode != 0:
            raise OSError(f"sending {archive.name}: {done.stderr.decode(errors='replace')[-300:]}")

    def fetch(self, paths: list[str], into: Path, base: str = REMOTE, timeout: float = 900) -> int:
        """The paths (relative to `base`, those that exist) unpacked under `into`; bytes read."""
        quoted = " ".join(f"'{p}'" for p in paths)
        command = f"cd {base} && tar cf - $(for p in {quoted}; do [ -e \"$p\" ] && echo \"$p\"; done)"
        proc = subprocess.Popen([*self.base, command], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        counted = Counted(proc.stdout)
        try:
            with tarfile.open(fileobj=counted, mode="r|") as tar:
                for member in tar:
                    if member.isfile() or member.isdir():
                        tar.extract(member, into, filter="data")
        except tarfile.ReadError:
            pass                                    # nothing to send: an empty stream
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise OSError("fetch timed out") from None
        if proc.returncode not in (0, None):
            raise OSError(f"fetch: {proc.stderr.read().decode(errors='replace')[-300:]}")
        return counted.n


class Counted(io.RawIOBase):
    def __init__(self, raw):
        self.raw, self.n = raw, 0

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        chunk = self.raw.read(len(b))
        self.n += len(chunk)
        b[:len(chunk)] = chunk
        return len(chunk)


def endpoint(instance: dict) -> tuple[str, int] | None:
    """Where ssh reaches an instance: its own port 22 when it has one, else vast's proxy."""
    ports = instance.get("ports") or {}
    direct = ports.get("22/tcp")
    if direct and instance.get("public_ipaddr"):
        return instance["public_ipaddr"].strip(), int(direct[0]["HostPort"])
    if instance.get("ssh_host") and instance.get("ssh_port"):
        return instance["ssh_host"], int(instance["ssh_port"])
    return None

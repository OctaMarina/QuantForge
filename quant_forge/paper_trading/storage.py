"""Durable files of a run directory: exclusive ownership, checkpoint generations and the append-only logs.

A run directory is the whole record of one paper experiment::

    run.lock                     who owns the directory (an advisory lock held by the owning process, see RunLock)
    config.json, config.sha256   the resolved configuration (written once, by ``init`` / the first checkpoint)
    inputs.jsonl                 every input the engine was given, fsynced before it is processed (append-only)
    journal.jsonl                every decision, order, fill, snapshot and warning (append-only)
    errors.jsonl                 inputs whose processing raised (append-only; survives recovery)
    status.json, heartbeat.json  what `status` prints (not part of the state)
    checkpoints/
        CURRENT                  pointer to the committed generation
        gen-00000041/            the previous generation (kept as a fallback)
        gen-00000042/            MANIFEST.json, state.json, streams/*.parquet, runners/*.parquet, ledger.parquet

**Ownership.**  :class:`RunLock` is a ``flock`` on ``run.lock``: the kernel grants it to one open file description
and takes it back when the process dies, however it dies.  There is no check-then-write window, a process id that
was reused cannot be mistaken for the owner, and a stale file is not a lock.  Everything that changes a run
directory - recovery (which cuts the journal back), the service, ``init``, ``replay`` - takes it first and keeps it
until it is done.

**Checkpoints.**  A checkpoint is several files that only make sense together (bar buffers, the strategies' aligned
arrays, the virtual ledger, and the state with its input and journal counters).  Replacing them one by one - each
replacement atomic - leaves, after a crash in between, new arrays next to old counters.  :class:`CheckpointStore`
therefore writes a generation into its own directory, makes it durable (``fsync`` of every file and directory),
renames the directory into place and only then replaces the ``CURRENT`` pointer.  Recovery reads the pointer and
loads that generation and nothing else; a generation the pointer never named is debris and is removed by the next
checkpoint.  Every file of a generation is listed in its manifest with size and sha256; a generation that fails
verification is refused, and the previous one (kept for this purpose) is used with the input log - loudly; the damaged
one is set aside as ``gen-XXXXXXXX.damaged``.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import socket
import time
import traceback
from pathlib import Path

import pandas as pd

try:                                     # POSIX advisory locks
    import fcntl
except ImportError:                      # pragma: no cover - the service is supported on POSIX systems only
    fcntl = None

__all__ = ["RunLock", "RunLocked", "CheckpointStore", "CheckpointError", "checkpoint_dir", "fsync_dir",
           "write_atomic", "trim_jsonl", "count_jsonl", "append_jsonl", "ERRORS_FILE", "error_record",
           "read_errors"]

ERRORS_FILE = "errors.jsonl"
MANIFEST = "MANIFEST.json"
CHECKPOINT_FORMAT = "quantforge-paper-checkpoint-v1"


class RunLocked(RuntimeError):
    """Another process owns the run directory."""


class CheckpointError(RuntimeError):
    """No complete, committed checkpoint can be loaded (or the logs do not cover the one that exists)."""


# ====================================================================================================== small helpers
def fsync_dir(path) -> None:
    """Make the directory entries of ``path`` durable (a rename is not on disk until its directory is)."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_file(path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_atomic(path, text: str, *, durable: bool = True) -> None:
    """Replace ``path`` by ``text``: readers see the old or the new content, never a part of either."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        fh.write(text)
        if durable:
            fh.flush()
            os.fsync(fh.fileno())
    os.replace(tmp, path)
    if durable:
        fsync_dir(path.parent)


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ====================================================================================================== append-only logs
def _complete(line: bytes) -> bool:
    if not line.endswith(b"\n"):
        return False
    try:
        json.loads(line)
        return True
    except ValueError:
        return False


def _good_tail(p: Path, size: int) -> int:
    """Length of ``p`` up to the end of its last complete, parseable record (only the tail is read)."""
    with open(p, "rb") as fh:
        buf, pos = b"", size
        while pos > 0:
            step = min(1 << 16, pos)
            pos -= step
            fh.seek(pos)
            buf = fh.read(step) + buf
            end = buf.rfind(b"\n")                        # end of the last terminated line
            if end < 0:
                continue                                  # no newline yet: the (torn) last line is longer
            start = buf.rfind(b"\n", 0, end)              # end of the line before it
            if start < 0 and pos > 0:
                continue                                  # the last terminated line starts further back
            try:
                json.loads(buf[start + 1:end])
                return pos + end + 1
            except ValueError:                            # terminated but not JSON (a garbage write): drop it too
                return pos + start + 1
    return 0


def trim_jsonl(path, keep: int | None = None) -> int:
    """Cut a JSON-lines log back **in place** to its complete records (a crash can only tear the last line of an
    append-only file) and, with ``keep``, to its first ``keep`` records.  Returns the number of records left.

    The file is truncated, never replaced: its identity stays and nothing is copied; without ``keep`` only the tail
    is parsed."""
    p = Path(path)
    if not p.exists():
        return 0
    size = p.stat().st_size
    if keep is None:
        good = _good_tail(p, size) if size else 0
        n = None
    else:
        n, good = 0, 0
        with open(p, "rb") as fh:
            for line in fh:
                if n >= keep or not _complete(line):
                    break
                n += 1
                good += len(line)
    if good != size:
        with open(p, "r+b") as fh:
            fh.truncate(good)
            fh.flush()
            os.fsync(fh.fileno())
    return count_jsonl(p) if n is None else n


def count_jsonl(path) -> int:
    """Complete (newline-terminated) lines of a log, without parsing them."""
    p = Path(path)
    if not p.exists():
        return 0
    n = 0
    with open(p, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                return n
            n += chunk.count(b"\n")


def append_jsonl(path, record: dict) -> None:
    """Append one durable record (used for the rare, important ones: processing failures)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as fh:
        fh.write(json.dumps(record, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def error_record(exc: BaseException, *, input_index: int | None = None, event: dict | None = None,
                 during: str = "service") -> dict:
    """What is kept about an input whose processing raised."""
    return {"utc": str(pd.Timestamp.now(tz="UTC")), "pid": os.getpid(), "during": during,
            "input_index": input_index, "input": event, "error": f"{type(exc).__name__}: {exc}"[:1000],
            "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-8000:]}


def read_errors(state_dir) -> list[dict]:
    p = Path(state_dir) / ERRORS_FILE
    if not p.exists():
        return []
    out = []
    with open(p) as fh:
        for line in fh:
            try:
                out.append(json.loads(line))
            except ValueError:
                break
    return out


# ====================================================================================================== ownership
_HELD: dict[str, list] = {}              # realpath of a directory this process owns -> [file descriptor, holders]


class RunLock:
    """Exclusive ownership of a run directory for as long as this object (or the process) holds it.

        with RunLock(state_dir, purpose="run"):          # raises RunLocked if another process owns it
            ...recover, run, checkpoint...

    The lock is a ``flock`` on ``<state_dir>/run.lock``.  Acquiring it never changes anything an owner wrote; the
    file is kept (never unlinked) and only says who took the lock last, which `status` shows when the lock is
    actually held.  Inside one process the lock is re-entrant, so a command can hold it around recovery and the
    service loop, each of which asks for it as well."""

    NAME = "run.lock"

    def __init__(self, state_dir, purpose: str = "run"):
        self.dir = Path(state_dir)
        self.path = self.dir / self.NAME
        self.purpose = purpose
        self._n = 0
        self._key: str | None = None

    @property
    def held(self) -> bool:
        return self._n > 0

    def acquire(self, *, retries: int = 6, wait: float = 0.05) -> "RunLock":
        if fcntl is None:                                 # pragma: no cover
            raise RuntimeError("the paper service needs POSIX file locks (fcntl.flock)")
        self.dir.mkdir(parents=True, exist_ok=True)
        key = os.path.realpath(self.dir)
        rec = _HELD.get(key)
        if rec is None:
            fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o644)
            for attempt in range(retries + 1):
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                        os.close(fd)
                        raise
                    if attempt == retries:                # (a `status` probe holds it for microseconds: retry first)
                        who = self._read(fd)
                        os.close(fd)
                        raise RunLocked(f"{self.dir} is already being run by process {who.get('pid', '?')} "
                                        f"({who.get('purpose', '?')} since {who.get('since', '?')} on "
                                        f"{who.get('host', '?')}); nothing was changed") from None
                    time.sleep(wait)
            os.ftruncate(fd, 0)
            os.pwrite(fd, json.dumps({"pid": os.getpid(), "purpose": self.purpose, "host": socket.gethostname(),
                                      "since": str(pd.Timestamp.now(tz="UTC").floor("s"))}).encode(), 0)
            os.fsync(fd)
            rec = _HELD[key] = [fd, 0]
        rec[1] += 1
        self._n += 1
        self._key = key
        return self

    def release(self) -> None:
        if self._n == 0:
            return
        self._n -= 1
        rec = _HELD.get(self._key)
        if rec is None:
            return
        rec[1] -= 1
        if rec[1] <= 0:
            del _HELD[self._key]
            try:
                fcntl.flock(rec[0], fcntl.LOCK_UN)
            finally:
                os.close(rec[0])

    def __enter__(self) -> "RunLock":
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()

    @staticmethod
    def _read(fd) -> dict:
        try:
            raw = os.pread(fd, 4096, 0).decode(errors="replace").strip()
            if raw.isdigit():                             # a pid file of the first service version
                return {"pid": int(raw)}
            return json.loads(raw) if raw else {}
        except (OSError, ValueError):
            return {}

    @classmethod
    def owner(cls, state_dir) -> dict | None:
        """Who holds the lock of ``state_dir`` right now (``None``: nobody) - a probe that takes nothing."""
        path = Path(state_dir) / cls.NAME
        if fcntl is None or not path.exists():
            return None
        key = os.path.realpath(state_dir)
        if key in _HELD:
            return cls._read(_HELD[key][0])
        fd = os.open(str(path), os.O_RDONLY)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except OSError:
                return cls._read(fd) or {"pid": "?"}
            fcntl.flock(fd, fcntl.LOCK_UN)
            return None
        finally:
            os.close(fd)


# ====================================================================================================== checkpoints
def checkpoint_dir(state_dir) -> Path | None:
    """The directory that holds the committed checkpoint of ``state_dir`` (``state.json``, ``ledger.parquet``,
    ``streams/``, ``runners/``): the committed generation, or ``state_dir`` itself for a directory written before
    generations existed; ``None`` when there is no checkpoint."""
    return CheckpointStore(state_dir).committed()


class CheckpointStore:
    """Generations of a run's checkpoint (see the module docstring for the protocol)."""

    DIR, POINTER, PREFIX = "checkpoints", "CURRENT", "gen-"
    LEGACY = ("state.json", "ledger.parquet", "streams", "runners")

    def __init__(self, state_dir, keep: int = 2):
        self.state = Path(state_dir)
        self.root = self.state / self.DIR
        self.keep = max(int(keep), 1)

    # ---------------------------------------------------------------- reading
    def _name(self, number: int) -> str:
        return f"{self.PREFIX}{number:08d}"

    def _number(self, path: Path) -> int | None:
        s = path.name[len(self.PREFIX):]
        return int(s) if path.name.startswith(self.PREFIX) and s.isdigit() else None

    def pointer(self) -> dict | None:
        p = self.root / self.POINTER
        try:
            d = json.loads(p.read_text())
            return d if isinstance(d, dict) and "dir" in d and "generation" in d else None
        except (OSError, ValueError):
            return None

    def has_legacy(self) -> bool:
        return (self.state / "state.json").exists()

    def generations(self) -> list[Path]:
        """Published-looking generation directories, oldest first (temporary ones excluded)."""
        if not self.root.is_dir():
            return []
        return sorted((p for p in self.root.iterdir() if p.is_dir() and self._number(p) is not None),
                      key=self._number)

    def committed(self) -> Path | None:
        """The generation the pointer names (``state_dir`` itself for the pre-generation layout)."""
        ptr = self.pointer()
        if ptr is not None:
            return self.root / ptr["dir"]
        return self.state if self.has_legacy() else None

    def verify(self, gen: Path, manifest_sha256: str | None = None) -> list[str]:
        """Problems of a generation directory (empty = every file of its manifest is there, with its size and
        sha256; with ``manifest_sha256`` the manifest itself is the one the pointer named)."""
        gen = Path(gen)
        try:
            man = json.loads((gen / MANIFEST).read_text())
        except (OSError, ValueError) as exc:
            return [f"{gen.name}: manifest unreadable ({type(exc).__name__})"]
        if manifest_sha256 and _sha256(gen / MANIFEST) != manifest_sha256:
            return [f"{gen.name}/{MANIFEST}: sha256 differs from the one the pointer recorded"]
        if man.get("format") != CHECKPOINT_FORMAT:
            return [f"{gen.name}: unknown checkpoint format {man.get('format')!r}"]
        out = []
        for rel, meta in man.get("files", {}).items():
            f = gen / rel
            if not f.is_file():
                out.append(f"{gen.name}/{rel}: missing")
            elif f.stat().st_size != meta["size"]:
                out.append(f"{gen.name}/{rel}: size {f.stat().st_size}, the manifest says {meta['size']}")
            elif _sha256(f) != meta["sha256"]:
                out.append(f"{gen.name}/{rel}: sha256 differs from the manifest")
        return out

    def resolve(self) -> tuple[Path, dict]:
        """``(directory to load, info)``: the committed generation if it verifies; otherwise the newest older one
        that does (``info["fallback_from"]`` and ``info["problems"]`` say what was wrong).  Raises
        :class:`CheckpointError` when nothing complete exists."""
        ptr = self.pointer()
        if ptr is None:
            if self.has_legacy():
                return self.state, {"layout": "legacy", "generation": None}
            raise CheckpointError(f"{self.state}: no committed checkpoint (was the run initialised?)")
        cur = self.root / ptr["dir"]
        problems = self.verify(cur, ptr.get("manifest_sha256"))
        if not problems:
            return cur, {"layout": "generations", "generation": int(ptr["generation"])}
        for g in reversed(self.generations()):
            if self._number(g) < int(ptr["generation"]) and not self.verify(g):
                return g, {"layout": "generations", "generation": self._number(g), "fallback_from": cur.name,
                           "problems": problems}
        raise CheckpointError(f"{self.state}: no complete checkpoint generation (the committed one, {cur.name}: "
                              f"{'; '.join(problems[:3])})")

    def quarantine(self, damaged: Path, fallback: Path) -> Path:
        """After a fallback: set the damaged generation aside (kept for inspection under ``<name>.damaged``, never
        loaded or counted again) and point ``CURRENT`` at the generation that was loaded, so the next checkpoint
        continues from a pointer that names a complete generation and keeps that one as its fallback."""
        damaged, fallback = Path(damaged), Path(fallback)
        aside = damaged.with_name(damaged.name + ".damaged")
        if damaged.exists():
            if aside.exists():
                shutil.rmtree(aside, ignore_errors=True)
            os.rename(damaged, aside)
        ptr = self.root / (self.POINTER + ".tmp")
        with open(ptr, "w") as fh:
            fh.write(json.dumps({"generation": self._number(fallback), "dir": fallback.name,
                                 "manifest_sha256": _sha256(fallback / MANIFEST)}))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(ptr, self.root / self.POINTER)
        fsync_dir(self.root)
        return aside

    # ---------------------------------------------------------------- writing
    def begin(self) -> tuple[int, Path]:
        """``(generation number, empty temporary directory)`` for the next checkpoint.  Debris of a checkpoint that
        was never committed (a temporary directory, a generation newer than the pointer) is removed first."""
        self.root.mkdir(parents=True, exist_ok=True)
        ptr = self.pointer()
        last = int(ptr["generation"]) if ptr is not None else 0
        for p in list(self.root.iterdir()):
            n = self._number(p) if p.is_dir() else None
            if p.name.endswith(".tmp") or (n is not None and n > last):
                shutil.rmtree(p) if p.is_dir() else p.unlink()
        number = last + 1
        tmp = self.root / (self._name(number) + ".tmp")
        tmp.mkdir()
        return number, tmp

    def commit(self, tmp: Path, number: int, meta: dict | None = None) -> Path:
        """Make ``tmp`` durable, publish it as generation ``number`` and point ``CURRENT`` at it."""
        tmp = Path(tmp)
        files = {}
        for f in sorted(p for p in tmp.rglob("*") if p.is_file()):
            _fsync_file(f)
            files[f.relative_to(tmp).as_posix()] = {"size": f.stat().st_size, "sha256": _sha256(f)}
        man = {"format": CHECKPOINT_FORMAT, "generation": number, "created_utc": str(pd.Timestamp.now(tz="UTC")),
               **(meta or {}), "files": files}
        with open(tmp / MANIFEST, "w") as fh:
            fh.write(json.dumps(man, indent=1, default=str))
            fh.flush()
            os.fsync(fh.fileno())
        for d in sorted((p for p in tmp.rglob("*") if p.is_dir()), reverse=True):
            fsync_dir(d)
        fsync_dir(tmp)
        final = self.root / self._name(number)
        os.rename(tmp, final)                             # the generation exists as a whole or not at all
        fsync_dir(self.root)
        ptr = self.root / (self.POINTER + ".tmp")
        with open(ptr, "w") as fh:
            fh.write(json.dumps({"generation": number, "dir": final.name,
                                 "manifest_sha256": _sha256(final / MANIFEST)}))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(ptr, self.root / self.POINTER)         # the commit point
        fsync_dir(self.root)
        self._after_commit(number)
        return final

    def _after_commit(self, number: int) -> None:
        """Keep the newest ``keep`` generations; retire the files of the pre-generation layout."""
        for g in self.generations():
            if self._number(g) <= number - self.keep:
                shutil.rmtree(g, ignore_errors=True)
        old = [self.state / n for n in self.LEGACY if (self.state / n).exists()]
        if old:
            dest = self.root / "legacy"
            dest.mkdir(exist_ok=True)
            for p in old:
                target = dest / p.name
                if target.exists():
                    shutil.rmtree(target) if target.is_dir() else target.unlink()
                os.rename(p, target)
            fsync_dir(self.state)

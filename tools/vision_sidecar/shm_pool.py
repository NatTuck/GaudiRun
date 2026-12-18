"""Zero-copy /dev/shm BF16 span allocator with orphan/TTL auto-reclamation (0-leak).

Each encoded image or video frame span `[M, 5120]` BF16 is written to an atomic
file under `/dev/shm/g2m_vis_<pid>_<seq>.bin` so all 4 or 8 g2m_server worker
ranks mmap it read-only with ZERO byte copies over RPC.

Leak-prevention invariants:
  1. Startup sweep reclaims any `/dev/shm/g2m_vis_<dead_pid>_*.bin` left behind
     by a previously SIGKILL'd sidecar.
  2. Periodic TTL sweep reclaims any span owned by this sidecar older than
     `ttl_sec` (default 120s) whose client crashed or timed out before `/release`.
  3. Total live `/dev/shm` bytes are strictly capped (`max_total_bytes`, default
     2 GiB) with emergency oldest-expired eviction + fail-closed rejection.
  4. `cleanup_all()` unlinks every live file on normal exit / SIGINT / SIGTERM.
"""
from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

_SHM_DIR = Path("/dev/shm")
_SHM_PREFIX = "g2m_vis_"
_SHM_RE = re.compile(r"^g2m_vis_(\d+)_(\d+)\.bin$")


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if Path(f"/proc/{pid}").exists():
        # Check zombie state too
        try:
            st = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
            rp = st.rfind(")")
            if rp > 0 and rp + 2 < len(st) and st[rp + 2] == "Z":
                return False
        except OSError:
            pass
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@dataclass
class ShmLease:
    path: str
    n_bytes: int
    created_mono: float


class ShmSpanPool:
    def __init__(self, shm_dir: str | Path = _SHM_DIR, ttl_sec: float = 600.0,
                 max_total_bytes: int = 2 * 1024 * 1024 * 1024):
        self.shm_dir = Path(shm_dir)
        self.ttl_sec = max(5.0, float(ttl_sec))
        self.max_total_bytes = max(64 * 1024 * 1024, int(max_total_bytes))
        self.pid = os.getpid()
        self._lock = threading.Lock()
        self._seq = 0
        self._active: dict[str, ShmLease] = {}
        self._active_bytes = 0
        self.orphans_reclaimed = 0
        self.ttl_reclaimed = 0
        self.reclaim_orphans(sweep_own_untracked=True)

    def reclaim_orphans(self, sweep_own_untracked: bool = False) -> int:
        """Unlinks `/dev/shm/g2m_vis_<dead_pid>_*.bin` files from dead sidecars
        and expired files owned by this sidecar.
        """
        reclaimed = 0
        now = time.monotonic()

        # 1. Reclaim expired leases owned by this process
        with self._lock:
            expired = [p for p, lease in self._active.items() if (now - lease.created_mono) >= self.ttl_sec]
            for p in expired:
                lease = self._active.pop(p)
                self._active_bytes = max(0, self._active_bytes - lease.n_bytes)
                try:
                    os.unlink(p)
                except FileNotFoundError:
                    pass
                except OSError:
                    pass
                self.ttl_reclaimed += 1
                reclaimed += 1

        # 2. Scan /dev/shm for dead-PID orphans
        try:
            entries = list(self.shm_dir.iterdir())
        except OSError:
            return reclaimed
        for ent in entries:
            m = _SHM_RE.match(ent.name)
            if not m:
                continue
            owner_pid = int(m.group(1))
            if owner_pid == self.pid:
                if not sweep_own_untracked:
                    continue
                full = str(ent)
                with self._lock:
                    tracked = full in self._active
                if not tracked:
                    try:
                        os.unlink(full)
                        self.orphans_reclaimed += 1
                        reclaimed += 1
                    except OSError:
                        pass
                continue
            if not _pid_alive(owner_pid):
                try:
                    os.unlink(ent)
                    self.orphans_reclaimed += 1
                    reclaimed += 1
                except FileNotFoundError:
                    pass
                except OSError:
                    pass
        return reclaimed

    def write_span(self, raw_bf16_bytes: bytes | memoryview) -> Tuple[str, int]:
        """Atomically writes raw BF16 bytes into a tracked `/dev/shm/g2m_vis_*` file.

        Reserves both the path lease and byte budget under `_lock` BEFORE creating/renaming
        the file so concurrent writers and the TTL/orphan reaper can never race or double-spend.
        """
        n_bytes = len(raw_bf16_bytes)
        if n_bytes <= 0:
            raise ValueError("Empty span bytes")

        self.reclaim_orphans(sweep_own_untracked=False)
        with self._lock:
            if self._active_bytes + n_bytes > self.max_total_bytes:
                raise MemoryError(
                    f"ShmSpanPool cap exceeded: active={self._active_bytes} + {n_bytes} > {self.max_total_bytes}"
                )
            self._seq += 1
            seq = self._seq
            final_path = str(self.shm_dir / f"{_SHM_PREFIX}{self.pid}_{seq}.bin")
            tmp_path = f"{final_path}.tmp"
            # Reserve lease + byte budget atomically BEFORE os.replace() publishes final_path!
            self._active[final_path] = ShmLease(path=final_path, n_bytes=n_bytes, created_mono=time.monotonic())
            self._active_bytes += n_bytes

        fd = -1
        try:
            fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            mv = memoryview(raw_bf16_bytes)
            written = 0
            while written < n_bytes:
                w = os.write(fd, mv[written:])
                if w <= 0:
                    raise OSError("Short write to /dev/shm")
                written += w
            os.close(fd)
            fd = -1
            os.replace(tmp_path, final_path)
            with self._lock:
                lease = self._active.get(final_path)
                if lease is not None:
                    lease.created_mono = time.monotonic()
        except Exception:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            with self._lock:
                lease = self._active.pop(final_path, None)
                if lease is not None:
                    self._active_bytes = max(0, self._active_bytes - lease.n_bytes)
            try:
                os.unlink(final_path)
            except OSError:
                pass
            raise

        return final_path, n_bytes

    def release(self, paths: list[str]) -> int:
        """Immediately unlinks released `/dev/shm` files owned by this pool."""
        released = 0
        with self._lock:
            for p in paths:
                if not isinstance(p, str):
                    continue
                # Strict prefix guard: never allow clients to unlink arbitrary paths!
                lease = self._active.pop(p, None)
                if lease is None:
                    continue
                self._active_bytes = max(0, self._active_bytes - lease.n_bytes)
                try:
                    os.unlink(p)
                except FileNotFoundError:
                    pass
                except OSError:
                    pass
                released += 1
        return released

    def cleanup_all(self) -> int:
        with self._lock:
            items = list(self._active.keys())
            self._active.clear()
            self._active_bytes = 0
        cnt = 0
        for p in items:
            try:
                os.unlink(p)
                cnt += 1
            except OSError:
                pass
        return cnt

    def stats(self) -> dict:
        with self._lock:
            return {
                "active_files": len(self._active),
                "active_bytes": self._active_bytes,
                "orphans_reclaimed": self.orphans_reclaimed,
                "ttl_reclaimed": self.ttl_reclaimed,
            }

"""Strong references to upstream loader objects; not a second GPU scheduler."""

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

GIB = 1024**3


@dataclass(frozen=True)
class ModelKey:
    kind: str
    files: tuple
    options: tuple

    @classmethod
    def build(cls, kind, paths, options=()):
        files = []
        for path in paths:
            resolved = Path(path).resolve(strict=True)
            stat = resolved.stat()
            if not resolved.is_file():
                raise ValueError(f"not a weight file: {resolved}")
            files.append((str(resolved), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns))
        return cls(kind, tuple(files), tuple(options))

    @property
    def file_bytes(self):
        return sum(f[3] for f in self.files)


@dataclass
class Entry:
    value: object
    bytes: int


class ResidentPool:
    """Process-local cache, no silent weight eviction or disk reload after warm."""

    def __init__(self, budget_bytes, headroom_bytes, available_bytes):
        if budget_bytes < 1 or headroom_bytes < 1:
            raise ValueError("positive budget and headroom required")
        self.budget = budget_bytes
        self.headroom = headroom_bytes
        self.available = available_bytes
        self.entries = {}
        self.hits = self.misses = 0
        self.total_bytes = 0
        self.lock = threading.RLock()

    def get(self, key, load, measure, clone):
        with self.lock:
            entry = self.entries.get(key)
            if entry is not None:
                self.hits += 1
                logging.info("MFlashKV model RAM cache HIT kind=%s bytes=%d", key.kind, entry.bytes)
                return clone(entry.value)
            # Native loaders may briefly have state_dict and constructed model
            # in RAM at the same time. Reserve conservative initial headroom.
            estimate = max(1, key.file_bytes)
            if self.total_bytes + estimate > self.budget:
                raise MemoryError(
                    "MFlashKV RAM cache budget exceeded; restart dedicated worker with a smaller model set or larger admitted budget"
                )
            if self.available() < self.headroom + 2 * estimate:
                raise MemoryError(
                    "MFlashKV RAM headroom insufficient for a safe cold load; no disk/swap cache fallback"
                )
            self.misses += 1
            value = load()
            measured = max(estimate, int(measure(value)))
            if self.total_bytes + measured > self.budget or self.available() < self.headroom:
                raise MemoryError(
                    "MFlashKV RAM model size exceeded admitted budget; refusing to cache"
                )
            # Clone before publication so a failed clone cannot poison cache.
            result = clone(value)
            self.entries[key] = Entry(value, measured)
            self.total_bytes += measured
            logging.info(
                "MFlashKV model RAM cache MISS/COLD kind=%s bytes=%d total=%d",
                key.kind,
                measured,
                self.total_bytes,
            )
            return result

    def stats(self):
        with self.lock:
            return dict(
                hits=self.hits,
                misses=self.misses,
                entries=len(self.entries),
                logical_weight_bytes=self.total_bytes,
                budget_bytes=self.budget,
                host_headroom_bytes=self.headroom,
            )

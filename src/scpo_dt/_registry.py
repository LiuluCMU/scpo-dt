from __future__ import annotations

from collections import defaultdict
from typing import Callable, TypeVar

T = TypeVar("T")

_BUCKETS: dict[str, dict[str, Callable]] = defaultdict(dict)


def register(bucket: str, name: str) -> Callable[[T], T]:
    def _wrap(obj: T) -> T:
        if name in _BUCKETS[bucket]:
            raise ValueError(f"{bucket}:{name} already registered")
        _BUCKETS[bucket][name] = obj
        return obj
    return _wrap


def lookup(bucket: str, name: str) -> Callable:
    if name not in _BUCKETS[bucket]:
        raise KeyError(f"{bucket}:{name} not registered (have {sorted(_BUCKETS[bucket])})")
    return _BUCKETS[bucket][name]


def available(bucket: str) -> list[str]:
    return sorted(_BUCKETS[bucket])

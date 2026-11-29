"""A bounded queue whose writers never wait.

Camera threads hand work to background threads through this. The rule is that
a camera thread must never block: a slow disk or a dead webhook must not cost
a single video frame. So ``put`` always returns immediately. When the queue is
full, the *oldest* item is dropped -- the newest event is the most useful one
-- and the drop is counted so it shows up in metrics instead of vanishing.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Generic, TypeVar

T = TypeVar("T")


class DropOldestQueue(Generic[T]):
    def __init__(self, maxsize: int) -> None:
        if maxsize < 1:
            msg = f"maxsize must be at least 1, got {maxsize}"
            raise ValueError(msg)
        self.maxsize = maxsize
        self._items: deque[T] = deque()
        self._ready = threading.Condition()
        self.dropped = 0

    def put(self, item: T) -> bool:
        """Add an item without ever waiting. Returns False if something was dropped."""
        with self._ready:
            dropped = len(self._items) >= self.maxsize
            if dropped:
                self._items.popleft()
                self.dropped += 1
            self._items.append(item)
            self._ready.notify()
        return not dropped

    def get(self, timeout: float | None = None) -> T | None:
        """Oldest item, waiting up to ``timeout`` seconds. None if nothing arrived."""
        with self._ready:
            if not self._items:
                self._ready.wait(timeout)
            return self._items.popleft() if self._items else None

    def __len__(self) -> int:
        with self._ready:
            return len(self._items)

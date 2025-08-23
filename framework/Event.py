import itertools
from typing import Callable

_seq_counter = itertools.count()


class Event:
    __slots__ = ('time', 'action', 'name', 'cancelled', 'seq')

    def __init__(self, time: float, action: Callable[[], None], name: str = ""):
        self.time = time
        self.action = action
        self.name = name
        self.cancelled = False
        self.seq = next(_seq_counter)

    def __lt__(self, other):
        if self.time < other.time: return True
        if self.time > other.time: return False
        return self.seq < other.seq

    def cancel(self):
        self.cancelled = True

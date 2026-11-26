# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""How much looking one layer may cause.

A small file can ask for a lot: every hole in a track is looked at in the pictures, and a file of ninety kilobytes can
have a thousand holes. Work is counted, not timed, so that a busy machine gives the same report as an idle one. One
unit is about half a microsecond of one core; the numbers are estimates and only their order matters.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

BASE = 12_000_000  # of every layer
PER_FRAME = 50_000  # and for every frame of its clip
PICTURES = 24  # and as many decoded pictures of it
CLIP_LAYERS = 3  # the layers of one clip together get this many times what one of them gets
RUN_BASE, RUN_CLIPS = 40_000_000, 4  # a whole dataset gets the base and a quarter of what its clips could ask for
CACHED = 192 * 2**20  # bytes of pictures thought to be at hand
DECODE = 0.025  # per pixel of a PNG or JPEG
VIDEO = 8  # a picture of a video is so many times cheaper, when it is the next one


def decode_cost(width: int, height: int) -> int:
    return 200 + round(width * height * DECODE)


def limit_of(frames: int, width: int, height: int) -> int:
    return BASE + frames * (PER_FRAME + PICTURES * decode_cost(width, height))


class Work:
    """What one layer may still cause, what its clip may, and what the whole dataset may."""

    def __init__(self, limit: int, parent: Work | None = None) -> None:
        self.limit, self.parent, self.used = limit, parent, 0

    def spend(self, n: int) -> None:
        self.used += n
        if self.parent is not None:
            self.parent.spend(n)

    @property
    def over(self) -> bool:
        return self.used > self.limit or (self.parent is not None and self.parent.over)


class Meter:
    """The layer that is being looked at pays. Until a layer is named nobody does."""

    def __init__(self) -> None:
        self.work: Work | None = None

    def spend(self, n: float) -> None:
        if self.work is not None:
            self.work.spend(int(n))

    @property
    def over(self) -> bool:
        return self.work is not None and self.work.over


class Reel:
    """What getting one picture costs, as if nobody else used the cache: the same in every run."""

    def __init__(self, meter: Meter, frames: Any, size: tuple[int, int]) -> None:
        self.meter, self.one = meter, decode_cost(*size)
        self.room = max(8, CACHED // max(1, size[0] * size[1] * 3))
        self.index = {n: i for i, n in enumerate(frames.numbers())} if getattr(frames, "in_order", False) else None
        self.next = 0
        self.at_hand: OrderedDict[int, None] = OrderedDict()

    def get(self, n: int) -> None:
        if n in self.at_hand:
            self.at_hand.move_to_end(n)
            return
        steps = 1
        if self.index is not None:  # a video is read from its beginning; there is no way back
            i = self.index.get(n, 0)
            steps = i + 1 - self.next if i >= self.next else i + 1
            self.next = i + 1
            steps = -(-steps // VIDEO)
        self.meter.spend(self.one * steps)
        self.at_hand[n] = None
        if len(self.at_hand) > self.room:
            self.at_hand.popitem(last=False)

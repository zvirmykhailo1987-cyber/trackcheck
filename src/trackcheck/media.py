# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Frames of a clip: a zip of PNG/JPEG images (what CVAT exports) or a video file.

Pixels are read only, never re-encoded: a version of a dataset refers to the media by its hash.
"""

from __future__ import annotations

import lzma
import os
import re
import struct
import threading
import weakref
import zipfile
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Any, Protocol

import numpy as np

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(2**25))  # a small file must not decode into gigabytes
import cv2

# one thread per picture operation: the same numbers on a busy machine as on an idle one, and a server with several
# visitors does not start a pool for each
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

Image = np.ndarray[Any, np.dtype[Any]]
NAME = re.compile(r"(?:^|/)[^/]*?(?<![0-9])([0-9]+)\.(?:png|jpe?g)\Z", re.I)
MAX_IMAGE = 20 * 1024 * 1024
MAX_FRAMES = 200_000


class MediaError(ValueError):
    pass


# whatever a broken file can make the readers raise
BROKEN = (
    cv2.error,
    zipfile.BadZipFile,
    OSError,
    EOFError,
    RuntimeError,
    NotImplementedError,
    ValueError,
    OverflowError,
    struct.error,
    zlib.error,
    lzma.LZMAError,
)
COLOUR = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION  # annotations are about the pixels as they are stored


def picture_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from the header of a PNG or JPEG, without decoding it."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 9 <= len(data):
        if data[i] != 0xFF:
            return None
        mark = data[i + 1]
        if mark == 0xFF or 0xD0 <= mark <= 0xD8 or mark == 0x01:
            i += 1 if mark == 0xFF else 2
            continue
        if 0xC0 <= mark <= 0xCF and mark not in (0xC4, 0xC8, 0xCC):
            return int.from_bytes(data[i + 7 : i + 9], "big"), int.from_bytes(data[i + 5 : i + 7], "big")
        i += 2 + int.from_bytes(data[i + 2 : i + 4], "big")
    return None


class Frames(Protocol):
    def numbers(self) -> list[int]: ...

    def get(self, n: int) -> Image | None: ...


class ArrayFrames:
    """Frames already in memory (the generator, tests)."""

    def __init__(self, images: dict[int, Image]) -> None:
        self.images = images

    def numbers(self) -> list[int]:
        return sorted(self.images)

    def get(self, n: int) -> Image | None:
        return self.images.get(n)


class ImageCache:
    """The last pictures decoded, for the whole process and within a number of bytes: many visitors of one
    server look at the same files."""

    def __init__(self, limit: int = int(os.environ.get("TRACKCHECK_CACHE_MB", "192")) * 2**20) -> None:
        self.limit, self.used = limit, 0
        self.rows: OrderedDict[tuple[str, int], Image] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: tuple[str, int]) -> Image | None:
        with self.lock:
            img = self.rows.get(key)
            if img is not None:
                self.rows.move_to_end(key)
            return img

    def put(self, key: tuple[str, int], img: Image) -> None:
        with self.lock:
            if key not in self.rows:
                self.rows[key] = img
                self.used += img.nbytes
            while self.used > self.limit and self.rows:
                _, old = self.rows.popitem(last=False)
                self.used -= old.nbytes


CACHE = ImageCache()


class Handles:
    """The files that are open. A dataset has thousands of clips, a process may open a thousand files. What nobody
    holds any more is closed by itself, so only weak references are kept."""

    def __init__(self, limit: int = 64) -> None:
        self.limit = limit
        self.rows: OrderedDict[int, weakref.ref[Cached]] = OrderedDict()
        self.lock = threading.Lock()

    def used(self, f: Cached) -> None:
        """`f` is in the hands of the caller. Others that nobody is reading from are closed."""
        with self.lock:
            self.rows[id(f)] = weakref.ref(f)
            self.rows.move_to_end(id(f))
            for k in list(self.rows):
                if len(self.rows) <= self.limit:
                    break
                old = self.rows[k]()
                if old is None:
                    del self.rows[k]
                elif old is not f and old.lock.acquire(blocking=False):
                    try:
                        old.close()
                    finally:
                        old.lock.release()
                    del self.rows[k]


HANDLES = Handles()


class Cached:
    """Pictures of one file through the shared cache; subclasses decode."""

    def __init__(self, path: Path, size: tuple[int, int] | None = None) -> None:
        stat = path.stat()
        self.size = size
        self.key = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{size}"
        self.lock = threading.Lock()  # a decoder has a position in its file

    def get(self, n: int) -> Image | None:
        img = CACHE.get((self.key, n))
        if img is None:
            with self.lock:
                HANDLES.used(self)
                img = self._decode(n)
            if img is not None:
                CACHE.put((self.key, n), img)
        return img

    def _decode(self, n: int) -> Image | None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class ZipFrames(Cached):
    def __init__(self, path: Path, size: tuple[int, int] | None = None) -> None:
        super().__init__(path, size)
        self.path = path
        self.zip: zipfile.ZipFile | None = None
        try:
            with zipfile.ZipFile(path) as z:
                infos = z.infolist()
        except BROKEN as exc:
            raise MediaError(f"not a readable zip: {_why(exc)}") from exc
        self.names: dict[int, str] = {}
        for info in infos:
            m = NAME.search(info.filename)
            if not m:
                continue
            if info.file_size > MAX_IMAGE:
                raise MediaError(f"{info.filename[:80]} is larger than {MAX_IMAGE // 2**20} MB")
            if len(m.group(1)) > 9 or not info.filename.isprintable():
                raise MediaError(f"{info.filename[:80]!a} has no usable frame number")
            if info.flag_bits & 1:
                raise MediaError("the pictures in the zip are encrypted")
            n = int(m.group(1))
            if n in self.names:
                raise MediaError(f"frame {n} is in the zip twice")
            self.names[n] = info.filename
            if len(self.names) > MAX_FRAMES:
                raise MediaError(f"more than {MAX_FRAMES} frames")
        if not self.names:
            raise MediaError("the zip has no numbered PNG or JPEG images")

    def numbers(self) -> list[int]:
        return sorted(self.names)

    def raw(self, n: int) -> bytes | None:
        if n not in self.names:
            return None
        if self.zip is None:
            self.zip = zipfile.ZipFile(self.path)
        return self.zip.read(self.names[n])

    def close(self) -> None:
        if self.zip is not None:
            self.zip.close()
            self.zip = None

    def _decode(self, n: int) -> Image | None:
        try:
            data = self.raw(n)
            if not data or len(data) > MAX_IMAGE or (picture_size(data) or (0, 0)) == (0, 0):
                return None
            if self.size is not None and picture_size(data) != self.size:
                return None  # a picture of another size is not a picture of this clip, and is not decoded at all
            img: Image | None = cv2.imdecode(np.frombuffer(data, np.uint8), COLOUR)
            return img
        except BROKEN:
            return None  # however it is broken; the decode pass reports it


class VideoFrames(Cached):
    """The k-th picture of the file is the k-th row of the frame table. Decoded in order: seeking in an
    inter-coded video is not exact."""

    in_order = True

    def __init__(self, path: Path, numbers: list[int], size: tuple[int, int] | None = None) -> None:
        super().__init__(path, size)
        self.path, self._numbers = path, numbers
        self._index = {n: i for i, n in enumerate(numbers)}
        self._cap: Any = None
        self._next = 0
        self.count = int(self._open().get(cv2.CAP_PROP_FRAME_COUNT))
        self.close()

    def _open(self) -> Any:
        if self._cap is not None:
            self._cap.release()
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise MediaError("the video cannot be opened")
        self._next = 0
        return self._cap

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def numbers(self) -> list[int]:
        return self._numbers[: self.count] if self.count > 0 else list(self._numbers)

    def _decode(self, n: int) -> Image | None:
        i = self._index.get(n)
        if i is None:
            return None
        if i < self._next or self._cap is None:
            self._open()
        img: Image | None = None
        while self._next <= i:
            ok, img = self._cap.read()
            if not ok:
                return None
            self._next += 1
        return img if img is None or self.size is None or (img.shape[1], img.shape[0]) == self.size else None


def open_media(path: Path, numbers: list[int], size: tuple[int, int] | None = None) -> Frames:
    """`size`: what the pictures should measure. Others are treated as unreadable. Raises MediaError, and only that."""
    if not path.is_file():
        raise MediaError("the media file does not exist")
    try:
        with path.open("rb") as fh:
            magic = fh.read(4)
        return ZipFrames(path, size) if magic[:2] == b"PK" else VideoFrames(path, numbers, size)
    except MediaError:
        raise
    except BROKEN as exc:
        raise MediaError(f"it cannot be opened: {_why(exc)}") from exc


def _why(exc: BaseException) -> str:
    """Without the path: a report says the same wherever it is made."""
    return (exc.strerror or type(exc).__name__) if isinstance(exc, OSError) else str(exc)[:200]


def png(img: Image) -> bytes:
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise MediaError("the frame cannot be encoded")
    return bytes(buf.tobytes())


def write_zip(path: Path, images: dict[int, Image]) -> None:
    """A reproducible frames.zip: sorted names, fixed dates, stored (PNG is compressed already)."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for n in sorted(images):
            info = zipfile.ZipInfo(f"images/frame_{n:06d}.png", date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3  # the same bytes on every system
            info.external_attr = 0o644 << 16
            z.writestr(info, png(images[n]))

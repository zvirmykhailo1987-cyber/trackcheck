# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""The two CSV tables next to the annotations: frame times and kinematics. Integers only."""

from __future__ import annotations

from trackcheck.formats import MAX_FILE, MAX_FRAME, Problems
from trackcheck.model import FormatError, Sample, bad_text

MAX_ROWS = 2_000_000
BIG = 2**53


def _rows(data: bytes, path: str, header: str) -> list[tuple[int, list[str]]]:
    if len(data) > MAX_FILE:
        raise FormatError(path, [f"the file is larger than {MAX_FILE // 2**20} MB"])
    try:
        lines = data.decode("utf-8-sig").replace("\r\n", "\n").split("\n")
    except UnicodeDecodeError as exc:
        raise FormatError(path, ["not UTF-8 text"]) from exc
    if not lines or lines[0].strip() != header:
        raise FormatError(path, [f"the first line must be exactly '{header}'"])
    if len(lines) > MAX_ROWS:
        raise FormatError(path, [f"more than {MAX_ROWS} rows"])
    return [(n, [c.strip() for c in line.split(",")]) for n, line in enumerate(lines[1:], 2) if line.strip()]


def _int(text: str) -> int:
    body = text[1:] if text[:1] == "-" else text
    if not (body.isascii() and body.isdigit()) or len(body) > 16:
        raise ValueError(f"not an integer: {text[:20]!r}")
    return int(text)


def read_frames(data: bytes, path: str = "frames.csv") -> list[tuple[int, int]]:
    """Frame number and time. Both must increase; a skipped frame number is data, not an error."""
    bad = Problems()
    out: list[tuple[int, int]] = []
    for n, cells in _rows(data, path, "frame,t_us"):
        try:
            if len(cells) != 2:
                raise ValueError(f"expected 2 values, found {len(cells)}")
            frame, t = _int(cells[0]), _int(cells[1])
        except ValueError as exc:
            bad.add(f"line {n}: {exc}")
            continue
        if not 0 <= frame <= MAX_FRAME or abs(t) > BIG:
            bad.add(f"line {n}: value out of range")
        elif out and frame <= out[-1][0]:
            bad.add(f"line {n}: frame {frame} does not follow {out[-1][0]}")
        elif out and t <= out[-1][1]:
            bad.add(f"line {n}: time does not increase")
        else:
            out.append((frame, t))
    if not out and not bad:
        bad.add("the table has no rows")
    if bad:
        raise FormatError(path, bad)
    return out


def write_frames(frames: list[tuple[int, int]]) -> bytes:
    return ("frame,t_us\n" + "".join(f"{f},{t}\n" for f, t in frames)).encode()


def read_kinematics(data: bytes, path: str = "kinematics.csv") -> list[Sample]:
    bad = Problems()
    out: list[Sample] = []
    last: dict[str, int] = {}
    for n, cells in _rows(data, path, "t_us,arm,x_um,y_um,z_um"):
        try:
            if len(cells) != 5:
                raise ValueError(f"expected 5 values, found {len(cells)}")
            t, x, y, z = (_int(cells[i]) for i in (0, 2, 3, 4))
        except ValueError as exc:
            bad.add(f"line {n}: {exc}")
            continue
        arm = cells[1]
        if bad_text(arm, 40):
            bad.add(f"line {n}: arm name is missing or too long")
        elif max(abs(t), abs(x), abs(y), abs(z)) > BIG:
            bad.add(f"line {n}: value out of range")
        elif arm in last and t <= last[arm]:
            bad.add(f"line {n}: time of arm {arm!r} does not increase")
        else:
            last[arm] = t
            out.append(Sample(t, arm, x, y, z))
    if not out and not bad:
        bad.add("the table has no rows")
    if bad:
        raise FormatError(path, bad)
    return out


def write_kinematics(samples: list[Sample]) -> bytes:
    rows = "".join(f"{s.t_us},{s.arm},{s.x_um},{s.y_um},{s.z_um}\n" for s in samples)
    return ("t_us,arm,x_um,y_um,z_um\n" + rows).encode()


def frame_times(n: int, num: int, den: int, start_us: int = 0) -> list[tuple[int, int]]:
    """Times of n frames at num/den frames per second. Each is rounded from the exact fraction, so the error
    never grows (frame 1 000 000 at 30000/1001 is as exact as frame 1)."""
    return [(i, start_us + (2 * i * den * 1_000_000 + num) // (2 * num)) for i in range(n)]

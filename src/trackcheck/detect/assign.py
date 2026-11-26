# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Minimum-cost assignment (the Hungarian method with potentials, O(n^2 m)), so that scipy is not needed
for matrices of a few boxes."""

from __future__ import annotations


def assign(cost: list[list[float]]) -> list[tuple[int, int]]:
    """Pairs (row, column) of the cheapest one-to-one assignment of the smaller side."""
    if not cost or not cost[0]:
        return []
    n, m = len(cost), len(cost[0])
    if n > m:
        flipped = [[cost[i][j] for i in range(n)] for j in range(m)]
        return sorted((i, j) for j, i in assign(flipped))
    inf = float("inf")
    u, v = [0.0] * (n + 1), [0.0] * (m + 1)
    match = [0] * (m + 1)
    for i in range(1, n + 1):
        match[0] = i
        j0 = 0
        low, used, way = [inf] * (m + 1), [False] * (m + 1), [0] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = match[j0], inf, 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < low[j]:
                    low[j], way[j] = cur, j0
                if low[j] < delta:
                    delta, j1 = low[j], j
            for j in range(m + 1):
                if used[j]:
                    u[match[j]] += delta
                    v[j] -= delta
                else:
                    low[j] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            match[j0] = match[j1]
            j0 = j1
    return sorted((match[j] - 1, j - 1) for j in range(1, m + 1) if match[j])

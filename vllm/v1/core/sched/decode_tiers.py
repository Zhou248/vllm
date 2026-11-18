# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph-tier targets and delay-only rebalancing for two decode phases."""

from bisect import bisect_left
from functools import lru_cache
from typing import Hashable


@lru_cache(maxsize=128)
def select_decode_tier_split(
    num_requests: int, capture_sizes: tuple[int, ...]
) -> tuple[int, int] | None:
    """Choose a split by padded capacity, larger graph, then full graph slots.

    Small cohorts retain the balanced policy. This is a graph-capacity
    heuristic, not a device-time predictor.
    """
    sizes = sorted({size for size in capture_sizes if size > 0})
    if num_requests < 2 or not sizes or num_requests > 2 * sizes[-1]:
        return None
    if num_requests <= 2 * sizes[0]:
        return (num_requests + 1) // 2, num_requests // 2

    best: tuple[tuple[int, int, int, int], tuple[int, int]] | None = None
    for light in range(1, num_requests // 2 + 1):
        heavy = num_requests - light
        heavy_index = bisect_left(sizes, heavy)
        light_index = bisect_left(sizes, light)
        if heavy_index == len(sizes) or light_index == len(sizes):
            continue
        heavy_graph, light_graph = sizes[heavy_index], sizes[light_index]
        full_graphs = int(heavy == heavy_graph) + int(light == light_graph)
        score = (
            heavy_graph + light_graph,
            heavy_graph,
            -full_graphs,
            heavy - light,
        )
        candidate = score, (heavy, light)
        if best is None or candidate < best:
            best = candidate
    return None if best is None else best[1]


def minimum_decode_phase_delays(
    due: int, waiting: int, heavy: int, light: int
) -> tuple[int, int] | None:
    """Return the fewest one-step delays needed to reach either orientation.

    The first result delays due requests to the next step; the second delays
    next-step requests by one further step. Neither operation runs early.
    """
    if (
        min(due, waiting) < 0
        or min(heavy, light) < 1
        or due + waiting != heavy + light
        or sorted((due, waiting)) == sorted((heavy, light))
    ):
        return None
    candidates = []
    for first_phase in (heavy, light):
        difference = first_phase - due
        delay_due = max(0, -difference)
        delay_next = max(0, difference)
        if delay_due <= due and delay_next <= waiting:
            candidates.append((delay_due + delay_next, delay_due, delay_next))
    if not candidates:
        return None
    _, delay_due, delay_next = min(candidates)
    return delay_due, delay_next


def decode_request_tiers(
    capture_sizes: tuple[int, ...],
    query_len: int,
    pcp_size: int,
    max_num_seqs: int,
    token_budget: int,
) -> tuple[int, ...]:
    """Mirror uniform graph rounding and PCP's rank-local dispatch width."""
    if min(query_len, pcp_size, max_num_seqs, token_budget) <= 0:
        return ()
    cap = min(max(capture_sizes, default=0), token_budget)
    return tuple(sorted({
        min(((size + query_len - 1) // query_len) * pcp_size,
            max_num_seqs, token_budget // query_len)
        for size in capture_sizes
        if size > 0 and ((size + query_len - 1) // query_len) * query_len <= cap
    } - {0}))


class DecodeTierCohorts:
    """Plan future admissions only; never change a batch already in flight.

    Keys include request incarnation. Partial allocation invalidates the plan;
    the scheduler can always fall back rather than waiting for a whole cohort.
    """

    def __init__(self, tiers: tuple[int, ...]):
        self.tiers = tiers
        self.members: tuple[Hashable, ...] = ()
        self.groups: tuple[tuple[Hashable, ...], ...] = ()
        self.turn = 0

    def clear(self) -> None:
        self.members = ()
        self.groups = ()
        self.turn = 0

    def choose(
        self, members: tuple[Hashable, ...], ready: set[Hashable],
        quiescent: bool,
    ) -> set[Hashable] | None:
        if members != self.members:
            self.clear()
            target = select_decode_tier_split(len(members), self.tiers)
            if target is None:
                return None
            groups = (members[:target[0]], members[target[0]:])
            if not quiescent and not any(set(group) <= ready for group in groups):
                return None
            self.members = members
            self.groups = groups
        if not self.groups:
            return None
        for index in (self.turn, 1 - self.turn):
            group = set(self.groups[index])
            if group <= ready:
                return group
        # Neither complete group is ready. Do not suppress otherwise safe work.
        return None

    def commit(self, scheduled: set[Hashable]) -> None:
        if not scheduled:
            return
        for index, group in enumerate(self.groups):
            if scheduled == set(group):
                self.turn = 1 - index
                return
        self.clear()

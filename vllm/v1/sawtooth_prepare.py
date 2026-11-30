# SPDX-License-Identifier: Apache-2.0
"""Immutable CPU input descriptions; never contain mutable worker/KV state."""

from itertools import accumulate


def build_cpu_input_plan(output):
    counts = output.num_scheduled_tokens
    if not counts or output.scheduled_spec_decode_tokens:
        return None
    ids = tuple(sorted(counts, key=lambda rid: (counts[rid] != 1, counts[rid])))
    sizes = tuple(counts[rid] for rid in ids)
    if any(n <= 0 for n in sizes) or sum(sizes) != output.total_num_scheduled_tokens:
        raise ValueError("Invalid scheduled-token counts for CPU input plan")
    return ids, sizes, (0, *accumulate(sizes))


def get_cpu_input_plan(output):
    plan = getattr(output, "sawtooth_cpu_input_plan", None)
    if plan is None or output.scheduled_spec_decode_tokens:
        return None
    ids, sizes, offsets = plan
    counts = output.num_scheduled_tokens
    if (
        len(ids) != len(counts)
        or len(set(ids)) != len(ids)
        or len(sizes) != len(ids)
        or any(counts.get(rid) != n for rid, n in zip(ids, sizes))
        or tuple(offsets) != (0, *accumulate(sizes))
        or offsets[-1] != output.total_num_scheduled_tokens
    ):
        raise RuntimeError("Stale CPU input plan")
    return plan

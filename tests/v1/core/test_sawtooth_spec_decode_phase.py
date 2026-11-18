# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative verification is decode only after the worker prefill boundary."""

import pytest

from vllm.v1.core.sched.scheduler import Scheduler

from .test_sawtooth_scheduler import (
    local_model_config as local_model_config,
)
from .test_sawtooth_scheduler import (
    result,
    scheduler,
)
from .utils import create_requests

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


@pytest.mark.parametrize(
    "spec,width,computed,boundary,expected",
    [
        (0, 1, 32, 32, True),
        (0, 2, 32, 32, False),
        (7, 1, 32, 32, True),
        (7, 2, 32, 32, True),
        (7, 8, 32, 32, True),
        (7, 0, 32, 32, False),
        (7, 9, 32, 32, False),
        (7, 8, 24, 32, False),
        (7, 1, 31, 32, False),
        (7, 8, 32, 64, False),
        (7, 8, 64, 64, True),
    ],
)
def test_speculative_decode_respects_width_and_worker_prefill_boundary(
    spec, width, computed, boundary, expected
):
    sched = Scheduler.__new__(Scheduler)
    sched.num_spec_tokens = spec
    (request,) = create_requests(1, num_tokens=32, max_tokens=64)
    request.num_computed_tokens = computed
    sched._sawtooth_prefill_lens = {request.request_id: boundary}
    assert sched._sawtooth_is_decode(request, width) is expected


def test_verification_sets_decode_flag_and_does_not_create_prefill_opportunity():
    sched = scheduler()
    sched.num_spec_tokens = 7
    (request,) = create_requests(1, num_tokens=32, max_tokens=64)
    sched.add_request(request)
    prefill = sched.schedule()
    assert not prefill.sawtooth_has_decode
    sched.update_from_output(prefill, result(prefill))
    request.spec_token_ids = [-1] * 7
    assert sched.sawtooth_has_decode_candidate()
    assert not sched.sawtooth_has_prefill_candidate(require_eligible=True)
    decode = sched.schedule()
    assert decode.num_scheduled_tokens[request.request_id] == 8
    assert decode.sawtooth_has_decode
    assert not sched.sawtooth_can_schedule(request)

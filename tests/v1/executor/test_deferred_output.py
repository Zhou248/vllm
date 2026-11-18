import threading
from types import SimpleNamespace
from vllm.v1.executor.deferred_output import DeferredOutputConfirm as Fence

def output(ready=False):
    return SimpleNamespace(get_output=lambda: None, copy_event=SimpleNamespace(query=lambda: ready))


def test_result_anchors_on_its_producing_forward():
    fence = Fence()
    first = fence.forward_queued()
    pending = output()
    fence.stamp(pending, first)
    fence.forward_queued()
    assert pending.result_gen == first
    assert fence.wait(pending)


def test_singleton_or_terminal_ready_result_does_not_wait_for_another_forward():
    fence = Fence()
    pending = output(True)
    fence.stamp(pending, fence.forward_queued())
    assert fence.wait(pending) is False


def test_async_copy_readiness_eventually_releases_feedback_dependency():
    fence = Fence()
    ready = threading.Event()
    pending = output()
    pending.copy_event.query = ready.is_set
    fence.stamp(pending, fence.forward_queued())
    ready.set()
    assert fence.wait(pending) is False


def test_wrapper_and_inner_share_result_generation():
    fence = Fence()
    inner = output(True)
    wrapper = SimpleNamespace(get_output=lambda: None, _inner=inner)
    fence.stamp(wrapper, 8)
    assert wrapper.result_gen == inner.result_gen == 8
    assert fence.wait(wrapper) is False


def test_missing_or_faulty_query_keeps_bounded_fallback_and_real_sync():
    fence = Fence()
    fence.TIMEOUT_SECONDS = 0
    pending = SimpleNamespace(get_output=lambda: None)
    fence.stamp(pending, fence.forward_queued())
    assert fence.wait(pending) is False
    pending.copy_event = SimpleNamespace(query=lambda: (_ for _ in ()).throw(RuntimeError("device")))
    assert fence.wait(pending) is False

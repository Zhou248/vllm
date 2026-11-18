# SPDX-License-Identifier: Apache-2.0
"""Bounded output-confirm deferral without a device-completion dependency cycle."""

import threading
import time


class DeferredOutputConfirm:
    TIMEOUT_SECONDS = 0.1
    POLL_SECONDS = 0.001

    def __init__(self):
        self.condition = threading.Condition()
        self.generation = 0

    def forward_queued(self) -> int:
        with self.condition:
            self.generation += 1
            self.condition.notify_all()
            return self.generation

    @staticmethod
    def stamp(output, generation: int) -> None:
        for obj in (output, getattr(output, "_inner", None)):
            if obj is not None and hasattr(obj, "get_output"):
                obj.result_gen = generation

    @staticmethod
    def copy_ready(output) -> bool:
        for obj in (output, getattr(output, "_inner", None)):
            event = getattr(obj, "copy_event", None)
            if event is not None:
                try:
                    return bool(event.query())
                except Exception:
                    # get_output still performs the original synchronization.
                    return False
        return False

    def wait(self, output) -> bool:
        anchor = getattr(output, "result_gen", None)
        if anchor is None:
            return False
        deadline = time.monotonic() + self.TIMEOUT_SECONDS
        while True:
            with self.condition:
                if self.generation > anchor:
                    return True
            # DSpark can require this result before admitting its successor.
            if self.copy_ready(output):
                return False
            with self.condition:
                if self.generation > anchor:
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self.condition.wait(min(self.POLL_SECONDS, remaining))

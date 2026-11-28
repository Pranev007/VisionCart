"""The webcam reader must hand out the newest frame, never a queued stale one."""

import threading
import unittest
from unittest.mock import Mock

import numpy as np

from camera import LatestFrameReader


class FakeCapture:
    """Delivers numbered frames only when the test releases them."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.ready = threading.Semaphore(0)
        self.release = Mock()

    def read(self):
        self.ready.acquire()
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def deliver(self, count=1):
        for _ in range(count):
            self.ready.release()


def frame(value):
    return np.full((2, 2, 3), value, dtype=np.uint8)


class LatestFrameReaderTests(unittest.TestCase):
    def test_skips_queued_frames_and_waits_for_a_new_one(self):
        capture = FakeCapture([frame(1), frame(2), frame(3), frame(4)])
        reader = LatestFrameReader(capture, timeout=1)
        capture.deliver(3)
        # Wait until the background thread has consumed all three frames.
        with reader._condition:
            reader._condition.wait_for(lambda: reader._sequence == 3, timeout=1)
        self.assertEqual(reader.read()[0, 0, 0], 3)
        # The same frame is never processed twice; the next read waits for frame 4.
        threading.Timer(0.05, capture.deliver).start()
        self.assertEqual(reader.read()[0, 0, 0], 4)
        capture.deliver()  # let the thread observe the end of the stream
        reader.close()
        capture.release.assert_called_once()

    def test_read_failure_is_reported(self):
        capture = FakeCapture([])
        reader = LatestFrameReader(capture, timeout=1)
        capture.deliver()
        with self.assertRaisesRegex(RuntimeError, "Could not read the webcam"):
            reader.read()
        reader.close()

    def test_read_times_out_when_the_camera_goes_quiet(self):
        capture = FakeCapture([frame(1)])
        reader = LatestFrameReader(capture, timeout=0.1)
        with self.assertRaisesRegex(RuntimeError, "stopped sending frames"):
            reader.read()
        capture.deliver(2)
        reader.close()


if __name__ == "__main__":
    unittest.main()

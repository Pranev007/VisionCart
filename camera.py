"""Shared webcam setup for VisionCart."""

import threading

import cv2


def open_camera(camera_index: int = 0) -> cv2.VideoCapture:
    """Open a local webcam; index 0 is usually the built-in camera."""
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            f"Cannot open camera {camera_index}. Check camera permissions, "
            "close other camera apps, or try --camera 1."
        )
    return capture


class LatestFrameReader:
    """Read the webcam on a background thread and keep only the newest frame.

    Webcam drivers queue frames when the consumer is slower than the camera
    (Windows MSMF ignores CAP_PROP_BUFFERSIZE), so a plain read() can return a
    frame that is several hundred milliseconds old. Draining the queue here
    means inference always sees what is in front of the camera now.
    """

    def __init__(self, capture: cv2.VideoCapture, timeout: float = 2.0):
        self.capture = capture
        self.timeout = timeout
        self._condition = threading.Condition()
        self._frame = None
        self._sequence = 0
        self._consumed = 0
        self._error = None
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name="webcam-reader", daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stopped:
            success, frame = self.capture.read()
            with self._condition:
                if not success or frame is None:
                    self._error = "Could not read the webcam. Check its connection and restart."
                    self._condition.notify_all()
                    return
                self._frame = frame
                self._sequence += 1
                self._condition.notify_all()

    def read(self):
        """Return the newest frame not yet returned, waiting briefly if needed."""
        with self._condition:
            if not self._condition.wait_for(
                lambda: self._sequence > self._consumed or self._error or self._stopped,
                timeout=self.timeout,
            ):
                raise RuntimeError("The webcam stopped sending frames. Check it and restart.")
            if self._error:
                raise RuntimeError(self._error)
            if self._stopped:
                raise RuntimeError("The webcam is closed.")
            self._consumed = self._sequence
            return self._frame

    def close(self):
        """Stop the reader thread before releasing the device it is using."""
        with self._condition:
            self._stopped = True
            self._condition.notify_all()
        self._thread.join(timeout=self.timeout)
        self.capture.release()

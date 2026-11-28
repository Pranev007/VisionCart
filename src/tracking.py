"""ByteTrack adapter that confirms a track over a few frames before emitting it."""

from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker


class CheckoutTracker(BYTETracker):
    """Use ByteTrack association, emitting a track once it is confirmed.

    A one-frame detection (a reflection, a hand, background clutter) used to
    enter the cart immediately. Now a track must be detected in `min_hits`
    frames before it is emitted, and it is labelled with the class it was
    detected as most often, so cup/bowl flicker does not bill the wrong item.
    At ~25 FPS, three hits cost roughly 0.1 s.
    """

    def __init__(self, confidence: float, min_hits: int = 3):
        if min_hits < 1:
            raise ValueError("min_hits must be at least 1.")
        super().__init__(SimpleNamespace(
            track_high_thresh=confidence,
            track_low_thresh=min(0.1, confidence / 2),
            new_track_thresh=confidence,
            track_buffer=30,
            match_thresh=0.8,
            fuse_score=True,
        ))
        self.min_hits = min_hits
        self.class_votes: defaultdict[int, Counter] = defaultdict(Counter)

    def update(self, results, img=None):
        super().update(results, img)
        current = []
        for track in self.tracked_stracks:
            # Never emit predictions for objects absent from the current frame.
            if track.frame_id != self.frame_id:
                continue
            track.is_activated = True
            votes = self.class_votes[track.track_id]
            votes[int(track.cls)] += 1
            if votes.total() < self.min_hits:
                continue
            row = np.asarray(track.result, dtype=np.float32)
            row[6] = votes.most_common(1)[0][0]
            current.append(row)
        # Forget votes for tracks ByteTrack has dropped, so memory stays bounded.
        alive = {track.track_id for track in (*self.tracked_stracks, *self.lost_stracks)}
        for track_id in self.class_votes.keys() - alive:
            del self.class_votes[track_id]
        # xyxy, tracking ID, confidence, class ID, source detection index.
        return np.asarray(current, dtype=np.float32).reshape(-1, 8)

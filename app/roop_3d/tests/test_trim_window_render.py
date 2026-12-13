"""A trimmed render scans and swaps only the trim window; frame indices stay absolute (real codecs, stub session)."""
from fractions import Fraction
import time

import pytest

from fastapi.testclient import TestClient

from roop_3d.media.video_reader import VideoReader, windowed_frames
from roop_3d.tests.test_stage05_media import make_video
from roop_3d.tests.test_stage12_worker import _fixture, _Session, _wait_state


def test_windowed_frames_select_like_the_muxer_with_absolute_indices(tmp_path):
    source = make_video(tmp_path / "clip.mp4")          # 8 frames at 25 fps: 0, .04, ... .28 s
    reader = VideoReader(source, hardware="software")
    picked = list(windowed_frames(reader, Fraction(2, 25), Fraction(6, 25)))
    assert [frame.index for frame in picked] == [2, 3, 4, 5]
    assert [frame.timestamp.seconds for frame in picked] == [Fraction(n, 25) for n in (2, 3, 4, 5)]
    assert all(frame.image is not None for frame in picked)
    assert [frame.index for frame in windowed_frames(reader)] == list(range(8))
    assert [frame.index for frame in windowed_frames(reader, Fraction(5, 25), None)] == [5, 6, 7]
    assert [frame.index for frame in windowed_frames(reader, None, Fraction(1, 25))] == [0]
    # Frames before the window are decoded (to keep the count) but never converted to RGB.
    early = list(reader.frames(convert_from=Fraction(3, 25)))
    assert [frame.image is None for frame in early] == [True] * 3 + [False] * 5


class _WindowSession(_Session):
    def __init__(self, config, log):
        super().__init__(config)
        self.log = log

    def infer_frame(self, image):
        self.log["inferred"] += 1
        return super().infer_frame(image)

    def set_angle_frame(self, frame_index):
        self.log["angle_frames"].append(frame_index)

    def scan_angle_trajectories(self, video_path, track_ids, *, on_frame=None, window=None, **_):
        self.log["window"] = window
        start, end = window if window is not None else (None, None)
        frames = list(windowed_frames(VideoReader(video_path, hardware="software"), start, end))
        for count in range(1, len(frames) + 1):
            on_frame(count)
        self.log["scanned"] = [frame.index for frame in frames]
        return {track_id: tuple([None] * (frames[-1].index + 1)) for track_id in track_ids}

    def set_angle_trajectories(self, trajectories):
        self.log["trajectory_length"] = {key: len(value) for key, value in trajectories.items()}


def test_trimmed_job_scans_and_swaps_only_the_window(tmp_path):
    log = {"inferred": 0, "angle_frames": []}
    app, worker, payload = _fixture(tmp_path, count=8,
                                    session_factory=lambda catalog, config: _WindowSession(config, log))
    payload.update({"trim_start_seconds": .08, "trim_end_seconds": .24})
    seen = []
    real_progress = app.state.jobs.progress

    def record_progress(job_id, value):
        seen.append((value.stage, value.frame, value.total_frames))
        return real_progress(job_id, value)

    app.state.jobs.progress = record_progress
    worker.start()
    try:
        with TestClient(app, base_url="http://127.0.0.1:8030") as client:
            created = client.post("/api/v1/jobs", json=payload, headers={"Idempotency-Key": "trim-window"})
            assert created.status_code == 201, created.text
            result = _wait_state(client, created.json()["job_id"], "succeeded")
    finally:
        worker.stop()
    assert result["output"]["frames"] == 4
    assert log["window"] == (Fraction(2, 25), Fraction(6, 25))
    assert log["scanned"] == [2, 3, 4, 5]
    assert log["trajectory_length"] == {0: 6}                 # absolute indices: frames 0-1 are empty slots
    assert log["inferred"] == 4                               # frames outside the trim are never swapped
    assert log["angle_frames"] == [2, 3, 4, 5]
    renders = [(frame, total) for stage, frame, total in seen if stage == "render"]
    assert renders == [(1, 4), (2, 4), (3, 4), (4, 4)]        # progress counts the window, not the whole clip
    assert ("mux", 4, 4) in seen
    assert all(total == 4 for _, _, total in seen)


def test_untrimmed_job_still_covers_every_frame(tmp_path):
    log = {"inferred": 0, "angle_frames": []}
    app, worker, payload = _fixture(tmp_path, count=8,
                                    session_factory=lambda catalog, config: _WindowSession(config, log))
    worker.start()
    try:
        with TestClient(app, base_url="http://127.0.0.1:8030") as client:
            created = client.post("/api/v1/jobs", json=payload, headers={"Idempotency-Key": "no-trim"})
            assert created.status_code == 201, created.text
            result = _wait_state(client, created.json()["job_id"], "succeeded")
    finally:
        worker.stop()
    assert result["output"]["frames"] == 8
    assert log["window"] is None and log["scanned"] == list(range(8))
    assert log["inferred"] == 8 and log["angle_frames"] == list(range(8))


class _SlowWindowSession(_WindowSession):
    def infer_frame(self, image):
        time.sleep(0.02)
        return super().infer_frame(image)


@pytest.mark.parametrize("trim", [None, (0.4, 2.2)])
def test_resumed_job_with_angle_scan_does_not_report_progress_regression(tmp_path, trim):
    """Resume reports the saved position, then the scan counts from 0 again: that must not fail the job."""
    log = {"inferred": 0, "angle_frames": []}
    app, worker, payload = _fixture(tmp_path, count=60,
                                    session_factory=lambda catalog, config: _SlowWindowSession(config, log))
    worker.runner.checkpoint_every = 1
    if trim is not None:
        payload.update({"trim_start_seconds": trim[0], "trim_end_seconds": trim[1]})
    worker.start()
    try:
        with TestClient(app, base_url="http://127.0.0.1:8030") as client:
            job_id = client.post("/api/v1/jobs", json=payload, headers={"Idempotency-Key": "resume-scan"}).json()["job_id"]
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                state = client.get(f"/api/v1/jobs/{job_id}").json()
                if state["state"] == "running" and state["progress"]["stage"] == "render" and state["progress"]["frame"] >= 36:
                    break
                time.sleep(0.005)
            else:
                raise AssertionError(f"Worker did not reach frame 36: {state}")
            assert client.post(f"/api/v1/jobs/{job_id}/pause").json()["state"] == "pausing"
            _wait_state(client, job_id, "paused")
            assert client.post(f"/api/v1/jobs/{job_id}/resume").json()["state"] == "queued"
            result = _wait_state(client, job_id, "succeeded")
    finally:
        worker.stop()
    assert result["output"]["frames"] == (60 if trim is None else 45)
    assert result["progress"]["frame"] == result["progress"]["total_frames"]

"""Preview contract, real compositor buffers and admission/lifecycle regressions.

Inference is replaced by deterministic arrays here; these tests make no neural
fidelity or GPU performance claims.
"""
from dataclasses import replace
import json
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from roop_3d.compositor.pipeline import FrameCompositor, CompositeOptions
from roop_3d.core.errors import DomainError
from roop_3d.core.workstation import WorkstationParameters
from roop_3d.engine.volumetric.session import Replacement, StageLatency
from roop_3d.jobs.schema import JobRequest
from roop_3d.server import workstation_preview as module
from roop_3d.server.workstation_preview import PreviewRequest, collect_composite
from roop_3d.tests.test_stage12_worker import _fixture, _Reader


def arrays():
    image = np.full((64, 96, 3), 80, np.uint8)
    crop = np.zeros((32, 32, 3), np.uint8); crop[:] = (35, 95, 180)
    points = np.array([[18, 18], [42, 18], [42, 42], [18, 42], [30, 30]], np.float32)
    face = SimpleNamespace(box=np.array([18, 18, 42, 42]), landmarks106=points, pose=(0, 0, 0))
    result = SimpleNamespace(observations=(SimpleNamespace(track_id=0, observation=face),),
        replacements=(Replacement(0, crop, np.array([[1, 0, 14], [0, 1, 14]], np.float32), 0, 'fixture'),),
        latency=StageLatency(1, 2, 0, 3))
    return image, result


class FixtureSession:
    instances = []

    def __init__(self, catalog, config):
        self.compositor = FrameCompositor(parser=SimpleNamespace(predict=lambda image: None))
        self.released = False
        self.inferred = 0
        self.__class__.instances.append(self)

    def prepare_session(self, *args, **kwargs): pass
    def infer_frame(self, image, **kwargs):
        self.inferred += 1
        return arrays()[1]
    def release_session(self):
        self.released = True
        self.compositor.release()


def preview_fixture(tmp_path, monkeypatch, count: int = 8):
    app, _, payload = _fixture(tmp_path, count=count)
    original = module.MasterPipelineRunner

    def runner(*args, **kwargs):
        return original(*args, **kwargs, faceset_reader=_Reader())

    monkeypatch.setattr(module, 'MasterPipelineRunner', runner)
    monkeypatch.setattr(module, 'ReferencePipeline', FixtureSession)
    return app, {'request': payload, 'timestamp': .08}


def test_capture_is_non_invasive_and_matte_is_real_grayscale():
    image, result = arrays()
    plain = FrameCompositor(parser=SimpleNamespace(predict=lambda image: None))
    expected = plain.compose(image, result.replacements, {0: result.observations[0].observation.landmarks106}, scene_cut=True)
    session = SimpleNamespace(compositor=FrameCompositor(parser=SimpleNamespace(predict=lambda image: None)))
    buffers = collect_composite(session, image, result, WorkstationParameters())
    assert np.array_equal(expected, buffers['final'])
    assert buffers['matte'].ndim == 2
    assert buffers['matte'].max() > buffers['matte'].min()
    assert not np.array_equal(buffers['swapper'], buffers['final'])
    a = collect_composite(session, image, result, WorkstationParameters(feather_px=0))['final']
    b = collect_composite(session, image, result, WorkstationParameters(feather_px=10))['final']
    c = collect_composite(session, image, result, WorkstationParameters(feather_px=0))['final']
    assert np.array_equal(a, c) and not np.array_equal(a, b)


def test_single_batch_produces_nine_coordinate_specific_cells_and_releases(tmp_path, monkeypatch):
    app, payload = preview_fixture(tmp_path, monkeypatch)
    payload.update(x={'parameter': 'color_strength', 'values': [.1, .5, .9]},
                   y={'parameter': 'feather_px', 'values': [0, 5, 10]})
    with TestClient(app, base_url='http://127.0.0.1:8030') as client:
        response = client.post('/api/v1/workstation/preview', json=payload)
    assert response.status_code == 200, response.text
    value = response.json()
    assert value['frame_index'] == 2 and len(value['cells']) == 9
    assert [(cell['row'], cell['column']) for cell in value['cells']] == [(y, x) for y in range(3) for x in range(3)]
    for cell in value['cells']:
        assert cell['parameters']['color_strength'] == cell['coordinates']['color_strength']
        assert cell['parameters']['feather_px'] == cell['coordinates']['feather_px']
        assert cell['image'].startswith('data:image/jpeg;base64,')
    assert len({cell['image'] for cell in value['cells']}) > 3
    assert FixtureSession.instances[-1].inferred == 3  # Replay once, compose nine variants.
    assert FixtureSession.instances[-1].released and app.state.previews.scheduler.active_count == 0
    assert app.state.jobs.list() == []


def test_buffers_and_bypass_match_parameter_contract(tmp_path, monkeypatch):
    app, payload = preview_fixture(tmp_path, monkeypatch)
    with TestClient(app, base_url='http://127.0.0.1:8030') as client:
        response = client.post('/api/v1/workstation/preview', json=payload)
        assert response.status_code == 200, response.text
        assert {'detector', 'pose', 'swapper', 'matte', 'restorer', 'color', 'final'} <= response.json()['buffers'].keys()
        escaped = {**payload, 'request': {**payload['request'], 'target_path': '../roop-ultimate/private.mp4'}}
        assert client.post('/api/v1/workstation/preview', json=escaped).status_code == 422
    parameters = WorkstationParameters(restoration_blend=.8, color_strength=.9, bypass=('restorer', 'color'))
    assert parameters.composite_options().restoration_blend == parameters.composite_options().color_strength == 0


@pytest.mark.parametrize('extra', [
    {'x': {'parameter': 'feather_px', 'values': [0, 5, 10]}},
    {'x': {'parameter': 'feather_px', 'values': [0, 5, 10]}, 'y': {'parameter': 'feather_px', 'values': [1, 2, 3]}},
    {'parameters': {'feather_px': -1}}, {'parameters': {'color_strength': float('inf')}},
    {'parameters': {'bypass': ['swapper']}},
    {'x': {'parameter': 'color_strength', 'values': [0, .5, 2]}, 'y': {'parameter': 'feather_px', 'values': [1, 2, 3]}},
])
def test_invalid_sweeps_are_rejected_before_inference(tmp_path, monkeypatch, extra):
    _, payload = preview_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValidationError): PreviewRequest.model_validate({**payload, **extra})


def test_cancel_and_failure_release_admission_and_busy_gate(tmp_path, monkeypatch):
    app, payload = preview_fixture(tmp_path, monkeypatch)
    cancel = Event(); cancel.set()
    with pytest.raises(DomainError): app.state.previews.render(PreviewRequest.model_validate(payload), cancel)
    assert app.state.previews.scheduler.active_count == 0
    assert app.state.previews.lock.acquire(blocking=False)
    try:
        with pytest.raises(DomainError, match='Another preview'): app.state.previews.render(PreviewRequest.model_validate(payload), Event())
    finally: app.state.previews.lock.release()


def test_new_parameters_affect_request_identity_without_rewriting_old_identity():
    payload = {'target_path': 'roop_3d/.runtime/media/target.mp4', 'inspection_id': 'a' * 32,
               'face_mappings': [{'track_id': 'track_0000', 'faceset_id': 'alice'}]}
    old = JobRequest.model_validate(payload)
    assert 'workstation_parameters' not in old.identity_payload()
    new = JobRequest.model_validate({**payload, 'workstation_parameters': {'feather_px': 10}})
    assert new.identity_payload() != old.identity_payload()


def test_preview_seek_at_later_timestamp_without_budget_exceeded(tmp_path, monkeypatch):
    app, payload = preview_fixture(tmp_path, monkeypatch, count=1300)
    payload['timestamp'] = 48.0
    with TestClient(app, base_url='http://127.0.0.1:8030') as client:
        response = client.post('/api/v1/workstation/preview', json=payload)
    assert response.status_code == 200, response.text
    value = response.json()
    assert value['frame_index'] == 1200
    assert value['timestamp'] >= 48.0
    assert FixtureSession.instances[-1].inferred == 1
    assert 'seeked to playhead keyframe' in value['notes'][0]


@pytest.mark.parametrize('face_count', [0, 1, 2])
def test_current_frame_preview_only_swaps_an_unambiguous_face(tmp_path, monkeypatch, face_count):
    app, payload = preview_fixture(tmp_path, monkeypatch)
    request = payload['request']
    image, result = arrays()
    decoded = SimpleNamespace(image=image, frame_index=1500, timestamp_sec=60)

    def read(path, *, frame_index):
        assert path == request['target_path']
        assert frame_index == 1500
        return decoded

    monkeypatch.setattr(app.state.media.frames, 'read', read)
    monkeypatch.setattr(FixtureSession, 'set_frame_timestamp', lambda self, timestamp: None, raising=False)
    monkeypatch.setattr(FixtureSession, 'track_frame',
                        lambda self, image, **kwargs: SimpleNamespace(faces=result.observations * face_count),
                        raising=False)
    selector = {'target_path': request['target_path'], 'frame_index': 1500,
                'single_face_source': request['face_mappings'][0]['faceset_id']}
    with TestClient(app, base_url='http://127.0.0.1:8030') as client:
        response = client.post('/api/preview', json=selector)
        conflict = client.post('/api/preview', json={**selector, 'inspection_id': request['inspection_id']})
    assert conflict.status_code == 422
    session = FixtureSession.instances[-1]
    assert session.released and app.state.jobs.list() == []
    if face_count == 1:
        assert response.status_code == 200, response.text
        assert json.loads(response.headers['X-Preview-Meta'])['frame_index'] == 1500
        assert session.inferred == 1
    else:
        assert response.status_code == 422, response.text
        assert response.json()['error']['code'] == 'PREVIEW_SINGLE_FACE_REQUIRED'
        assert session.inferred == 0


def test_six_gigabyte_profile_downscales_preview_frame(tmp_path, monkeypatch):
    import av
    import hashlib
    from fractions import Fraction
    from roop_3d.core.storage import atomic_json
    from roop_3d.media.schema import FaceInspection, FaceTrack, BoundingBox, PoseRange

    target_path = tmp_path / "roop_3d/.runtime/media/target_large.mp4"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(target_path), "w") as output:
        stream = output.add_stream("libx264", rate=25)
        stream.width, stream.height, stream.pix_fmt = 800, 600, "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 25)
        stream.codec_context.max_b_frames = 0
        for index in range(8):
            image = np.full((600, 800, 3), 100, np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts, frame.time_base = index, Fraction(1, 25)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)

    digest = hashlib.sha256(target_path.read_bytes()).hexdigest()
    insp = FaceInspection(inspection_id="b" * 32, target_sha256=digest,
        detector_model_id="fixture", detector_sha256="0" * 64,
        tracks=(FaceTrack(track_id="track_0000", persistent_id=0, first_frame=0,
            last_frame=7, first_timestamp_seconds=0, last_timestamp_seconds=7 / 25,
            bounding_box=BoundingBox(x1=10, y1=10, x2=80, y2=80), pose_range=PoseRange(),
            thumbnail_base64="", sampled_detections=2),),
        decoded_frames=8, sampled_frames=8, truncated=False,
        tracking_method="iou_arcface_hungarian")
    atomic_json(tmp_path, f"roop_3d/.runtime/inspections/{insp.inspection_id}.json", insp.model_dump(mode="json"))

    app, payload = preview_fixture(tmp_path, monkeypatch)
    payload["request"]["target_path"] = "roop_3d/.runtime/media/target_large.mp4"
    payload["request"]["inspection_id"] = insp.inspection_id

    class FakeScheduled:
        profile = "6gb"
        provider = "CPUExecutionProvider"
        def release(self): pass
    monkeypatch.setattr(app.state.previews.scheduler, "try_admit", lambda key, settings, **kwargs: FakeScheduled())

    with TestClient(app, base_url="http://127.0.0.1:8030") as client:
        response = client.post("/api/v1/workstation/preview", json=payload)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["profile"] == "6gb"
    assert data["width"] <= 512
    assert data["height"] <= 512
    assert max(data["width"], data["height"]) == 512

    # Now verify 12GB profile retains full native resolution
    FakeScheduled.profile = "12gb"
    with TestClient(app, base_url="http://127.0.0.1:8030") as client:
        response12 = client.post("/api/v1/workstation/preview", json=payload)
    assert response12.status_code == 200, response12.text
    data12 = response12.json()
    assert data12["profile"] == "12gb"
    assert data12["width"] == 800
    assert data12["height"] == 600


def test_configure_temporal_installs_both_stabilizers():
    """Regression: configure_temporal raised NameError (TemporalStabilizer not imported), failing every swap preview with a 500."""
    from types import SimpleNamespace
    from roop_3d.core.settings import Settings
    from roop_3d.engine.volumetric.session import ReferencePipeline
    from roop_3d.temporal import TrackTemporalStabilizer
    from roop_3d.temporal_stabilizer import TemporalStabilizer
    stub = SimpleNamespace(tracker=SimpleNamespace(stabilizer=None), compositor=SimpleNamespace(histogram_stabilizer=None),
                           swapper=SimpleNamespace(pose_deadband=None, _hysteresis={'x': 1}))
    ReferencePipeline.configure_temporal(stub, Settings())
    assert isinstance(stub.tracker.stabilizer, TrackTemporalStabilizer)
    assert isinstance(stub.compositor.histogram_stabilizer, TemporalStabilizer)
    assert stub.swapper._hysteresis == {}


def test_single_face_index_selects_requested_face_from_left_to_right(tmp_path, monkeypatch):
    app, payload = preview_fixture(tmp_path, monkeypatch)
    request = payload["request"]
    image, result = arrays()
    right_face = SimpleNamespace(box=np.array([200, 10, 260, 70], np.float32), landmarks106=result.observations[0].observation.landmarks106, pose=(0, 0, 0))
    left_face = SimpleNamespace(box=np.array([20, 10, 80, 70], np.float32), landmarks106=result.observations[0].observation.landmarks106, pose=(0, 0, 0))
    seen_boxes = []

    def fake_infer(self, frame_image, **kwargs):
        self.inferred += 1
        seen_boxes.append([(item.track_id, float(item.observation.box[0])) for item in kwargs["tracked"].faces])
        return result

    monkeypatch.setattr(app.state.media.frames, "read", lambda path, *, frame_index: SimpleNamespace(image=image, frame_index=frame_index, timestamp_sec=60.0))
    monkeypatch.setattr(FixtureSession, "set_frame_timestamp", lambda self, timestamp: None, raising=False)
    monkeypatch.setattr(FixtureSession, "track_frame",
                        lambda self, img, **kwargs: SimpleNamespace(faces=(SimpleNamespace(track_id=0, observation=right_face),
                                                                           SimpleNamespace(track_id=1, observation=left_face))),
                        raising=False)
    monkeypatch.setattr(FixtureSession, "infer_frame", fake_infer)

    base = {"target_path": request["target_path"], "frame_index": 1500, "single_face_source": request["face_mappings"][0]["faceset_id"]}
    with TestClient(app, base_url="http://127.0.0.1:8030") as client:
        ambiguous = client.post("/api/preview", json=base)
        first = client.post("/api/preview", json={**base, "single_face_index": 0})
        second = client.post("/api/preview", json={**base, "single_face_index": 1})
    assert ambiguous.status_code == 422
    assert ambiguous.json()["error"]["code"] == "PREVIEW_SINGLE_FACE_REQUIRED"
    assert first.status_code == 200 and second.status_code == 200
    assert seen_boxes == [[(0, 20.0)], [(0, 200.0)]]


def test_identity_lock_inspection_seeks_past_max_frames_and_seeds_tracks(tmp_path, monkeypatch):
    import av
    import hashlib
    from fractions import Fraction
    from roop_3d.core.storage import atomic_json
    from roop_3d.engine.detection.track_policy import TrackPolicy
    from roop_3d.identity.report import write_report
    from roop_3d.media.schema import BoundingBox, FaceInspection, FaceTrack, PoseRange

    target_path = tmp_path / "roop_3d/.runtime/media/long_seek.mp4"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(target_path), "w") as output:
        stream = output.add_stream("mpeg4", rate=25)
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 25)
        stream.codec_context.gop_size = 10
        for index in range(120):
            frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), index % 200, np.uint8), format="bgr24")
            frame.pts, frame.time_base = index, Fraction(1, 25)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)

    digest = hashlib.sha256(target_path.read_bytes()).hexdigest()
    policy = TrackPolicy()
    insp_id = "c" * 32
    report_sha = write_report(tmp_path, {
        "inspection_id": insp_id,
        "target_sha256": digest,
        "tracking_policy_fingerprint": policy.fingerprint(),
        "tracks": {"track_0000": {"persistent_id": 0, "signature": {"centroid": [1.0] + [0.0] * 511, "anchors": [[0.9, 0.4] + [0.0] * 510]}}},
    })
    insp = FaceInspection(inspection_id=insp_id, target_sha256=digest, detector_model_id="fixture", detector_sha256="0" * 64,
                          tracks=(FaceTrack(track_id="track_0000", persistent_id=0, first_frame=0, last_frame=119,
                                            first_timestamp_seconds=0.0, last_timestamp_seconds=119 / 25.0,
                                            bounding_box=BoundingBox(x1=10, y1=10, x2=50, y2=50), pose_range=PoseRange(),
                                            thumbnail_base64="", sampled_detections=8),),
                          decoded_frames=120, sampled_frames=12, truncated=False, tracking_method="identity_lock_v1",
                          tracking_policy_fingerprint=policy.fingerprint(), detection_threshold=0.5, identity_report_sha256=report_sha)
    atomic_json(tmp_path, f"roop_3d/.runtime/inspections/{insp.inspection_id}.json", insp.model_dump(mode="json"))

    app, payload = preview_fixture(tmp_path, monkeypatch)
    payload["request"]["target_path"] = "roop_3d/.runtime/media/long_seek.mp4"
    payload["request"]["inspection_id"] = insp.inspection_id
    payload["frame_index"] = 100
    payload["timestamp"] = 4.0

    seeded_calls = []
    monkeypatch.setattr(module.PreviewService, "MAX_FRAMES", 50)
    monkeypatch.setattr(FixtureSession, "tracker", SimpleNamespace(seed_tracks=lambda seeds: seeded_calls.append(seeds)), raising=False)

    with TestClient(app, base_url="http://127.0.0.1:8030") as client:
        response = client.post("/api/v1/workstation/preview", json=payload)
    assert response.status_code == 200, response.text
    assert response.json()["frame_index"] == 100
    assert any("seeked to playhead keyframe" in note for note in response.json()["notes"])
    assert len(seeded_calls) == 1 and seeded_calls[0][0][0] == 0 and len(seeded_calls[0][0][2]) == 1

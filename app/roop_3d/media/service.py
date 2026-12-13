"""Bounded local PyAV decoding; remote protocols and external references disabled."""
from __future__ import annotations

import base64
from contextlib import closing, contextmanager
from fractions import Fraction
import json
import math
from pathlib import Path
import time
import threading
from typing import Callable, Iterator
import uuid

import av
import cv2
import numpy as np

from roop_3d.audit.isolation import sha256_file, safe_path
from roop_3d.core.errors import DomainError
from roop_3d.core.pose import as_legacy_triplet, as_pose3d, pose_cell
from roop_3d.core.settings import Settings, runtime_path
from roop_3d.core.storage import atomic_json
from roop_3d.media.detector import Detector
from roop_3d.media.frame_service import VideoFrameService
from roop_3d.engine.detection.face_tracker import FaceTracker
from roop_3d.engine.detection.track_policy import TrackPolicy
from roop_3d.identity.report import IdentityReportCollector, write_report
from roop_3d.color.description import WorkingColor, working_color
from roop_3d.media.probe import open_media, probe
from roop_3d.media.timestamps import Timestamp
from roop_3d.media.video_reader import VideoReader
from roop_3d.media.schema import (AudioTrack, BoundingBox, FaceInspection, FaceTrack, InspectRequest, MediaProbe, PoseRange,
                                  SubtitleTrack)
from roop_3d.models.catalog import ModelCatalog

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts"}


class MediaService:
    def __init__(self, root: Path, catalog: ModelCatalog, settings: Callable[[], Settings] = Settings):
        self.root = root
        self.detector = Detector(catalog, model_id=lambda: settings().detector_model_id)
        self.settings = settings
        self._color_cache: dict = {}
        from roop_3d.identity.target_lock import TargetLockStore
        self.target_locks = TargetLockStore()
        self._face_edit_lock = threading.RLock()
        # Persistent decoders + frame/detection caches for timeline scrubbing (see media/frame_service.py).
        from roop_3d.faceset.recognizer import Recognizer
        from roop_3d.faceset_loader import LandmarkEngine
        from roop_3d.media.face_analysis import FaceAnalyzer
        self.analyzer = FaceAnalyzer(self.detector, Recognizer(catalog), LandmarkEngine(root))
        self.frames = VideoFrameService(self.path, self.detector, analyzer=self.analyzer)

    def path(self, value: str) -> Path:
        try:
            path = runtime_path(value, self.root)
        except ValueError:
            raise DomainError("MEDIA_PATH_DENIED", "Media must be a local file inside the owned runtime", 422) from None
        permitted = (self.root / "roop_3d/.runtime/media", runtime_path(self.settings().output_root, self.root))
        if not any(path.is_relative_to(parent) for parent in permitted) or path.suffix.lower() not in VIDEO_SUFFIXES:
            raise DomainError("MEDIA_PATH_DENIED", "Only video files in runtime/media or runtime/outputs are accepted", 422)
        if not path.is_file():
            raise DomainError("MEDIA_NOT_FOUND", "Local video file does not exist", 404)
        return path

    @contextmanager
    def open(self, value: str) -> Iterator[av.container.InputContainer]:
        path = self.path(value)
        with open_media(path) as container:
            yield container

    def probe(self, value: str) -> MediaProbe:
        info = probe(self.path(value))
        video = info.videos[0]
        rate = video.average_rate
        duration = video.duration * video.time_base if video.duration is not None else info.duration
        audio = tuple(AudioTrack(stream_index=item.index, codec=item.codec, sample_rate=item.sample_rate,
                                 channels=item.channels, language=item.language, time_base=str(item.time_base),
                                 channel_layout=item.layout) for item in info.audio)
        return MediaProbe(container=info.container, duration_seconds=float(duration) if duration is not None else None,
                          fps=float(rate) if rate else None, fps_rational=str(rate) if rate else None,
                          width=video.width, height=video.height, video_stream_index=video.index,
                          video_codec=video.codec, declared_frame_count=video.frame_count,
                          vfr=video.vfr, vfr_state="VERIFIED_LOCAL" if video.vfr is not None else "UNKNOWN",
                          timing_sample_frames=video.sampled_frames, timing_sample_complete=video.sample_complete,
                          audio_tracks=audio, time_base=str(video.time_base), nominal_frame_rate=str(video.nominal_rate) if video.nominal_rate else None,
                          pixel_format=video.pixel_format, color_space=video.color_space_name,
                          color_range=video.color_range, rotation_degrees=video.rotation,
                          bit_depth=video.bit_depth, chroma_format=video.chroma, **self._color_fields(video),
                          subtitle_tracks=tuple(SubtitleTrack(stream_index=s.index, codec=s.codec, kind=s.kind,
                                                              language=s.language, title=s.title) for s in info.subtitles))

    @staticmethod
    def _color_fields(video) -> dict:
        from roop_3d.color import codes
        color = video.color
        return {"color_primaries": codes.name_of("primaries", color.primaries),
                "color_transfer": codes.name_of("transfer", color.transfer),
                "color_matrix": codes.name_of("matrix", color.matrix),
                "color_range_name": codes.name_of("range", color.range), "dynamic_range": color.dynamic_range,
                "color_assumed_fields": color.assumed_fields,
                "hdr_static_metadata": color.hdr.as_dict() if color.hdr else None}

    def working_color(self, value: str, hdr_policy: str = "tonemap_sdr") -> WorkingColor:
        """What the 8-bit frames of this media mean (primaries, transfer, matrix, range) under an HDR policy."""
        path = self.path(value)
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size, hdr_policy)
        cached = self._color_cache.get(key)
        if cached is None:
            video = probe(path).videos[0]
            cached = working_color(video.color, hdr_policy, (video.width, video.height))
            if len(self._color_cache) > 64:
                self._color_cache.clear()
            self._color_cache[key] = cached
        return cached

    def frame(self, value: str, timestamp: float | None, frame_index: int | None) -> np.ndarray:
        if (timestamp is None) == (frame_index is None):
            raise DomainError("FRAME_SELECTOR_INVALID", "Specify exactly one timestamp or frame_index", 422)
        if timestamp is not None and (not math.isfinite(timestamp) or not 0 <= timestamp <= 86400):
            raise DomainError("FRAME_SELECTOR_INVALID", "Timestamp must be finite and within one day", 422)
        if frame_index is not None and not 0 <= frame_index < 10000:
            raise DomainError("FRAME_SELECTOR_INVALID", "Frame index must be between 0 and 9999", 422)
        path = self.path(value)
        reader = VideoReader(path)
        if timestamp is not None:
            with self.open(value) as container:
                stream = container.streams.video[0]
                at = Fraction(str(timestamp)) + (stream.start_time or 0) * Fraction(stream.time_base)
            return reader.at(Timestamp(at.numerator, Fraction(1, at.denominator))).image
        began = time.monotonic()
        iterator = reader.frames()
        try:
            for frame in iterator:
                if time.monotonic() - began > 15:
                    raise DomainError("DECODE_BUDGET_EXCEEDED", "Requested frame exceeds the decode budget", 422)
                if frame.index == frame_index:
                    return frame.image
        finally:
            iterator.close()
        raise DomainError("FRAME_OUT_OF_RANGE", "Requested frame is beyond the video", 416)

    def preview(self, value: str, timestamp: float | None, frame_index: int | None,
                comparison_path: str | None = None) -> bytes:
        images = [self.frame(value, timestamp, frame_index)]
        if comparison_path is not None:
            images.append(self.frame(comparison_path, timestamp, frame_index))
        images = [cv2.resize(image, (max(1, int(image.shape[1] * min(720 / image.shape[0], 1280 / image.shape[1], 1))),
                                    max(1, int(image.shape[0] * min(720 / image.shape[0], 1280 / image.shape[1], 1)))))
                  for image in images]
        if len(images) == 2:
            height = min(image.shape[0] for image in images)
            images = [cv2.resize(image, (max(1, int(image.shape[1] * height / image.shape[0])), height)) for image in images]
        success, jpeg = cv2.imencode(".jpg", np.hstack(images), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not success:
            raise DomainError("PREVIEW_ENCODE_FAILED", "Preview JPEG could not be encoded", 422)
        return jpeg.tobytes()

    def _inspect_tracker(self, request: InspectRequest, sample_step: int, policy: TrackPolicy | None):
        """Build the inspection tracker, preferring the configured GPU accelerator on full-video scans."""
        settings = self.settings()
        max_missed = 30 if sample_step > 1 else 15
        if request.full_video and settings.hardware_profile != "cpu" and settings.preferred_provider != "CPUExecutionProvider":
            try:
                from roop_3d.core.hardware import probe_hardware, resolve_accelerator, resolve_hardware_profile
                from roop_3d.engine.runtime import RuntimeConfig, session_factory
                hardware = probe_hardware(settings)
                if hardware.gpus:
                    hw_profile = resolve_hardware_profile(
                        hardware.gpus[0].total_vram_mib, hardware.gpus[0].free_vram_mib, settings.hardware_profile)
                    provider = resolve_accelerator(settings.preferred_provider, hardware.advertised_providers, True)
                    if hw_profile != "cpu" and provider in ("TensorrtExecutionProvider", "CUDAExecutionProvider"):
                        runtime = RuntimeConfig(
                            provider=provider, hardware_profile=hw_profile,
                            reserve_mib=settings.memory_safety_reserve_mb,
                            precision_policy=settings.precision_policy,
                            detector_model_id=settings.detector_model_id)
                        factory = session_factory(self.detector.catalog, runtime)
                        detector = Detector(
                            self.detector.catalog, factory, model_id=lambda: self.settings().detector_model_id,
                            provider=provider, precision=settings.precision_policy)
                        tracker = FaceTracker(
                            self.detector.catalog, max_missed=max_missed, threshold=request.detection_threshold,
                            config=runtime, detector=detector, policy=policy)
                        return tracker, detector
            except Exception:
                pass
        tracker = FaceTracker(
            self.detector.catalog, max_missed=max_missed, threshold=request.detection_threshold,
            detector=self.detector, policy=policy)
        return tracker, self.detector

    def inspect(self, request: InspectRequest) -> FaceInspection:
        path = self.path(request.path)
        _, digest = sha256_file(path)
        records: dict[int, dict] = {}
        samples = decoded = 0
        complete = True
        began = time.monotonic()
        detector_record = self.detector.catalog.detector()
        recognizer_record = self.detector.catalog.recognizer()
        policy = TrackPolicy() if request.identity_lock else None
        sample_step = 1
        with self.open(request.path) as container:
            stream = container.streams.video[0]
            origin = (stream.start_time or 0) * Fraction(stream.time_base)
            if request.full_video:
                fps = float(stream.average_rate or stream.guessed_rate or 30)
                total_frames = int(stream.frames or 0)
                if total_frames <= 0 and stream.duration and stream.time_base:
                    total_frames = int(round(float(stream.duration * Fraction(stream.time_base)) * fps))
                if total_frames > 450:
                    sample_step = max(1, min(max(1, int(round(fps / 3.0))), total_frames // 400))
        tracker, scan_detector = self._inspect_tracker(request, sample_step, policy)
        collector = (IdentityReportCollector(policy, detection_threshold=request.detection_threshold,
                                             segment_gap=sample_step)
                     if policy is not None else None)
        inspection_id = uuid.uuid4().hex
        cuts: list[int] = []
        fast_scan = bool(request.full_video)
        try:
            with closing(VideoReader(path).frames(sample_step=sample_step)) as frames:
                for index, frame in enumerate(frames):
                    decoded = index + 1
                    image = frame.image
                    if image is None:
                        continue
                    tracked = tracker.process(image, include106=not fast_scan, include478=not fast_scan)
                    if tracker.scene_cut and len(cuts) < 64:
                        cuts.append(index)
                    at = max(0.0, float(frame.timestamp.seconds - origin))
                    if collector is not None:
                        collector.observe(index, at, image, tracked)
                    for face in tracked:
                        observation = face.observation
                        box = observation.box
                        yaw, pitch, roll = pose = as_legacy_triplet(observation.pose)
                        if face.track_id not in records:
                            if len(records) >= 64:
                                complete = False
                                break
                            x1, y1, x2, y2 = box.astype(int)
                            h, w = image.shape[:2]
                            x1_c, y1_c = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
                            x2_c, y2_c = max(x1_c + 1, min(x2, w)), max(y1_c + 1, min(y2, h))
                            crop = cv2.resize(image[y1_c:y2_c, x1_c:x2_c], (128, 128))
                            success, jpg = cv2.imencode(".jpg", crop)
                            if not success:
                                raise DomainError("PREVIEW_ENCODE_FAILED", "Face thumbnail could not be encoded", 422)
                            records[face.track_id] = dict(first=index, last=index, first_at=at, last_at=at,
                                box=box, pose_min=[yaw, pitch, roll], pose_max=[yaw, pitch, roll], count=1,
                                scene_id=face.scene_id, thumbnail=base64.b64encode(jpg).decode("ascii"))
                        else:
                            item = records[face.track_id]
                            item.update(last=index, last_at=at, count=item["count"] + 1)
                            item["pose_min"] = np.minimum(item["pose_min"], pose).tolist()
                            item["pose_max"] = np.maximum(item["pose_max"], pose).tolist()
                    if sample_step > 1 or frame.key_frame or index == 0:
                        samples += 1
                    if (not complete or (not request.full_video and
                            (decoded >= request.max_decoded_frames or samples >= request.max_samples))
                            or time.monotonic() - began > request.time_budget_seconds):
                        complete = False
                        break
        finally:
            tracker.release()
            if scan_detector is not self.detector:
                scan_detector.release_for_build()
        if sha256_file(path)[1] != digest:
            raise DomainError("MEDIA_CHANGED", "Video changed during inspection")
        identity_extra: dict = {}
        identity_warnings: tuple[str, ...] = ()
        if collector is not None:
            document = collector.finalize(inspection_id=inspection_id, target_sha256=digest, events=tracker.events,
                                          events_dropped=tracker.events_dropped, scene_cut_frames=cuts,
                                          decoded_frames=decoded, truncated=not complete)
            identity_extra = dict(tracking_policy_fingerprint=policy.fingerprint(),
                                  detection_threshold=request.detection_threshold,
                                  identity_report_sha256=write_report(self.root, document))
            identity_warnings = ("Identity lock: faces whose identity is uncertain or ambiguous are never swapped.",
                                 "Identity thresholds are uncalibrated heuristics; review the contact sheet before locking.")
            if not complete:
                identity_warnings += ("Inspection stopped early; later appearances of a person may be unreviewed.",)
        result = FaceInspection(inspection_id=inspection_id, target_sha256=digest,
            detector_model_id=detector_record["model_id"], detector_sha256=detector_record["sha256"],
            recognizer_model_id=recognizer_record["model_id"], recognizer_sha256=recognizer_record["sha256"],
            decoded_frames=decoded, sampled_frames=samples, truncated=not complete,
            tracking_method="identity_lock_v1" if collector is not None else "iou_arcface_hungarian",
            scene_cut_frames=tuple(cuts), **identity_extra,
            tracks=tuple(FaceTrack(track_id=f"track_{identity:04d}", persistent_id=identity,
                scene_id=item["scene_id"], landmark_count=106, first_frame=item["first"], last_frame=item["last"],
                first_timestamp_seconds=item["first_at"], last_timestamp_seconds=item["last_at"],
                bounding_box=BoundingBox(**dict(zip(("x1", "y1", "x2", "y2"), item["box"]))),
                pose_range=PoseRange(yaw_degrees=(item["pose_min"][0], item["pose_max"][0]),
                    pitch_degrees=(item["pose_min"][1], item["pose_max"][1]),
                    roll_degrees=(item["pose_min"][2], item["pose_max"][2]),
                    method="five_point_geometric_estimate", yaw_pitch_state="CANDIDATE"),
                sampled_detections=item["count"],
                thumbnail_base64=(collector.best_thumbnail(identity) if collector is not None else None) or item["thumbnail"])
                for identity, item in records.items()),
            warnings=("IoU and ArcFace assignment can still split or merge tracks; review mappings.",
                      "Yaw and pitch are uncalibrated geometric estimates, not reconstructed 3D pose.",
                      "persistent_id is the integer engine track ID; track_id retains the job mapping label.",
                      *identity_warnings))
        atomic_json(self.root, f"roop_3d/.runtime/inspections/{result.inspection_id}.json", result.model_dump(mode="json"))
        return result

    def detect_frame_faces(self, value: str, timestamp: float | None = None,
                           frame_index: int | None = None, threshold: float = 0.5) -> dict:
        with self._face_edit_lock:
            return self._detect_frame_faces(value, timestamp, frame_index, threshold)

    def _detect_frame_faces(self, value: str, timestamp: float | None,
                            frame_index: int | None, threshold: float) -> dict:
        path = self.path(value)
        _, digest = sha256_file(path)

        info = self.probe(value)
        fps = info.fps or 30.0
        width = info.width
        height = info.height

        if timestamp is None and frame_index is None:
            timestamp = 0.0
            frame_index = 0
        elif timestamp is not None and frame_index is None:
            frame_index = int(round(timestamp * fps))
        elif frame_index is not None and timestamp is None:
            timestamp = float(frame_index / fps)

        image = self.frame(value, timestamp, None)
        retained, detector_record = self.detector.detect(image, threshold=threshold)
        from roop_3d.engine.detection.dense_landmarks import geometric_pose
        from roop_3d.media.face_analysis import agrees_with_106, five_point_plausible
        filtered = []
        for box, points in retained:
            ok, _ = five_point_plausible(box, points)
            if not ok:
                continue
            bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
            border_or_small = bw < 56.0 or bh < 56.0 or box[0] <= 2.0 or box[1] <= 2.0 or box[2] >= width - 2.0 or box[3] >= height - 2.0
            engine = getattr(self.analyzer, "engine", None)
            if border_or_small and engine is not None and getattr(engine, "has_106", False):
                kps106 = engine.landmarks106(image, box)
                if kps106 is not None:
                    agreed, _ = agrees_with_106(box, points, kps106)
                    if not agreed:
                        continue
            filtered.append((box, points))
        retained = filtered
        recognizer_record = self.detector.catalog.recognizer()

        inspections_dir = safe_path(self.root, "roop_3d/.runtime/inspections")
        inspections_dir.mkdir(parents=True, exist_ok=True)

        existing_inspection = None
        for insp_path in inspections_dir.glob("*.json"):
            try:
                insp_data = json.loads(insp_path.read_text("utf-8"))
                if insp_data.get("target_sha256") == digest:
                    existing_inspection = FaceInspection.model_validate(insp_data)
                    break
            except Exception:
                continue

        if not retained:
            return {
                "inspection_id": existing_inspection.inspection_id if existing_inspection else "",
                "faces": [],
                "inspection": existing_inspection.model_dump(mode="json") if existing_inspection else None,
            }

        faces_output = []
        new_tracks = list(existing_inspection.tracks) if existing_inspection else []
        from roop_3d.identity.target_lock import FaceRef
        registry = self.target_locks.registry(value)
        refs = []
        for box, points in retained:
            pose = as_pose3d(geometric_pose(points))
            embedding = self.analyzer.recognizer.embed(image, points)
            refs.append(FaceRef(embedding, pose.yaw, pose.pitch, pose.roll, box.tolist()))
        associations = registry.associate(refs, frame_index, learn=True)
        next_track = max((t.persistent_id or 0 for t in new_tracks), default=-1) + 1

        for idx, (box, points) in enumerate(retained):
            x1, y1, x2, y2 = box.astype(int)
            x1_cl = max(0, min(x1, width - 1))
            y1_cl = max(0, min(y1, height - 1))
            x2_cl = max(x1_cl + 1, min(x2, width))
            y2_cl = max(y1_cl + 1, min(y2, height))

            crop = cv2.resize(image[y1_cl:y2_cl, x1_cl:x2_cl], (128, 128))
            success, jpg = cv2.imencode(".jpg", crop)
            thumb_b64 = base64.b64encode(jpg).decode("ascii") if success else ""

            yaw, pitch, roll = geometric_pose(points)
            pose3d = as_pose3d((yaw, pitch, roll))

            cluster = registry.clusters[associations[idx].cluster_id]
            if cluster.track_id is None:
                # Reuse an inspection track only with an observation at this frame.
                from roop_3d.media.detector import iou
                exact = [t for t in new_tracks if t.first_frame == frame_index and iou(
                    np.array([t.bounding_box.x1, t.bounding_box.y1, t.bounding_box.x2, t.bounding_box.y2]), box) >= .6]
                cluster.track_id = exact[0].track_id if len(exact) == 1 else f'track_{next_track:04d}'
                if not exact:
                    next_track += 1
            track_id = cluster.track_id
            existing = next((t for t in new_tracks if t.track_id == track_id), None)
            bbox_norm = [float(x1 / width), float(y1 / height), float(x2 / width), float(y2 / height)]
            landmarks5_norm = [[float(p[0] / width), float(p[1] / height)] for p in points]

            face_item = {
                "id": f"{track_id}_{frame_index}",
                "track_id": track_id,
                "frame_index": frame_index,
                "timestamp": timestamp,
                "bbox": bbox_norm,
                "landmarks5": landmarks5_norm,
                "confidence": 0.98,
                "pose": {"yaw": yaw, "pitch": pitch, "roll": roll},   # legacy frame (pitch + = down), kept for existing clients
                "pose3d": pose3d.model_dump(), "pose_cell": pose_cell(pose3d).name,   # standard frame (pitch + = up)
                "thumbnail_base64": thumb_b64,
            }
            faces_output.append(face_item)

            track_obj = FaceTrack(
                track_id=track_id,
                persistent_id=existing.persistent_id if existing else int(track_id.removeprefix('track_')),
                scene_id=0,
                landmark_count=5,
                first_frame=frame_index,
                last_frame=frame_index,
                first_timestamp_seconds=timestamp,
                last_timestamp_seconds=timestamp,
                bounding_box=BoundingBox(x1=float(x1_cl), y1=float(y1_cl), x2=float(x2_cl), y2=float(y2_cl)),
                pose_range=PoseRange(
                    yaw_degrees=(yaw, yaw),
                    pitch_degrees=(pitch, pitch),
                    roll_degrees=(roll, roll),
                    method="five_point_geometric_estimate",
                    yaw_pitch_state="CANDIDATE",
                ),
                thumbnail_base64=thumb_b64,
                sampled_detections=1,
            )
            if existing is None:
                new_tracks.append(track_obj)
            else:
                def widen(current, value):
                    # A track whose pose was never measured has no range yet: this observation starts it.
                    return (value, value) if current is None else (min(current[0], value), max(current[1], value))
                pose_range = existing.pose_range.model_copy(update={
                    'yaw_degrees': widen(existing.pose_range.yaw_degrees, yaw),
                    'pitch_degrees': widen(existing.pose_range.pitch_degrees, pitch),
                    'roll_degrees': widen(existing.pose_range.roll_degrees, roll),
                })
                new_tracks[new_tracks.index(existing)] = existing.model_copy(update={
                    'first_frame': min(existing.first_frame, frame_index), 'last_frame': max(existing.last_frame, frame_index),
                    'first_timestamp_seconds': min(existing.first_timestamp_seconds, timestamp),
                    'last_timestamp_seconds': max(existing.last_timestamp_seconds, timestamp),
                    'sampled_detections': len(cluster.seen), 'pose_range': pose_range,
                })

        inspection_id = existing_inspection.inspection_id if existing_inspection else uuid.uuid4().hex
        inspection_obj = FaceInspection(
            inspection_id=inspection_id,
            target_sha256=digest,
            detector_model_id=detector_record["model_id"],
            detector_sha256=detector_record["sha256"],
            recognizer_model_id=recognizer_record["model_id"],
            recognizer_sha256=recognizer_record["sha256"],
            decoded_frames=max(1, frame_index + 1, existing_inspection.decoded_frames if existing_inspection else 0),
            sampled_frames=max(1, existing_inspection.sampled_frames if existing_inspection else 0),
            truncated=False,
            tracking_method="iou_arcface_hungarian",
            scene_cut_frames=(),
            tracks=tuple(new_tracks),
            warnings=("Target face selected directly from frame preview.",),
        )
        atomic_json(self.root, f"roop_3d/.runtime/inspections/{inspection_id}.json",
                    inspection_obj.model_dump(mode="json"))

        return {
            "inspection_id": inspection_id,
            "faces": faces_output,
            "inspection": inspection_obj.model_dump(mode="json"),
        }

    def segment_boundaries(self, path_str: str, max_segment_duration: float = 15.0) -> list[dict]:
        target = self.path(path_str)
        probe_res = self.probe(path_str)
        total_duration = probe_res.duration_seconds or 0.0
        if total_duration <= 0.0:
            return [{"segment_index": 0, "start_seconds": 0.0, "end_seconds": None, "duration": 0.0}]

        if total_duration <= max_segment_duration:
            return [{"segment_index": 0, "start_seconds": 0.0, "end_seconds": round(total_duration, 3), "duration": round(total_duration, 3)}]

        keyframes: list[float] = [0.0]
        try:
            with self.open(path_str) as container:
                stream = container.streams.video[0]
                time_base = Fraction(stream.time_base)
                start_pts = stream.start_time or 0
                for packet in container.demux(stream):
                    if packet.is_keyframe and packet.pts is not None:
                        sec = float((packet.pts - start_pts) * time_base)
                        if sec > 0.05 and (not keyframes or sec - keyframes[-1] >= 0.5):
                            keyframes.append(sec)
        except Exception:
            pass

        if len(keyframes) <= 1:
            step = max_segment_duration
            cuts = [i * step for i in range(int(math.ceil(total_duration / step)) + 1)]
            cuts[-1] = total_duration
        else:
            cuts = [0.0]
            current_target = max_segment_duration
            while current_target < total_duration - 1.0:
                candidates = [k for k in keyframes if k > cuts[-1] + 1.0 and k <= current_target + max_segment_duration * 0.5]
                if candidates:
                    best = min(candidates, key=lambda k: abs(k - current_target))
                    cuts.append(best)
                    current_target = best + max_segment_duration
                else:
                    after = [k for k in keyframes if k > cuts[-1] + 1.0]
                    if after:
                        cuts.append(after[0])
                        current_target = after[0] + max_segment_duration
                    else:
                        break
            if cuts[-1] < total_duration:
                cuts.append(total_duration)

        segments = []
        for idx in range(len(cuts) - 1):
            start_t = round(cuts[idx], 3)
            end_t = round(cuts[idx + 1], 3)
            segments.append({
                "segment_index": idx,
                "start_seconds": start_t,
                "end_seconds": end_t,
                "duration": round(end_t - start_t, 3)
            })
        return segments

    def concat_segments(self, segment_paths: list[str], output_filename: str | None = None) -> dict:
        import subprocess
        import shutil
        if not segment_paths:
            raise DomainError("SEGMENTS_EMPTY", "No segment paths provided", 422)

        resolved_paths = [self.path(p) for p in segment_paths]
        for p in resolved_paths:
            if not p.is_file():
                raise DomainError("SEGMENT_FILE_MISSING", f"Segment file {p.name} does not exist", 404)

        out_name = output_filename or f"roop3d_concat_{uuid.uuid4().hex[:12]}.mp4"
        if not out_name.endswith(".mp4"):
            out_name += ".mp4"

        output_dir = runtime_path(self.settings().output_root, self.root)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_file = output_dir / out_name

        token = uuid.uuid4().hex
        temp_list = self.root / f"roop_3d/outputs/{token}_list.txt"
        temp_list.parent.mkdir(parents=True, exist_ok=True)

        lines = [f"file '{p.resolve().as_posix()}'\n" for p in resolved_paths]
        temp_list.write_text("".join(lines), encoding="utf-8")

        ffmpeg_exe = shutil.which("ffmpeg") or "ffmpeg"
        try:
            cmd = [
                ffmpeg_exe, "-y", "-f", "concat", "-safe", "0",
                "-i", str(temp_list), "-c", "copy", str(out_file)
            ]
            subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as err:
            temp_list.unlink(missing_ok=True)
            raise DomainError("CONCAT_FAILED", f"FFmpeg stream copy failed: {err.stderr[-200:] if err.stderr else 'unknown'}", 500)
        finally:
            temp_list.unlink(missing_ok=True)

        try:
            out_rel = out_file.relative_to(self.root).as_posix()
            out_probe = self.probe(out_rel)
            total_frames = out_probe.declared_frame_count or 0
        except Exception:
            out_rel = out_file.relative_to(self.root).as_posix()
            total_frames = 0

        return {
            "output_path": out_rel,
            "frames": total_frames,
            "segments_concatenated": len(segment_paths)
        }

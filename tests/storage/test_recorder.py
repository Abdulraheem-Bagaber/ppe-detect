"""EventRecorder and snapshots: event JSON + JPEG + database row, faces blurred."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

import ppe.api.render as render
from ppe.cli import app as cli_app
from ppe.config.schema import AppConfig, StorageConfig
from ppe.core.types import BBox, Detection, PersonAssessment, PPEClass, ViolationEvent
from ppe.pipeline.runner import FrameResult
from ppe.storage import EventRecorder, EventStore
from ppe.storage.snapshots import snapshot_path

START = datetime(2026, 11, 29, 9, 0, tzinfo=UTC)
PERSON = Detection(BBox(200, 100, 300, 400), PPEClass.PERSON, 0.9)


def config_for(tmp_path: Path) -> AppConfig:
    return AppConfig(
        storage=StorageConfig(
            db_path=str(tmp_path / "events.db"), snapshot_dir=str(tmp_path / "snaps")
        )
    )


def frame_with_event(**event_fields: object) -> tuple[np.ndarray, FrameResult, ViolationEvent]:
    frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    fields: dict[str, object] = {
        "track_id": 7,
        "missing": PPEClass.ppe_items(),
        "first_frame_index": 10,
        "frame_index": 70,
        "timestamp_s": 12.5,
        "started_at_s": 10.5,
        "person_box": PERSON.box,
        "streak_length": 60,
        "mean_person_confidence": 0.87654,
    }
    fields.update(event_fields)
    event = ViolationEvent(**fields)  # type: ignore[arg-type]
    assessment = PersonAssessment(person=PERSON, missing=event.missing, track_id=7)
    result = FrameResult(
        frame_index=70,
        timestamp_s=12.5,
        detections=[PERSON],
        tracks=[],
        assessments=[assessment],
        events=[event],
    )
    return frame, result, event


class TestRecorder:
    def test_records_the_event_json_snapshot_and_row(self, tmp_path: Path) -> None:
        config = config_for(tmp_path)
        store = EventStore(config.storage.db_path)
        frame, result, event = frame_with_event()

        [stored] = EventRecorder("gate-1", store, config, START).record(frame, result)

        assert stored.event_id == event.event_id
        assert stored.camera_id == "gate-1"
        assert stored.type == "no_ppe"
        assert stored.track_id == 7
        assert stored.confidence == 0.8765
        assert stored.missing == ("helmet", "vest")
        # Event time = source start + video/stream seconds.
        assert stored.timestamp == "2026-11-29T09:00:12.500+00:00"
        assert stored.started_at == "2026-11-29T09:00:10.500+00:00"
        assert store.get(event.event_id) == stored

    def test_the_snapshot_is_a_readable_jpeg_in_a_per_camera_per_day_folder(
        self, tmp_path: Path
    ) -> None:
        config = config_for(tmp_path)
        frame, result, event = frame_with_event()
        [stored] = EventRecorder(
            "gate-1", EventStore(config.storage.db_path), config, START
        ).record(frame, result)
        expected = snapshot_path(
            config.storage.snapshot_dir, "gate-1", "2026-11-29", event.event_id
        )
        assert stored.snapshot_path == expected.as_posix()
        image = cv2.imread(str(expected))
        assert image is not None and image.shape == frame.shape

    def test_every_snapshot_goes_through_face_blurring(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[int] = []
        real = render.anonymise

        def spy(frame: np.ndarray, persons: list[Detection], cfg: object) -> np.ndarray:
            calls.append(len(persons))
            return real(frame, persons, cfg)  # type: ignore[arg-type]

        monkeypatch.setattr(render, "anonymise", spy)
        config = config_for(tmp_path)
        frame, result, _ = frame_with_event()
        EventRecorder("gate-1", EventStore(config.storage.db_path), config, START).record(
            frame, result
        )
        assert calls == [1]

    def test_the_head_region_in_the_snapshot_is_blurred(self, tmp_path: Path) -> None:
        config = config_for(tmp_path)
        frame, result, _ = frame_with_event()
        [stored] = EventRecorder(
            "gate-1", EventStore(config.storage.db_path), config, START
        ).record(frame, result)
        snap = cv2.imread(str(stored.snapshot_path))
        head = (slice(130, 160), slice(225, 275))  # inside the head band, clear of labels
        assert snap[head].std() < frame[head].std() / 3

    def test_a_failed_snapshot_still_stores_the_event(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(*_: object) -> np.ndarray:
            raise RuntimeError("blur failed")

        monkeypatch.setattr(render, "anonymise", broken)
        config = config_for(tmp_path)
        store = EventStore(config.storage.db_path)
        frame, result, event = frame_with_event()
        [stored] = EventRecorder("gate-1", store, config, START).record(frame, result)
        assert stored.snapshot_path is None
        assert store.get(event.event_id) is not None
        assert not (tmp_path / "snaps").exists() or not any((tmp_path / "snaps").rglob("*.jpg"))

    def test_frames_without_events_store_nothing(self, tmp_path: Path) -> None:
        config = config_for(tmp_path)
        store = EventStore(config.storage.db_path)
        frame, _, _ = frame_with_event()
        quiet = FrameResult(
            frame_index=1, timestamp_s=0.0, detections=[], tracks=[], assessments=[]
        )
        assert EventRecorder("gate-1", store, config, START).record(frame, quiet) == []
        assert store.count() == 0

    def test_a_naive_start_time_is_refused(self, tmp_path: Path) -> None:
        config = config_for(tmp_path)
        with pytest.raises(ValueError, match="timezone-aware"):
            EventRecorder("g", EventStore(config.storage.db_path), config, datetime(2026, 1, 1))

    def test_odd_camera_ids_make_safe_folder_names(self) -> None:
        path = snapshot_path("snaps", "gate 1/../x", "2026-11-29", "e1")
        assert path == Path("snaps") / "gate_1____x" / "2026-11-29" / "e1.jpg"


class TestCli:
    def test_watch_records_events_from_a_video_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.pipeline.test_runner import WORKER, ScriptedDetector, person, vest

        clip = tmp_path / "yard.mp4"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
        for _ in range(40):  # 4 s of video
            writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
        writer.release()

        config_file = tmp_path / "cfg.yaml"
        config_file.write_text(
            f"storage:\n  db_path: {(tmp_path / 'e.db').as_posix()}\n"
            f"  snapshot_dir: {(tmp_path / 'snaps').as_posix()}\n"
        )
        detector = ScriptedDetector([[person(*WORKER), vest(320.0, 220.0)]])
        monkeypatch.setattr("ppe.detection.factory.build_detector", lambda _cfg: detector)
        # watch installs a Ctrl+C handler; keep it from replacing pytest's own.
        monkeypatch.setattr("signal.signal", lambda *_: None)

        result = CliRunner().invoke(cli_app, ["watch", str(clip), "--config", str(config_file)])
        assert result.exit_code == 0, result.output

        listing = CliRunner().invoke(cli_app, ["events", "--config", str(config_file)])
        assert "yard" in listing.output and "no_helmet" in listing.output
        assert "per type:   {'no_helmet': 1}" in listing.output

    def test_events_on_an_empty_database(self, tmp_path: Path) -> None:
        config_file = tmp_path / "cfg.yaml"
        config_file.write_text(f"storage:\n  db_path: {(tmp_path / 'e.db').as_posix()}\n")
        result = CliRunner().invoke(cli_app, ["events", "--config", str(config_file)])
        assert "no events" in result.output

    def test_watch_rejects_an_unknown_camera(self, tmp_path: Path) -> None:
        result = CliRunner().invoke(cli_app, ["watch", "no-such-camera"])
        assert result.exit_code != 0

    def test_watch_with_db_keeps_measurements_out_of_the_main_database(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.pipeline.test_runner import WORKER, ScriptedDetector, person, vest

        clip = tmp_path / "measure.mp4"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
        for _ in range(40):
            writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
        writer.release()
        main_db = tmp_path / "main" / "events.db"
        config_file = tmp_path / "cfg.yaml"
        config_file.write_text(f"storage:\n  db_path: {main_db.as_posix()}\n")
        detector = ScriptedDetector([[person(*WORKER), vest(320.0, 220.0)]])
        monkeypatch.setattr("ppe.detection.factory.build_detector", lambda _cfg: detector)
        monkeypatch.setattr("signal.signal", lambda *_: None)

        measure_db = tmp_path / "measure" / "events.db"
        args = ["watch", str(clip), "--config", str(config_file), "--db", str(measure_db)]
        assert CliRunner().invoke(cli_app, args).exit_code == 0
        assert EventStore(measure_db).count() == 1
        assert any((tmp_path / "measure" / "events").rglob("*.jpg"))
        assert not main_db.exists()

        refused = CliRunner().invoke(
            cli_app, ["watch", str(clip), "--config", str(config_file), "--db", str(main_db)]
        )
        assert refused.exit_code != 0 and "main event database" in refused.output

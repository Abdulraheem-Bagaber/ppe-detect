"""Labels never overlap the top-left info panel ("faces blurred", time)."""

from __future__ import annotations

import numpy as np

from ppe.api.render import HEADER_H, HEADER_W, annotate
from ppe.config.schema import AppConfig
from ppe.core.types import BBox, Detection, PersonAssessment, PPEClass
from ppe.pipeline.runner import FrameResult

FRAME = np.full((480, 640, 3), 120, dtype=np.uint8)


def _result(person_box: BBox | None) -> FrameResult:
    if person_box is None:
        return FrameResult(frame_index=0, timestamp_s=1.0, detections=[], tracks=[], assessments=[])
    person = Detection(person_box, PPEClass.PERSON, 0.9)
    vest = Detection(
        BBox(person_box.x1 + 5, person_box.y1 + 2, person_box.x1 + 60, person_box.y1 + 40),
        PPEClass.VEST,
        0.8,
    )
    assessment = PersonAssessment(person=person, missing=frozenset({PPEClass.HELMET}), track_id=5)
    return FrameResult(
        frame_index=0,
        timestamp_s=1.0,
        detections=[person, vest],
        tracks=[],
        assessments=[assessment],
    )


def test_a_person_in_the_top_left_corner_leaves_the_header_untouched() -> None:
    """The snapshot case from step 3: '#5 NO helmet' was drawn over 'faces blurred'."""
    config = AppConfig()
    empty = annotate(FRAME, _result(None), config)
    crowded = annotate(FRAME, _result(BBox(4, 4, 160, 400)), config)
    header = (slice(0, HEADER_H), slice(0, HEADER_W))
    assert np.array_equal(empty[header], crowded[header])


def test_the_label_is_still_drawn_just_below_the_header() -> None:
    config = AppConfig()
    plain = annotate(FRAME, _result(BBox(4, 4, 160, 400)), config)
    below = plain[HEADER_H : HEADER_H + 24, 4:150]
    red = (below[..., 2] > 200) & (below[..., 0] < 60) & (below[..., 1] < 60)
    assert red.any(), "the violation label should sit just under the header panel"


def test_people_lower_down_are_labelled_where_they_were() -> None:
    config = AppConfig()
    image = annotate(FRAME, _result(BBox(300, 200, 400, 450)), config)
    above_box = image[180:200, 300:420]
    red = (above_box[..., 2] > 200) & (above_box[..., 0] < 60) & (above_box[..., 1] < 60)
    assert red.any()

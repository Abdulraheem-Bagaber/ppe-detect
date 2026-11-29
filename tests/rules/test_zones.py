"""Tests for zone filtering. The event engine has its own file, test_event_engine.py."""

from __future__ import annotations

import pytest

from ppe.config.schema import ZoneConfig, ZonesConfig
from ppe.core.errors import GeometryError
from ppe.core.types import BBox, Detection, PPEClass
from ppe.rules.zones import anchor_point, in_scope, point_in_polygon, zone_for

SQUARE = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]


def person_at(x1: float, y1: float, x2: float, y2: float, conf: float = 0.9) -> Detection:
    return Detection(BBox(x1, y1, x2, y2), PPEClass.PERSON, conf)


class TestPointInPolygon:
    def test_inside(self) -> None:
        assert point_in_polygon((50.0, 50.0), SQUARE)

    def test_outside(self) -> None:
        assert not point_in_polygon((150.0, 50.0), SQUARE)

    def test_on_an_edge_counts_as_inside(self) -> None:
        """Zone boundaries get drawn along walkways; people stand on them."""
        assert point_in_polygon((50.0, 0.0), SQUARE)
        assert point_in_polygon((0.0, 50.0), SQUARE)

    def test_on_a_vertex_counts_as_inside(self) -> None:
        assert point_in_polygon((0.0, 0.0), SQUARE)

    def test_concave_polygon_excludes_the_notch(self) -> None:
        """An L-shape: the missing quadrant must not count as inside."""
        l_shape = [
            (0.0, 0.0),
            (100.0, 0.0),
            (100.0, 50.0),
            (50.0, 50.0),
            (50.0, 100.0),
            (0.0, 100.0),
        ]
        assert point_in_polygon((25.0, 75.0), l_shape)
        assert not point_in_polygon((75.0, 75.0), l_shape)

    def test_a_degenerate_polygon_is_rejected(self) -> None:
        with pytest.raises(GeometryError, match="at least 3 vertices"):
            point_in_polygon((1.0, 1.0), [(0.0, 0.0), (1.0, 1.0)])


class TestAnchorPoint:
    BOX = BBox(100.0, 200.0, 200.0, 500.0)

    def test_bottom_centre_is_where_the_feet_are(self) -> None:
        assert anchor_point(self.BOX, "bottom_centre") == (150.0, 500.0)

    def test_centre(self) -> None:
        assert anchor_point(self.BOX, "centre") == (150.0, 350.0)

    def test_unknown_anchor_is_rejected(self) -> None:
        with pytest.raises(GeometryError, match="unknown zone anchor"):
            anchor_point(self.BOX, "elbow")


class TestZoneScope:
    def _zones(self, **kwargs: object) -> ZonesConfig:
        return ZonesConfig(
            zones=[ZoneConfig(zone_id="bay", polygon=SQUARE)],
            **kwargs,  # type: ignore[arg-type]
        )

    def test_a_worker_standing_in_the_zone_is_in_scope(self) -> None:
        worker = person_at(40.0, 20.0, 60.0, 90.0)  # feet at (50, 90)
        assert in_scope(worker, self._zones())

    def test_a_worker_outside_the_zone_is_not_evaluated(self) -> None:
        worker = person_at(400.0, 20.0, 460.0, 90.0)
        assert not in_scope(worker, self._zones())

    def test_leaning_over_the_boundary_still_belongs_to_the_zone(self) -> None:
        """Feet inside, head outside: they are standing in the work area."""
        leaning = person_at(80.0, -40.0, 120.0, 95.0)  # feet at (100, 95)
        assert in_scope(leaning, self._zones())

    def test_zone_for_names_the_zone(self) -> None:
        worker = person_at(40.0, 20.0, 60.0, 90.0)
        zone = zone_for(worker, self._zones())
        assert zone is not None
        assert zone.zone_id == "bay"

    def test_a_disabled_zone_does_not_capture_anyone(self) -> None:
        config = ZonesConfig(zones=[ZoneConfig(zone_id="bay", polygon=SQUARE, enabled=False)])
        worker = person_at(40.0, 20.0, 60.0, 90.0)
        assert zone_for(worker, config) is None

    def test_no_zones_means_the_whole_frame(self) -> None:
        assert in_scope(person_at(900.0, 900.0, 950.0, 990.0), ZonesConfig())

    def test_no_zones_can_instead_mean_nothing_is_evaluated(self) -> None:
        config = ZonesConfig(evaluate_when_no_zones=False)
        assert not in_scope(person_at(40.0, 20.0, 60.0, 90.0), config)

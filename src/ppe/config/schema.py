"""Typed configuration tree.

Every threshold in the system is declared here and nowhere else. If a magic
number appears in ``src/ppe`` outside this module, that is a bug: the whole
argument for a separate rule layer is that the business rule is tunable
without retraining, which only holds if the knobs are actually in config.

Values may be overridden by environment variables using the ``PPE_`` prefix
and ``__`` as the nesting delimiter, e.g. ``PPE_DEBOUNCE__PERSISTENCE_S=3``.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from ppe.core.types import PPEClass


class _Base(BaseModel):
    """Reject unknown keys, so a typo in YAML fails loudly instead of silently."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelConfig(_Base):
    """Detector backend selection and inference thresholds."""

    backend: str = Field(default="ultralytics", description="'ultralytics' or 'onnx'.")
    weights: str = Field(default="runs/train/baseline/weights/best.pt")
    imgsz: int = Field(default=640, gt=0)
    conf_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    max_detections: int = Field(default=300, gt=0)
    device: str = Field(default="auto", description="'auto', 'cpu', 'cuda', 'cuda:0'.")
    class_map: dict[int, PPEClass] = Field(
        default={0: PPEClass.PERSON, 1: PPEClass.HELMET, 2: PPEClass.VEST},
        description="Model class index -> our vocabulary. Owned by the dataset build.",
    )


class ItemRule(_Base):
    """Geometric rule for associating one PPE class with a person.

    The band is expressed as fractions of the person's own box height, which
    makes the rule scale-invariant: identical behaviour for a distant worker
    80px tall and a near one 800px tall.
    """

    band_top: float = Field(ge=0.0, le=1.0)
    band_bottom: float = Field(ge=0.0, le=1.0)
    min_containment: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Fraction of the item's area that must fall inside the person box.",
    )
    max_centre_offset: float = Field(
        default=0.6,
        ge=0.0,
        description=(
            "Max horizontal distance from the person's centreline, as a fraction of "
            "half the person's width. Stops a neighbour's helmet being borrowed."
        ),
    )
    min_confidence: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Items below this are ignored for association.",
    )

    # Once a candidate clears the gates above, these decide which person wins
    # it when several are plausible. They are weights rather than constants in
    # code so the ranking can be retuned for a site without a release.
    weight_containment: float = Field(default=0.6, ge=0.0, le=1.0)
    weight_band: float = Field(default=0.2, ge=0.0, le=1.0)
    weight_centre: float = Field(default=0.2, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _band_ordered(self) -> ItemRule:
        if self.band_top >= self.band_bottom:
            msg = f"band_top ({self.band_top}) must be < band_bottom ({self.band_bottom})"
            raise ValueError(msg)
        total = self.weight_containment + self.weight_band + self.weight_centre
        if abs(total - 1.0) > 1e-6:
            msg = f"score weights must sum to 1.0, got {total}"
            raise ValueError(msg)
        return self


class AssociationConfig(_Base):
    """The rule layer's knobs."""

    required: list[PPEClass] = Field(
        default=[PPEClass.HELMET, PPEClass.VEST],
        description="Which items a person inside the zone must be wearing.",
    )
    rules: dict[PPEClass, ItemRule] = Field(
        default={
            PPEClass.HELMET: ItemRule(band_top=0.0, band_bottom=0.35),
            PPEClass.VEST: ItemRule(band_top=0.15, band_bottom=0.75, min_containment=0.6),
        }
    )
    min_person_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    min_person_height_px: float = Field(
        default=64.0,
        ge=0.0,
        description="Below this the person is too small to judge; skipped, not accused.",
    )
    edge_margin_px: float = Field(
        default=4.0,
        ge=0.0,
        description="A person box within this of a frame edge counts as cropped.",
    )
    skip_when_cropped: bool = Field(
        default=True,
        description=(
            "If the region a required item must occupy is outside the frame, record "
            "a skip reason instead of asserting a violation."
        ),
    )
    min_band_visibility: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of an item's expected band that must lie inside the frame "
            "before the person is judged for that item."
        ),
    )

    @model_validator(mode="after")
    def _rules_cover_required(self) -> AssociationConfig:
        missing = [item for item in self.required if item not in self.rules]
        if missing:
            msg = f"required items without an association rule: {missing}"
            raise ValueError(msg)
        if PPEClass.PERSON in self.required:
            msg = "'person' cannot be a required PPE item"
            raise ValueError(msg)
        return self


class TrackingConfig(_Base):
    """ByteTrack parameters. Names mirror ``supervision.ByteTrack``."""

    enabled: bool = True
    track_activation_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    lost_track_buffer: int = Field(default=30, ge=0)
    minimum_matching_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    frame_rate: int = Field(default=30, gt=0)


class DebounceConfig(_Base):
    """Turns per-frame verdicts into events a human would agree with.

    Everything is in seconds, not frames: a phone stream's frame rate varies,
    so "15 frames" would mean a different amount of time on every run.
    """

    persistence_s: float = Field(
        default=2.0,
        gt=0.0,
        description="A missing item must stay missing this long before it becomes an event.",
    )
    max_gap_s: float = Field(
        default=2.0,
        gt=0.0,
        description=(
            "How long the evidence for a violation may go quiet (item seen, person not "
            "judged, or no frames at all) before the violation counts as over."
        ),
    )
    cooldown_s: float = Field(
        default=60.0,
        ge=0.0,
        description="Once an item is reported for a person, wait this long to report it again.",
    )
    forget_after_s: float = Field(
        default=30.0,
        gt=0.0,
        description="Drop a person's state after this long unseen.",
    )


class ZoneConfig(_Base):
    """A work area polygon. Only people inside an enabled zone are evaluated."""

    zone_id: str
    polygon: list[tuple[float, float]] = Field(min_length=3)
    enabled: bool = True

    @model_validator(mode="after")
    def _no_degenerate_polygon(self) -> ZoneConfig:
        if len({(round(x, 6), round(y, 6)) for x, y in self.polygon}) < 3:
            msg = f"zone '{self.zone_id}' needs at least 3 distinct vertices"
            raise ValueError(msg)
        return self


class ZonesConfig(_Base):
    """Zone set plus the policy for people outside every zone."""

    zones: list[ZoneConfig] = Field(default_factory=list)
    anchor: str = Field(
        default="bottom_centre",
        description="Point on the person box tested against the polygon.",
    )
    evaluate_when_no_zones: bool = Field(
        default=True,
        description="With no zones configured, evaluate the whole frame.",
    )


class PrivacyConfig(_Base):
    """PDPL posture: faces are blurred by default, not on request."""

    blur_faces: bool = True
    method: str = Field(default="gaussian", description="'gaussian' or 'pixelate'.")
    kernel_fraction: float = Field(
        default=0.12,
        gt=0.0,
        le=1.0,
        description="Blur kernel as a fraction of the blurred region's width.",
    )
    head_band_bottom: float = Field(
        default=0.25,
        gt=0.0,
        le=1.0,
        description="Fraction of the person box treated as head when no face model is used.",
    )
    strict: bool = Field(
        default=True,
        description="If blurring fails, drop the frame rather than emit it unblurred.",
    )


STREAM_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://")


class CameraConfig(_Base):
    """One camera. ``source`` decides what kind it is, so there is one field to edit.

    - ``rtsp://...`` or ``http(s)://...``  -> network stream (phone, IP camera)
    - ``0``, ``1``, ...                    -> local webcam by index
    - anything else                        -> a video file path
    """

    id: str = Field(min_length=1, description="Short name used in events, e.g. 'gate-1'.")
    source: str = Field(min_length=1)
    enabled: bool = True
    max_fps: float | None = Field(
        default=None, gt=0, description="Override detection.max_fps for this camera."
    )

    @property
    def kind(self) -> str:
        """'stream', 'webcam' or 'file'."""
        if self.source.lower().startswith(STREAM_PREFIXES):
            return "stream"
        if self.source.strip().isdigit():
            return "webcam"
        return "file"


class DetectionConfig(_Base):
    """How often live cameras run the detector."""

    max_fps: float = Field(
        default=10.0,
        gt=0,
        description=(
            "Run detection at most this often per camera. Frames in between reuse the "
            "last result for display; the event engine only sees real detections."
        ),
    )


class CaptureConfig(_Base):
    """How live sources are opened, and how hard we try to get them back."""

    rtsp_transport: str = Field(
        default="tcp",
        description="'tcp' or 'udp'. TCP survives Wi-Fi packet loss; UDP smears frames.",
    )
    open_timeout_s: float = Field(default=5.0, gt=0)
    read_timeout_s: float = Field(
        default=5.0,
        gt=0,
        description="A read that blocks longer than this counts as the stream dropping.",
    )
    reconnect_initial_delay_s: float = Field(default=1.0, gt=0)
    reconnect_max_delay_s: float = Field(
        default=10.0,
        gt=0,
        description="Waits double after each failed attempt, up to this ceiling.",
    )

    @model_validator(mode="after")
    def _delays_ordered(self) -> CaptureConfig:
        if self.reconnect_max_delay_s < self.reconnect_initial_delay_s:
            msg = "reconnect_max_delay_s must be >= reconnect_initial_delay_s"
            raise ValueError(msg)
        if self.rtsp_transport not in {"tcp", "udp"}:
            msg = f"rtsp_transport must be 'tcp' or 'udp', got {self.rtsp_transport!r}"
            raise ValueError(msg)
        return self


class StorageConfig(_Base):
    """Where events and their snapshot images are kept."""

    db_path: str = Field(default="data/events.db", min_length=1)
    snapshot_dir: str = Field(default="data/events", min_length=1)
    jpeg_quality: int = Field(default=85, ge=10, le=100)
    retention_days: float = Field(
        default=30.0,
        gt=0,
        description="Events and snapshots older than this are deleted (at startup, then daily).",
    )
    queue_size: int = Field(
        default=256,
        gt=0,
        description="Events waiting to be stored. When full, the oldest is dropped and counted.",
    )


class WebhookConfig(_Base):
    """POST each event as JSON. The HMAC secret comes from PPE_WEBHOOK_SECRET."""

    enabled: bool = False
    url: str = "http://127.0.0.1:9000/events"
    timeout_s: float = Field(default=3.0, gt=0)


class MqttConfig(_Base):
    """Publish each event to <topic_prefix>/<camera_id>/events.

    Username and password come from PPE_MQTT_USER / PPE_MQTT_PASSWORD.
    """

    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = Field(default=1883, gt=0, lt=65536)
    topic_prefix: str = "ppe"
    qos: int = Field(default=1, ge=0, le=2)
    retain: bool = False
    ack_timeout_s: float = Field(
        default=3.0, gt=0, description="Wait this long for the broker to confirm a publish."
    )


class MilestoneConfig(_Base):
    """Milestone XProtect generic event: one line of text over TCP per event."""

    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = Field(default=1234, gt=0, lt=65536)  # XProtect's default generic-event port
    timeout_s: float = Field(default=3.0, gt=0)
    template: str = Field(
        default="PPE {type} camera={camera_id} track={track_id} event={event_id}",
        description="Python format string over the event JSON fields.",
    )
    terminator: str = "\r\n"
    encoding: str = "utf-8"


class OutputsConfig(_Base):
    """Where events go after they are stored. Each output is independent."""

    queue_size: int = Field(
        default=1000,
        gt=0,
        description="Events waiting for the dispatcher. When full, the oldest is dropped.",
    )
    retry_delays_s: list[float] = Field(
        default_factory=lambda: [1.0, 2.0, 4.0, 8.0],
        description="Wait before each retry. len + 1 = max attempts; then 'failed'.",
    )
    webhook: WebhookConfig = Field(default_factory=WebhookConfig)
    mqtt: MqttConfig = Field(default_factory=MqttConfig)
    milestone: MilestoneConfig = Field(default_factory=MilestoneConfig)


class DashboardConfig(_Base):
    """The /dashboard page: preview streams and the local time zone."""

    stream_fps: float = Field(default=10.0, gt=0, le=30, description="Preview frames per second.")
    stream_max_width: int = Field(
        default=640, ge=160, description="Previews are downscaled to this."
    )
    stream_jpeg_quality: int = Field(default=60, ge=10, le=95)
    utc_offset_hours: float = Field(
        default=3.0, description="Local time for 'today' and display. Riyadh is UTC+3, no DST."
    )


WHOLE_FRAME = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]


class GateConfig(_Base):
    """One door: the camera that watches it, its zone, and its controller."""

    id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    zone: list[tuple[float, float]] = Field(
        default_factory=lambda: list(WHOLE_FRAME),
        min_length=3,
        description="Polygon in FRACTIONS of the frame (0-1), so it survives a resolution change.",
    )
    controller_url: str = "http://127.0.0.1:8002"

    @model_validator(mode="after")
    def _zone_in_frame(self) -> GateConfig:
        if any(not (0 <= x <= 1 and 0 <= y <= 1) for x, y in self.zone):
            msg = f"gate {self.id}: zone points must be fractions of the frame (0-1)"
            raise ValueError(msg)
        return self


class GatePolicyConfig(_Base):
    """When a door may open. Deliberately stricter than the alert thresholds."""

    min_confidence: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="Person, helmet and vest must EACH be detected at least this confidently.",
    )
    hold_s: float = Field(
        default=1.0, gt=0, description="Continuous seconds of all checks passing."
    )
    decision_timeout_s: float = Field(default=5.0, gt=0, description="No decision by then: DENY.")
    command_ttl_s: float = Field(
        default=2.0, gt=0, description="An OPEN command expires after this."
    )
    ack_timeout_s: float = Field(default=1.0, gt=0)


class GateControllerConfig(_Base):
    """The mock door controller (a separate service, `ppe gate-controller`)."""

    gate_id: str = "gate-1"
    host: str = "127.0.0.1"
    port: int = Field(default=8002, gt=0, lt=65536)
    relock_s: float = Field(
        default=3.0, gt=0, description="The door locks itself again after this."
    )


class ApiConfig(_Base):
    host: str = "127.0.0.1"
    port: int = Field(default=8001, gt=0, lt=65536)
    max_upload_mb: int = Field(default=512, gt=0)
    return_annotated_frames: bool = False
    shutdown_timeout_s: float = Field(
        default=10.0,
        gt=0,
        description="On shutdown, wait this long for queued events to be stored and delivered.",
    )


class AppConfig(BaseSettings):
    """Root configuration object, assembled from YAML then environment."""

    model_config = SettingsConfigDict(
        env_prefix="PPE_",
        env_nested_delimiter="__",
        extra="forbid",
        frozen=True,
    )

    model: ModelConfig = Field(default_factory=ModelConfig)
    association: AssociationConfig = Field(default_factory=AssociationConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    debounce: DebounceConfig = Field(default_factory=DebounceConfig)
    zones: ZonesConfig = Field(default_factory=ZonesConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    cameras: list[CameraConfig] = Field(default_factory=list)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    outputs: OutputsConfig = Field(default_factory=OutputsConfig)
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)
    gates: list[GateConfig] = Field(default_factory=list)
    gate_policy: GatePolicyConfig = Field(default_factory=GatePolicyConfig)
    gate_controller: GateControllerConfig = Field(default_factory=GateControllerConfig)
    seed: int = Field(default=1337, description="Fixed everywhere for reproducibility.")

    @model_validator(mode="after")
    def _camera_ids_unique(self) -> AppConfig:
        ids = [camera.id for camera in self.cameras]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            msg = f"camera ids must be unique, duplicated: {duplicates}"
            raise ValueError(msg)
        return self

    def detection_fps(self, camera: CameraConfig) -> float:
        """The detection rate for one camera: its own override, else the global one."""
        return camera.max_fps if camera.max_fps is not None else self.detection.max_fps

    @model_validator(mode="after")
    def _gates_watch_known_cameras(self) -> AppConfig:
        known = {camera.id for camera in self.cameras}
        for gate in self.gates:
            if gate.camera_id not in known:
                msg = f"gate {gate.id!r} watches camera {gate.camera_id!r}, which is not configured"
                raise ValueError(msg)
        return self

    def camera(self, camera_id: str) -> CameraConfig:
        """Look a camera up by id. Raises KeyError with the valid ids listed."""
        for camera in self.cameras:
            if camera.id == camera_id:
                return camera
        known = ", ".join(c.id for c in self.cameras) or "none configured"
        msg = f"no camera {camera_id!r} (known: {known})"
        raise KeyError(msg)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],  # noqa: ARG003 - pydantic's signature
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Give the environment the last word.

        Pydantic ranks constructor arguments highest by default, and the YAML
        file arrives as constructor arguments. That would make
        ``PPE_DEBOUNCE__PERSISTENCE_S`` silently useless whenever the key is
        also present in the file -- which is the only case anyone would use it.
        Reordering puts env above YAML above schema defaults, so a container
        can retune a deployment without editing a mounted file.
        """
        return (env_settings, dotenv_settings, init_settings, file_secret_settings)

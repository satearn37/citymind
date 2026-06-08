from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from PyQt6.QtCore import QPointF, QTimer, Qt
from PyQt6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFormLayout,
    QGraphicsItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from citymind.ui.models import (
    Coordinate,
    Edge,
    EventRecord,
    NODE_TYPE_COLORS,
    RISK_COLORS,
    ReplayFrame,
    SEVERITY_COLORS,
    SimulationSnapshot,
    VIEW_MODES,
)
from citymind.ui.simulation_builder import build_event_replay_frames, build_simulation_snapshots, normalize_edge


class EOCMainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("CityMind - Emergency Operations Center")
        self.resize(1500, 900)

        self.snapshots: List[SimulationSnapshot] = []
        self.replay_frames: List[ReplayFrame] = []
        self.events: List[EventRecord] = []
        self.current_stage = 0
        self._internal_timeline_update = False
        self.selected_event_index: Optional[int] = None
        self.snapshot_override: Optional[SimulationSnapshot] = None
        self.selected_asset_node: Optional[Coordinate] = None
        self.selected_asset_edge: Optional[Edge] = None
        self.replay_cursor = -1
        self.is_event_replay_running = False
        self.is_route_animating = False
        self.is_flood_animating = False
        self.route_anim_points: List[QPointF] = []
        self.route_anim_snapshot: Optional[SimulationSnapshot] = None
        self.route_anim_segment_index = 0
        self.route_anim_progress = 0.0
        self.route_revealed_edges: Set[Edge] = set()
        self.route_edge_items: Dict[Edge, object] = {}
        self.route_block_markers_by_step: Dict[int, List[Edge]] = {}
        self.route_current_block_edges: Set[Edge] = set()
        self.route_node_positions: Dict[Coordinate, QPointF] = {}
        self.route_marker_item = None
        self.flood_anim_snapshot: Optional[SimulationSnapshot] = None
        self.flood_visible_edges: Set[Edge] = set()
        self.flood_marker_sequence: List[Tuple[int, Edge]] = []
        self.flood_marker_index = -1
        self.route_timer = QTimer(self)
        self.route_timer.timeout.connect(self._advance_route_animation)
        self.event_replay_timer = QTimer(self)
        self.event_replay_timer.timeout.connect(self._advance_event_replay)
        self.flood_timer = QTimer(self)
        self.flood_timer.timeout.connect(self._advance_flood_animation)

        self._setup_ui()
        self._apply_theme()

    def _setup_ui(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(8)

        self.header_label = QLabel("Mission Status: Idle")
        self.header_label.setObjectName("headerLabel")
        self.header_label.setMinimumHeight(48)
        root_layout.addWidget(self.header_label)

        content_layout = QHBoxLayout()
        content_layout.setSpacing(8)
        root_layout.addLayout(content_layout, 1)

        left_panel = QWidget()
        left_panel.setObjectName("leftPanel")
        left_panel.setFixedWidth(300)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(12, 12, 12, 12)
        left_layout.setSpacing(10)

        control_form = QFormLayout()
        control_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)

        self.grid_size_spin = QSpinBox()
        self.grid_size_spin.setRange(10, 15)
        self.grid_size_spin.setValue(10)
        control_form.addRow("Grid Size", self.grid_size_spin)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(-1, 999999)
        self.seed_spin.setValue(42)
        control_form.addRow("Random Seed", self.seed_spin)

        self.view_mode_combo = QComboBox()
        self.view_mode_combo.addItems(VIEW_MODES)
        self.view_mode_combo.currentTextChanged.connect(self._on_view_mode_changed)
        control_form.addRow("View Mode", self.view_mode_combo)

        left_layout.addLayout(control_form)

        self.run_button = QPushButton("Run Simulation")
        self.run_button.clicked.connect(self._run_simulation)
        left_layout.addWidget(self.run_button)

        self.play_replay_button = QPushButton("Play Event Replay")
        self.play_replay_button.clicked.connect(self._start_event_replay)
        left_layout.addWidget(self.play_replay_button)

        self.pause_replay_button = QPushButton("Pause Replay")
        self.pause_replay_button.clicked.connect(self._pause_event_replay)
        left_layout.addWidget(self.pause_replay_button)

        replay_nav_row = QHBoxLayout()
        replay_nav_row.setSpacing(6)
        self.prev_event_button = QPushButton("Prev Event")
        self.prev_event_button.clicked.connect(self._step_to_previous_event)
        replay_nav_row.addWidget(self.prev_event_button)
        self.next_event_button = QPushButton("Next Event")
        self.next_event_button.clicked.connect(self._step_to_next_event)
        replay_nav_row.addWidget(self.next_event_button)
        left_layout.addLayout(replay_nav_row)

        self.reset_replay_button = QPushButton("Reset Replay")
        self.reset_replay_button.clicked.connect(self._reset_event_replay)
        left_layout.addWidget(self.reset_replay_button)

        self.play_flood_button = QPushButton("Play Flood Spread")
        self.play_flood_button.clicked.connect(self._start_flood_animation)
        left_layout.addWidget(self.play_flood_button)

        self.play_route_button = QPushButton("Play Routing Animation")
        self.play_route_button.clicked.connect(self._start_route_animation)
        left_layout.addWidget(self.play_route_button)

        self.pause_route_button = QPushButton("Pause Animation")
        self.pause_route_button.clicked.connect(self._pause_route_animation)
        left_layout.addWidget(self.pause_route_button)

        self.reset_route_button = QPushButton("Reset Animation")
        self.reset_route_button.clicked.connect(self._reset_route_animation)
        left_layout.addWidget(self.reset_route_button)

        self.animation_speed_spin = QSpinBox()
        self.animation_speed_spin.setRange(1, 12)
        self.animation_speed_spin.setValue(6)
        control_form.addRow("Anim Speed", self.animation_speed_spin)

        self.replay_speed_spin = QSpinBox()
        self.replay_speed_spin.setRange(1, 10)
        self.replay_speed_spin.setValue(4)
        self.replay_speed_spin.valueChanged.connect(self._on_replay_speed_changed)
        control_form.addRow("Replay Speed", self.replay_speed_spin)

        self.stage_label = QLabel("Stage: N/A")
        self.stage_label.setObjectName("stageLabel")
        left_layout.addWidget(self.stage_label)
        self.replay_cursor_label = QLabel("Replay Cursor: N/A")
        self.replay_cursor_label.setObjectName("stageLabel")
        left_layout.addWidget(self.replay_cursor_label)
        left_layout.addStretch(1)
        content_layout.addWidget(left_panel)

        self.scene = QGraphicsScene(self)
        self.scene.selectionChanged.connect(self._on_scene_selection_changed)
        self.graphics_view = QGraphicsView(self.scene)
        self.graphics_view.setRenderHints(
            self.graphics_view.renderHints() | QPainter.RenderHint.Antialiasing
        )
        self.graphics_view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        content_layout.addWidget(self.graphics_view, 1)

        right_panel = QWidget()
        right_panel.setObjectName("rightPanel")
        right_panel.setFixedWidth(340)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(12, 12, 12, 12)
        right_layout.setSpacing(8)

        details_title = QLabel("Event Details")
        details_title.setObjectName("detailsTitle")
        right_layout.addWidget(details_title)

        self.event_details_label = QLabel("Select an event from the feed to inspect details.")
        self.event_details_label.setObjectName("detailsLabel")
        self.event_details_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.event_details_label.setWordWrap(True)
        self.event_details_label.setMinimumHeight(300)
        right_layout.addWidget(self.event_details_label, 1)

        content_layout.addWidget(right_panel)

        bottom_panel = QWidget()
        bottom_layout = QVBoxLayout(bottom_panel)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(6)

        timeline_row = QHBoxLayout()
        timeline_row.setSpacing(8)
        timeline_label = QLabel("Timeline")
        self.timeline_slider = QSlider(Qt.Orientation.Horizontal)
        self.timeline_slider.setRange(0, 0)
        self.timeline_slider.valueChanged.connect(self._on_timeline_changed)
        self.timeline_stage_name = QLabel("No stages loaded")
        timeline_row.addWidget(timeline_label)
        timeline_row.addWidget(self.timeline_slider, 1)
        timeline_row.addWidget(self.timeline_stage_name)
        bottom_layout.addLayout(timeline_row)

        event_tools_row = QHBoxLayout()
        event_tools_row.setSpacing(8)
        event_tools_row.addWidget(QLabel("Severity"))

        self.event_severity_filter = QComboBox()
        self.event_severity_filter.addItems(["All", "INFO", "WARNING", "ALERT", "CRITICAL"])
        self.event_severity_filter.currentTextChanged.connect(lambda _: self._refresh_event_feed())
        event_tools_row.addWidget(self.event_severity_filter)

        event_tools_row.addWidget(QLabel("Type"))
        self.event_type_filter = QComboBox()
        self.event_type_filter.addItems(["All", "system", "csp", "mst", "ml", "ambulance", "flood", "routing"])
        self.event_type_filter.currentTextChanged.connect(lambda _: self._refresh_event_feed())
        event_tools_row.addWidget(self.event_type_filter)

        self.event_search_input = QLineEdit()
        self.event_search_input.setPlaceholderText("Search events...")
        self.event_search_input.textChanged.connect(lambda _: self._refresh_event_feed())
        event_tools_row.addWidget(self.event_search_input, 1)
        bottom_layout.addLayout(event_tools_row)

        self.event_list = QListWidget()
        self.event_list.itemSelectionChanged.connect(self._on_event_selection_changed)
        bottom_layout.addWidget(self.event_list)

        root_layout.addWidget(bottom_panel, 0)

        self.setCentralWidget(root)

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow {
                background: #2f3237;
            }
            QLabel, QPushButton, QComboBox, QSpinBox, QLineEdit {
                color: #f2f2f2;
                font-size: 13px;
            }
            #headerLabel {
                background: #3a3f45;
                border: 1px solid #4f565f;
                border-radius: 6px;
                padding: 10px;
                font-weight: 600;
                font-size: 15px;
            }
            #leftPanel {
                background: #3a3f45;
                border: 1px solid #4f565f;
                border-radius: 6px;
            }
            #rightPanel {
                background: #3a3f45;
                border: 1px solid #4f565f;
                border-radius: 6px;
            }
            #stageLabel {
                background: #31363c;
                border-radius: 4px;
                padding: 8px;
            }
            #detailsTitle {
                font-size: 15px;
                font-weight: 600;
                color: #f6f6f6;
            }
            #detailsLabel {
                background: #2e3338;
                border: 1px solid #565f68;
                border-radius: 6px;
                padding: 8px;
                color: #e6e6e6;
                font-family: Consolas;
                font-size: 12px;
            }
            QPushButton {
                background: #5a6b6e;
                border: 1px solid #6f8286;
                border-radius: 4px;
                padding: 7px;
            }
            QPushButton:hover {
                background: #678185;
            }
            QGraphicsView {
                background: #25292d;
                border: 1px solid #4f565f;
                border-radius: 6px;
            }
            QComboBox, QSpinBox, QLineEdit {
                background: #31363c;
                border: 1px solid #5a6068;
                border-radius: 4px;
                padding: 4px;
            }
            QListWidget {
                background: #24282d;
                border: 1px solid #4f565f;
                border-radius: 6px;
                padding: 6px;
                color: #f2f2f2;
                font-family: Consolas;
                font-size: 12px;
            }
            """
        )

    def _run_simulation(self) -> None:
        grid_size = self.grid_size_spin.value()
        seed_value = self.seed_spin.value()
        seed = None if seed_value < 0 else seed_value
        self._stop_all_playbacks()
        self.selected_event_index = None
        self.snapshot_override = None
        self.replay_cursor = -1

        self.header_label.setText("Mission Status: Running simulation pipeline...")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)

        try:
            self.snapshots, self.events = build_simulation_snapshots(grid_size=grid_size, seed=seed)
            self.replay_frames = build_event_replay_frames(self.snapshots, self.events)
            if not self.snapshots:
                self.header_label.setText("Mission Status: No snapshots produced.")
                return

            self.timeline_slider.setRange(0, len(self.snapshots) - 1)
            self.timeline_slider.setValue(len(self.snapshots) - 1)
            self.current_stage = len(self.snapshots) - 1
            self.replay_cursor_label.setText("Replay Cursor: N/A")
            self._refresh_event_feed()
            self._render_current_stage()
            self._update_event_details()
            self.header_label.setText("Mission Status: Simulation complete, monitoring active.")
        finally:
            QApplication.restoreOverrideCursor()

    def _on_timeline_changed(self, value: int) -> None:
        if not self._internal_timeline_update:
            if self.is_route_animating:
                self._pause_route_animation()
            if self.is_flood_animating:
                self._stop_flood_animation()
            if self.is_event_replay_running:
                self._pause_event_replay()
            self.snapshot_override = None
        self.current_stage = value
        self._refresh_event_feed()
        self._render_current_stage()
        self._update_event_details()

    def _on_view_mode_changed(self, _: str) -> None:
        if self.is_route_animating:
            self._pause_route_animation()
        if self.is_flood_animating and self.view_mode_combo.currentText() != "Flood Impact":
            self._stop_flood_animation()
        self._render_current_stage()

    def _on_replay_speed_changed(self, _: int) -> None:
        if self.is_event_replay_running:
            self.event_replay_timer.start(self._event_replay_interval_ms())
        if self.is_flood_animating and self.flood_timer.isActive():
            self.flood_timer.start(self._flood_interval_ms())

    def _refresh_event_feed(self) -> None:
        selected_filter = self.event_severity_filter.currentText().strip().upper()
        selected_type = self.event_type_filter.currentText().strip().lower()
        search_term = self.event_search_input.text().strip().lower()
        max_event_index = self.replay_cursor if self.snapshot_override is not None and self.replay_cursor >= 0 else None

        self.event_list.blockSignals(True)
        self.event_list.clear()
        selected_row = -1

        for event_index, event in enumerate(self.events):
            if max_event_index is not None and event_index > max_event_index:
                continue
            if event.stage_index > self.current_stage:
                continue
            if selected_filter != "ALL" and event.severity.upper() != selected_filter:
                continue
            if selected_type != "all" and event.event_type.lower() != selected_type:
                continue
            haystack = f"{event.timestamp} {event.message} {event.event_type} {event.severity} {event.ai_note}".lower()
            if search_term and search_term not in haystack:
                continue

            item = QListWidgetItem(
                f"[{event.timestamp}] [S{event.stage_index + 1}] "
                f"[{event.severity}] {event.message}"
            )
            item.setForeground(QColor(SEVERITY_COLORS.get(event.severity, "#d9d9d9")))
            if event.severity == "CRITICAL":
                item.setBackground(QColor(90, 15, 15, 190))
            elif event.severity == "ALERT":
                item.setBackground(QColor(80, 30, 20, 140))
            item.setData(Qt.ItemDataRole.UserRole, event_index)
            self.event_list.addItem(item)
            if self.selected_event_index == event_index:
                selected_row = self.event_list.count() - 1

        if selected_row >= 0:
            self.event_list.setCurrentRow(selected_row)
            self.event_list.scrollToItem(self.event_list.item(selected_row))
        elif self.event_list.count() > 0:
            self.event_list.scrollToBottom()
        elif self.selected_event_index is not None:
            self.selected_event_index = None
            self.snapshot_override = None
            if not self.is_event_replay_running:
                self.replay_cursor_label.setText("Replay Cursor: N/A")
        self.event_list.blockSignals(False)
        self._update_event_details()

    def _on_event_selection_changed(self) -> None:
        selected_items = self.event_list.selectedItems()
        if not selected_items:
            self.selected_event_index = None
            self.snapshot_override = None
            if not self.is_event_replay_running:
                self.replay_cursor_label.setText("Replay Cursor: N/A")
            self._render_current_stage()
            return

        item = selected_items[0]
        event_index = item.data(Qt.ItemDataRole.UserRole)
        if event_index is None:
            self.selected_event_index = None
            self.snapshot_override = None
            if not self.is_event_replay_running:
                self.replay_cursor_label.setText("Replay Cursor: N/A")
            self._render_current_stage()
            return

        self._step_to_event(int(event_index))
        event = self.events[int(event_index)]
        self.header_label.setText(f"Mission Status: Focused event -> {event.message}")

    def _stop_all_playbacks(self) -> None:
        self._stop_event_replay()
        self._stop_route_animation()
        self._stop_flood_animation()
        self.snapshot_override = None

    def _event_replay_interval_ms(self) -> int:
        speed = max(1, self.replay_speed_spin.value())
        return max(140, 1300 - speed * 110)

    def _start_event_replay(self) -> None:
        if not self.events:
            self.header_label.setText("Mission Status: Run simulation before replay.")
            return

        self._stop_route_animation()
        self._stop_flood_animation()
        self.event_severity_filter.setCurrentText("All")
        self.event_type_filter.setCurrentText("All")
        self.event_search_input.setText("")

        if self.replay_cursor >= len(self.events) - 1:
            self.replay_cursor = -1
            self.selected_event_index = None

        self.is_event_replay_running = True
        self.header_label.setText("Mission Status: Event replay active.")
        self.event_replay_timer.start(self._event_replay_interval_ms())
        self._advance_event_replay()

    def _pause_event_replay(self) -> None:
        if not self.is_event_replay_running:
            return
        self.event_replay_timer.stop()
        self.is_event_replay_running = False
        self.header_label.setText("Mission Status: Event replay paused.")

    def _stop_event_replay(self) -> None:
        self.event_replay_timer.stop()
        self.is_event_replay_running = False

    def _reset_event_replay(self) -> None:
        self._stop_event_replay()
        self.replay_cursor = -1
        self.selected_event_index = None
        self.snapshot_override = None
        self.replay_cursor_label.setText("Replay Cursor: N/A")
        if self.snapshots:
            self._internal_timeline_update = True
            try:
                self.timeline_slider.setValue(0)
            finally:
                self._internal_timeline_update = False
            self.current_stage = 0
        self._refresh_event_feed()
        self._render_current_stage()
        self._update_event_details()
        self.header_label.setText("Mission Status: Event replay reset.")

    def _step_to_event(self, event_index: int) -> None:
        if event_index < 0 or event_index >= len(self.events):
            return
        self._stop_route_animation()
        self._stop_flood_animation()
        event = self.events[event_index]
        frame = self.replay_frames[event_index] if event_index < len(self.replay_frames) else None
        self.selected_event_index = event_index
        self.replay_cursor = event_index
        self.replay_cursor_label.setText(f"Replay Cursor: {event_index + 1}/{len(self.events)}")
        if frame is not None:
            self.snapshot_override = frame.snapshot

        if event.event_type == "flood":
            self.view_mode_combo.setCurrentText("Flood Impact")
        elif event.event_type in {"routing"}:
            self.view_mode_combo.setCurrentText("Emergency Routing")
        elif event.event_type == "ml":
            self.view_mode_combo.setCurrentText("Crime Risk Heatmap")
        elif event.event_type == "ambulance":
            self.view_mode_combo.setCurrentText("Ambulance Coverage")

        self._internal_timeline_update = True
        try:
            self.timeline_slider.setValue(event.stage_index)
        finally:
            self._internal_timeline_update = False
        self.current_stage = event.stage_index

        self._refresh_event_feed()
        self._render_current_stage()
        self._update_event_details()

    def _step_to_next_event(self) -> None:
        if not self.events:
            return
        next_index = min(self.replay_cursor + 1, len(self.events) - 1)
        self._step_to_event(next_index)
        self.header_label.setText("Mission Status: Stepped to next event.")

    def _step_to_previous_event(self) -> None:
        if not self.events:
            return
        prev_index = max(self.replay_cursor - 1, 0)
        self._step_to_event(prev_index)
        self.header_label.setText("Mission Status: Stepped to previous event.")

    def _advance_event_replay(self) -> None:
        if not self.is_event_replay_running:
            return
        if not self.events:
            self._stop_event_replay()
            return

        next_index = self.replay_cursor + 1
        if next_index >= len(self.events):
            self._stop_event_replay()
            self.header_label.setText("Mission Status: Event replay complete.")
            return

        self._step_to_event(next_index)
        event = self.events[next_index]
        self.header_label.setText(f"Mission Status: Replaying {event.timestamp} -> {event.message}")

    def _flood_interval_ms(self) -> int:
        speed = max(1, self.replay_speed_spin.value())
        return max(160, 1200 - speed * 105)

    def _start_flood_animation(self) -> None:
        if not self.snapshots:
            self.header_label.setText("Mission Status: Run simulation before flood playback.")
            return

        self._stop_event_replay()
        self._stop_route_animation()
        self.snapshot_override = None
        self.view_mode_combo.setCurrentText("Flood Impact")

        flood_stage = len(self.snapshots) - 1
        self._internal_timeline_update = True
        try:
            self.timeline_slider.setValue(flood_stage)
        finally:
            self._internal_timeline_update = False
        self.current_stage = flood_stage

        snapshot = self.snapshots[flood_stage]
        if not snapshot.blocked_edges:
            self.header_label.setText("Mission Status: No flood roadblock events to animate.")
            return

        if self.is_flood_animating and not self.flood_timer.isActive():
            self.flood_timer.start(self._flood_interval_ms())
            self.header_label.setText("Mission Status: Flood spread playback resumed.")
            return

        self.is_flood_animating = True
        self.flood_anim_snapshot = snapshot
        self.flood_visible_edges = set()
        self.flood_marker_index = -1
        if snapshot.roadblock_markers:
            self.flood_marker_sequence = sorted(snapshot.roadblock_markers, key=lambda item: item[0])
        else:
            self.flood_marker_sequence = [
                (i, edge) for i, edge in enumerate(sorted(snapshot.blocked_edges))
            ]

        self._render_current_stage()
        self._update_event_details()
        self.flood_timer.start(self._flood_interval_ms())
        self.header_label.setText("Mission Status: Flood spread playback active.")

    def _pause_flood_animation(self) -> None:
        if not self.is_flood_animating:
            return
        self.flood_timer.stop()
        self.header_label.setText("Mission Status: Flood spread playback paused.")

    def _stop_flood_animation(self) -> None:
        self.flood_timer.stop()
        self.is_flood_animating = False
        self.flood_anim_snapshot = None
        self.flood_visible_edges = set()
        self.flood_marker_sequence = []
        self.flood_marker_index = -1

    def _advance_flood_animation(self) -> None:
        if not self.is_flood_animating or self.flood_anim_snapshot is None:
            self._stop_flood_animation()
            return
        if not self.flood_marker_sequence:
            self._stop_flood_animation()
            return

        self.flood_marker_index += 1
        if self.flood_marker_index >= len(self.flood_marker_sequence):
            self.flood_timer.stop()
            self.header_label.setText("Mission Status: Flood spread playback complete.")
            return

        step, edge = self.flood_marker_sequence[self.flood_marker_index]
        self.flood_visible_edges.add(edge)
        self._render_current_stage()
        self.header_label.setText(f"Mission Status: Flood propagation -> disabled road {edge} at route step {step}.")

    def _start_route_animation(self) -> None:
        if not self.snapshots:
            self.header_label.setText("Mission Status: Run simulation before playback.")
            return

        self._stop_event_replay()
        self._stop_flood_animation()
        self.snapshot_override = None

        if self.view_mode_combo.currentText() != "Emergency Routing":
            self.view_mode_combo.setCurrentText("Emergency Routing")

        self.current_stage = len(self.snapshots) - 1
        self.timeline_slider.setValue(self.current_stage)
        self._render_current_stage()
        snapshot = self.snapshots[self.current_stage]

        if len(snapshot.routing_path) < 2:
            self.header_label.setText("Mission Status: Routing path unavailable for animation.")
            return

        self.is_route_animating = True
        self.route_anim_snapshot = snapshot
        self.route_revealed_edges = set()
        self.route_current_block_edges = set()
        self.route_anim_segment_index = 0
        self.route_anim_progress = 0.0
        self.route_anim_points = []
        for coord in snapshot.routing_path:
            if coord in self.route_node_positions:
                self.route_anim_points.append(self.route_node_positions[coord])

        if len(self.route_anim_points) < 2:
            self._render_current_stage()
            self.route_anim_points = []
            for coord in snapshot.routing_path:
                if coord in self.route_node_positions:
                    self.route_anim_points.append(self.route_node_positions[coord])

        if len(self.route_anim_points) < 2:
            self.is_route_animating = False
            self.header_label.setText("Mission Status: Could not initialize routing animation.")
            return

        self._render_current_stage()
        self.header_label.setText("Mission Status: Live routing playback active.")
        self.route_timer.start(45)

    def _pause_route_animation(self) -> None:
        if not self.is_route_animating:
            return
        self.route_timer.stop()
        self.is_route_animating = False
        self.header_label.setText("Mission Status: Routing playback paused.")
        self._render_current_stage()

    def _reset_route_animation(self) -> None:
        self._stop_route_animation()
        self._render_current_stage()
        self.header_label.setText("Mission Status: Routing playback reset.")

    def _stop_route_animation(self) -> None:
        self.route_timer.stop()
        self.is_route_animating = False
        self.route_anim_snapshot = None
        self.route_anim_points = []
        self.route_anim_segment_index = 0
        self.route_anim_progress = 0.0
        self.route_revealed_edges = set()
        self.route_current_block_edges = set()
        self.route_marker_item = None

    def _advance_route_animation(self) -> None:
        if not self.is_route_animating or self.route_anim_snapshot is None or len(self.route_anim_points) < 2:
            self._stop_route_animation()
            return

        speed_factor = max(1, self.animation_speed_spin.value())
        progress_step = 0.01 + speed_factor * 0.012
        self.route_anim_progress += progress_step

        if self.route_anim_progress >= 1.0:
            self.route_anim_progress = 0.0
            if self.route_anim_segment_index < len(self.route_anim_points) - 1:
                coord_a = self.route_anim_snapshot.routing_path[self.route_anim_segment_index]
                coord_b = self.route_anim_snapshot.routing_path[self.route_anim_segment_index + 1]
                self.route_revealed_edges.add(normalize_edge(coord_a, coord_b))
            self.route_anim_segment_index += 1

            if self.route_anim_segment_index >= len(self.route_anim_points) - 1:
                self._render_current_stage()
                self._stop_route_animation()
                self.header_label.setText("Mission Status: Routing playback complete.")
                return

            block_edges = self.route_block_markers_by_step.get(self.route_anim_segment_index, [])
            self.route_current_block_edges = set(block_edges)
            if block_edges:
                self.header_label.setText("Mission Status: Route invalidated, recalculating safe path...")

            self._render_current_stage()

        marker_point = self._current_route_point()
        if self.route_marker_item is not None:
            self.route_marker_item.setRect(marker_point.x() - 8, marker_point.y() - 8, 16, 16)

    def _current_route_point(self) -> QPointF:
        if not self.route_anim_points:
            return QPointF(0.0, 0.0)
        if self.route_anim_segment_index >= len(self.route_anim_points) - 1:
            return self.route_anim_points[-1]

        start = self.route_anim_points[self.route_anim_segment_index]
        end = self.route_anim_points[self.route_anim_segment_index + 1]
        t = self.route_anim_progress
        x = start.x() + (end.x() - start.x()) * t
        y = start.y() + (end.y() - start.y()) * t
        return QPointF(x, y)

    def _active_event_highlights(self) -> Tuple[Set[Coordinate], Set[Edge], Optional[EventRecord]]:
        if self.selected_event_index is None:
            return set(), set(), None
        if self.selected_event_index < 0 or self.selected_event_index >= len(self.events):
            return set(), set(), None

        event = self.events[self.selected_event_index]
        if event.stage_index > self.current_stage:
            return set(), set(), None

        nodes = set(event.affected_nodes)
        edges = set(event.affected_edges)
        for edge in edges:
            nodes.add(edge[0])
            nodes.add(edge[1])
        return nodes, edges, event

    def _current_snapshot(self) -> Optional[SimulationSnapshot]:
        if not self.snapshots:
            return None
        if self.snapshot_override is not None:
            return self.snapshot_override
        stage = max(0, min(self.current_stage, len(self.snapshots) - 1))
        return self.snapshots[stage]

    def _on_scene_selection_changed(self) -> None:
        selected_items = self.scene.selectedItems()
        if not selected_items:
            self.selected_asset_node = None
            self.selected_asset_edge = None
            self._update_event_details()
            return

        item = selected_items[0]
        item_type = item.data(0)
        item_value = item.data(1)
        if item_type == "node":
            self.selected_asset_node = item_value
            self.selected_asset_edge = None
        elif item_type == "edge":
            self.selected_asset_edge = item_value
            self.selected_asset_node = None
        else:
            self.selected_asset_node = None
            self.selected_asset_edge = None
        self._update_event_details()

    def _update_event_details(self) -> None:
        snapshot = self._current_snapshot()
        if snapshot is None:
            self.event_details_label.setText("Select an event from the feed to inspect details.")
            return

        asset_details = "None"
        if self.selected_asset_node is not None:
            node = snapshot.city.get_node(self.selected_asset_node[0], self.selected_asset_node[1])
            asset_details = (
                f"Node {self.selected_asset_node}\n"
                f"Type={getattr(node, 'loc_type', 'Unknown')}, "
                f"Risk={getattr(node, 'risk_level', 'N/A')}, "
                f"Pop={getattr(node, 'pop_density', 0)}, "
                f"Accessible={getattr(node, 'accessibility', True)}"
            )
        elif self.selected_asset_edge is not None:
            edge_data = snapshot.city.graph.get_edge_data(self.selected_asset_edge[0], self.selected_asset_edge[1], default={})
            asset_details = (
                f"Road {self.selected_asset_edge}\n"
                f"Weight={edge_data.get('weight', 1.0)}, "
                f"Base={edge_data.get('base_weight', edge_data.get('weight', 1.0))}, "
                f"Blocked={self.selected_asset_edge in snapshot.blocked_edges}"
            )

        event: Optional[EventRecord] = None
        if self.selected_event_index is not None and 0 <= self.selected_event_index < len(self.events):
            event = self.events[self.selected_event_index]

        if event is None:
            self.event_details_label.setText(
                "No event selected.\n\n"
                f"Current Stage: {self.current_stage + 1}/{len(self.snapshots)}\n"
                f"Stage Name: {snapshot.stage_name}\n"
                f"Visible Events: {len([e for e in self.events if e.stage_index <= self.current_stage])}\n\n"
                f"Asset Inspector:\n{asset_details}"
            )
            return

        affected_nodes = ", ".join(str(node) for node in event.affected_nodes) if event.affected_nodes else "None"
        affected_edges = ", ".join(str(edge) for edge in event.affected_edges) if event.affected_edges else "None"
        route_step_text = str(event.route_step) if event.route_step is not None else "N/A"
        ai_note = event.ai_note if event.ai_note else "No AI narration available."
        replay_snapshot = self.replay_frames[self.selected_event_index].snapshot if (
            self.selected_event_index is not None and self.selected_event_index < len(self.replay_frames)
        ) else None
        replay_route_nodes = len(replay_snapshot.routing_path) if replay_snapshot is not None else 0
        replay_blocked = len(replay_snapshot.blocked_edges) if replay_snapshot is not None else 0

        self.event_details_label.setText(
            f"Timestamp: {event.timestamp}\n"
            f"Stage: {event.stage_index + 1}/{len(self.snapshots)}\n"
            f"Type: {event.event_type}\n"
            f"Severity: {event.severity}\n"
            f"Route Step: {route_step_text}\n\n"
            f"Summary:\n{event.message}\n\n"
            f"Replay State:\nRoute Nodes Visible={replay_route_nodes}, Flooded Roads Visible={replay_blocked}\n\n"
            f"Affected Nodes:\n{affected_nodes}\n\n"
            f"Affected Roads:\n{affected_edges}\n\n"
            f"Asset Inspector:\n{asset_details}\n\n"
            f"AI Decision Note:\n{ai_note}"
        )

    def _render_current_stage(self) -> None:
        if not self.snapshots:
            return

        stage = max(0, min(self.current_stage, len(self.snapshots) - 1))
        snapshot = self.snapshot_override if self.snapshot_override is not None else self.snapshots[stage]
        mode = self.view_mode_combo.currentText()

        self.stage_label.setText(f"Stage: {stage + 1}/{len(self.snapshots)}")
        self.timeline_stage_name.setText(snapshot.stage_name)

        self.scene.clear()
        self._draw_snapshot(snapshot, mode)
        if self.scene.items():
            self.graphics_view.fitInView(self.scene.itemsBoundingRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._update_event_details()

    def _draw_snapshot(self, snapshot: SimulationSnapshot, mode: str) -> None:
        graph = snapshot.city.graph
        if graph.number_of_nodes() == 0:
            return

        highlighted_nodes, highlighted_edges, _ = self._active_event_highlights()
        self.route_edge_items = {}
        self.route_node_positions = {}
        self.route_block_markers_by_step = {}

        spacing = 52
        margin = 36
        node_radius = 11
        text_font = QFont("Consolas", 8)

        edge_pen_default = QPen(QColor("#76808A"))
        edge_pen_default.setWidthF(1.4)

        edge_pen_path = QPen(QColor("#2EC27E"))
        edge_pen_path.setWidthF(3.2)

        edge_pen_path_pending = QPen(QColor("#6F7A84"))
        edge_pen_path_pending.setWidthF(2.1)

        edge_pen_blocked_routing = QPen(QColor("#D64545"))
        edge_pen_blocked_routing.setWidthF(2.8)
        edge_pen_blocked_routing.setStyle(Qt.PenStyle.DashLine)

        edge_pen_blocked_flood = QPen(QColor("#3B82F6"))
        edge_pen_blocked_flood.setWidthF(3.2)
        edge_pen_blocked_flood.setStyle(Qt.PenStyle.DashLine)

        edge_pen_selected_event = QPen(QColor("#FDE047"))
        edge_pen_selected_event.setWidthF(4.0)
        edge_pen_selected_asset = QPen(QColor("#F8FAFC"))
        edge_pen_selected_asset.setWidthF(4.6)

        route_edges = [
            normalize_edge(snapshot.routing_path[i], snapshot.routing_path[i + 1])
            for i in range(len(snapshot.routing_path) - 1)
        ]
        route_edge_set = set(route_edges)
        for marker_step, marker_edge in snapshot.roadblock_markers:
            self.route_block_markers_by_step.setdefault(marker_step, []).append(marker_edge)

        animating_this_snapshot = (
            mode == "Emergency Routing"
            and self.is_route_animating
            and self.route_anim_snapshot is snapshot
        )
        flood_animating_this_snapshot = (
            mode == "Flood Impact"
            and self.is_flood_animating
            and self.flood_anim_snapshot is snapshot
        )
        flood_edges_for_view = self.flood_visible_edges if flood_animating_this_snapshot else snapshot.blocked_edges

        for u, v in graph.edges():
            ux, uy = u
            vx, vy = v
            x1 = margin + ux * spacing
            y1 = margin + uy * spacing
            x2 = margin + vx * spacing
            y2 = margin + vy * spacing
            edge = normalize_edge(u, v)

            pen = edge_pen_default
            if mode == "Emergency Routing" and edge in route_edge_set:
                if animating_this_snapshot:
                    pen = edge_pen_path if edge in self.route_revealed_edges else edge_pen_path_pending
                else:
                    pen = edge_pen_path
            if mode == "Emergency Routing" and edge in snapshot.blocked_edges:
                if not animating_this_snapshot or edge in self.route_current_block_edges:
                    pen = edge_pen_blocked_routing
            if mode == "Flood Impact" and edge in flood_edges_for_view:
                pen = edge_pen_blocked_flood
            if edge in highlighted_edges:
                pen = edge_pen_selected_event
            if self.selected_asset_edge is not None and edge == self.selected_asset_edge:
                pen = edge_pen_selected_asset

            line_item = self.scene.addLine(x1, y1, x2, y2, pen)
            line_item.setData(0, "edge")
            line_item.setData(1, edge)
            line_item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
            edge_data = graph.get_edge_data(u, v, default={})
            weight = edge_data.get("weight", 1.0)
            base_weight = edge_data.get("base_weight", weight)
            line_item.setToolTip(
                f"Road: {edge}\n"
                f"Cost: {weight}\n"
                f"Base Cost: {base_weight}\n"
                f"Blocked: {'Yes' if edge in snapshot.blocked_edges else 'No'}"
            )
            if mode == "Emergency Routing" and edge in route_edge_set:
                self.route_edge_items[edge] = line_item

        blocked_nodes: Set[Coordinate] = set()
        blocked_source_edges = flood_edges_for_view if mode == "Flood Impact" else snapshot.blocked_edges
        for u, v in blocked_source_edges:
            blocked_nodes.add(u)
            blocked_nodes.add(v)

        for coord in graph.nodes():
            x, y = coord
            node_data = snapshot.city.get_node(x, y)
            loc_type = getattr(node_data, "loc_type", "Empty")
            risk_level = getattr(node_data, "risk_level", "Low")

            node_color = self._resolve_node_color(
                mode=mode,
                coord=coord,
                loc_type=loc_type,
                risk_level=risk_level,
                snapshot=snapshot,
                blocked_nodes=blocked_nodes,
            )

            center_x = margin + x * spacing
            center_y = margin + y * spacing
            self.route_node_positions[coord] = QPointF(float(center_x), float(center_y))
            if coord in highlighted_nodes:
                self.scene.addEllipse(
                    center_x - (node_radius + 4),
                    center_y - (node_radius + 4),
                    (node_radius + 4) * 2,
                    (node_radius + 4) * 2,
                    QPen(QColor("#FDE047")),
                )
            if self.selected_asset_node is not None and coord == self.selected_asset_node:
                self.scene.addEllipse(
                    center_x - (node_radius + 6),
                    center_y - (node_radius + 6),
                    (node_radius + 6) * 2,
                    (node_radius + 6) * 2,
                    QPen(QColor("#F8FAFC")),
                )
            node_item = self.scene.addEllipse(
                center_x - node_radius,
                center_y - node_radius,
                node_radius * 2,
                node_radius * 2,
                QPen(QColor("#1E1E1E")),
                QBrush(QColor(node_color)),
            )
            node_item.setData(0, "node")
            node_item.setData(1, coord)
            node_item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
            node_item.setToolTip(
                f"Node: {coord}\n"
                f"Type: {loc_type}\n"
                f"Risk: {risk_level}\n"
                f"Population: {getattr(node_data, 'pop_density', 0)}\n"
                f"Accessible: {getattr(node_data, 'accessibility', True)}"
            )

            label = self._node_label(mode, coord, loc_type, risk_level, snapshot)
            text_item = self.scene.addText(label, text_font)
            text_item.setDefaultTextColor(QColor("#111111"))
            text_item.setPos(center_x - 8, center_y - 8)

        if mode == "Flood Impact":
            flood_pen = QPen(QColor("#3B82F6"))
            flood_pen.setStyle(Qt.PenStyle.DashLine)
            for node in blocked_nodes:
                center = self.route_node_positions.get(node)
                if center is None:
                    continue
                self.scene.addEllipse(
                    center.x() - 20,
                    center.y() - 20,
                    40,
                    40,
                    flood_pen,
                    QBrush(QColor(59, 130, 246, 35)),
                )

        if animating_this_snapshot and self.route_anim_points:
            marker_point = self._current_route_point()
            self.route_marker_item = self.scene.addEllipse(
                marker_point.x() - 8,
                marker_point.y() - 8,
                16,
                16,
                QPen(QColor("#F8FAFC")),
                QBrush(QColor("#F97316")),
            )

    def _resolve_node_color(
        self,
        mode: str,
        coord: Coordinate,
        loc_type: str,
        risk_level: str,
        snapshot: SimulationSnapshot,
        blocked_nodes: Set[Coordinate],
    ) -> str:
        if mode == "Crime Risk Heatmap":
            return RISK_COLORS.get(risk_level, "#C9D1D9")

        if mode == "Ambulance Coverage":
            if coord in snapshot.ambulance_positions:
                return "#F59E0B"
            if loc_type == "Residential":
                return "#78B46A"
            return "#A3ABB4"

        if mode == "Emergency Routing":
            if snapshot.start_position is not None and coord == snapshot.start_position:
                return "#3B82F6"
            if coord in snapshot.civilian_targets:
                return "#DC2626"
            if coord in set(snapshot.routing_path):
                return "#FBBF24"
            return NODE_TYPE_COLORS.get(loc_type, "#BDC3C7")

        if mode == "Flood Impact":
            if coord in blocked_nodes:
                return "#60A5FA"
            return NODE_TYPE_COLORS.get(loc_type, "#BDC3C7")

        return NODE_TYPE_COLORS.get(loc_type, "#BDC3C7")

    @staticmethod
    def _node_label(
        mode: str,
        coord: Coordinate,
        loc_type: str,
        risk_level: str,
        snapshot: SimulationSnapshot,
    ) -> str:
        if mode == "Emergency Routing":
            if snapshot.start_position is not None and coord == snapshot.start_position:
                return "S"
            if coord in snapshot.civilian_targets:
                return "C"
            if coord in set(snapshot.routing_path):
                return "R"

        if mode == "Crime Risk Heatmap":
            return risk_level[:1]

        return loc_type[:2]


def launch_eoc_app() -> int:
    app = QApplication.instance() or QApplication([])
    window = EOCMainWindow()
    window.show()
    return app.exec()

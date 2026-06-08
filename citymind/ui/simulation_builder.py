from __future__ import annotations

import copy
import random
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

from citymind.city_graph import CityGraph
from citymind.challenges.csp import CityLayoutCSP, apply_layout_to_graph
from citymind.challenges.mst import optimize_road_network
from citymind.challenges.ml import run_crime_risk_pipeline
from citymind.challenges.routing import RoutingResult, run_emergency_routing
from citymind.challenges.sa import AmbulancePlacementResult, run_ambulance_placement
from citymind.ui.models import Coordinate, Edge, EventRecord, ReplayFrame, SimulationSnapshot


def normalize_edge(u: Coordinate, v: Coordinate) -> Edge:
    return tuple(sorted((u, v)))


def _generate_random_counts(width: int, height: int) -> dict:
    total_cells = width * height

    counts = {
        "Primary Hospital": 1,
        "Hospital": random.randint(1, 2),
        "Ambulance Depot": 1,
        "Power Plant": random.randint(1, 2),
        "Industrial": random.randint(2, 4),
        "School": random.randint(1, 3),
        "Residential": random.randint(int(total_cells * 0.3), int(total_cells * 0.5)),
    }

    current_total = sum(counts.values())
    if current_total > total_cells:
        counts["Residential"] -= current_total - total_cells
    return counts


def _snapshot_from_city(
    stage_name: str,
    city: CityGraph,
    ambulance_result: Optional[AmbulancePlacementResult] = None,
    routing_result: Optional[RoutingResult] = None,
) -> SimulationSnapshot:
    snapshot_city = copy.deepcopy(city)
    ambulance_positions = []
    start_position = None
    civilian_targets: List[Coordinate] = []
    routing_path: List[Coordinate] = []
    blocked_edges = set()
    roadblock_markers = []

    if ambulance_result is not None:
        ambulance_positions = list(ambulance_result.ambulance_positions)

    if routing_result is not None:
        start_position = routing_result.start_position
        civilian_targets = list(routing_result.civilian_targets)
        routing_path = list(routing_result.actual_path_taken)
        last_index = 0
        for event in routing_result.roadblock_events:
            edge = event.get("edge")
            team_position = event.get("team_position")
            if edge and len(edge) == 2:
                normalized = normalize_edge(edge[0], edge[1])
                blocked_edges.add(normalized)
                marker_index = max(0, min(len(routing_path) - 1, last_index))
                if team_position in routing_path[last_index:]:
                    marker_index = last_index + routing_path[last_index:].index(team_position)
                    last_index = marker_index
                roadblock_markers.append((marker_index, normalized))

    return SimulationSnapshot(
        stage_name=stage_name,
        city=snapshot_city,
        ambulance_positions=ambulance_positions,
        start_position=start_position,
        civilian_targets=civilian_targets,
        routing_path=routing_path,
        blocked_edges=blocked_edges,
        roadblock_markers=roadblock_markers,
    )


def _assign_event_timestamps(events: List[EventRecord]) -> None:
    base_time = datetime(2026, 1, 1, 12, 0, 0)
    for index, event in enumerate(events):
        if not event.timestamp:
            event.timestamp = (base_time + timedelta(seconds=index * 4)).strftime("%H:%M:%S")


def build_simulation_snapshots(grid_size: int, seed: Optional[int]) -> Tuple[List[SimulationSnapshot], List[EventRecord]]:
    if seed is not None:
        random.seed(seed)

    events: List[EventRecord] = []
    snapshots: List[SimulationSnapshot] = []

    city = CityGraph(grid_size, grid_size)
    location_counts = _generate_random_counts(grid_size, grid_size)

    events.append(
        EventRecord(
            0,
            "INFO",
            f"Initialized {grid_size}x{grid_size} city graph.",
            timestamp="",
            event_type="system",
            ai_note="System boot sequence complete. Core graph memory allocated.",
        )
    )

    csp = CityLayoutCSP(grid_size, grid_size, location_counts)
    layout, conflict_rule, success = csp.solve()
    apply_layout_to_graph(city, layout)

    if success:
        events.append(
            EventRecord(
                0,
                "INFO",
                "CSP layout generated successfully.",
                timestamp="",
                event_type="csp",
                ai_note="Constraint engine converged without fallback.",
            )
        )
    else:
        events.append(
            EventRecord(
                0,
                "WARNING",
                f"CSP used fallback: {conflict_rule}.",
                timestamp="",
                event_type="csp",
                ai_note="Backtracking search exceeded budget. Min-conflicts fallback activated.",
            )
        )
    snapshots.append(_snapshot_from_city("CSP Layout", city))

    mst_edges = optimize_road_network(city)
    events.append(
        EventRecord(
            1,
            "INFO",
            f"MST built with {len(mst_edges)} roads.",
            timestamp="",
            event_type="mst",
            ai_note="Road optimizer minimized build cost while preserving connectivity.",
        )
    )
    snapshots.append(_snapshot_from_city("MST Network", city))

    ml_result = run_crime_risk_pipeline(
        city_graph=city,
        n_clusters=3,
        total_officers=10,
        random_state=42,
        max_depth=5,
    )
    label_dist = ml_result.label_distribution
    events.append(
        EventRecord(
            2,
            "INFO",
            f"Crime model updated risk map (Low={label_dist.get('Low', 0)}, "
            f"Medium={label_dist.get('Medium', 0)}, High={label_dist.get('High', 0)}).",
            timestamp="",
            event_type="ml",
            ai_note="K-Means clustering and decision tree classification refreshed node risk multipliers.",
        )
    )
    snapshots.append(_snapshot_from_city("Crime Risk", city))

    ambulance_result = run_ambulance_placement(
        city_graph=city,
        ambulance_count=3,
        random_state=42,
        max_iterations=None,
        initial_temperature=None,
        cooling_rate=0.995,
    )
    events.append(
        EventRecord(
            3,
            "INFO",
            f"Ambulances deployed at {ambulance_result.ambulance_positions}.",
            timestamp="",
            event_type="ambulance",
            affected_nodes=list(ambulance_result.ambulance_positions),
            ai_note="Simulated annealing converged to improved worst-case civilian response time.",
        )
    )
    snapshots.append(_snapshot_from_city("Ambulance Coverage", city, ambulance_result=ambulance_result))

    routing_result = run_emergency_routing(
        city_graph=city,
        civilian_count=4,
        block_probability=0.3,
        random_state=42,
    )
    if routing_result.civilians_unreachable:
        severity = "ALERT"
        summary = (
            f"Routing complete: rescued {routing_result.civilians_reached}/"
            f"{routing_result.total_civilians}, unreachable {routing_result.civilians_unreachable}."
        )
    else:
        severity = "INFO"
        summary = (
            f"Routing complete: rescued all {routing_result.total_civilians} civilians "
            f"with {routing_result.recalculations_triggered} recalculations."
        )

    for block_event in routing_result.roadblock_events:
        edge = block_event.get("edge")
        if edge and len(edge) == 2:
            norm_edge = normalize_edge(edge[0], edge[1])
            marker_step = None
            team_position = block_event.get("team_position")
            if team_position in routing_result.actual_path_taken:
                marker_step = routing_result.actual_path_taken.index(team_position)
            events.append(
                EventRecord(
                    4,
                    "WARNING",
                    f"Flood warning: road {norm_edge} disabled.",
                    timestamp="",
                    event_type="flood",
                    affected_edges=[norm_edge],
                    affected_nodes=[norm_edge[0], norm_edge[1]],
                    route_step=marker_step,
                    ai_note=(
                        "Primary route segment invalidated by flooding. "
                        "Routing engine requested shortest safe alternative."
                    ),
                )
            )

    events.append(
        EventRecord(
            4,
            severity,
            summary,
            timestamp="",
            event_type="routing",
            affected_nodes=list(routing_result.civilian_targets),
            ai_note=(
                f"A* routing completed with {routing_result.recalculations_triggered} route recalculation(s) "
                f"across {len(routing_result.roadblock_events)} disruption event(s)."
            ),
        )
    )

    snapshots.append(
        _snapshot_from_city(
            "Emergency Routing",
            city,
            ambulance_result=ambulance_result,
            routing_result=routing_result,
        )
    )

    _assign_event_timestamps(events)
    return snapshots, events


def build_event_replay_frames(snapshots: List[SimulationSnapshot], events: List[EventRecord]) -> List[ReplayFrame]:
    """
    Builds per-event replay frames with progressively updated route/flood state.

    This produces a true event-by-event state timeline rather than only stage jumps.
    """
    if not snapshots or not events:
        return []

    frames: List[ReplayFrame] = []
    routing_stage_index = len(snapshots) - 1
    cumulative_flood_edges: set[Edge] = set()
    cumulative_route_step = 0

    for index, event in enumerate(events):
        stage_index = max(0, min(event.stage_index, len(snapshots) - 1))
        frame_snapshot = copy.deepcopy(snapshots[stage_index])

        if stage_index == routing_stage_index:
            if event.event_type == "flood":
                for edge in event.affected_edges:
                    cumulative_flood_edges.add(normalize_edge(edge[0], edge[1]))
                frame_snapshot.blocked_edges = set(cumulative_flood_edges)
                if event.route_step is not None:
                    cumulative_route_step = max(cumulative_route_step, event.route_step)
                if frame_snapshot.routing_path:
                    cutoff = max(1, min(cumulative_route_step + 1, len(frame_snapshot.routing_path)))
                    frame_snapshot.routing_path = frame_snapshot.routing_path[:cutoff]
            else:
                if cumulative_flood_edges:
                    frame_snapshot.blocked_edges = set(cumulative_flood_edges)

        frame_snapshot.stage_name = f"{frame_snapshot.stage_name} | {event.timestamp}"
        frames.append(ReplayFrame(event_index=index, event=event, snapshot=frame_snapshot))

    return frames


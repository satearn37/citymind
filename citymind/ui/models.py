from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

from citymind.city_graph import CityGraph

Coordinate = Tuple[int, int]
Edge = Tuple[Coordinate, Coordinate]

NODE_TYPE_COLORS = {
    "Primary Hospital": "#D64545",
    "Hospital": "#E67E80",
    "Ambulance Depot": "#F2A541",
    "Power Plant": "#6B7077",
    "Industrial": "#8A8F97",
    "School": "#45B7D1",
    "Residential": "#78B46A",
    "Empty": "#BDC3C7",
}

RISK_COLORS = {
    "Low": "#6CBF84",
    "Medium": "#E0B742",
    "High": "#C94C4C",
}

SEVERITY_COLORS = {
    "INFO": "#2A9D8F",
    "WARNING": "#E9C46A",
    "ALERT": "#E76F51",
    "CRITICAL": "#C1121F",
}

VIEW_MODES = [
    "Road Network",
    "Ambulance Coverage",
    "Crime Risk Heatmap",
    "Emergency Routing",
    "Flood Impact",
]


@dataclass
class EventRecord:
    stage_index: int
    severity: str
    message: str
    timestamp: str = ""
    event_type: str = "general"
    affected_nodes: List[Coordinate] = field(default_factory=list)
    affected_edges: List[Edge] = field(default_factory=list)
    route_step: Optional[int] = None
    ai_note: str = ""


@dataclass
class SimulationSnapshot:
    stage_name: str
    city: CityGraph
    ambulance_positions: List[Coordinate] = field(default_factory=list)
    start_position: Optional[Coordinate] = None
    civilian_targets: List[Coordinate] = field(default_factory=list)
    routing_path: List[Coordinate] = field(default_factory=list)
    blocked_edges: Set[Edge] = field(default_factory=set)
    roadblock_markers: List[Tuple[int, Edge]] = field(default_factory=list)


@dataclass
class ReplayFrame:
    event_index: int
    event: EventRecord
    snapshot: SimulationSnapshot


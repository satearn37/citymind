"""
Challenge 4: Emergency Routing Under Changing Conditions.

CityMind AI Project

Important implementation note:
- A* Search is implemented manually in this file.
- Manhattan distance heuristic is implemented manually.
- Imported libraries are used only for data structures, graph access, maths, and visualization.

Purpose:
A medical team must travel through the city to reach a series of trapped civilians
in sequence. Roads may flood or become blocked while the team is moving. When a
road becomes impassable the team must immediately recalculate the shortest
currently available path using A* Search.

Integration order:
Challenge 1 creates the city layout.
Challenge 2 builds the road network.
Challenge 5 writes risk multipliers and risk-adjusted edge weights.
Challenge 3 places ambulances.
Challenge 4 simulates emergency routing from an ambulance depot through a
sequence of civilian rescue targets under dynamic road failures.
"""

from __future__ import annotations

import math
import random
import heapq
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

Coordinate = Tuple[int, int]


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class RoutingResult:
    """Stores all outputs from the emergency routing simulation."""

    start_position: Coordinate
    civilian_targets: List[Coordinate]
    actual_path_taken: List[Coordinate]
    total_distance: float
    civilians_reached: int
    civilians_unreachable: int
    total_civilians: int
    roadblock_events: List[Dict[str, Any]]
    recalculations_triggered: int
    segments: List[Dict[str, Any]]
    notes: List[str]


# ---------------------------------------------------------------------------
# Safe graph helpers (consistent with sa.py patterns)
# ---------------------------------------------------------------------------

def _safe_node_getattr(node_data: Any, attribute: str, default: Any = None) -> Any:
    """Safely reads an attribute from a CityNode-like object."""
    return getattr(node_data, attribute, default)


def _is_node_accessible(node_data: Any) -> bool:
    """Returns False for locations that have been marked inaccessible."""
    return bool(_safe_node_getattr(node_data, "accessibility", True))


def _is_edge_usable(edge_data: Dict[str, Any]) -> bool:
    """
    Checks whether a road is currently passable.

    Mirrors the convention used in sa.py so that blocked roads are
    consistently recognized across all challenge modules.
    """
    if edge_data.get("blocked") is True:
        return False
    if edge_data.get("is_blocked") is True:
        return False
    if edge_data.get("accessible") is False:
        return False
    if edge_data.get("passable") is False:
        return False

    raw_weight = edge_data.get("weight", 1.0)
    try:
        raw_float = float(raw_weight)
    except (TypeError, ValueError):
        return True

    if math.isinf(raw_float):
        return False

    return True


def _get_edge_weight(edge_data: Dict[str, Any]) -> float:
    """Returns the traversal cost of a usable edge, or inf if blocked."""
    if not _is_edge_usable(edge_data):
        return math.inf

    raw = edge_data.get("weight", 1.0)
    try:
        w = float(raw)
    except (TypeError, ValueError):
        w = 1.0

    if math.isnan(w) or math.isinf(w):
        return math.inf

    return max(w, 0.0)


# ---------------------------------------------------------------------------
# Manual A* Search
# ---------------------------------------------------------------------------

def manhattan_distance(a: Coordinate, b: Coordinate) -> float:
    """
    Manhattan distance heuristic for A* on a grid.

    This heuristic is admissible because movement on the grid is restricted
    to horizontal and vertical steps. Manhattan distance never overestimates
    the actual shortest path cost, which guarantees A* optimality.
    """
    return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))


def astar_search(
    city_graph: Any,
    start: Coordinate,
    goal: Coordinate,
    blocked_edges: Optional[Set[Tuple[Coordinate, Coordinate]]] = None,
) -> Optional[List[Coordinate]]:
    """
    Manual A* Search implementation.

    Parameters
    ----------
    city_graph : CityGraph
        The shared city graph with nodes and edges.
    start : Coordinate
        Starting (x, y) position.
    goal : Coordinate
        Target (x, y) position.
    blocked_edges : set, optional
        Additional set of blocked edges beyond what is marked on the graph.

    Returns
    -------
    list[Coordinate] or None
        The shortest path as a list of coordinates, or None if no path exists.

    Algorithm
    ---------
    A* maintains an open set (priority queue) ordered by f(n) = g(n) + h(n):
    - g(n): actual cost from start to n
    - h(n): Manhattan distance estimate from n to goal
    The node with lowest f is expanded first. When the goal is popped from the
    open set, the shortest path has been found.
    """
    if blocked_edges is None:
        blocked_edges = set()

    if start not in city_graph.graph or goal not in city_graph.graph:
        return None

    # g_score[node] = cost of cheapest known path from start to node
    g_score: Dict[Coordinate, float] = {start: 0.0}

    # For path reconstruction: came_from[node] = previous node on best path
    came_from: Dict[Coordinate, Coordinate] = {}

    # Priority queue: (f_score, tie_breaker, node)
    counter = 0
    open_set: List[Tuple[float, int, Coordinate]] = []
    h_start = manhattan_distance(start, goal)
    heapq.heappush(open_set, (h_start, counter, start))
    counter += 1

    # Closed set to avoid re-expanding nodes
    closed_set: Set[Coordinate] = set()

    while open_set:
        f_current, _, current = heapq.heappop(open_set)

        # Goal reached — reconstruct and return the path
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path

        if current in closed_set:
            continue
        closed_set.add(current)

        # Expand neighbors
        for neighbor in city_graph.graph.neighbors(current):
            if neighbor in closed_set:
                continue

            # Check if this specific edge is dynamically blocked
            edge_key = tuple(sorted((current, neighbor)))
            if edge_key in blocked_edges:
                continue

            # Check if the edge is blocked on the graph itself
            edge_data = city_graph.graph.get_edge_data(current, neighbor, default={})
            edge_weight = _get_edge_weight(edge_data)
            if math.isinf(edge_weight):
                continue

            # Check if the neighbor node is accessible
            neighbor_data = city_graph.get_node(neighbor[0], neighbor[1])
            if not _is_node_accessible(neighbor_data):
                continue

            tentative_g = g_score[current] + edge_weight

            if tentative_g < g_score.get(neighbor, math.inf):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score = tentative_g + manhattan_distance(neighbor, goal)
                heapq.heappush(open_set, (f_score, counter, neighbor))
                counter += 1

    # No path found
    return None


# ---------------------------------------------------------------------------
# Roadblock event generation
# ---------------------------------------------------------------------------

def _generate_roadblock_events(
    city_graph: Any,
    team_path_edges: List[Tuple[Coordinate, Coordinate]],
    existing_blocks: Set[Tuple[Coordinate, Coordinate]],
    rng: random.Random,
    block_probability: float = 0.3,
    max_blocks_per_event: int = 2,
) -> List[Tuple[Coordinate, Coordinate]]:
    """
    Generates random roadblock events that affect the team's current path.

    To create a meaningful simulation, this function biases roadblocks toward
    edges that lie on the team's planned route. This forces rerouting rather
    than having blocks only appear on irrelevant roads.
    """
    new_blocks: List[Tuple[Coordinate, Coordinate]] = []

    if not team_path_edges:
        return new_blocks

    # Select edges from the team's planned path that aren't already blocked
    candidate_edges = [e for e in team_path_edges if e not in existing_blocks]

    if not candidate_edges:
        return new_blocks

    if rng.random() < block_probability:
        num_blocks = rng.randint(1, min(max_blocks_per_event, len(candidate_edges)))
        new_blocks = rng.sample(candidate_edges, num_blocks)

    return new_blocks


# ---------------------------------------------------------------------------
# Emergency routing simulation
# ---------------------------------------------------------------------------

def _select_civilian_targets(
    city_graph: Any,
    count: int,
    rng: random.Random,
    exclude: Optional[Set[Coordinate]] = None,
) -> List[Coordinate]:
    """
    Selects random residential nodes as trapped civilian locations.

    Prefers Residential nodes. Falls back to any non-empty accessible node.
    """
    if exclude is None:
        exclude = set()

    residential: List[Coordinate] = []
    fallback: List[Coordinate] = []

    for coord, attrs in city_graph.graph.nodes(data=True):
        node_data = attrs.get("data")
        if node_data is None or coord in exclude:
            continue
        if not _is_node_accessible(node_data):
            continue
        if city_graph.graph.degree(coord) <= 0:
            continue

        loc_type = _safe_node_getattr(node_data, "loc_type", "Empty") or "Empty"
        if loc_type == "Residential":
            residential.append(coord)
        elif loc_type != "Empty":
            fallback.append(coord)

    pool = residential if residential else fallback
    if not pool:
        return []

    actual_count = min(count, len(pool))
    return rng.sample(pool, actual_count)


def _find_start_position(city_graph: Any) -> Optional[Coordinate]:
    """
    Finds the starting position for the medical team.

    Prefers Ambulance Depot. Falls back to Primary Hospital, then any
    connected accessible node.
    """
    preference_order = ["Ambulance Depot", "Primary Hospital", "Hospital"]

    for target_type in preference_order:
        for coord, attrs in city_graph.graph.nodes(data=True):
            node_data = attrs.get("data")
            if node_data is None:
                continue
            loc_type = _safe_node_getattr(node_data, "loc_type", "Empty")
            if loc_type == target_type and city_graph.graph.degree(coord) > 0:
                return coord

    # Fallback: any connected node
    for coord in city_graph.graph.nodes():
        if city_graph.graph.degree(coord) > 0:
            return coord

    return None


def simulate_emergency_routing(
    city_graph: Any,
    civilian_count: int = 4,
    block_probability: float = 0.3,
    max_blocks_per_event: int = 2,
    random_state: int = 42,
) -> RoutingResult:
    """
    Simulates the emergency routing mission with dynamic roadblocks.

    The simulation proceeds as follows:
    1. Select a starting position (Ambulance Depot) and civilian targets.
    2. For each target in sequence:
       a. Run A* to find the shortest path.
       b. Begin moving the team step by step.
       c. At random intervals, introduce roadblocks on the planned path.
       d. If the current path is affected, re-run A* from the team's current
          position to find a new shortest path.
    3. Record all metrics: path taken, recalculations, blocked roads, etc.
    """
    rng = random.Random(random_state)
    notes: List[str] = []
    blocked_edges: Set[Tuple[Coordinate, Coordinate]] = set()
    roadblock_events: List[Dict[str, Any]] = []
    recalculations = 0
    total_distance = 0.0
    full_path: List[Coordinate] = []
    segments: List[Dict[str, Any]] = []
    civilians_reached = 0
    civilians_unreachable = 0

    # Find starting position
    start = _find_start_position(city_graph)
    if start is None:
        notes.append("CRITICAL: No valid starting position found in the city graph.")
        return RoutingResult(
            start_position=(0, 0), civilian_targets=[], actual_path_taken=[],
            total_distance=0.0, civilians_reached=0, civilians_unreachable=0,
            total_civilians=0, roadblock_events=[], recalculations_triggered=0,
            segments=[], notes=notes,
        )

    # Select civilian targets
    targets = _select_civilian_targets(city_graph, civilian_count, rng, exclude={start})
    if not targets:
        notes.append("WARNING: No valid civilian targets could be selected.")
        return RoutingResult(
            start_position=start, civilian_targets=[], actual_path_taken=[start],
            total_distance=0.0, civilians_reached=0, civilians_unreachable=0,
            total_civilians=0, roadblock_events=[], recalculations_triggered=0,
            segments=[], notes=notes,
        )

    print(f"\n[ROUTING] Medical team starting at {start}")
    print(f"[ROUTING] Civilians to rescue: {targets}")

    current_position = start
    full_path.append(current_position)

    for target_idx, target in enumerate(targets):
        print(f"\n[ROUTING] --- Rescuing Civilian {target_idx + 1}/{len(targets)} at {target} ---")

        # Initial A* from current position to this target
        path = astar_search(city_graph, current_position, target, blocked_edges)

        if path is None:
            print(f"[ROUTING] No path available to civilian at {target}. Skipping.")
            civilians_unreachable += 1
            notes.append(f"Civilian at {target} was unreachable (no path exists).")
            segments.append({
                "target": target,
                "reached": False,
                "reason": "No path found",
                "recalculations": 0,
                "distance": 0.0,
                "path": [],
                "blocks_encountered": [],
            })
            continue

        segment_recalcs = 0
        segment_distance = 0.0
        segment_blocks: List[Tuple[Coordinate, Coordinate]] = []
        reached = False

        # Move step-by-step along the path
        step_index = 0
        while step_index < len(path) - 1:
            next_node = path[step_index + 1]

            # Check for roadblock events at certain steps
            remaining_edges = [
                tuple(sorted((path[i], path[i + 1])))
                for i in range(step_index, len(path) - 1)
            ]

            new_blocks = _generate_roadblock_events(
                city_graph, remaining_edges, blocked_edges, rng,
                block_probability=block_probability,
                max_blocks_per_event=max_blocks_per_event,
            )

            if new_blocks:
                for block in new_blocks:
                    blocked_edges.add(block)
                    segment_blocks.append(block)
                    roadblock_events.append({
                        "edge": block,
                        "team_position": current_position,
                        "target": target,
                        "step": step_index,
                    })

                print(f"[ROUTING] ROADBLOCK at step {step_index}! "
                      f"Blocked edges: {new_blocks}")
                print(f"[ROUTING] Team at {current_position}, recalculating route...")

                # Check if ANY remaining edge on the path is now blocked
                path_affected = any(
                    tuple(sorted((path[i], path[i + 1]))) in blocked_edges
                    for i in range(step_index, len(path) - 1)
                )

                if path_affected:
                    # Re-run A* from current position
                    new_path = astar_search(
                        city_graph, current_position, target, blocked_edges
                    )
                    recalculations += 1
                    segment_recalcs += 1

                    if new_path is None:
                        print(f"[ROUTING] No alternative path to {target}! "
                              f"Civilian unreachable.")
                        civilians_unreachable += 1
                        notes.append(
                            f"Civilian at {target} became unreachable after "
                            f"{len(segment_blocks)} roadblock(s)."
                        )
                        segments.append({
                            "target": target,
                            "reached": False,
                            "reason": "Path blocked, no alternative",
                            "recalculations": segment_recalcs,
                            "distance": segment_distance,
                            "path": full_path[-10:],
                            "blocks_encountered": segment_blocks,
                        })
                        reached = False
                        break

                    path = new_path
                    step_index = 0
                    print(f"[ROUTING] New path found: {path}")
                    continue

            # Move to next node
            edge_data = city_graph.graph.get_edge_data(
                current_position, next_node, default={}
            )
            step_cost = _get_edge_weight(edge_data)
            if math.isinf(step_cost):
                step_cost = 1.0  # fallback for unweighted edges

            segment_distance += step_cost
            total_distance += step_cost
            current_position = next_node
            full_path.append(current_position)
            step_index += 1

        if step_index == len(path) - 1:
            reached = True

        if reached:
            civilians_reached += 1
            print(f"[ROUTING] Civilian at {target} RESCUED! "
                  f"(Distance: {segment_distance:.2f}, "
                  f"Recalculations: {segment_recalcs})")

        if reached or step_index == len(path) - 1:
            segments.append({
                "target": target,
                "reached": reached,
                "reason": "Reached" if reached else "Failed",
                "recalculations": segment_recalcs,
                "distance": segment_distance,
                "path": path,
                "blocks_encountered": segment_blocks,
            })

    return RoutingResult(
        start_position=start,
        civilian_targets=targets,
        actual_path_taken=full_path,
        total_distance=total_distance,
        civilians_reached=civilians_reached,
        civilians_unreachable=civilians_unreachable,
        total_civilians=len(targets),
        roadblock_events=roadblock_events,
        recalculations_triggered=recalculations,
        segments=segments,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_emergency_routing(
    city_graph: Any,
    civilian_count: int = 4,
    block_probability: float = 0.3,
    random_state: int = 42,
) -> RoutingResult:
    """Convenience wrapper called by the main integration script."""
    print("\n--- Challenge 4: Emergency Routing (A* Search) ---")
    print("[ROUTING] Simulating dynamic roadblock scenario...")

    result = simulate_emergency_routing(
        city_graph=city_graph,
        civilian_count=civilian_count,
        block_probability=block_probability,
        random_state=random_state,
    )

    print_routing_summary(result)
    return result


# ---------------------------------------------------------------------------
# Reporting, verification, and visualization
# ---------------------------------------------------------------------------

def print_routing_summary(result: RoutingResult) -> None:
    """Prints a terminal-friendly summary for testing and viva."""
    print("\n[ROUTING SUMMARY] Emergency Routing Results")
    print("-" * 60)
    print(f"Start position:           {result.start_position}")
    print(f"Civilian targets:         {result.civilian_targets}")
    print(f"Civilians reached:        {result.civilians_reached}/{result.total_civilians}")
    print(f"Civilians unreachable:    {result.civilians_unreachable}")
    print(f"Total distance traveled:  {result.total_distance:.2f}")
    print(f"Roadblock events:         {len(result.roadblock_events)}")
    print(f"Route recalculations:     {result.recalculations_triggered}")
    print(f"Total steps taken:        {len(result.actual_path_taken)}")

    if result.segments:
        print("\n[ROUTING] Per-Civilian Breakdown:")
        for i, seg in enumerate(result.segments):
            status = "RESCUED" if seg["reached"] else f"FAILED ({seg['reason']})"
            print(f"  Civilian {i+1} at {seg['target']}: {status} | "
                  f"Distance: {seg['distance']:.2f} | "
                  f"Recalcs: {seg['recalculations']} | "
                  f"Blocks: {len(seg['blocks_encountered'])}")

    if result.notes:
        print("\nNotes:")
        for note in result.notes:
            print(f"  -> {note}")


def verify_emergency_routing(result: RoutingResult) -> Tuple[bool, str]:
    """Basic validation for the Challenge 4 output."""
    if result.total_civilians == 0:
        return False, "No civilian targets were set for the mission."

    if result.civilians_reached == 0 and result.total_civilians > 0:
        return False, (
            f"None of the {result.total_civilians} civilians could be reached. "
            f"The road network may be too fragmented."
        )

    if result.civilians_reached == result.total_civilians:
        return True, (
            f"All {result.total_civilians} civilians were rescued. "
            f"Route was recalculated {result.recalculations_triggered} time(s) "
            f"due to {len(result.roadblock_events)} roadblock event(s)."
        )

    return True, (
        f"{result.civilians_reached}/{result.total_civilians} civilians rescued. "
        f"{result.civilians_unreachable} unreachable due to blocked roads. "
        f"Recalculations: {result.recalculations_triggered}."
    )


def visualize_emergency_routing(
    city_graph: Any,
    result: RoutingResult,
    title: str,
    filename: str,
) -> None:
    """Saves a visualization of the emergency routing mission."""
    fig = None
    try:
        pos = {node: (node[0], -node[1]) for node in city_graph.graph.nodes()}

        # Classify nodes by role in the mission
        target_set = set(result.civilian_targets)
        path_set = set(result.actual_path_taken)
        blocked_edge_set: Set[Tuple[Coordinate, Coordinate]] = set()
        for event in result.roadblock_events:
            blocked_edge_set.add(event["edge"])

        # Node colors
        colors: List[str] = []
        labels: Dict[Coordinate, str] = {}

        for coord in city_graph.graph.nodes():
            x, y = coord
            node_data = city_graph.get_node(x, y)
            loc_type = _safe_node_getattr(node_data, "loc_type", "Empty") or "Empty"

            if coord == result.start_position:
                colors.append("#1e90ff")   # Dodger blue for start
                labels[coord] = "START"
            elif coord in target_set:
                colors.append("#ff4444")   # Red for civilian targets
                labels[coord] = "CIV"
            elif coord in path_set:
                colors.append("#ffd700")   # Gold for path taken
                labels[coord] = loc_type[:3]
            else:
                colors.append("#e0e0e0")   # Light grey for others
                labels[coord] = loc_type[:3]

        fig = plt.figure(figsize=(14, 10))
        plt.title(title, fontsize=15)

        # Draw all edges first (light grey)
        edge_colors = []
        edge_widths = []
        for u, v in city_graph.graph.edges():
            edge_key = tuple(sorted((u, v)))
            if edge_key in blocked_edge_set:
                edge_colors.append("#ff0000")
                edge_widths.append(3.0)
            else:
                edge_colors.append("#cccccc")
                edge_widths.append(1.0)

        nx.draw_networkx_edges(
            city_graph.graph, pos,
            edge_color=edge_colors, width=edge_widths, alpha=0.6,
        )

        # Draw the actual path taken as bold edges
        path_edges = [
            (result.actual_path_taken[i], result.actual_path_taken[i + 1])
            for i in range(len(result.actual_path_taken) - 1)
            if city_graph.graph.has_edge(
                result.actual_path_taken[i], result.actual_path_taken[i + 1]
            )
        ]
        if path_edges:
            nx.draw_networkx_edges(
                city_graph.graph, pos, edgelist=path_edges,
                edge_color="#00cc66", width=3.5, alpha=0.9,
            )

        # Draw nodes
        nx.draw_networkx_nodes(
            city_graph.graph, pos,
            node_color=colors, node_size=800, edgecolors="black", linewidths=0.8,
        )
        nx.draw_networkx_labels(
            city_graph.graph, pos,
            labels=labels, font_size=7,
        )

        # Legend
        handles = [
            mpatches.Patch(color="#1e90ff", label="Start (Ambulance Depot)"),
            mpatches.Patch(color="#ff4444", label="Trapped Civilian"),
            mpatches.Patch(color="#ffd700", label="Path Taken"),
            mpatches.Patch(color="#e0e0e0", label="Other Nodes"),
            plt.Line2D([0], [0], color="#00cc66", linewidth=3, label="Route Traveled"),
            plt.Line2D([0], [0], color="#ff0000", linewidth=3, label="Blocked Road"),
        ]
        plt.legend(
            handles=handles, loc="center left",
            bbox_to_anchor=(1, 0.5), title="Emergency Routing",
        )

        plt.tight_layout()
        plt.savefig(filename, bbox_inches="tight", dpi=150)
        print(f"[ROUTING VISUALIZER]: Saved routing map to '{filename}'")

    except Exception as exc:
        print(f"[ROUTING VISUALIZER ERROR]: Could not save '{filename}'. Reason: {exc}")
    finally:
        if fig is not None:
            plt.close(fig)

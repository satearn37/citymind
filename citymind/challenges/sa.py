"""
Challenge 3: Ambulance Placement using manually implemented Simulated Annealing.

CityMind AI Project

Important implementation note:
- Simulated Annealing is implemented manually in this file.
- Dijkstra's shortest path calculation is implemented manually in this file.
- Imported libraries are used only for data structures, graph access, maths, and visualization.

Purpose:
Place 3 ambulances on the shared CityGraph so that the worst-case response time
from any civilian node to its nearest ambulance is minimized.

Integration order:
Challenge 1 creates the city layout.
Challenge 2 builds the road network.
Challenge 5 writes risk multipliers and risk-adjusted edge weights.
Challenge 3 reads the same shared graph and places ambulances using those costs.
"""

from __future__ import annotations

import math
import random
import heapq
from dataclasses import dataclass
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import networkx as nx

Coordinate = Tuple[int, int]


# A finite penalty is better than math.inf inside Simulated Annealing because
# acceptance probability needs numeric differences between current and neighbor cost.
UNREACHABLE_PENALTY = 1_000_000.0


@dataclass
class AmbulancePlacementResult:
    """Stores all outputs from the ambulance placement module."""

    ambulance_positions: List[Coordinate]
    best_cost: float
    max_response_time: float
    average_response_time: float
    covered_civilians: int
    unreachable_civilians: int
    total_civilians: int
    iterations_run: int
    accepted_moves: int
    accepted_worse_moves: int
    initial_cost: float
    final_temperature: float
    cooling_rate: float
    objective_history: List[float]
    notes: List[str]


# -----------------------------------------------------------------------------
# Safe graph helpers
# -----------------------------------------------------------------------------

def _safe_node_getattr(node_data: Any, attribute: str, default: Any = None) -> Any:
    """Safely reads an attribute from a CityNode-like object."""
    return getattr(node_data, attribute, default)


def _clean_number(value: Any, default: float = 0.0, minimum: Optional[float] = None) -> float:
    """Converts input into a safe float and optionally clips it to a minimum."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float(default)

    if math.isnan(number) or math.isinf(number):
        number = float(default)

    if minimum is not None and number < minimum:
        number = minimum

    return number


def _iter_city_nodes(city_graph: Any) -> Iterable[Tuple[Coordinate, Any]]:
    """Iterates through nodes as ((x, y), CityNode)."""
    for coord, attrs in city_graph.graph.nodes(data=True):
        yield coord, attrs.get("data")


def _is_node_accessible(node_data: Any) -> bool:
    """Returns False for locations that have been marked inaccessible."""
    return bool(_safe_node_getattr(node_data, "accessibility", True))


def _is_edge_usable(edge_data: Dict[str, Any]) -> bool:
    """
    Treats blocked/closed roads as unusable.

    This supports several common field names so the module can still work if a
    later Challenge 4 module marks blocked roads using a slightly different key.
    """
    if edge_data.get("blocked") is True:
        return False
    if edge_data.get("is_blocked") is True:
        return False
    if edge_data.get("accessible") is False:
        return False
    if edge_data.get("passable") is False:
        return False

    # Important: check the raw value before _clean_number() because _clean_number
    # converts math.inf to the default value. An infinite weight is a deliberate
    # blocked-road signal and must remain unusable.
    raw_weight = edge_data.get("weight", 1.0)
    try:
        raw_float = float(raw_weight)
    except (TypeError, ValueError):
        return True

    if math.isinf(raw_float):
        return False

    return True


def _effective_edge_weight(city_graph: Any, u: Coordinate, v: Coordinate, edge_data: Dict[str, Any]) -> float:
    """
    Returns the travel cost used by Challenge 3.

    The safest calculation is:
    base road cost × average endpoint risk multiplier.

    If Challenge 5 has already run, edges should have base_weight and node risk
    multipliers. If it has not run, risk multipliers default to 1.0, so this
    still falls back to normal road cost.
    """
    if not _is_edge_usable(edge_data):
        return math.inf

    base_weight = _clean_number(
        edge_data.get("base_weight", edge_data.get("weight", 1.0)),
        1.0,
        minimum=0.0,
    )

    node_u = city_graph.get_node(u[0], u[1])
    node_v = city_graph.get_node(v[0], v[1])

    multiplier_u = _clean_number(_safe_node_getattr(node_u, "risk_multiplier", 1.0), 1.0, minimum=0.0)
    multiplier_v = _clean_number(_safe_node_getattr(node_v, "risk_multiplier", 1.0), 1.0, minimum=0.0)
    average_multiplier = (multiplier_u + multiplier_v) / 2.0

    return base_weight * average_multiplier


# -----------------------------------------------------------------------------
# Civilian and candidate extraction
# -----------------------------------------------------------------------------

def get_civilian_nodes(city_graph: Any, civilian_types: Sequence[str] = ("Residential",)) -> List[Coordinate]:
    """
    Returns the nodes treated as citizen-demand points.

    Default choice:
    Residential nodes are used because the project describes citizens needing
    reasonable ambulance response time. If no residential nodes exist, the
    function falls back to any populated node, then any non-empty node.
    """
    civilian_set = set(civilian_types)

    civilians = [
        coord
        for coord, node_data in _iter_city_nodes(city_graph)
        if _is_node_accessible(node_data)
        and _safe_node_getattr(node_data, "loc_type", "Empty") in civilian_set
    ]

    if civilians:
        return civilians

    # Fallback 1: nodes with non-zero population density.
    civilians = [
        coord
        for coord, node_data in _iter_city_nodes(city_graph)
        if _is_node_accessible(node_data)
        and _clean_number(_safe_node_getattr(node_data, "pop_density", 0.0), 0.0, minimum=0.0) > 0
    ]

    if civilians:
        return civilians

    # Fallback 2: any non-empty accessible location.
    return [
        coord
        for coord, node_data in _iter_city_nodes(city_graph)
        if _is_node_accessible(node_data)
        and _safe_node_getattr(node_data, "loc_type", "Empty") != "Empty"
    ]


def get_ambulance_candidate_nodes(city_graph: Any) -> List[Coordinate]:
    """
    Returns valid nodes where ambulances may be placed.

    Preferred candidates are accessible, non-empty nodes connected to at least
    one road. If there are too few such nodes, the function falls back to all
    accessible road-connected nodes. This keeps the algorithm robust even on
    sparse or impossible test scenarios.
    """
    preferred: List[Coordinate] = []
    fallback: List[Coordinate] = []

    for coord, node_data in _iter_city_nodes(city_graph):
        if not _is_node_accessible(node_data):
            continue
        if city_graph.graph.degree(coord) <= 0:
            continue

        fallback.append(coord)

        loc_type = _safe_node_getattr(node_data, "loc_type", "Empty") or "Empty"
        if loc_type != "Empty":
            preferred.append(coord)

    return preferred if preferred else fallback


# -----------------------------------------------------------------------------
# Manual Dijkstra and objective function
# -----------------------------------------------------------------------------

def multi_source_dijkstra_manual(
    city_graph: Any,
    sources: Sequence[Coordinate],
) -> Tuple[Dict[Coordinate, float], Dict[Coordinate, Coordinate]]:
    """
    Manual multi-source Dijkstra.

    Instead of running Dijkstra once for every civilian, this runs one Dijkstra
    from all ambulance locations at the same time. The resulting distance for a
    civilian node is automatically its distance to the nearest ambulance.
    """
    distances: Dict[Coordinate, float] = {}
    nearest_source: Dict[Coordinate, Coordinate] = {}
    heap: List[Tuple[float, int, Coordinate, Coordinate]] = []
    counter = 0

    for source in sources:
        if source not in city_graph.graph:
            continue
        node_data = city_graph.get_node(source[0], source[1])
        if not _is_node_accessible(node_data):
            continue

        distances[source] = 0.0
        nearest_source[source] = source
        heapq.heappush(heap, (0.0, counter, source, source))
        counter += 1

    while heap:
        current_distance, _, current, source = heapq.heappop(heap)

        if current_distance > distances.get(current, math.inf):
            continue

        current_node_data = city_graph.get_node(current[0], current[1])
        if not _is_node_accessible(current_node_data):
            continue

        for neighbor in city_graph.graph.neighbors(current):
            neighbor_data = city_graph.get_node(neighbor[0], neighbor[1])
            if not _is_node_accessible(neighbor_data):
                continue

            edge_data = city_graph.graph.get_edge_data(current, neighbor, default={})
            edge_weight = _effective_edge_weight(city_graph, current, neighbor, edge_data)
            if math.isinf(edge_weight):
                continue

            candidate_distance = current_distance + edge_weight
            if candidate_distance < distances.get(neighbor, math.inf):
                distances[neighbor] = candidate_distance
                nearest_source[neighbor] = source
                heapq.heappush(heap, (candidate_distance, counter, neighbor, source))
                counter += 1

    return distances, nearest_source


def evaluate_ambulance_placement(
    city_graph: Any,
    ambulance_positions: Sequence[Coordinate],
    civilian_nodes: Optional[Sequence[Coordinate]] = None,
) -> Dict[str, Any]:
    """
    Objective function for Simulated Annealing.

    Objective being minimized:
    Worst-case response time from any civilian node to its nearest ambulance.

    A placement is bad if any civilian is unreachable. Unreachable civilians add
    a large finite penalty so Simulated Annealing can still compare states.
    """
    if civilian_nodes is None:
        civilians = get_civilian_nodes(city_graph)
    else:
        civilians = list(civilian_nodes)

    positions = list(dict.fromkeys(ambulance_positions))

    if not civilians:
        return {
            "cost": 0.0,
            "max_response_time": 0.0,
            "average_response_time": 0.0,
            "covered_civilians": 0,
            "unreachable_civilians": 0,
            "total_civilians": 0,
            "distances": {},
            "nearest_source": {},
        }

    if not positions:
        return {
            "cost": UNREACHABLE_PENALTY * len(civilians),
            "max_response_time": math.inf,
            "average_response_time": math.inf,
            "covered_civilians": 0,
            "unreachable_civilians": len(civilians),
            "total_civilians": len(civilians),
            "distances": {},
            "nearest_source": {},
        }

    distances, nearest_source = multi_source_dijkstra_manual(city_graph, positions)

    reached_distances: List[float] = []
    unreachable = 0

    for civilian in civilians:
        distance = distances.get(civilian, math.inf)
        if math.isinf(distance):
            unreachable += 1
        else:
            reached_distances.append(distance)

    max_response = max(reached_distances) if reached_distances else math.inf
    average_response = sum(reached_distances) / len(reached_distances) if reached_distances else math.inf

    # The penalty makes unreachable states much worse than reachable states.
    finite_max = 0.0 if math.isinf(max_response) else max_response
    cost = finite_max + (UNREACHABLE_PENALTY * unreachable)

    return {
        "cost": cost,
        "max_response_time": max_response,
        "average_response_time": average_response,
        "covered_civilians": len(reached_distances),
        "unreachable_civilians": unreachable,
        "total_civilians": len(civilians),
        "distances": distances,
        "nearest_source": nearest_source,
    }


# -----------------------------------------------------------------------------
# Manual Simulated Annealing
# -----------------------------------------------------------------------------

def _random_initial_state(
    candidates: Sequence[Coordinate],
    ambulance_count: int,
    rng: random.Random,
) -> List[Coordinate]:
    """Creates the first random ambulance placement."""
    if not candidates:
        return []

    unique_candidates = list(dict.fromkeys(candidates))
    if len(unique_candidates) <= ambulance_count:
        return unique_candidates[:]

    return rng.sample(unique_candidates, ambulance_count)


def _generate_neighbor_state(
    city_graph: Any,
    current_state: Sequence[Coordinate],
    candidates: Sequence[Coordinate],
    rng: random.Random,
) -> Optional[List[Coordinate]]:
    """
    Creates a neighboring ambulance placement.

    It randomly selects one ambulance and attempts to move it to an adjacent
    valid node. If all adjacent nodes are invalid/occupied, it jumps that one
    ambulance to another valid candidate. If no move is possible, it returns
    None so the SA loop does not count a no-op as an accepted move.
    """
    if not current_state:
        return None

    candidate_set = set(candidates)
    state = list(current_state)
    occupied = set(state)

    ambulance_index = rng.randrange(len(state))
    old_position = state[ambulance_index]

    adjacent_candidates = []
    for neighbor in city_graph.graph.neighbors(old_position):
        if neighbor not in candidate_set:
            continue
        if neighbor in occupied and neighbor != old_position:
            continue

        node_data = city_graph.get_node(neighbor[0], neighbor[1])
        if not _is_node_accessible(node_data):
            continue

        edge_data = city_graph.graph.get_edge_data(old_position, neighbor, default={})
        if not _is_edge_usable(edge_data):
            continue

        adjacent_candidates.append(neighbor)

    if adjacent_candidates:
        state[ambulance_index] = rng.choice(adjacent_candidates)
        return state

    # Fallback: random relocation to a currently unoccupied valid candidate.
    free_candidates = [node for node in candidates if node not in occupied]
    if free_candidates:
        state[ambulance_index] = rng.choice(free_candidates)
        return state

    return None


def _accept_neighbor(current_cost: float, neighbor_cost: float, temperature: float, rng: random.Random) -> bool:
    """
    Manual Simulated Annealing acceptance rule.

    Better moves are always accepted. Worse moves are accepted with probability:
    exp(-(neighbor_cost - current_cost) / temperature).
    """
    delta = neighbor_cost - current_cost
    if delta < 0:
        return True

    if temperature <= 0:
        return False

    # Avoid math overflow in extreme penalty cases.
    probability = math.exp(max(-700.0, -delta / temperature))
    return rng.random() < probability


def simulated_annealing_ambulance_placement(
    city_graph: Any,
    ambulance_count: int = 3,
    civilian_types: Sequence[str] = ("Residential",),
    initial_temperature: Optional[float] = None,
    cooling_rate: float = 0.995,
    min_temperature: float = 0.001,
    max_iterations: Optional[int] = None,
    random_state: int = 42,
) -> AmbulancePlacementResult:
    """
    Manually implemented Simulated Annealing for Challenge 3.

    The algorithm searches for ambulance positions that minimize the maximum
    risk-weighted distance from any civilian node to its nearest ambulance.
    """
    rng = random.Random(random_state)
    notes: List[str] = []

    candidates = get_ambulance_candidate_nodes(city_graph)
    civilians = get_civilian_nodes(city_graph, civilian_types=civilian_types)

    if not candidates:
        notes.append("No valid ambulance placement candidates were found.")
        metrics = evaluate_ambulance_placement(city_graph, [], civilians)
        return AmbulancePlacementResult(
            ambulance_positions=[],
            best_cost=metrics["cost"],
            max_response_time=metrics["max_response_time"],
            average_response_time=metrics["average_response_time"],
            covered_civilians=metrics["covered_civilians"],
            unreachable_civilians=metrics["unreachable_civilians"],
            total_civilians=metrics["total_civilians"],
            iterations_run=0,
            accepted_moves=0,
            accepted_worse_moves=0,
            initial_cost=metrics["cost"],
            final_temperature=0.0,
            cooling_rate=cooling_rate,
            objective_history=[metrics["cost"]],
            notes=notes,
        )

    if len(candidates) < ambulance_count:
        notes.append(
            f"Only {len(candidates)} valid placement candidates found; "
            f"placing {len(candidates)} ambulances instead of {ambulance_count}."
        )
        ambulance_count = len(candidates)

    if not civilians:
        notes.append("No civilian/residential demand nodes found; objective cost is zero.")
        initial_state = _random_initial_state(candidates, ambulance_count, rng)
        return AmbulancePlacementResult(
            ambulance_positions=initial_state,
            best_cost=0.0,
            max_response_time=0.0,
            average_response_time=0.0,
            covered_civilians=0,
            unreachable_civilians=0,
            total_civilians=0,
            iterations_run=0,
            accepted_moves=0,
            accepted_worse_moves=0,
            initial_cost=0.0,
            final_temperature=float(initial_temperature) if initial_temperature else 0.0,
            cooling_rate=cooling_rate,
            objective_history=[0.0],
            notes=notes,
        )

    if max_iterations is None:
        # Enough iterations for 10x10 to 15x15 grids without becoming too slow.
        max_iterations = max(800, min(3000, city_graph.graph.number_of_nodes() * 10))

    current_state = _random_initial_state(candidates, ambulance_count, rng)
    current_metrics = evaluate_ambulance_placement(city_graph, current_state, civilians)
    current_cost = current_metrics["cost"]

    best_state = current_state[:]
    best_cost = current_cost
    best_metrics = current_metrics

    if initial_temperature is None:
        # Scale the starting temperature to graph size but keep it bounded.
        initial_temperature = max(5.0, min(50.0, (city_graph.width + city_graph.height) * 1.5))

    temperature = float(initial_temperature)
    accepted_moves = 0
    accepted_worse_moves = 0
    objective_history: List[float] = [best_cost]
    last_recorded_best = best_cost
    iterations_run = 0

    for iteration in range(1, max_iterations + 1):
        if temperature < min_temperature:
            break

        neighbor_state = _generate_neighbor_state(city_graph, current_state, candidates, rng)

        if neighbor_state is None:
            # No valid move exists; cool the temperature and continue without
            # inflating accepted move counts or evaluating an identical state.
            temperature *= cooling_rate
            iterations_run = iteration
            continue

        neighbor_metrics = evaluate_ambulance_placement(city_graph, neighbor_state, civilians)
        neighbor_cost = neighbor_metrics["cost"]

        accepted = _accept_neighbor(current_cost, neighbor_cost, temperature, rng)
        if accepted:
            if neighbor_cost > current_cost:
                accepted_worse_moves += 1
            accepted_moves += 1
            current_state = neighbor_state
            current_cost = neighbor_cost
            current_metrics = neighbor_metrics

            if current_cost < best_cost:
                best_state = current_state[:]
                best_cost = current_cost
                best_metrics = current_metrics

        temperature *= cooling_rate
        iterations_run = iteration

        # Keep history compact but useful for debugging/demo.
        # Record periodically, and also whenever the best cost genuinely improves.
        improved = best_cost < last_recorded_best
        if iteration == 1 or iteration % 50 == 0 or improved:
            objective_history.append(best_cost)
            if improved:
                last_recorded_best = best_cost

    # Final metrics are recomputed to ensure they match the final best placement.
    best_metrics = evaluate_ambulance_placement(city_graph, best_state, civilians)

    return AmbulancePlacementResult(
        ambulance_positions=best_state,
        best_cost=best_metrics["cost"],
        max_response_time=best_metrics["max_response_time"],
        average_response_time=best_metrics["average_response_time"],
        covered_civilians=best_metrics["covered_civilians"],
        unreachable_civilians=best_metrics["unreachable_civilians"],
        total_civilians=best_metrics["total_civilians"],
        iterations_run=iterations_run,
        accepted_moves=accepted_moves,
        accepted_worse_moves=accepted_worse_moves,
        initial_cost=current_metrics["cost"] if iterations_run == 0 else objective_history[0],
        final_temperature=temperature,
        cooling_rate=cooling_rate,
        objective_history=objective_history,
        notes=notes,
    )


# -----------------------------------------------------------------------------
# Reporting, verification, and visualization
# -----------------------------------------------------------------------------

def run_ambulance_placement(
    city_graph: Any,
    ambulance_count: int = 3,
    random_state: int = 42,
    max_iterations: Optional[int] = None,
    initial_temperature: Optional[float] = None,
    cooling_rate: float = 0.995,
) -> AmbulancePlacementResult:
    """Convenience wrapper called by main.py."""
    print("\n--- Challenge 3: Ambulance Placement (Simulated Annealing) ---")
    print("[SA] Reading risk-weighted shared graph and identifying civilian demand nodes...")

    result = simulated_annealing_ambulance_placement(
        city_graph=city_graph,
        ambulance_count=ambulance_count,
        civilian_types=("Residential",),
        initial_temperature=initial_temperature,
        cooling_rate=cooling_rate,
        min_temperature=0.001,
        max_iterations=max_iterations,
        random_state=random_state,
    )

    print_ambulance_summary(result)
    return result


def print_ambulance_summary(result: AmbulancePlacementResult) -> None:
    """Prints a terminal-friendly summary for testing and viva."""
    print("\n[SA SUMMARY] Ambulance Placement Results")
    print("-" * 60)
    print(f"Ambulance positions: {result.ambulance_positions}")
    print(f"Worst-case response time: {result.max_response_time:.2f}")
    print(f"Average response time: {result.average_response_time:.2f}")
    print(f"Objective cost: {result.best_cost:.2f}")
    print(f"Covered civilians: {result.covered_civilians}/{result.total_civilians}")
    print(f"Unreachable civilians: {result.unreachable_civilians}")
    print(f"Iterations run: {result.iterations_run}")
    print(f"Accepted moves: {result.accepted_moves}")
    print(f"Accepted worse moves: {result.accepted_worse_moves}")
    print(f"Cooling rate: {result.cooling_rate}")
    print(f"Final temperature: {result.final_temperature:.5f}")

    if result.notes:
        print("Notes:")
        for note in result.notes:
            print(f" -> {note}")


def verify_ambulance_placement(city_graph: Any, result: AmbulancePlacementResult) -> Tuple[bool, str]:
    """Basic validation for the Challenge 3 output."""
    if not result.ambulance_positions:
        return False, "No ambulance positions were produced."

    for position in result.ambulance_positions:
        if position not in city_graph.graph:
            return False, f"Ambulance position {position} is not in the city graph."
        node_data = city_graph.get_node(position[0], position[1])
        if not _is_node_accessible(node_data):
            return False, f"Ambulance position {position} is marked inaccessible."

    if len(set(result.ambulance_positions)) != len(result.ambulance_positions):
        return False, "Duplicate ambulance positions were produced."

    if result.total_civilians > 0 and result.covered_civilians == 0:
        return False, "Civilian nodes exist, but none are reachable from the ambulance placement."

    return True, "Ambulance positions are valid and response-time metrics were computed."


def visualize_ambulance_placement(city_graph: Any, result: AmbulancePlacementResult, title: str, filename: str) -> None:
    """Saves a simple ambulance placement overlay image."""
    fig = None
    try:
        ambulance_set = set(result.ambulance_positions)
        civilians = set(get_civilian_nodes(city_graph))

        pos = {node: (node[0], -node[1]) for node in city_graph.graph.nodes()}
        colors: List[str] = []
        labels: Dict[Coordinate, str] = {}

        for x, y in city_graph.graph.nodes():
            coord = (x, y)
            node_data = city_graph.get_node(x, y)
            loc_type = _safe_node_getattr(node_data, "loc_type", "Empty") or "Empty"

            if coord in ambulance_set:
                colors.append("#ff9900")
                labels[coord] = "AMB"
            elif coord in civilians:
                colors.append("#99ff99")
                labels[coord] = "CIV"
            elif loc_type == "Empty":
                colors.append("#ffffff")
                labels[coord] = "Emp"
            else:
                colors.append("#d9d9d9")
                labels[coord] = loc_type[:3]

        fig = plt.figure(figsize=(12, 9))
        plt.title(title, fontsize=15)
        nx.draw(
            city_graph.graph,
            pos,
            node_color=colors,
            labels=labels,
            with_labels=True,
            node_size=900,
            font_size=7,
            edgecolors="black",
            width=1.8,
        )

        handles = [
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#ff9900", markersize=12, label="Ambulance"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#99ff99", markersize=12, label="Civilian/Residential"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#d9d9d9", markersize=12, label="Other location"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#ffffff", markersize=12, label="Empty"),
        ]
        plt.legend(handles=handles, loc="center left", bbox_to_anchor=(1, 0.5), title="Ambulance Coverage")
        plt.tight_layout()
        plt.savefig(filename, bbox_inches="tight", dpi=150)
        print(f"[SA VISUALIZER]: Saved ambulance placement map to '{filename}'")

    except Exception as exc:
        print(f"[SA VISUALIZER ERROR]: Could not save ambulance placement map '{filename}'. Reason: {exc}")
    finally:
        if fig is not None:
            plt.close(fig)

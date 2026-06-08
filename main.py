"""
Integrated CityMind runner with Challenge 4: Emergency Routing.

This file runs the full pipeline (Challenges 1-5, then 3, then 4) and
demonstrates dynamic A* rerouting under changing road conditions.

Integration order:
1. Challenge 1 (CSP)  — City layout planning
2. Challenge 2 (MST)  — Road network optimization
3. Challenge 5 (ML)   — Crime risk prediction & police allocation
4. Challenge 3 (SA)   — Ambulance placement
5. Challenge 4 (A*)   — Emergency routing under dynamic roadblocks
"""

import sys
import os
import random
import networkx as nx

# Add src to the system path to allow importing the citymind package
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from citymind.city_graph import CityGraph
from citymind.challenges.csp import CityLayoutCSP, apply_layout_to_graph, verify_layout_rules
from citymind.challenges.mst import optimize_road_network, verify_redundancy
from citymind.visualizer import visualize_city

# Define results path relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

from citymind.challenges.ml import (
    run_crime_risk_pipeline,
    print_crime_risk_summary,
    verify_risk_integration,
    visualize_crime_risk_heatmap,
)

from citymind.challenges.sa import (
    run_ambulance_placement,
    verify_ambulance_placement,
    visualize_ambulance_placement,
)

from citymind.challenges.routing import (
    run_emergency_routing,
    verify_emergency_routing,
    visualize_emergency_routing,
)


def generate_random_counts(width, height, make_impossible=False):
    """
    Uses the same count-generation logic from your existing main file.

    I have kept this unchanged so Challenge 1's layout behavior is not altered
    from your side of the project. This main only integrates the ML module.
    """
    total_cells = width * height

    # Base requirements
    ph_count = 0 if make_impossible else 1
    h_count = 0 if make_impossible else random.randint(1, 2)
    ad_count = 1

    # Fill remaining proportions
    r_count = random.randint(int(total_cells * 0.3), int(total_cells * 0.5))
    i_count = random.randint(2, 4)
    p_count = random.randint(1, 2)
    s_count = random.randint(1, 3)

    counts = {
        "Primary Hospital": ph_count,
        "Hospital": h_count,
        "Ambulance Depot": ad_count,
        "Power Plant": p_count,
        "Industrial": i_count,
        "School": s_count,
        "Residential": r_count,
    }

    # Ensure we don't exceed grid limits
    current_total = sum(counts.values())
    if current_total > total_cells:
        counts["Residential"] -= current_total - total_cells

    return counts


def run_simulation(width, height, location_counts, scenario_name="", file_prefix=""):
    print(f"\n{'=' * 60}")
    print(f"--- RUNNING SCENARIO: {scenario_name} ---")
    print(f"{'=' * 60}")

    print("\n--- Initializing City Graph ---")
    city = CityGraph(width, height)

    # Data stats for Main Graph
    print("\n[DATA] Main Graph Stats:")
    print(f" -> Total Nodes Available: {city.graph.number_of_nodes()}")
    print(f" -> Total Possible Roads (Fully connected grid): {2 * width * height - width - height}")

    print("\n--- Challenge 1: City Layout Planning (CSP) ---")
    csp = CityLayoutCSP(width, height, location_counts)
    layout, conflict_rule, success = csp.solve()

    apply_layout_to_graph(city, layout)

    # Data stats for CSP
    print("\n[DATA] CSP Graph Distribution:")
    counts = {}
    for y in range(height):
        for x in range(width):
            t = city.get_node(x, y).loc_type
            counts[t] = counts.get(t, 0) + 1
    for t, c in counts.items():
        if c > 0:
            print(f" -> {t}: {c} nodes")

    # Visualize CSP (Nodes only, no edges yet)
    visualize_city(city, f"{scenario_name}\nCSP Layout", os.path.join(RESULTS_DIR, f"{file_prefix}_csp.png"))

    # Print the resulting layout
    print("\nGenerated City Grid Layout:")
    for y in range(height):
        row = [city.get_node(x, y).loc_type[:3] for x in range(width)]
        print(" | ".join(f"{item:>3}" for item in row))

    if success:
        print("\n[CSP Status]: Successfully found a strictly valid layout without conflicts!")
    else:
        print("\n[CSP Status]: Failed to find strict layout.")
        print(f"[CSP Status]: IDENTIFIED CONFLICTING RULE: '{conflict_rule}'")
        print("[CSP Status]: Proposed minimum conflict solution instead.")

    # TEST FUNCTIONALITY: Verify Layout Rules
    print("\n[TEST]: Verifying Urban Planning Rules...")
    violations = verify_layout_rules(city)
    if not violations:
        print(" -> SUCCESS: All Challenge 1 Rules Passed.")
    else:
        print(" -> FAILURE: The following constraints were broken (Expected if Min-Conflicts fallback was triggered):")
        for v in violations:
            print(f"    - {v}")

    print("\n--- Challenge 2: Road Network Optimization (MST) ---")
    mst_edges = optimize_road_network(city)

    # Data stats for MST
    print("\n[DATA] MST Graph Stats:")
    print(f" -> Total Nodes Connected: {city.graph.number_of_nodes()}")
    print(f" -> Total Edges Built (Roads): {city.graph.number_of_edges()}")
    total_cost = sum(cost for cost, u, v in mst_edges)
    print(f" -> Total Road Network Cost: {total_cost:.2f}")

    degrees = [deg for node, deg in city.graph.degree()]
    avg_degree = sum(degrees) / len(degrees) if degrees else 0
    print(f" -> Average Road Intersections per Node: {avg_degree:.2f}")
    print(f" -> Network Density: {nx.density(city.graph):.3f}")

    # Visualize MST (Nodes + Kruskal Edges)
    visualize_city(city, f"{scenario_name}\nMST Road Network", os.path.join(RESULTS_DIR, f"{file_prefix}_mst.png"))

    # TEST FUNCTIONALITY: Verify Redundancy
    print("\n[TEST]: Verifying Safety Redundancy (2 Independent Routes)...")
    is_safe, message = verify_redundancy(city)
    if is_safe:
        print(" -> Status: Safety constraint SATISFIED!")
        print(f" -> Details: {message}")
    else:
        print(" -> Status: Safety constraint FAILED!")
        print(f" -> Details: {message}")

    # ================================================================
    # Challenge 5 Integration Point
    # ================================================================
    ml_result = run_crime_risk_pipeline(
        city_graph=city,
        n_clusters=3,
        total_officers=10,
        random_state=42,
        max_depth=5,
    )

    print_crime_risk_summary(ml_result, max_rows=12)

    print("\n[TEST]: Verifying ML Risk Integration...")
    integration_ok, integration_message = verify_risk_integration(city)
    if integration_ok:
        print(" -> SUCCESS:", integration_message)
    else:
        print(" -> FAILURE:", integration_message)

    risk_adjusted_cost = sum(
        data.get("weight", 0.0)
        for _, _, data in city.graph.edges(data=True)
    )
    print(f"\n[DATA] Risk-Adjusted Road Network Cost: {risk_adjusted_cost:.2f}")

    # ================================================================
    # Challenge 3 Integration Point
    # ================================================================
    ambulance_result = run_ambulance_placement(
        city_graph=city,
        ambulance_count=3,
        random_state=42,
        max_iterations=None,
        initial_temperature=None,
        cooling_rate=0.995,
    )

    print("\n[TEST]: Verifying Ambulance Placement...")
    ambulance_ok, ambulance_message = verify_ambulance_placement(city, ambulance_result)
    if ambulance_ok:
        print(" -> SUCCESS:", ambulance_message)
    else:
        print(" -> FAILURE:", ambulance_message)

    visualize_ambulance_placement(
        city,
        ambulance_result,
        f"{scenario_name}\nAmbulance Placement",
        os.path.join(RESULTS_DIR, f"{file_prefix}_ambulance_placement.png"),
    )

    visualize_crime_risk_heatmap(
        city,
        f"{scenario_name}\nCrime Risk Heatmap",
        os.path.join(RESULTS_DIR, f"{file_prefix}_crime_risk.png"),
    )

    # ================================================================
    # Challenge 4 Integration Point
    # ================================================================
    # Emergency routing is run AFTER all other challenges because it needs
    # the final road network, risk weights, and ambulance depot location.
    routing_result = run_emergency_routing(
        city_graph=city,
        civilian_count=4,
        block_probability=0.3,
        random_state=42,
    )

    print("\n[TEST]: Verifying Emergency Routing...")
    routing_ok, routing_message = verify_emergency_routing(routing_result)
    if routing_ok:
        print(" -> SUCCESS:", routing_message)
    else:
        print(" -> FAILURE:", routing_message)

    visualize_emergency_routing(
        city,
        routing_result,
        f"{scenario_name}\nEmergency Routing",
        os.path.join(RESULTS_DIR, f"{file_prefix}_emergency_routing.png"),
    )

    return city, ml_result, ambulance_result, routing_result


def prompt_grid_size():
    while True:
        value = input("Enter grid size (10-15): ").strip()
        if not value:
            print("Please enter a number between 10 and 15.")
            continue
        if not value.isdigit():
            print("Invalid input. Enter a whole number between 10 and 15.")
            continue
        size = int(value)
        if 10 <= size <= 15:
            return size, size
        print("Grid size must be between 10 and 15.")


def main():
    width, height = prompt_grid_size()

    # ==========================================
    # SCENARIO 1: Random Valid Configuration
    # ==========================================
    valid_counts = generate_random_counts(width, height, make_impossible=False)
    run_simulation(width, height, valid_counts, "Random Valid Configuration", "valid")

    # ==========================================
    # SCENARIO 2: Random Mathematically Impossible Configuration
    # ==========================================
    invalid_counts = generate_random_counts(width, height, make_impossible=True)
    run_simulation(width, height, invalid_counts, "Random Impossible Configuration", "invalid")


if __name__ == "__main__":
    main()

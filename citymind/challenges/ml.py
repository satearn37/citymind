"""
Challenge 5: Crime Risk Prediction and Integration
CityMind AI Project

Important implementation note:
- K-Means is implemented manually in this file.
- Decision Tree classification is implemented manually in this file.
- No sklearn clustering/classification model is used.
- Imported libraries are used only for basic data structures, graph access, maths, and visualization.

Pipeline:
1. Extract node features from the shared CityGraph.
2. Clean and standardize numeric features.
3. Manually cluster neighborhoods using K-Means.
4. Validate cluster quality using a manually calculated silhouette score.
5. Generate a synthetic crime dataset from graph properties.
6. Train and test a manual Decision Tree using stratified cross-validation.
7. Train the final tree on all available data.
8. Predict risk for every node and write it back into the shared CityGraph.
9. Update edge weights using risk multipliers.
10. Allocate police officers using normalized priority scoring.
"""

from __future__ import annotations

import math
import random
import heapq
from dataclasses import dataclass
from collections import defaultdict, Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import networkx as nx


# -----------------------------------------------------------------------------
# Basic encodings and risk settings
# -----------------------------------------------------------------------------

LOCATION_TYPE_CODE = {
    "Empty": 0,
    "Residential": 1,
    "School": 2,
    "Hospital": 3,
    "Primary Hospital": 4,
    "Industrial": 5,
    "Power Plant": 6,
    "Ambulance Depot": 7,
}

# Location types are categories, not ranked numbers.
# The code value is kept only for display/debugging, while the Decision Tree
# now uses one-hot columns such as loc_residential and loc_industrial.
LOCATION_TYPES = list(LOCATION_TYPE_CODE.keys())


def _location_to_column_name(location_type: str) -> str:
    """Converts a location type into a safe one-hot feature column name."""
    return "loc_" + location_type.lower().replace(" ", "_")


ONE_HOT_LOCATION_COLUMNS = [
    _location_to_column_name(location_type)
    for location_type in LOCATION_TYPES
]


RISK_MULTIPLIER = {
    "Low": 1.00,
    "Medium": 1.25,
    "High": 1.60,
}

RISK_INDEX = {
    "Low": 0.25,
    "Medium": 0.60,
    "High": 1.00,
}

FEATURE_COLUMNS = [
    "population_density",
    "industrial_proximity",
] + ONE_HOT_LOCATION_COLUMNS + [
    "crime_cluster",
    "road_degree",
    "is_critical",
    "residential_proximity",
]

CLUSTER_FEATURE_COLUMNS = [
    "population_density",
    "industrial_proximity",
]

CRITICAL_TYPES = {
    "Industrial",
    "Power Plant",
    "Primary Hospital",
    "Hospital",
    "School",
    "Ambulance Depot",
}


# -----------------------------------------------------------------------------
# Result object used by main.py
# -----------------------------------------------------------------------------

@dataclass
class CrimeRiskResult:
    """Stores all important outputs from the ML pipeline."""

    feature_rows: List[Dict[str, Any]]
    crime_rows: List[Dict[str, Any]]
    classifier: Optional["ManualDecisionTreeClassifier"]
    cv_accuracy: Optional[float]
    cv_std: Optional[float]
    cv_scores: List[float]
    classification_report: str
    cluster_silhouette: Optional[float]
    label_distribution: Dict[str, int]
    feature_importances: Dict[str, float]
    tree_rules: str
    police_allocation: List[Dict[str, Any]]


# -----------------------------------------------------------------------------
# Safe graph and numeric helpers
# -----------------------------------------------------------------------------

def _safe_node_getattr(node_data: Any, attribute: str, default: Any = None) -> Any:
    """
    Safely reads an attribute from a CityNode.

    Why this exists:
    Some values such as risk_level and crime_cluster are created by the ML module.
    Before the ML module runs, those attributes may not exist. This function prevents
    crashes and gives a controlled default value.
    """
    return getattr(node_data, attribute, default)


def _clean_number(value: Any, default: float = 0.0, minimum: Optional[float] = None) -> float:
    """
    Converts a value into a clean float.

    Data cleaning handled here:
    - None becomes default.
    - Non-numeric values become default.
    - NaN and infinity become default.
    - Optional minimum clipping prevents negative values where they make no sense.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float(default)

    if math.isnan(number) or math.isinf(number):
        number = float(default)

    if minimum is not None and number < minimum:
        number = minimum

    return number


def _iter_city_nodes(city_graph: Any) -> Iterable[Tuple[Tuple[int, int], Any]]:
    """
    Iterates through the shared CityGraph nodes as ((x, y), CityNode).

    This ensures the ML module reads from the same graph used by CSP, MST,
    routing, ambulance placement, and visualization.
    """
    for coord, attrs in city_graph.graph.nodes(data=True):
        yield coord, attrs.get("data")


def _euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Manual Euclidean distance used by K-Means and silhouette score."""
    if len(a) != len(b):
        raise ValueError(
            f"_euclidean_distance requires equal-length vectors, "
            f"got lengths {len(a)} and {len(b)}."
        )
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _mean(values: Sequence[float]) -> float:
    """Safe mean helper."""
    return sum(values) / len(values) if values else 0.0


def _std(values: Sequence[float]) -> float:
    """Population standard deviation helper used for manual feature scaling."""
    if not values:
        return 1.0
    m = _mean(values)
    variance = sum((v - m) ** 2 for v in values) / len(values)
    s = math.sqrt(variance)
    return s if s > 0 else 1.0


def _sample_std(values: Sequence[float]) -> float:
    """
    Sample standard deviation helper used for cross-validation fold scores.

    Cross-validation scores are a small sample of possible folds, so the reported
    spread should use n-1 in the denominator rather than n.
    """
    n = len(values)
    if n < 2:
        return 0.0
    m = _mean(values)
    variance = sum((v - m) ** 2 for v in values) / (n - 1)
    return math.sqrt(variance)


def _standardize_matrix(rows: List[Dict[str, Any]], columns: List[str]) -> Tuple[List[List[float]], Dict[str, Tuple[float, float]]]:
    """
    Manually standardizes selected columns.

    Why scaling is needed:
    Population density may be 0-500 while industrial proximity may be 0-20.
    Without scaling, K-Means would mostly follow population density and ignore
    proximity. Standardization gives each clustering feature comparable influence.
    """
    stats: Dict[str, Tuple[float, float]] = {}
    for col in columns:
        values = [_clean_number(row.get(col), 0.0, minimum=0.0) for row in rows]
        stats[col] = (_mean(values), _std(values))

    matrix: List[List[float]] = []
    for row in rows:
        scaled_row: List[float] = []
        for col in columns:
            value = _clean_number(row.get(col), 0.0, minimum=0.0)
            mean_value, std_value = stats[col]
            scaled_row.append((value - mean_value) / std_value)
        matrix.append(scaled_row)

    return matrix, stats


def _manual_minmax(values: List[float]) -> List[float]:
    """
    Manually normalizes a list to the [0, 1] range.

    Used in police allocation so that risk, population, and critical-infrastructure
    values can be combined fairly even though they originally have different scales.
    """
    if not values:
        return []

    min_value = min(values)
    max_value = max(values)

    if max_value == min_value:
        return [0.0 for _ in values]

    return [(v - min_value) / (max_value - min_value) for v in values]


# -----------------------------------------------------------------------------
# Manual graph distance helpers
# -----------------------------------------------------------------------------

def _multi_source_dijkstra_manual(city_graph: Any, sources: List[Tuple[int, int]]) -> Dict[Tuple[int, int], float]:
    """
    Manually computes shortest weighted road distance from multiple source nodes.

    This is not an imported pathfinding algorithm. It uses heapq as a priority queue
    data structure and follows Dijkstra's logic manually.

    Purpose in ML:
    - Distance to nearest Industrial node.
    - Distance to nearest Residential node.
    These distances become features for clustering and classification.
    """
    distances: Dict[Tuple[int, int], float] = {}
    heap: List[Tuple[float, Tuple[int, int]]] = []

    for source in sources:
        if source in city_graph.graph:
            distances[source] = 0.0
            heapq.heappush(heap, (0.0, source))

    while heap:
        current_dist, current = heapq.heappop(heap)

        if current_dist > distances.get(current, math.inf):
            continue

        for neighbor in city_graph.graph.neighbors(current):
            edge_data = city_graph.graph.get_edge_data(current, neighbor, default={})
            weight = _clean_number(edge_data.get("weight", 1.0), 1.0, minimum=0.0)
            candidate = current_dist + weight

            if candidate < distances.get(neighbor, math.inf):
                distances[neighbor] = candidate
                heapq.heappush(heap, (candidate, neighbor))

    return distances


def _manhattan_to_nearest(coord: Tuple[int, int], sources: List[Tuple[int, int]], default_distance: float) -> float:
    """Fallback distance if the graph has no roads or a node is unreachable."""
    if not sources:
        return default_distance
    x, y = coord
    return float(min(abs(x - sx) + abs(y - sy) for sx, sy in sources))


def _compute_proximity_to_type(city_graph: Any, target_type: str) -> Dict[Tuple[int, int], float]:
    """
    Computes the distance of every node to the nearest node of target_type.

    If roads exist, it uses manually implemented multi-source Dijkstra.
    If roads do not exist yet, or a node is unreachable, it falls back to Manhattan distance.
    """
    default_distance = float(city_graph.width + city_graph.height)

    target_nodes = [
        coord
        for coord, node_data in _iter_city_nodes(city_graph)
        if _safe_node_getattr(node_data, "loc_type", "Empty") == target_type
    ]

    graph_has_edges = city_graph.graph.number_of_edges() > 0
    road_distances = _multi_source_dijkstra_manual(city_graph, target_nodes) if graph_has_edges and target_nodes else {}

    proximity: Dict[Tuple[int, int], float] = {}
    for coord, _ in _iter_city_nodes(city_graph):
        if coord in road_distances:
            proximity[coord] = float(road_distances[coord])
        else:
            proximity[coord] = _manhattan_to_nearest(coord, target_nodes, default_distance)

    return proximity


# -----------------------------------------------------------------------------
# Feature extraction and cleaning
# -----------------------------------------------------------------------------

def build_feature_table(city_graph: Any) -> List[Dict[str, Any]]:
    """
    Converts the shared graph into ML-ready rows.

    Each node becomes one row. This is not a separate city copy; it is a temporary
    table representation of the same CityGraph state.

    Features created:
    - population_density: population/workload around the location.
    - industrial_proximity: distance to nearest industrial zone.
    - location_type_code: numeric encoding of location type.
    - road_degree: number of connected roads/intersections.
    - is_critical: binary flag for important infrastructure.
    - residential_proximity: distance to nearest residential node.
    """
    industrial_proximity = _compute_proximity_to_type(city_graph, "Industrial")
    residential_proximity = _compute_proximity_to_type(city_graph, "Residential")
    degree_map = dict(city_graph.graph.degree())

    feature_rows: List[Dict[str, Any]] = []

    for coord, node_data in _iter_city_nodes(city_graph):
        x, y = coord
        loc_type = _safe_node_getattr(node_data, "loc_type", "Empty") or "Empty"
        pop_density = _clean_number(_safe_node_getattr(node_data, "pop_density", 0), 0.0, minimum=0.0)

        row = {
            "node": coord,
            "x": x,
            "y": y,
            "location_type": loc_type,
            # Kept only for display/debugging. The classifier uses one-hot columns.
            "location_type_code": LOCATION_TYPE_CODE.get(loc_type, 0),
            "population_density": pop_density,
            "industrial_proximity": _clean_number(industrial_proximity.get(coord), city_graph.width + city_graph.height, minimum=0.0),
            "road_degree": int(degree_map.get(coord, 0)),
            "is_critical": 1 if loc_type in CRITICAL_TYPES else 0,
            "residential_proximity": _clean_number(residential_proximity.get(coord), city_graph.width + city_graph.height, minimum=0.0),
            "existing_risk_multiplier": _clean_number(_safe_node_getattr(node_data, "risk_multiplier", 1.0), 1.0, minimum=0.0),
            # Explicit default; overwritten after K-Means runs.
            "crime_cluster": int(_safe_node_getattr(node_data, "crime_cluster", 0)),
        }

        for location_type in LOCATION_TYPES:
            column_name = _location_to_column_name(location_type)
            row[column_name] = 1.0 if loc_type == location_type else 0.0

        feature_rows.append(row)

    clean_feature_rows(feature_rows)
    return feature_rows


def clean_feature_rows(rows: List[Dict[str, Any]]) -> None:
    """
    Cleans feature rows in-place.

    Cleaning steps:
    - Numeric columns are converted to floats.
    - Missing, NaN, infinite, or invalid values are replaced with safe defaults.
    - Negative values are clipped to 0 because distances, density, and degree cannot be negative.
    - Unknown location types are encoded as 0.
    """
    numeric_columns = [
        "population_density",
        "industrial_proximity",
        "location_type_code",
        "crime_cluster",
        "road_degree",
        "is_critical",
        "residential_proximity",
        "existing_risk_multiplier",
    ] + ONE_HOT_LOCATION_COLUMNS

    for row in rows:
        loc_type = row.get("location_type") or "Empty"
        row["location_type"] = loc_type
        row["location_type_code"] = LOCATION_TYPE_CODE.get(loc_type, 0)

        for location_type in LOCATION_TYPES:
            column_name = _location_to_column_name(location_type)
            row[column_name] = 1.0 if loc_type == location_type else 0.0

        for col in numeric_columns:
            default = 1.0 if col == "existing_risk_multiplier" else 0.0
            row[col] = _clean_number(row.get(col), default, minimum=0.0)


# -----------------------------------------------------------------------------
# Manual K-Means clustering and silhouette score
# -----------------------------------------------------------------------------

def manual_k_means(
    data_matrix: List[List[float]],
    n_clusters: int = 3,
    max_iterations: int = 100,
    random_state: int = 42,
) -> Tuple[List[int], List[List[float]], float]:
    """
    Manual K-Means clustering.

    Algorithm steps:
    1. Select initial centroids from data points.
    2. Assign each point to the closest centroid.
    3. Recalculate centroids as the mean of assigned points.
    4. Repeat until assignments stop changing or max_iterations is reached.

    Returns:
    - labels: cluster ID for each row.
    - centroids: final cluster centers.
    - inertia: total squared distance to assigned centroids.
    """
    if not data_matrix:
        return [], [], 0.0

    rng = random.Random(random_state)
    n_samples = len(data_matrix)
    n_features = len(data_matrix[0])
    k = max(1, min(int(n_clusters), n_samples))

    initial_indices = list(range(n_samples))
    rng.shuffle(initial_indices)
    initial_indices = initial_indices[:k]
    centroids = [data_matrix[i][:] for i in initial_indices]

    labels = [-1 for _ in range(n_samples)]

    for _ in range(max_iterations):
        changed = False

        # Assignment step
        for i, point in enumerate(data_matrix):
            distances = [_euclidean_distance(point, centroid) for centroid in centroids]
            closest = distances.index(min(distances))
            if labels[i] != closest:
                labels[i] = closest
                changed = True

        # Stop early if clusters are stable
        if not changed:
            break

        # Update step
        new_centroids: List[List[float]] = []
        for cluster_id in range(k):
            members = [data_matrix[i] for i in range(n_samples) if labels[i] == cluster_id]

            if not members:
                # Empty cluster fix: steal only from a donor cluster with more than
                # one member so the donor cluster does not become empty too.
                cluster_sizes = Counter(labels)
                donor_cluster = max(
                    (cid for cid in range(k) if cid != cluster_id and cluster_sizes.get(cid, 0) > 1),
                    key=lambda cid: cluster_sizes[cid],
                    default=None,
                )

                if donor_cluster is None:
                    # Degenerate case: keep the old centroid and accept the empty cluster.
                    new_centroids.append(centroids[cluster_id][:])
                else:
                    donor_indices = [i for i in range(n_samples) if labels[i] == donor_cluster]
                    farthest_index = max(
                        donor_indices,
                        key=lambda idx: _euclidean_distance(data_matrix[idx], centroids[donor_cluster]),
                    )
                    new_centroids.append(data_matrix[farthest_index][:])
                    labels[farthest_index] = cluster_id
            else:
                centroid = []
                for feature_idx in range(n_features):
                    centroid.append(_mean([row[feature_idx] for row in members]))
                new_centroids.append(centroid)

        centroids = new_centroids

    inertia = 0.0
    for point, label in zip(data_matrix, labels):
        inertia += _euclidean_distance(point, centroids[label]) ** 2

    return labels, centroids, inertia


def manual_silhouette_score(data_matrix: List[List[float]], labels: List[int]) -> Optional[float]:
    """
    Manually calculates the silhouette score for K-Means clusters.

    For each point:
    - a = average distance to points in the same cluster.
    - b = lowest average distance to points in another cluster.
    - silhouette = (b - a) / max(a, b)

    Interpretation:
    - > 0.5: strong separation.
    - 0.2 to 0.5: moderate separation.
    - < 0.2: weak overlapping clusters.
    """
    if not data_matrix or len(data_matrix) != len(labels):
        return None

    unique_labels = sorted(set(labels))
    if len(unique_labels) < 2 or len(unique_labels) >= len(data_matrix):
        return None

    clusters: Dict[int, List[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        clusters[label].append(idx)

    scores: List[float] = []

    for i, point in enumerate(data_matrix):
        own_label = labels[i]
        own_cluster = clusters[own_label]

        if len(own_cluster) <= 1:
            a = 0.0
        else:
            same_distances = [
                _euclidean_distance(point, data_matrix[j])
                for j in own_cluster
                if j != i
            ]
            a = _mean(same_distances)

        b_values: List[float] = []
        for other_label, member_indices in clusters.items():
            if other_label == own_label:
                continue
            other_distances = [_euclidean_distance(point, data_matrix[j]) for j in member_indices]
            b_values.append(_mean(other_distances))

        b = min(b_values) if b_values else 0.0
        denominator = max(a, b)
        score = 0.0 if denominator == 0 else (b - a) / denominator
        scores.append(score)

    return _mean(scores)


def cluster_neighborhoods(
    city_graph: Any,
    n_clusters: int = 3,
    random_state: int = 42,
) -> Tuple[List[Dict[str, Any]], Optional[float]]:
    """
    Runs manual K-Means clustering on graph-derived neighborhood features.

    Clustering features:
    - population_density
    - industrial_proximity

    Why this is unsupervised:
    At this stage, no Low/Medium/High crime labels exist. K-Means groups similar
    neighborhoods without using target labels.
    """
    feature_rows = build_feature_table(city_graph)
    scaled_matrix, _ = _standardize_matrix(feature_rows, CLUSTER_FEATURE_COLUMNS)

    actual_clusters = max(1, min(n_clusters, len(feature_rows)))
    labels, _, inertia = manual_k_means(
        scaled_matrix,
        n_clusters=actual_clusters,
        max_iterations=100,
        random_state=random_state,
    )

    for row, label in zip(feature_rows, labels):
        row["crime_cluster"] = int(label)
        node_data = city_graph.get_node(row["x"], row["y"])
        node_data.crime_cluster = int(label)

    silhouette = manual_silhouette_score(scaled_matrix, labels)

    print(f"[ML] Manual K-Means completed with {actual_clusters} clusters. Inertia: {inertia:.3f}")
    if silhouette is not None:
        print(f"[ML] Manual silhouette score: {silhouette:.3f}  (>0.5 = strong, <0.2 = weak)")
        if silhouette < 0.2:
            print("[ML] WARNING: Cluster separation is weak. Consider using fewer clusters or richer clustering features.")
    else:
        print("[ML] Silhouette score skipped because cluster count/sample count is not suitable.")

    return feature_rows, silhouette


# -----------------------------------------------------------------------------
# Synthetic crime data generation
# -----------------------------------------------------------------------------

def _location_type_risk_bonus(location_type: str) -> float:
    """
    Gives a justifiable synthetic risk contribution based on location type.

    This does not claim real-world crime statistics. It only creates a reasonable
    synthetic signal because the project does not provide historical crime data.
    """
    return {
        "Empty": 0.00,
        "Residential": 0.35,
        "School": 0.20,
        "Hospital": 0.25,
        "Primary Hospital": 0.30,
        "Industrial": 0.70,
        "Power Plant": 0.60,
        "Ambulance Depot": 0.15,
    }.get(location_type, 0.10)


def generate_synthetic_crime_dataset(
    feature_rows: List[Dict[str, Any]],
    random_state: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Generates synthetic incident rates and risk labels.

    Synthetic incident rate logic:
    - Higher population density increases risk because more people/activity exist.
    - Closer industrial proximity increases risk because industrial areas add operational complexity.
    - Location type affects risk through a controlled risk bonus.
    - Higher road degree increases movement/exposure.
    - Closer residential proximity increases population-center relevance.
    - Critical infrastructure receives a small extra emphasis.
    - Small random noise prevents completely identical rows.

    Labels are assigned by sorted incident-rate rank, producing approximately balanced
    Low/Medium/High classes. This makes training/testing more reliable on 10x10-15x15 grids.
    """
    if not feature_rows:
        print("[ML] Label distribution: {}")
        return [], {}

    rng = random.Random(random_state)

    max_population = max((_clean_number(row.get("population_density"), 0.0, 0.0) for row in feature_rows), default=1.0) or 1.0
    max_industrial = max((_clean_number(row.get("industrial_proximity"), 0.0, 0.0) for row in feature_rows), default=1.0) or 1.0
    max_residential = max((_clean_number(row.get("residential_proximity"), 0.0, 0.0) for row in feature_rows), default=1.0) or 1.0
    max_degree = max((_clean_number(row.get("road_degree"), 0.0, 0.0) for row in feature_rows), default=1.0) or 1.0

    crime_rows: List[Dict[str, Any]] = []

    for row in feature_rows:
        location_type = row["location_type"]
        population_score = _clean_number(row.get("population_density"), 0.0, 0.0) / max_population
        industrial_score = 1.0 - (_clean_number(row.get("industrial_proximity"), 0.0, 0.0) / max_industrial)
        residential_score = 1.0 - (_clean_number(row.get("residential_proximity"), 0.0, 0.0) / max_residential)
        road_score = _clean_number(row.get("road_degree"), 0.0, 0.0) / max_degree
        type_bonus = _location_type_risk_bonus(location_type)
        critical_bonus = 1.0 if row.get("is_critical") == 1 else 0.0
        noise = rng.uniform(-0.03, 0.03)

        incident_rate = (
            0.38 * population_score
            + 0.20 * industrial_score
            + 0.17 * type_bonus
            + 0.10 * road_score
            + 0.10 * residential_score
            + 0.05 * critical_bonus
            + noise
        )

        crime_row = dict(row)
        crime_row["incident_rate"] = round(max(0.0, incident_rate), 4)
        crime_rows.append(crime_row)

    # Balanced label assignment by sorted risk rank.
    sorted_indices = sorted(range(len(crime_rows)), key=lambda idx: crime_rows[idx]["incident_rate"])
    n = len(sorted_indices)

    for rank, idx in enumerate(sorted_indices):
        if rank < n / 3:
            label = "Low"
        elif rank < (2 * n) / 3:
            label = "Medium"
        else:
            label = "High"

        crime_rows[idx]["risk_level"] = label
        crime_rows[idx]["risk_multiplier"] = RISK_MULTIPLIER[label]
        crime_rows[idx]["risk_index"] = RISK_INDEX[label]
        crime_rows[idx]["incident_percentile"] = round((rank + 1) / n, 4) if n else 0.0

    label_distribution = dict(Counter(row["risk_level"] for row in crime_rows))
    print(f"[ML] Label distribution: {label_distribution}")

    required_classes = {"Low", "Medium", "High"}
    assigned_classes = set(label_distribution.keys())
    missing_classes = required_classes - assigned_classes
    if missing_classes:
        print(
            f"[ML] WARNING: Classes {sorted(missing_classes)} were not assigned. "
            "Predictions will be unreliable on very small graphs."
        )

    if label_distribution and min(label_distribution.values()) < 3:
        print(
            "[ML] WARNING: One or more classes have fewer than 3 samples. "
            "Classifier accuracy will be unreliable."
        )

    return crime_rows, label_distribution


# -----------------------------------------------------------------------------
# Manual Decision Tree classifier
# -----------------------------------------------------------------------------

@dataclass
class _TreeNode:
    """Internal node used by the manual Decision Tree."""

    prediction: str
    samples: int
    class_counts: Dict[str, int]
    feature_index: Optional[int] = None
    feature_name: Optional[str] = None
    threshold: Optional[float] = None
    left: Optional["_TreeNode"] = None
    right: Optional["_TreeNode"] = None
    information_gain: float = 0.0

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


class ManualDecisionTreeClassifier:
    """
    Manual multi-class Decision Tree classifier.

    This implementation uses entropy/information gain:
    - Entropy measures impurity in a node.
    - Each possible split is tested manually.
    - The split with highest information gain is selected.
    - Recursion continues until max_depth, pure labels, or too few samples.

    This is intentionally implemented without sklearn because the project requires
    algorithms such as K-Means and Decision Trees to be implemented manually.
    """

    def __init__(
        self,
        max_depth: int = 5,
        min_samples_split: int = 4,
        min_samples_leaf: int = 2,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root: Optional[_TreeNode] = None
        self.feature_names: List[str] = []
        self._raw_importances: Dict[str, float] = defaultdict(float)

    def fit(self, X: List[List[float]], y: List[str], feature_names: List[str]) -> "ManualDecisionTreeClassifier":
        """Trains the tree recursively on numeric feature rows and class labels."""
        if not X or not y or len(X) != len(y):
            raise ValueError("X and y must be non-empty and must have the same length.")

        self.feature_names = list(feature_names)
        self._raw_importances = defaultdict(float)
        self.root = self._build_tree(X, y, depth=0)
        return self

    def predict(self, X: List[List[float]]) -> List[str]:
        """Predicts one risk class for every row."""
        return [self.predict_one(row) for row in X]

    def predict_one(self, row: List[float]) -> str:
        """Traverses the trained tree for a single row."""
        if self.root is None:
            raise ValueError("Decision Tree has not been trained yet.")

        node = self.root
        while not node.is_leaf:
            assert node.feature_index is not None
            assert node.threshold is not None

            value = row[node.feature_index]
            if value <= node.threshold:
                if node.left is None:
                    raise RuntimeError(
                        f"Decision Tree is malformed: non-leaf node on feature "
                        f"'{node.feature_name}' has no left child."
                    )
                node = node.left
            else:
                if node.right is None:
                    raise RuntimeError(
                        f"Decision Tree is malformed: non-leaf node on feature "
                        f"'{node.feature_name}' has no right child."
                    )
                node = node.right

        return node.prediction

    def feature_importances(self) -> Dict[str, float]:
        """Returns normalized feature importances based on information gain."""
        total = sum(self._raw_importances.values())
        if total <= 0:
            return {name: 0.0 for name in self.feature_names}
        return {name: round(self._raw_importances.get(name, 0.0) / total, 4) for name in self.feature_names}

    def export_rules(self) -> str:
        """Exports the manually learned tree as readable if-else rules for viva/report."""
        if self.root is None:
            return "Decision Tree has not been trained yet."

        lines: List[str] = []

        def recurse(node: _TreeNode, depth: int) -> None:
            indent = "  " * depth
            counts = ", ".join(f"{k}:{v}" for k, v in sorted(node.class_counts.items()))

            if node.is_leaf:
                lines.append(f"{indent}Predict {node.prediction}  [samples={node.samples}, classes={{{counts}}}]")
                return

            lines.append(
                f"{indent}IF {node.feature_name} <= {node.threshold:.3f} "
                f"[gain={node.information_gain:.4f}, samples={node.samples}]"
            )
            if node.left is not None:
                recurse(node.left, depth + 1)
            lines.append(f"{indent}ELSE {node.feature_name} > {node.threshold:.3f}")
            if node.right is not None:
                recurse(node.right, depth + 1)

        recurse(self.root, 0)
        return "\n".join(lines)

    def _build_tree(self, X: List[List[float]], y: List[str], depth: int) -> _TreeNode:
        """Recursive tree builder."""
        prediction = self._majority_class(y)
        class_counts = dict(Counter(y))
        node = _TreeNode(prediction=prediction, samples=len(y), class_counts=class_counts)

        # Stopping conditions
        if len(set(y)) == 1:
            return node
        if depth >= self.max_depth:
            return node
        if len(y) < self.min_samples_split:
            return node

        split = self._best_split(X, y)
        if split is None:
            return node

        feature_index, threshold, gain, left_indices, right_indices = split
        if gain <= 0:
            return node

        node.feature_index = feature_index
        node.feature_name = self.feature_names[feature_index]
        node.threshold = threshold
        node.information_gain = gain

        # Importance is weighted by node size so splits affecting more samples count more.
        self._raw_importances[node.feature_name] += gain * len(y)

        left_X = [X[i] for i in left_indices]
        left_y = [y[i] for i in left_indices]
        right_X = [X[i] for i in right_indices]
        right_y = [y[i] for i in right_indices]

        node.left = self._build_tree(left_X, left_y, depth + 1)
        node.right = self._build_tree(right_X, right_y, depth + 1)
        return node

    def _best_split(
        self,
        X: List[List[float]],
        y: List[str],
    ) -> Optional[Tuple[int, float, float, List[int], List[int]]]:
        """Finds the split with the highest information gain."""
        parent_entropy = self._entropy(y)
        best_gain = 0.0
        best_result: Optional[Tuple[int, float, float, List[int], List[int]]] = None
        n_features = len(X[0])

        for feature_index in range(n_features):
            values = sorted(set(row[feature_index] for row in X))
            if len(values) <= 1:
                continue

            thresholds = [(values[i] + values[i + 1]) / 2.0 for i in range(len(values) - 1)]

            # Limit extremely large threshold sets for speed while preserving coverage.
            if len(thresholds) > 80:
                step = max(1, len(thresholds) // 80)
                thresholds = thresholds[::step]

            for threshold in thresholds:
                left_indices = [i for i, row in enumerate(X) if row[feature_index] <= threshold]
                right_indices = [i for i, row in enumerate(X) if row[feature_index] > threshold]

                if len(left_indices) < self.min_samples_leaf or len(right_indices) < self.min_samples_leaf:
                    continue

                left_y = [y[i] for i in left_indices]
                right_y = [y[i] for i in right_indices]

                weighted_entropy = (
                    (len(left_y) / len(y)) * self._entropy(left_y)
                    + (len(right_y) / len(y)) * self._entropy(right_y)
                )
                gain = parent_entropy - weighted_entropy

                if gain > best_gain:
                    best_gain = gain
                    best_result = (feature_index, threshold, gain, left_indices, right_indices)

        return best_result

    @staticmethod
    def _entropy(labels: List[str]) -> float:
        """Manual entropy calculation."""
        counts = Counter(labels)
        total = len(labels)
        if total == 0:
            return 0.0

        entropy = 0.0
        for count in counts.values():
            probability = count / total
            if probability > 0:
                entropy -= probability * math.log2(probability)
        return entropy

    @staticmethod
    def _majority_class(labels: List[str]) -> str:
        """Returns the most common class. Ties are resolved alphabetically for determinism."""
        counts = Counter(labels)
        return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


# -----------------------------------------------------------------------------
# Manual model training, testing, and metrics
# -----------------------------------------------------------------------------

def _rows_to_matrix(rows: List[Dict[str, Any]], feature_columns: List[str]) -> List[List[float]]:
    """Converts row dictionaries into a numeric feature matrix."""
    matrix: List[List[float]] = []
    for row in rows:
        matrix.append([_clean_number(row.get(col), 0.0, minimum=0.0) for col in feature_columns])
    return matrix


def _stratified_k_fold_indices(labels: List[str], n_splits: int, random_state: int = 42) -> List[List[int]]:
    """
    Manually creates stratified folds.

    Each fold receives examples from every risk class as evenly as possible.
    This is better than a single train/test split, especially on small generated cities.
    """
    rng = random.Random(random_state)
    label_to_indices: Dict[str, List[int]] = defaultdict(list)

    for index, label in enumerate(labels):
        label_to_indices[label].append(index)

    folds: List[List[int]] = [[] for _ in range(n_splits)]

    for indices in label_to_indices.values():
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            folds[position % n_splits].append(index)

    for fold in folds:
        rng.shuffle(fold)

    return folds


def _accuracy_score_manual(actual: List[str], predicted: List[str]) -> float:
    """Manual accuracy calculation."""
    if not actual:
        return 0.0
    correct = sum(1 for a, p in zip(actual, predicted) if a == p)
    return correct / len(actual)


def _classification_report_manual(actual: List[str], predicted: List[str]) -> str:
    """Creates a simple manual classification report with precision, recall, and F1."""
    labels = sorted(set(actual) | set(predicted))
    lines = ["class       precision   recall   f1-score   support"]

    for label in labels:
        tp = sum(1 for a, p in zip(actual, predicted) if a == label and p == label)
        fp = sum(1 for a, p in zip(actual, predicted) if a != label and p == label)
        fn = sum(1 for a, p in zip(actual, predicted) if a == label and p != label)
        support = sum(1 for a in actual if a == label)

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        lines.append(f"{label:<10} {precision:>9.2f} {recall:>8.2f} {f1:>10.2f} {support:>9}")

    overall_accuracy = _accuracy_score_manual(actual, predicted)
    lines.append(f"\naccuracy: {overall_accuracy:.2f} on {len(actual)} cross-validated samples")
    return "\n".join(lines)


def train_crime_risk_classifier(
    crime_rows: List[Dict[str, Any]],
    random_state: int = 42,
    max_depth: int = 5,
) -> Tuple[ManualDecisionTreeClassifier, Optional[float], Optional[float], List[float], str, Dict[str, float], str]:
    """
    Trains and tests the manual Decision Tree classifier.

    Testing approach:
    - Uses manual stratified cross-validation instead of one fixed 70/30 split.
    - Reports mean accuracy and standard deviation.
    - Then trains the final tree on all available rows so predictions use all data.

    Why this is better:
    A 10x10 graph gives 100 rows and a 15x15 graph gives 225 rows. Cross-validation
    makes evaluation more stable than a single split, while final all-data training
    makes the final prediction model use the complete generated city dataset.
    """
    if not crime_rows:
        raise ValueError("Cannot train crime risk classifier because crime_rows is empty.")

    X = _rows_to_matrix(crime_rows, FEATURE_COLUMNS)
    y = [row["risk_level"] for row in crime_rows]

    label_counts = Counter(y)
    min_class_count = min(label_counts.values()) if label_counts else 0

    cv_scores: List[float] = []
    cv_actual: List[str] = []
    cv_predicted: List[str] = []

    if len(label_counts) >= 2 and min_class_count >= 2:
        n_splits = min(5, min_class_count)
        folds = _stratified_k_fold_indices(y, n_splits=n_splits, random_state=random_state)

        for fold_number, test_indices in enumerate(folds, start=1):
            train_indices = [i for i in range(len(y)) if i not in set(test_indices)]

            X_train = [X[i] for i in train_indices]
            y_train = [y[i] for i in train_indices]
            X_test = [X[i] for i in test_indices]
            y_test = [y[i] for i in test_indices]

            fold_tree = ManualDecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_split=4,
                min_samples_leaf=2,
            )
            fold_tree.fit(X_train, y_train, FEATURE_COLUMNS)
            predictions = fold_tree.predict(X_test)
            fold_accuracy = _accuracy_score_manual(y_test, predictions)

            cv_scores.append(fold_accuracy)
            cv_actual.extend(y_test)
            cv_predicted.extend(predictions)

            print(f"[ML] Fold {fold_number} accuracy: {fold_accuracy:.2f}")

        cv_accuracy = _mean(cv_scores)
        cv_std = _sample_std(cv_scores)
        classification_report = _classification_report_manual(cv_actual, cv_predicted)
        print(f"[ML] Stratified CV accuracy: {cv_accuracy:.2f} ± {cv_std:.2f}")
    else:
        cv_accuracy = None
        cv_std = None
        classification_report = "Cross-validation skipped because at least one class has fewer than 2 samples."
        print("[ML] Cross-validation skipped because there are not enough samples per class.")

    final_tree = ManualDecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_split=4,
        min_samples_leaf=2,
    )
    final_tree.fit(X, y, FEATURE_COLUMNS)

    feature_importances = final_tree.feature_importances()
    tree_rules = final_tree.export_rules()

    return final_tree, cv_accuracy, cv_std, cv_scores, classification_report, feature_importances, tree_rules


# -----------------------------------------------------------------------------
# Graph feedback and road-cost integration
# -----------------------------------------------------------------------------

def apply_crime_predictions_to_graph(
    city_graph: Any,
    classifier: ManualDecisionTreeClassifier,
    feature_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Predicts risk for each node and writes it back into the shared CityGraph.

    Values written to every CityNode:
    - risk_level: Low, Medium, or High.
    - risk_multiplier: numeric travel-cost multiplier.
    - risk_index: numeric risk score.

    This is the point where ML stops being a separate report and becomes part of
    the operational city graph used by later modules.
    """
    X = _rows_to_matrix(feature_rows, FEATURE_COLUMNS)
    predictions = classifier.predict(X)

    updated_rows: List[Dict[str, Any]] = []

    for row, predicted_label in zip(feature_rows, predictions):
        coord = row["node"]
        x, y = coord
        node_data = city_graph.get_node(x, y)

        risk_multiplier = RISK_MULTIPLIER[predicted_label]
        risk_index = RISK_INDEX[predicted_label]

        node_data.risk_level = predicted_label
        node_data.risk_multiplier = risk_multiplier
        node_data.risk_index = risk_index

        updated = dict(row)
        updated["predicted_risk_level"] = predicted_label
        updated["risk_multiplier"] = risk_multiplier
        updated["risk_index"] = risk_index
        updated_rows.append(updated)

    return updated_rows


def update_edge_risk_weights(city_graph: Any) -> None:
    """
    Updates road weights based on predicted node risks.

    Formula:
    risk-adjusted weight = base road weight × average risk multiplier of both endpoints

    base_weight is preserved so repeated ML updates do not multiply an already
    multiplied value again and again.
    """
    for u, v, edge_data in city_graph.graph.edges(data=True):
        if "base_weight" not in edge_data:
            edge_data["base_weight"] = _clean_number(edge_data.get("weight", 1.0), 1.0, minimum=0.0)

        node_u = city_graph.get_node(u[0], u[1])
        node_v = city_graph.get_node(v[0], v[1])

        multiplier_u = _clean_number(_safe_node_getattr(node_u, "risk_multiplier", 1.0), 1.0, minimum=0.0)
        multiplier_v = _clean_number(_safe_node_getattr(node_v, "risk_multiplier", 1.0), 1.0, minimum=0.0)
        average_multiplier = (multiplier_u + multiplier_v) / 2.0

        edge_data["weight"] = round(edge_data["base_weight"] * average_multiplier, 4)


# -----------------------------------------------------------------------------
# Police officer allocation
# -----------------------------------------------------------------------------

def allocate_police_officers(city_graph: Any, total_officers: int = 10) -> List[Dict[str, Any]]:
    """
    Allocates police officers using normalized priority scoring.

    Priority score:
    - 50% predicted risk multiplier
    - 35% population density
    - 15% critical infrastructure flag

    Normalization is important because population density, risk multiplier, and
    critical flag are on different scales. Without normalization, one feature could
    dominate unfairly.
    """
    candidate_rows: List[Dict[str, Any]] = []

    for coord, node_data in _iter_city_nodes(city_graph):
        loc_type = _safe_node_getattr(node_data, "loc_type", "Empty") or "Empty"
        if loc_type == "Empty":
            continue

        row = {
            "node": coord,
            "location_type": loc_type,
            "risk_level": _safe_node_getattr(node_data, "risk_level", "Low"),
            "risk_multiplier": _clean_number(_safe_node_getattr(node_data, "risk_multiplier", 1.0), 1.0, minimum=0.0),
            "population_density": _clean_number(_safe_node_getattr(node_data, "pop_density", 0.0), 0.0, minimum=0.0),
            "is_critical": 1.0 if loc_type in CRITICAL_TYPES else 0.0,
        }
        candidate_rows.append(row)

    if not candidate_rows:
        return []

    risk_norm = _manual_minmax([row["risk_multiplier"] for row in candidate_rows])
    population_norm = _manual_minmax([row["population_density"] for row in candidate_rows])
    critical_norm = _manual_minmax([row["is_critical"] for row in candidate_rows])

    for idx, row in enumerate(candidate_rows):
        row["priority_score"] = round(
            0.50 * risk_norm[idx]
            + 0.35 * population_norm[idx]
            + 0.15 * critical_norm[idx],
            4,
        )

    candidate_rows.sort(key=lambda r: r["priority_score"], reverse=True)
    allocation = candidate_rows[: min(total_officers, len(candidate_rows))]

    for officer_number, row in enumerate(allocation, start=1):
        row["officer_id"] = officer_number

    return allocation


# -----------------------------------------------------------------------------
# Full pipeline
# -----------------------------------------------------------------------------

def run_crime_risk_pipeline(
    city_graph: Any,
    n_clusters: int = 3,
    total_officers: int = 10,
    random_state: int = 42,
    max_depth: int = 5,
) -> CrimeRiskResult:
    """
    Runs the complete manually implemented ML pipeline.

    This is the main function called by main.py after Challenge 1 and Challenge 2.
    """
    print("\n--- Challenge 5: Crime Risk Prediction and Integration ---")
    print("[ML] Extracting graph features and running K-Means...")

    feature_rows, silhouette = cluster_neighborhoods(
        city_graph,
        n_clusters=n_clusters,
        random_state=random_state,
    )

    if not feature_rows:
        print("[ML] WARNING: city_graph has no nodes. Skipping ML pipeline.")
        return CrimeRiskResult(
            feature_rows=[],
            crime_rows=[],
            classifier=None,
            cv_accuracy=None,
            cv_std=None,
            cv_scores=[],
            classification_report="No data — city graph is empty.",
            cluster_silhouette=None,
            label_distribution={},
            feature_importances={},
            tree_rules="",
            police_allocation=[],
        )

    print("[ML] Generating synthetic crime dataset...")
    crime_rows, label_distribution = generate_synthetic_crime_dataset(
        feature_rows,
        random_state=random_state,
    )

    print("[ML] Training Decision Tree classifier...")
    (
        classifier,
        cv_accuracy,
        cv_std,
        cv_scores,
        classification_report,
        feature_importances,
        tree_rules,
    ) = train_crime_risk_classifier(
        crime_rows,
        random_state=random_state,
        max_depth=max_depth,
    )

    print("[ML] Applying predicted crime risk back into the shared CityGraph...")
    prediction_rows = apply_crime_predictions_to_graph(city_graph, classifier, feature_rows)

    print("[ML] Updating road weights using predicted risk multipliers...")
    update_edge_risk_weights(city_graph)

    print("[ML] Allocating police officers...")
    police_allocation = allocate_police_officers(city_graph, total_officers=total_officers)

    return CrimeRiskResult(
        feature_rows=prediction_rows,
        crime_rows=crime_rows,
        classifier=classifier,
        cv_accuracy=cv_accuracy,
        cv_std=cv_std,
        cv_scores=cv_scores,
        classification_report=classification_report,
        cluster_silhouette=silhouette,
        label_distribution=label_distribution,
        feature_importances=feature_importances,
        tree_rules=tree_rules,
        police_allocation=police_allocation,
    )


# -----------------------------------------------------------------------------
# Reporting, verification, and visualization
# -----------------------------------------------------------------------------

def print_crime_risk_summary(result: CrimeRiskResult, max_rows: int = 12) -> None:
    """Prints a readable summary of ML results for terminal demo and viva."""
    print("\n[ML SUMMARY] Crime Risk Model Results")
    print("-" * 60)

    if result.cluster_silhouette is not None:
        print(f"K-Means silhouette score: {result.cluster_silhouette:.3f}")
    else:
        print("K-Means silhouette score: not available")

    print(f"Label distribution: {result.label_distribution}")

    if result.cv_accuracy is not None:
        print(f"Decision Tree CV accuracy: {result.cv_accuracy:.2f} ± {result.cv_std:.2f}")
        print("Fold scores:", [round(score, 2) for score in result.cv_scores])
    else:
        print("Decision Tree CV accuracy: not available")

    print("\nClassification report:")
    print(result.classification_report)

    print("\nFeature importances from Decision Tree:")
    for feature, importance in sorted(result.feature_importances.items(), key=lambda item: item[1], reverse=True):
        print(f" -> {feature}: {importance:.4f}")

    print("\nSample synthetic crime rows:")
    for row in result.crime_rows[:max_rows]:
        print(
            f" -> {row['node']} {row['location_type']:<16} "
            f"pop={row['population_density']:<6.1f} "
            f"ind_prox={row['industrial_proximity']:<5.2f} "
            f"res_prox={row['residential_proximity']:<5.2f} "
            f"cluster={row['crime_cluster']} "
            f"incident={row['incident_rate']:<5.3f} "
            f"label={row['risk_level']}"
        )

    print("\nTop police officer allocations:")
    for row in result.police_allocation:
        print(
            f" -> Officer {row['officer_id']:02d}: node={row['node']} "
            f"type={row['location_type']:<16} risk={row['risk_level']:<6} "
            f"pop={row['population_density']:<6.1f} score={row['priority_score']:.4f}"
        )

    print("\nDecision Tree rules:")
    print(result.tree_rules)


def verify_risk_integration(city_graph: Any) -> Tuple[bool, str]:
    """
    Verifies that predicted risk was written into nodes and edges.

    Checks:
    - Every node has risk_level, risk_multiplier, and risk_index.
    - Every edge has base_weight and updated weight.
    """
    missing_node_fields: List[Tuple[Tuple[int, int], str]] = []

    for coord, node_data in _iter_city_nodes(city_graph):
        for attr in ["risk_level", "risk_multiplier", "risk_index"]:
            if not hasattr(node_data, attr):
                missing_node_fields.append((coord, attr))

    missing_edge_fields: List[Tuple[Tuple[int, int], Tuple[int, int], str]] = []
    for u, v, edge_data in city_graph.graph.edges(data=True):
        for attr in ["base_weight", "weight"]:
            if attr not in edge_data:
                missing_edge_fields.append((u, v, attr))

    if missing_node_fields or missing_edge_fields:
        return (
            False,
            f"Missing node fields: {missing_node_fields[:5]}, missing edge fields: {missing_edge_fields[:5]}",
        )

    return True, "Risk level, risk index, risk multiplier, base weights, and risk-adjusted weights are present."


def visualize_crime_risk_heatmap(city_graph: Any, title: str, filename: str) -> None:
    """
    Saves a crime risk heatmap image.

    This supports the required UI/visualization idea for a crime-risk overlay.
    """
    fig = None
    try:
        color_map = {
            "Low": "#99ff99",
            "Medium": "#ffe066",
            "High": "#ff6666",
        }

        pos = {node: (node[0], -node[1]) for node in city_graph.graph.nodes()}
        colors = []
        labels = {}

        for x, y in city_graph.graph.nodes():
            node_data = city_graph.get_node(x, y)
            risk_level = _safe_node_getattr(node_data, "risk_level", "Low")
            loc_type = _safe_node_getattr(node_data, "loc_type", "Empty")
            colors.append(color_map.get(risk_level, "#ffffff"))
            labels[(x, y)] = f"{loc_type[:3]}\n{risk_level[0]}"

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
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color, markersize=12, label=label)
            for label, color in color_map.items()
        ]
        plt.legend(handles=handles, loc="center left", bbox_to_anchor=(1, 0.5), title="Predicted Risk")
        plt.tight_layout()
        plt.savefig(filename, bbox_inches="tight", dpi=150)
        print(f"[ML VISUALIZER]: Saved crime risk heatmap to '{filename}'")
    except Exception as exc:
        print(f"[ML VISUALIZER ERROR]: Could not save heatmap '{filename}'. Reason: {exc}")
    finally:
        if fig is not None:
            plt.close(fig)

import networkx as nx

class DisjointSet:
    def __init__(self, nodes):
        self.parent = {n: n for n in nodes}
        self.rank = {n: 0 for n in nodes}
        
    def find(self, i):
        if self.parent[i] == i:
            return i
        self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i, j):
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            if self.rank[root_i] < self.rank[root_j]:
                self.parent[root_i] = root_j
            elif self.rank[root_i] > self.rank[root_j]:
                self.parent[root_j] = root_i
            else:
                self.parent[root_j] = root_i
                self.rank[root_i] += 1
            return True
        return False

def optimize_road_network(city_graph):
    """
    Challenge 2: Road Network Optimization using Kruskal's Algorithm.
    
    Problem Nature:
    This is a Minimum Spanning Tree (MST) optimization problem with a custom Redundancy constraint.
    
    Search Space:
    The search space is the set of all possible edge subset combinations on the grid (2^E). 
    Checking every combination is computationally infeasible.
    
    Approach Studied:
    To find the globally optimal solution under minimum cost constraints, we use Kruskal's Algorithm:
    1. Sort all possible road edges by their cost.
    2. Greedily add edges using a Disjoint Set (Union-Find) to detect and avoid loops.
    This provides the mathematical minimum cost to connect the entire city.
    
    Constraint Handling:
    Since an MST explicitly has exactly 1 path between any two nodes, the safety constraint 
    (2 independent routes between Primary Hospital and Ambulance Depot) is inherently violated initially.
    We fix this by post-processing the MST: we find the cheapest non-MST edge that, when built, 
    creates a continuous cycle containing both specific nodes, thereby guaranteeing a second disjoint path.
    """
    width = city_graph.width
    height = city_graph.height
    
    # 1. Generate all possible grid edges (roads)
    edges = []
    for y in range(height):
        for x in range(width):
            node_u = (x, y)
            type_u = city_graph.get_node(x, y).loc_type
            
            # Check Right neighbor
            if x + 1 < width:
                node_v = (x + 1, y)
                type_v = city_graph.get_node(x + 1, y).loc_type
                # Roads through residential zones cost 0.8
                cost = 0.8 if type_u == 'Residential' or type_v == 'Residential' else 1.0
                edges.append((cost, node_u, node_v))
                
            # Check Bottom neighbor
            if y + 1 < height:
                node_v = (x, y + 1)
                type_v = city_graph.get_node(x, y + 1).loc_type
                cost = 0.8 if type_u == 'Residential' or type_v == 'Residential' else 1.0
                edges.append((cost, node_u, node_v))
                
    # 2. Sort edges by cost (Kruskal's requirement)
    edges.sort(key=lambda x: x[0])
    
    # 3. Apply Kruskal's MST
    nodes = [(x, y) for x in range(width) for y in range(height)]
    ds = DisjointSet(nodes)
    mst_edges = []
    
    # Clear any existing edges in the graph
    city_graph.graph.clear_edges()
    
    for cost, u, v in edges:
        if ds.union(u, v):
            mst_edges.append((cost, u, v))
            city_graph.graph.add_edge(u, v, weight=cost)
            
    # 4. Enforce redundancy (Two edge-disjoint paths between Primary Hospital and Ambulance Depot)
    primary_hospital = None
    ambulance_depot = None
    for y in range(height):
        for x in range(width):
            t = city_graph.get_node(x, y).loc_type
            if t == 'Primary Hospital':
                primary_hospital = (x, y)
            elif t == 'Ambulance Depot':
                ambulance_depot = (x, y)
                
    if primary_hospital and ambulance_depot:
        # Implement Suurballe's Algorithm (Bhandari's undirected graph variant)
        # 1. Build directed graph with all possible grid edges
        G = nx.DiGraph()
        for c, u, v in edges:
            G.add_edge(u, v, weight=c)
            G.add_edge(v, u, weight=c)
            
        try:
            # 2. Find the first shortest path P1 (Dijkstra)
            path1 = nx.shortest_path(G, primary_hospital, ambulance_depot, weight='weight')
            
            # 3. Modify edge weights of P1: reverse direction and negate weight
            for i in range(len(path1) - 1):
                u, v = path1[i], path1[i+1]
                G.remove_edge(u, v) # Remove forward edge
                G[v][u]['weight'] = -G[v][u]['weight'] # Negate backward edge weight
                
            # 4. Find the second shortest path P2 using Bellman-Ford
            path2 = nx.bellman_ford_path(G, primary_hospital, ambulance_depot, weight='weight')
            
            # 5. Discard overlapping/cancelled edges to get true disjoint paths
            edges1 = set((path1[i], path1[i+1]) for i in range(len(path1) - 1))
            edges2 = set((path2[i], path2[i+1]) for i in range(len(path2) - 1))
            
            final_path_edges = set()
            for u, v in edges1:
                if (v, u) not in edges2:
                    final_path_edges.add(tuple(sorted((u, v))))
            for u, v in edges2:
                if (v, u) not in edges1:
                    final_path_edges.add(tuple(sorted((u, v))))
                    
            # 6. Add these disjoint paths into our MST network
            for u, v in final_path_edges:
                if not city_graph.graph.has_edge(u, v):
                    type_u = city_graph.get_node(u[0], u[1]).loc_type
                    type_v = city_graph.get_node(v[0], v[1]).loc_type
                    # Re-verify residential costs (Challenge 2 requirement)
                    cost = 0.8 if type_u == 'Residential' or type_v == 'Residential' else 1.0
                    
                    city_graph.graph.add_edge(u, v, weight=cost)
                    mst_edges.append((cost, u, v))
                    
        except (nx.NetworkXNoPath, nx.NetworkXUnbounded):
            # Teleport road has been explicitly eliminated. If no paths exist, do nothing.
            pass
            
    return mst_edges

def verify_redundancy(city_graph):
    """
    TEST FUNCTIONALITY: 
    Explicitly extracts and calculates the independent routes between 
    the Primary Hospital and Ambulance Depot to prove safety compliance.
    """
    width = city_graph.width
    height = city_graph.height
    ph = None
    ad = None
    
    for y in range(height):
        for x in range(width):
            t = city_graph.get_node(x, y).loc_type
            if t == 'Primary Hospital': ph = (x, y)
            if t == 'Ambulance Depot': ad = (x, y)
            
    if not ph or not ad:
        return False, "Missing Primary Hospital or Ambulance Depot."
        
    try:
        # Use edge disjoint paths to mathematically prove two paths share NO roads
        paths = list(nx.edge_disjoint_paths(city_graph.graph.copy(), ph, ad))
        if len(paths) >= 2:
            return True, f"Found {len(paths)} independent paths.\n      Path 1: {paths[0]}\n      Path 2: {paths[1]}"
        else:
            return False, f"Only found {len(paths)} independent paths."
    except nx.NetworkXError as e:
        return False, f"Graph is disjoint or paths could not be evaluated: {e}"

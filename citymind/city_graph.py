import networkx as nx

class CityNode:
    """
    Represents a single location on the city grid. 
    Stores all required properties (type, population density, risk) as specified in the project rules.
    This object acts as the shared state modified by different modules (e.g., Risk Multiplier).
    """
    def __init__(self, x, y, loc_type='Empty', pop_density=0):
        self.x = x
        self.y = y
        self.loc_type = loc_type
        self.pop_density = pop_density
        self.risk_index = 0.0
        self.accessibility = True
        self.risk_multiplier = 1.0

    def __repr__(self):
        return f"({self.x},{self.y}:{self.loc_type})"

class CityGraph:
    """
    The Single Source of Truth for the entire CityMind system.
    
    Data Structure Choice:
    We use NetworkX to represent the grid as a graph. 
    - Nodes: Locations mapped by their (x, y) coordinates containing a CityNode object.
    - Edges: Roads connecting adjacent nodes.
    
    All 5 challenge modules will read from and write to this single object, 
    satisfying the requirement that no module maintains its own separate copy.
    """
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.graph = nx.Graph()
        
        # Initialize empty grid graph nodes
        for y in range(height):
            for x in range(width):
                self.graph.add_node((x, y), data=CityNode(x, y))
                
    def get_node(self, x, y):
        """Helper to get node data easily."""
        return self.graph.nodes[(x, y)]['data']
        
    def set_node_type(self, x, y, loc_type):
        """Helper to set node type easily."""
        self.graph.nodes[(x, y)]['data'].loc_type = loc_type

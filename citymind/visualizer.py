import networkx as nx
import matplotlib.pyplot as plt

def visualize_city(city_graph, title, filename):
    """
    Creates a visual plot of the CityGraph mapping using matplotlib.
    Nodes are color-coded based on their location type, and edges (roads) are drawn if they exist.
    """
    try:
        color_map = {
            'Primary Hospital': '#ff0000', # Red
            'Hospital': '#ff6666',         # Light Red
            'Ambulance Depot': '#ff9900',  # Orange
            'Power Plant': '#666666',      # Dark Grey
            'Industrial': '#999999',       # Grey
            'School': '#00ccff',           # Light Blue
            'Residential': '#99ff99',      # Light Green
            'Empty': '#ffffff'             # White
        }
        
        # Grid positions (invert Y so 0,0 is at the top-left)
        pos = {node: (node[0], -node[1]) for node in city_graph.graph.nodes()}
        
        # Determine colors based on assigned types
        colors = [color_map.get(city_graph.get_node(x, y).loc_type, '#ffffff') 
                  for x, y in city_graph.graph.nodes()]
        
        # First 3 letters for labels
        labels = { (x,y): city_graph.get_node(x, y).loc_type[:3] for x,y in city_graph.graph.nodes() }

        plt.figure(figsize=(10, 8))
        plt.title(title, fontsize=16)
        
        # Draw the graph (if there are no edges, it will just draw the nodes)
        nx.draw(city_graph.graph, pos, node_color=colors, labels=labels, 
                with_labels=True, node_size=1200, font_size=9, 
                edgecolors='black', width=3.0)
                
        # Generate custom legend
        handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=c, markersize=12, label=t) 
                   for t, c in color_map.items()]
        plt.legend(handles=handles, loc='center left', bbox_to_anchor=(1, 0.5), title="Location Types")
        
        plt.tight_layout()
        plt.savefig(filename, bbox_inches="tight", dpi=150)
        plt.close()
        print(f"\n[VISUALIZER]: Successfully saved map visual to '{filename}'")
    except Exception as e:
        print(f"\n[VISUALIZER ERROR]: Could not generate visual '{filename}'. Is matplotlib installed? ({e})")

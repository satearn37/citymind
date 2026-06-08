import random
from collections import defaultdict

class CityLayoutCSP:
    """
    Challenge 1: City Layout Planning using a Constraint Satisfaction Problem (CSP).
    
    Problem Nature:
    This is an assignment problem where we must assign categorical values (location types)
    to discrete spatial variables (grid cells) under hard rules.
    
    Approach Studied (CSP Formulation):
    - Variables: The physical cells in our grid (x, y).
    - Domains: The list of buildings to be placed (Hospital, Industrial, etc.).
    - Constraints: Urban planning rules mapping spatial relationships (adjacency, distance).
    
    We use Backtracking Search combined with a variable ordering heuristic 
    (placing heavily constrained buildings like Hospitals and Industrial zones first) 
    to rapidly prune the search space. If mathematical validity fails (or search takes too long),
    we fall back to Min-Conflicts local search to find a near-optimal arrangement and 
    identify the conflicting rule.
    """
    def __init__(self, width, height, location_counts):
        self.width = width
        self.height = height
        self.location_counts = location_counts.copy()
        
        # Fill remaining spots with 'Empty'
        total_cells = width * height
        placed_count = sum(self.location_counts.values())
        if placed_count < total_cells:
            self.location_counts['Empty'] = self.location_counts.get('Empty', 0) + (total_cells - placed_count)
        elif placed_count > total_cells:
            raise ValueError("More locations requested than available grid cells.")

    def is_valid_placement(self, x, y, b_type, placed_positions, track_fails=None):
        """
        Checks if placing `b_type` at `(x, y)` violates any hard constraints with currently placed buildings.
        Tracks failures to identify the most problematic rule.
        """
        def manhattan(p1, p2):
            return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

        # Rule 1: Industrial zones cannot be placed next to schools or hospitals
        if b_type == 'Industrial':
            for ht in ['Primary Hospital', 'Hospital', 'School']:
                for pos in placed_positions.get(ht, []):
                    if manhattan((x,y), pos) == 1:
                        if track_fails is not None: track_fails['Industrial adjacency (Rule 1)'] += 1
                        return False
        elif b_type in ['Primary Hospital', 'Hospital', 'School']:
            for pos in placed_positions.get('Industrial', []):
                if manhattan((x,y), pos) == 1:
                    if track_fails is not None: track_fails['Industrial adjacency (Rule 1)'] += 1
                    return False
                    
        # Rule 3: Power plants must be placed within 2 road hops of at least one Industrial zone
        elif b_type == 'Power Plant':
            inds = placed_positions.get('Industrial', [])
            if not inds or not any(manhattan((x,y), pos) <= 2 for pos in inds):
                if track_fails is not None: track_fails['Power Plant distance (Rule 3)'] += 1
                return False
                    
        # Rule 2: Every residential area must be within three road hops of at least one hospital
        elif b_type == 'Residential':
            hosps = placed_positions.get('Primary Hospital', []) + placed_positions.get('Hospital', [])
            if not hosps or not any(manhattan((x,y), pos) <= 3 for pos in hosps):
                if track_fails is not None: track_fails['Residential distance (Rule 2)'] += 1
                return False
                    
        return True

    def count_conflicts(self, grid):
        """Used by the Min-Conflicts algorithm to score a layout."""
        conflicts = 0
        conflict_cells = set()
        
        def add_conflict(c1, c2):
            nonlocal conflicts
            conflicts += 1
            conflict_cells.add(c1)
            conflict_cells.add(c2)
            
        def add_single_conflict(c1):
            nonlocal conflicts
            conflicts += 1
            conflict_cells.add(c1)

        positions = defaultdict(list)
        for y in range(self.height):
            for x in range(self.width):
                if grid[y][x]:
                    positions[grid[y][x]].append((x,y))
                    
        # Check Rule 1
        for i_pos in positions['Industrial']:
            for ht in ['Primary Hospital', 'Hospital', 'School']:
                for h_pos in positions[ht]:
                    if abs(i_pos[0] - h_pos[0]) + abs(i_pos[1] - h_pos[1]) == 1:
                        add_conflict(i_pos, h_pos)
                        
        # Check Rule 3
        inds = positions['Industrial']
        for p_pos in positions['Power Plant']:
            if not inds or not any(abs(p_pos[0] - i[0]) + abs(p_pos[1] - i[1]) <= 2 for i in inds):
                add_single_conflict(p_pos)
                
        # Check Rule 2
        hosps = positions['Primary Hospital'] + positions['Hospital']
        for r_pos in positions['Residential']:
            if not hosps or not any(abs(r_pos[0] - h[0]) + abs(r_pos[1] - h[1]) <= 3 for h in hosps):
                add_single_conflict(r_pos)
                
        return conflicts, list(conflict_cells)

    def min_conflicts(self, max_steps=1000):
        """
        Local search algorithm to resolve deadlocks. Swaps buildings to minimize total constraints broken.
        """
        buildings = []
        for t, c in self.location_counts.items():
            buildings.extend([t] * c)
        random.shuffle(buildings)
        
        grid = [[None for _ in range(self.width)] for _ in range(self.height)]
        idx = 0
        for y in range(self.height):
            for x in range(self.width):
                grid[y][x] = buildings[idx]
                idx += 1
                
        best_grid = [row[:] for row in grid]
        min_c, _ = self.count_conflicts(grid)
        
        for step in range(max_steps):
            c, conflict_cells = self.count_conflicts(grid)
            if c == 0:
                return grid, True # Solved perfectly
                
            if c < min_c:
                min_c = c
                best_grid = [row[:] for row in grid]
                
            # Pick a random cell that violates a rule
            cx, cy = random.choice(conflict_cells)
            
            best_swap = None
            best_swap_c = c
            
            # Try swapping with random other cells to find an improvement
            cells_to_try = [(nx, ny) for nx in range(self.width) for ny in range(self.height) if (nx, ny) != (cx, cy)]
            random.shuffle(cells_to_try)
            
            for nx, ny in cells_to_try[:50]: # Limit to 50 swaps to keep it fast
                grid[cy][cx], grid[ny][nx] = grid[ny][nx], grid[cy][cx]
                new_c, _ = self.count_conflicts(grid)
                
                if new_c < best_swap_c:
                    best_swap_c = new_c
                    best_swap = (nx, ny)
                    
                # Revert swap
                grid[cy][cx], grid[ny][nx] = grid[ny][nx], grid[cy][cx]
                
            if best_swap:
                nx, ny = best_swap
                grid[cy][cx], grid[ny][nx] = grid[ny][nx], grid[cy][cx]
            else:
                # Random walk to escape local minima
                nx, ny = random.choice(cells_to_try)
                grid[cy][cx], grid[ny][nx] = grid[ny][nx], grid[cy][cx]
                
        return best_grid, False

    def solve(self):
        """
        Solves the layout using Backtracking CSP with MRV and Forward Checking.
        If it fails, identifies the broken rule and falls back to min-conflicts.
        """
        placed_positions = defaultdict(list)
        current_grid = [[None for _ in range(self.width)] for _ in range(self.height)]
        track_fails = {'Industrial adjacency (Rule 1)': 0, 'Power Plant distance (Rule 3)': 0, 'Residential distance (Rule 2)': 0}
        
        remaining_counts = self.location_counts.copy()
        
        # Initialize domains for all building types
        all_cells = {(x, y) for x in range(self.width) for y in range(self.height)}
        domains = {b_type: all_cells.copy() for b_type in remaining_counts.keys()}
        
        steps = 0
        max_backtrack_steps = 15000
        
        def manhattan(p1, p2):
            return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

        def backtrack(domains_state):
            nonlocal steps
            steps += 1
            if steps > max_backtrack_steps:
                return False
                
            # Forward Checking Pruning:
            # If any required building type has fewer valid domain cells than needed, prune this branch
            for b_type, count in remaining_counts.items():
                if count > 0 and len(domains_state[b_type]) < count:
                    return False
                    
            unplaced_types = [t for t, c in remaining_counts.items() if c > 0]
            if not unplaced_types:
                return True # All placed
                
            # Dynamic Variable Ordering (MRV):
            # Pick the building type with the fewest valid cells remaining in its domain
            b_type = min(unplaced_types, key=lambda t: len(domains_state[t]))
            
            # Extract list of possible cells, shuffle for variability
            cells = list(domains_state[b_type])
            random.shuffle(cells)
            
            for x, y in cells:
                if self.is_valid_placement(x, y, b_type, placed_positions, track_fails):
                    # Place building
                    current_grid[y][x] = b_type
                    placed_positions[b_type].append((x,y))
                    remaining_counts[b_type] -= 1
                    
                    # Create new domains for the next step (Forward Checking)
                    new_domains = {k: v.copy() for k, v in domains_state.items()}
                    
                    # 1. The cell is now occupied, remove from ALL domains
                    for k in new_domains:
                        new_domains[k].discard((x, y))
                        
                    # 2. Adjacency Forward Checking
                    adjacents = [(x+dx, y+dy) for dx, dy in [(0,1),(1,0),(0,-1),(-1,0)] 
                                 if 0 <= x+dx < self.width and 0 <= y+dy < self.height]
                                 
                    if b_type == 'Industrial':
                        for adj in adjacents:
                            for ht in ['Primary Hospital', 'Hospital', 'School']:
                                if ht in new_domains:
                                    new_domains[ht].discard(adj)
                    elif b_type in ['Primary Hospital', 'Hospital', 'School']:
                        for adj in adjacents:
                            if 'Industrial' in new_domains:
                                new_domains['Industrial'].discard(adj)
                    
                    if backtrack(new_domains):
                        return True
                        
                    # Backtrack
                    current_grid[y][x] = None
                    placed_positions[b_type].pop()
                    remaining_counts[b_type] += 1
                    
            return False

        success = backtrack(domains)
        
        if success:
            return current_grid, None, True
            
        # Fallback to Min-Conflicts if mathematically impossible or too computationally complex
        conflict_rule = max(track_fails, key=track_fails.get) if any(track_fails.values()) else 'Unknown constraints'
        best_grid, mc_success = self.min_conflicts()
        
        return best_grid, conflict_rule, mc_success

def apply_layout_to_graph(city_graph, layout_grid):
    """Writes the generated 2D layout onto the CityGraph nodes and assigns population densities."""
    for y in range(city_graph.height):
        for x in range(city_graph.width):
            loc_type = layout_grid[y][x]
            city_graph.set_node_type(x, y, loc_type)
            
            # Challenge 1: Initialize population density realistically based on location type
            node = city_graph.get_node(x, y)
            if loc_type == 'Residential':
                node.pop_density = random.randint(100, 500)
            elif loc_type in ['Industrial', 'Commercial']:
                node.pop_density = random.randint(50, 150)
            elif loc_type in ['School', 'Hospital', 'Primary Hospital']:
                node.pop_density = random.randint(10, 50)
            else:
                node.pop_density = 0

def verify_layout_rules(city_graph):
    """
    TEST FUNCTIONALITY: 
    Explicitly evaluates the grid against all 3 urban planning rules.
    Returns a list of violation messages. Empty list means the layout is perfectly valid.
    """
    violations = []
    width = city_graph.width
    height = city_graph.height
    
    def manhattan(x1, y1, x2, y2):
        return abs(x1 - x2) + abs(y1 - y2)
        
    positions = defaultdict(list)
    for y in range(height):
        for x in range(width):
            t = city_graph.get_node(x, y).loc_type
            if t != 'Empty':
                positions[t].append((x, y))
                
    # Check Rule 1: Industrial zones cannot be placed next to schools or hospitals
    for ix, iy in positions['Industrial']:
        for ht in ['Primary Hospital', 'Hospital', 'School']:
            for hx, hy in positions[ht]:
                if manhattan(ix, iy, hx, hy) == 1:
                    violations.append(f"Rule 1 Violation: Industrial at ({ix},{iy}) is adjacent to {ht} at ({hx},{hy})")
                    
    # Check Rule 2: Every residential area must be within three road hops of at least one hospital
    hosps = positions.get('Primary Hospital', []) + positions.get('Hospital', [])
    for rx, ry in positions['Residential']:
        if not hosps or not any(manhattan(rx, ry, hx, hy) <= 3 for hx, hy in hosps):
            violations.append(f"Rule 2 Violation: Residential at ({rx},{ry}) is not within 3 hops of any hospital.")
            
    # Check Rule 3: Power plants must be placed within 2 road hops of at least one Industrial zone
    inds = positions['Industrial']
    for px, py in positions['Power Plant']:
        if not inds or not any(manhattan(px, py, ix, iy) <= 2 for ix, iy in inds):
            violations.append(f"Rule 3 Violation: Power Plant at ({px},{py}) is not within 2 hops of an Industrial zone.")
            
    return violations

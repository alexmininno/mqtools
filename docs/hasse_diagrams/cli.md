# CLI Subgraph Extractor

**Required Modules:**
```python
from mqtools.diagrams.cli import interactive_spine_plot
```

## Physical Description

The `interactive_spine_plot` function provides an automated command-line interface for projecting maximal totally ordered topological sub-chains (spines) out of a directed acyclic moduli space graph (Hasse diagram). 

When querying non-trivial representation phases (such as quotient sequences), overlapping topological branches often obscure sequential physics transitions (e.g. alternating Kraft-Procesi and quotient jumps). This function performs a depth-first search (DFS) initiated at the maximal ultraviolet (UV) state, filtering the multi-graph to isolate a single continuous transition sequence, effectively pruning all orthogonal hyper-Kähler branches.

## API Specification

### `interactive_spine_plot`

Extracts and visually renders a maximal totally ordered topological spine from the `HasseDiagram`.

**Arguments:**
- `hasse_diagram` (*HasseDiagram*): The populated moduli space graph from which the topological sub-chain is extracted.
- `output_filename` (*str, optional*): The file path for the resulting PNG rendering. Defaults to `"spine_plot.png"`.
- `spine_choice` (*int, optional*): An integer (1-indexed) dictating the exact topological spine to extract, bypassing the interactive terminal prompt.
- `**kwargs`: Additional rendering configuration passed to `HasseDiagram.plot()`, such as `layout`, `title`, and `draw_quivers`.

**Raises:**
- `ValueError`: If no spines are found in the diagram or if the DFS path reconstruction fails to match the expected topological sequence.

**Example Usage:**

```python
from mqtools.generation.dynkin import AffineDynkinQuivers
from mqtools.diagrams.hasse import HasseDiagram
from mqtools.diagrams.cli import interactive_spine_plot

# Generate the initial parent quiver (e.g., E6)
parent_quiver = AffineDynkinQuivers.get_e6()

# Initialize and build the Hasse Diagram
diagram = HasseDiagram(parent_quiver)
diagram.build(rank_limit=10, allowed_transitions=["kraft_procesi"], max_depth=3)

# Extract and render the first topological spine programmatically
interactive_spine_plot(diagram, output_filename="e6_spine.png", spine_choice=1)
```

**Output:**

```text
Extracting spine: Main KP Branch
Spine extracted. Plotting to e6_spine.png...
Spine: Main KP Branch saved to e6_spine.png
Done!
```

### `find_path`

**Physical Description:**
The `find_path` function is an internal depth-first search (DFS) algorithm implemented within `interactive_spine_plot`. It is responsible for recursively tracing a specified physical transition sequence through the Hasse diagram multigraph. By traversing the directed edges of the moduli space diagram, it matches the topological transitions encoded in the edge metadata against the expected sequence array (e.g., $A_5^{(1)}$, $d_6$). The function reconstructs the exact physical spine corresponding to the maximal totally ordered sub-chain of quiver transitions, isolating the linear physical moduli space transitions.

**Mathematical Formulation:**
- `current_node` (*int*): The current quiver node index in the DFS traversal.
- `sequence_idx` (*int*): The index mapping to the current expected transition string in the physical sequence array.
- `current_path_nodes` (*List[int]*): The accumulated sequence of visited node indices forming the topological trace.
- `current_path_edges` (*List[Tuple[int, int]]*): The accumulated sequence of traversed directed edges representing the transition sequence.

**Output Type:** `Tuple[Optional[List[int]], Optional[List[Tuple[int, int]]]]`
The completed sequence of nodes and directed edges forming the physical spine. Returns `(None, None)` if the topological trace terminates without satisfying the expected sequence.

**Example DFS Trace:**
```text
Generating Min E6 Quiver...
Building Hasse Diagram...
Executing interactive_spine_plot (testing find_path DFS)...

Extracting spine: Main KP Branch
Spine extracted. Plotting to scratch/test_spine.png...
Spine: Main KP Branch saved to scratch/test_spine.png
Done!
```

# Module: `mqtools.diagrams.hasse`

## Required Modules
**Required Modules:** `mqtools.diagrams.hasse`, `mqtools.generation.dynkin`, `mqtools.generation.t_rho_sigma`

- `mqtools.deformation.subtraction`: Provides the core algorithms to subtract affine Dynkin subquivers.
- `mqtools.nilpotent_orbits.catalog`: Supplies the catalog of nilpotent orbits and their dimensions for identification.
- `mqtools.diagrams.base`: Defines the base diagram infrastructure.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### HasseDiagram.build
This method constructs a directed acyclic graph mapping the hierarchy of quiver subtractions. It initializes the diagram with a parent quiver at the root and recursively identifies and applies valid affine Dynkin subtractions up to a specified rank or depth limit.

The construction of the Hasse diagram formalizes the partially ordered set (poset) of theories interconnected by Higgs branch renormalization group flows, which map to transitions between symplectic leaves of the moduli space. The subtraction of an affine Dynkin subquiver $\mathcal{T}_{\text{sub}}$ from a parent theory $\mathcal{T}$ yields a descendant theory $\mathcal{T}'$. This transition reflects a generalized Kraft--Procesi transition. The set of reachable theories forms a poset $\mathcal{P}$, where $\mathcal{T}' \le \mathcal{T}$ if there exists a sequence of valid subtractions reducing $\mathcal{T}$ to $\mathcal{T}'$. The algorithm recursively maps this structure by evaluating possible subtractions at each node.

**Arguments:**
- `rank_limit` (int, default: 10): The maximum rank of affine Dynkin templates to consider.
- `algebra` (Optional[List[str]], default: None): Specific algebra families to restrict the search to.
- `max_depth` (Optional[int], default: None): The maximum recursion depth for diagram generation.

**Example Usage:**
```python
from mqtools.generation.dynkin import AffineDynkinQuivers
from mqtools.diagrams.hasse import HasseDiagram
import mqtools.deformation.subtraction
import mqtools.nilpotent_orbits.catalog
import mqtools.diagrams.base

q = AffineDynkinQuivers(rank_algebra="U(1)").get_dn(4)
diagram = HasseDiagram(parent_quiver=q)
diagram.build(rank_limit=4, max_depth=2)

print("Graph Nodes:", diagram.graph.nodes)
print("Graph Edges:", diagram.graph.edges(data=True))
```

**Output:**
```text
Graph Nodes: [0, 1]
Graph Edges: [(0, 1, {'types': ['D4^(1)']})]
```

### HasseDiagram.plot
This method visualizes the Hasse diagram using the underlying plotting backend inherited from `BaseDiagram`.

The visualization assigns spatial coordinates to the elements of the poset $\mathcal{P}$, generating a topological representation of the web of RG flows.

**Arguments:**
- `**kwargs`: Arbitrary keyword arguments parsed to the underlying plotting backend. Overrides default title and color if specified.

**Example Usage:**
```python
from mqtools.generation.dynkin import AffineDynkinQuivers
from mqtools.diagrams.hasse import HasseDiagram
import mqtools.deformation.subtraction
import mqtools.nilpotent_orbits.catalog
import mqtools.diagrams.base

q = AffineDynkinQuivers(rank_algebra="U(1)").get_dn(4)
diagram = HasseDiagram(parent_quiver=q)
diagram.build(rank_limit=4, max_depth=2)

diagram.plot(
    title="Hasse Diagram of Affine D4", 
    draw_quivers=True, 
    quiver_size=0.15, 
    filename="docs/../images/mqtools_hasse_diagram.png"
)
```

**Output:**

![Hasse Diagram](../images/mqtools_hasse_diagram.png)


### HasseDiagram.identify_nilpotent_orbit
This method identifies the specific nilpotent orbit corresponding to the parent quiver of the Hasse diagram. It computes the complex dimension of the Coulomb branch of the root quiver and matches it against the dimensions of nilpotent orbits in the catalog for a given algebra.

For a theory $\mathcal{T}$ with an associated Coulomb branch $\mathcal{C}$, the complex dimension $\dim_{\mathbb{C}}(\mathcal{C})$ is determined by the gauge group ranks. When the moduli space coincides with the closure of a nilpotent orbit $\mathcal{O}$ in a simple Lie algebra $\mathfrak{g}$, we have
$$
\dim_{\mathbb{C}}(\mathcal{O}) = \dim_{\mathbb{C}}(\mathcal{C}) \, .
$$
This method extracts $\dim_{\mathbb{C}}(\mathcal{C})$ directly from the `parent_quiver` and queries the catalog for partitions or Bala--Carter labels in $\mathfrak{g}$ that reproduce this exact dimension.

**Arguments:**
- `algebra_str` (str): The flavor symmetry algebra (e.g. 'A2', 'B3', 'C4', 'D5', 'E6', 'F4').

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import TSU
from mqtools.diagrams.hasse import HasseDiagram

# Consider the T(SU(4)) quiver, parameterized by maximal partitions
q = TSU(rho=[1, 1, 1, 1], sigma=[1, 1, 1, 1])
diagram = HasseDiagram(parent_quiver=q)

# The flavor symmetry algebra is A3 for SU(4)
orbit = diagram.identify_nilpotent_orbit("A3")

print("Identified Orbit:", orbit)
```

**Output:**
```text
Identified Orbit: ['[2, 1, 1]']
```

### HasseDiagram.get_spines
This method extracts the maximal totally ordered sub-chains (spines) from the Hasse diagram of quiver subtractions. 

It isolates the primary physical decay sequence generated by standard Kraft-Procesi (KP) transitions, which are mapped to solid edges in the directed acyclic graph (DAG). For moduli space jumps governed by hyper-Kähler quotient subtractions (mapped to dashed edges), the algorithm computes the longest linear transition sequence originating from the ultraviolet (UV) root quiver, traversing the quotient jump, and cascading down to the infrared (IR) trivial theory.

Topologically, the primary KP spine is computed as the longest path of the edge-induced solid subgraph. For quotient spines, the algorithm identifies the shortest path from the root to the pre-jump state within the solid subgraph, concatenates the quotient transition, and appends the longest directed path within the sub-DAG accessible from the post-jump state.

**Returns:**
- `dict`: A dictionary mapping branch identifiers to an ordered list of elementary transition labels.

**Example Usage:**
```python
from mqtools.generation import AffineDynkinQuivers, QuotientQuivers
from mqtools.diagrams.hasse import HasseDiagram

# Generate the initial parent quiver (e.g., E6)
parent_quiver = AffineDynkinQuivers.get_e6()

# Initialize the Hasse Diagram
diagram = HasseDiagram(parent_quiver)

# Define the quotient templates to branch into
quotient_templates = [
    ("SU(2)", QuotientQuivers.get_su_n(2))
]

# Build the DAG, allowing both standard KP transitions and Unitary quotient jumps
diagram.build(
    rank_limit=10, 
    algebra=["A", "D", "E"],
    quotient_templates=quotient_templates,
    quotient_depth_limit=3,
    allowed_transitions=["kraft_procesi", "unitary"]
)

# Extract and print the topological spines
spines = diagram.get_spines()

for branch_name, transitions in spines.items():
    print(f"Branch: {branch_name}")
    print(f"Transitions: {transitions}\n")
```

**Output:**
```text
Branch: Main KP Branch
Transitions: ['E6^(1)']

Branch: Quotient Jump: SU(2) (from node 0)
Transitions: ['SU(2)', 'SU(2)', 'A1^(1)', 'A1^(1)', 'A3^(1)']

Branch: Quotient Jump: SU(2) (from node 2)
Transitions: ['SU(2)', 'A1^(1)', 'A1^(1)', 'A3^(1)']
```

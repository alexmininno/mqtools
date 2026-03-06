# Deformer Diagram

The `DeformerDiagram` class provides a structured way to explore the space of quiver theories connected by valid physical deformations. Unlike `HasseDiagram`, which focuses on subtraction lattices in general, `DeformerDiagram` imposes strict physical constraints to explore the "moduli space" of theories reachable from a parent quiver.

## Purpose

To systematically discover all "Good" quivers that can be reached from a parent quiver via **Dynkin subtractions**, ensuring that:
1. The **Higgs Branch Dimension** remains constant (isomorphic moduli spaces).
2. The theory remains well-defined ("Good" classification).
3. The quiver remains **Connected**.
4. The quiver is **NOT** a scaled affine diagram.

This effectively maps out the deformation web for a given class of theories (e.g., Affine E8).

## Class: `mqtools.deformer_diagram.DeformerDiagram`

### Initialization

```python
from mqtools.quiver import Quiver
from mqtools.deformer_diagram import DeformerDiagram

# Create a parent quiver
parent = Quiver(nodes, edges)

# Initialize diagram
dd = DeformerDiagram(parent)
```

### Building the Diagram

The `build` method recursively applies `QuiverDeformer` to find all valid descendants.

```python
dd.build(
    max_depth=5,       # Optional: Limit recursion depth
    rank_limit=10      # Optional: Max rank of Dynkin templates to subtract
)
```

**Constraints Enforced:**
*   **Connectivity**: Disconnected quivers are discarded.
*   **Goodness**: Only "Good" quivers (non-negative excess) are kept.
*   **HB Dimension**: The dimension of the Higgs Branch must match the parent's exactly.
*   **Not Scaled Affine**: Quivers that are just scaled versions of affine diagrams (e.g., 2*E8) are discarded to avoid redundancies.
*   **Physical Isomorphism**: Structurally identical quivers are merged into a single node, ignoring deformation history flags (e.g. `is_rebalancing`), ensuring a compact DAG.

### Visualization

#### 1. Diagram Plot (Graph)
Plots the directed acyclic graph (DAG) of deformations. Nodes represent theories, edges represent deformation steps (e.g., `A3 (x1)`).

```python
dd.plot(
    layout="hierarchical",  # "hierarchical", "spring", or "circular"
    draw_quivers=True,      # Draw miniature quivers at nodes
    hide_nodes=True,        # Hide node circles/labels for cleaner look
    quiver_size=0.15,       # Scale of miniature quivers
    filename="diagram.pdf"  # Optional: Save to file
)
```

#### 2. Theory Gallery
Plots every discovered unique theory in a grid layout.

```python
dd.plot_theory_gallery(
    cols=4,                 # Number of columns
    filename="gallery.pdf"  # Optional: Save to file
)
```

### Analysis

*   `get_minimal_theories()`: Returns the IDs of leaf nodes (theories that cannot be further deformed).
*   `theory_store`: Dictionary mapping Node IDs to `Quiver` objects.

# Module: `mqtools.diagrams.deformer`

**Required Modules:** `mqtools.diagrams.deformer`, `mqtools.generation.dynkin`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

The `mqtools.diagrams.deformer` module constructs the directed graph of allowed quiver deformations. It maps RG flows between interacting superconformal field theories induced by scaled Dynkin subtractions, restricting the network to 'Good' infrared fixed points that conserve the Higgs branch dimension.

### DeformerDiagram

The `DeformerDiagram` class constructs the deformation graph mapping valid transitions originating from a parent quiver theory.

#### build

Applies the `QuiverDeformer` recursively across the accessible theory space. A subtraction transition to a resultant child quiver $\mathcal{T}_d$ is retained as a valid physical deformation strictly when:
1. $\mathcal{T}_d$ is connected.
2. $\mathcal{T}_d$ is classified as a 'Good' theory.
3. The Higgs branch dimension remains invariant: $\dim \mathcal{H}(\mathcal{T}_d) = \dim \mathcal{H}(\mathcal{T}_0)$.
4. $\mathcal{T}_d$ is not a scaled affine quiver (preventing trivial cyclic non-terminating subtractions).

The invariant Higgs branch constraint enforces the conservation of the quaternionic dimension, explicitly computed from the foundational quiver data:
$$
\dim \mathcal{H} = n_H - n_V = \sum_{(i, j) \in E} w_{ij} N_i N_j - \sum_{v \in V_{\text{gauge}}} \dim G_v
$$
where $w_{ij}$ is the edge multiplicity, $N_i$ denotes the fundamental representation dimension of node $i$, and $V_{\text{gauge}}$ restricts the second sum strictly to propagating gauge nodes.

**Arguments:**
- `rank_limit` (`int`, default: `10`): The maximum rank considered for the subtracted Dynkin templates.
- `algebra` (`Optional[Union[str, List[str]]]`, default: `None`): Specific algebra families to search for during subtraction.
- `max_depth` (`Optional[int]`, default: `None`): The depth cutoff for the recursive tree generation.

**Example Usage:**
```python
from mqtools.generation.dynkin import AffineDynkinQuivers
from mqtools.diagrams.deformer import DeformerDiagram

q = AffineDynkinQuivers(6).get_e6()

diagram = DeformerDiagram(q)
diagram.build(max_depth=3)

print(f"Diagram nodes: {diagram.graph.number_of_nodes()}")
print(f"Diagram edges: {diagram.graph.number_of_edges()}")
```
*Output:*
```text
Diagram nodes: 8
Diagram edges: 19
```

#### plot

Renders the visual directed graph structure of the physical deformations. Individual theories constitute the nodes, connected by directed edges parametrised by the specific scaled Dynkin subtractions tracking the RG flows.

**Arguments:**
- `**kwargs`: Keyword arguments passed to the parent `BaseDiagram.plot` method.

**Example Usage:**
```python
from mqtools.generation.dynkin import AffineDynkinQuivers
from mqtools.diagrams.deformer import DeformerDiagram

q = AffineDynkinQuivers(6).get_e6()

diagram = DeformerDiagram(q)
diagram.build(max_depth=3)

# Pass draw_quivers=True to natively utilize mqtools.plotting
# and render the quiver graphs inside the diagram nodes.
diagram.plot(
    title="Deformer Diagram (Affine E6)", 
    draw_quivers=True, 
    quiver_size=0.15,
    filename="docs/../images/mqtools_deformer_diagram.png"
)
```

**Output:**

![Deformer Diagram](../images/mqtools_deformer_diagram.png)

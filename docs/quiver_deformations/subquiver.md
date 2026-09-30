# `mqtools.deformation.subquiver`

**Required Modules:** `mqtools.deformation.subquiver`, `mqtools.quiver`, `networkx`

The `mqtools.deformation.subquiver` module provides the foundational algebraic logic for evaluating induced connected subgraphs within a parent quiver architecture. It handles the structural decomposition and reconstruction of subquivers, requiring the `mqtools.quiver` module to parse the foundational `Quiver` object classes and their respective adjacency geometries.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

---

### `SubQuiver`

The `SubQuiver` class implements a topological container representing a connected induced subgraph extracted from a parent quiver topology. It preserves the mapping of indices relative to the parent structure while holding the isolated graphical configuration natively.

**Physical formulation:** Let the parent quiver $\mathcal{Q}$ be defined over the node set $\mathcal{I}_{\mathcal{Q}}$ and symmetric adjacency constraints $A_{uv}$. The subquiver restricts the topology to a subset $\mathcal{I}_{\mathcal{S}} \subseteq \mathcal{I}_{\mathcal{Q}}$. The localized connectivity is dictated by the induced adjacency sub-matrix defined precisely over the domain $u, v \in \mathcal{I}_{\mathcal{S}}$.

**Arguments:**
- `parent_quiver` (`Quiver`): The original parent quiver configuration from which the subquiver is extracted.
- `node_indices` (`List[int]`): The array of integer indices identifying the structural node subset $\mathcal{I}_{\mathcal{S}}$ relative to the parent $\mathcal{I}_{\mathcal{Q}}$.
- `graph` (`nx.Graph`): The isolated physical `networkx.Graph` encoding the induced symmetric subquiver topology.

**Example Usage:**
```python
from mqtools.quiver import Quiver, QuiverNode
from mqtools.deformation.subquiver import SubQuiver
import networkx as nx

q = Quiver([QuiverNode(rank=1)] * 3, [(0, 1, 1), (1, 2, 1)])
indices = [0, 1]
subgraph = q.graph.subgraph(indices).copy()

sq = SubQuiver(parent_quiver=q, node_indices=indices, graph=subgraph)
print(sq)
```
**Output:**
```text
SubQuiver(parent_quiver=<mqtools.quiver.Quiver object at 0x...>, node_indices=[0, 1], graph=<networkx.classes.graph.Graph object at 0x...>)
```

---

### `SubQuiver.n`

Evaluates the dimensional cardinality of the induced subquiver configuration by extracting the number of nodes present in the bounded topology.

**Physical formulation:** The subquiver node dimensionality $n_{\mathcal{S}}$ extracts the length of the set domain $\mathcal{I}_{\mathcal{S}}$ mapping the subquiver:
$$
n_{\mathcal{S}} = |\mathcal{I}_{\mathcal{S}}|
$$

**Arguments:**
*(Property, takes no arguments.)*

**Example Usage:**
```python
print(f"Subquiver node cardinality: {sq.n}")
```
**Output:**
```text
Subquiver node cardinality: 2
```

---

### `SubQuiver.get_quiver`

Transforms the encapsulated subquiver topological data into a mathematically standalone `Quiver` class initialization. It dynamically reindexes the local subspace $u \in \mathcal{I}_{\mathcal{S}}$ back to an absolute index sequence $i \in \{0, \dots, n_{\mathcal{S}}-1\}$ while selectively mutating or preserving the unitary node gauge ranks.

**Physical formulation:** The local mapping projects the original subspace node variables $N_u$ onto the reconstructed basis $\tilde{N}_i$. If the gauge rank overrides are provided uniformly or element-wise via the parameter vector $r_v$, the evaluation strictly enforces $\tilde{N}_i = r_i$. The localized adjacencies map symmetrically such that $\tilde{A}_{ij} = A_{\mathcal{M}(i)\mathcal{M}(j)}$ where $\mathcal{M}$ translates the local index domain back to the absolute $\mathcal{I}_{\mathcal{S}}$ subset geometry.

**Arguments:**
- `ranks` (`Union[int, List[int]]`, optional, default `None`): The new gauge unitary rank variables to assign the reconstructed basis nodes. Evaluates as a broadcast scalar or element-wise vector scaling. If undefined, inherently retains the initial rank configurations from the parent framework.

**Example Usage:**
```python
new_q = sq.get_quiver(ranks=2)
print(f"n={new_q.n}, Adj={new_q.get_adj_matrix()}")
```
**Output:**
```text
n=2, Adj=[[0.0, 1.0], [1.0, 0.0]]
```

---

### `SubQuiverIterator.__init__`

Constructs the iterator domain bounding the search space of strictly connected, induced subquivers across the full physical bounds of the given parent quiver. The iterator isolates bounds on the structural node sizes generated.

**Physical formulation:** The configuration limits the subset generator domain $\Omega$ over all subsets $\mathcal{S}$ satisfying strict node dimension inequalities:
$$
\Omega = \left\{ \mathcal{I}_{\mathcal{S}} \subset \mathcal{I}_{\mathcal{Q}} \;\Big|\; n_{\text{min}} \leq |\mathcal{I}_{\mathcal{S}}| \leq n_{\text{max}}, \text{ and } \mathcal{I}_{\mathcal{S}} \text{ is connected} \right\}
$$
The condition of connectivity strictly enforces that paths $A_{uv} > 0$ evaluate over all continuous $u, v \in \mathcal{I}_{\mathcal{S}}$.

**Arguments:**
- `quiver` (`Quiver`): The base algebraic quiver configuration enforcing the physical topology.
- `min_nodes` (`int`, optional, default `2`): The lower physical boundary scalar defining the minimum subquiver size $n_{\text{min}}$. 
- `max_nodes` (`int`, optional, default `None`): The upper physical boundary scalar defining the maximum subquiver size $n_{\text{max}}$. Defers to $n_{\mathcal{Q}}$ if omitted.

**Example Usage:**
```python
from mqtools.quiver import Quiver, QuiverNode
from mqtools.deformation.subquiver import SubQuiverIterator

q = Quiver([QuiverNode(rank=1)] * 3, [(0, 1, 1), (1, 2, 1)])
iterator = SubQuiverIterator(q, min_nodes=1, max_nodes=3)
print(f"Iterator domain spans max_nodes={iterator.max_nodes}")
```
**Output:**
```text
Iterator domain spans max_nodes=3
```

---

### `SubQuiverIterator.count`

Computes the total sum integer quantity representing the exhaustive cardinality of the yielded subsets within the iterator space. It explicitly traverses the iterator geometry once to resolve the scalar total.

**Physical formulation:** Evaluates the aggregate integral length of the restricted subset domain space:
$$
C = |\Omega| = \sum_{\mathcal{I}_{\mathcal{S}} \in \Omega} 1
$$

**Arguments:**
- `self` (`SubQuiverIterator`): The operating subquiver iterator stream instance.

**Example Usage:**
```python
iterator = SubQuiverIterator(q, min_nodes=1, max_nodes=3)
print(f"Total subquivers: {iterator.count()}")
```
**Output:**
```text
Total subquivers: 6
```

---

### `SubQuiverIterator.to_list`

Materializes the dynamic iterator generator stream into a rigidly stored list array object. It exhausts the full domain tree iteration explicitly and stores the ordered array of `SubQuiver` containers.

**Physical formulation:** Aggregates the dynamic states yielded over the bounded physical domain geometry into a single finite ordered matrix variable array:
$$
\mathcal{L} = \bigoplus_{\mathcal{I}_{\mathcal{S}} \in \Omega} \mathcal{S}(\mathcal{I}_{\mathcal{S}})
$$

**Arguments:**
- `self` (`SubQuiverIterator`): The operating subquiver iterator stream instance.

**Example Usage:**
```python
iterator = SubQuiverIterator(q, min_nodes=1, max_nodes=3)
sq_list = iterator.to_list()
for sq in sq_list:
    print(sq.node_indices)
```
**Output:**
```text
[0]
[1]
[2]
[0, 1]
[1, 2]
[0, 1, 2]
```

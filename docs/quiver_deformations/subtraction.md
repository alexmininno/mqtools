# Module: `mqtools.deformation.subtraction`

## Required Modules
**Required Modules:** `mqtools.deformation.subtraction`, `mqtools.quiver`, `mqtools.generation.dynkin`

This module requires `mqtools.deformation.subquiver`, `mqtools.quiver`, and `mqtools.deformation.base`. The `mqtools.quiver` module provides the core `Quiver` data structure representing the gauge theory. The `mqtools.deformation.subquiver` module implements the iterators necessary to locate and match sub-diagrams within the parent quiver. The `mqtools.deformation.base` module provides the abstract base class `BaseDeformer` that orchestrates the overall deformation framework.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### QuiverSubtraction.find_subtractions

The `find_subtractions` method identifies all valid affine Dynkin subquivers within a parent quiver $\mathcal{Q}$ that can be subtracted to generate a new theory along the Hasse diagram. The algorithm iterates over all connected subgraphs of $\mathcal{Q}$ via `SubQuiverIterator`. For each subquiver $\mathcal{S} \subset \mathcal{Q}$, the topology and ranks are compared against a pre-computed list of affine Dynkin templates $\mathcal{T}_{\text{aff}}$. A subtraction is physically valid if there exists an isomorphic mapping between the nodes of $\mathcal{S}$ and $\mathcal{T}_{\text{aff}}$, such that the gauge rank at each node in the parent quiver is greater than or equal to the corresponding rank in the affine template.

The constraint for a valid subtraction is governed by the gauge ranks $N_v$ of the nodes $v \in \mathcal{V}_{\mathcal{S}}$ and the ranks $n_v$ of the nodes in the template $\mathcal{T}_{\text{aff}}$:
\begin{equation}
    N_v \geq n_v \, , \quad \forall v \in \mathcal{V}_{\mathcal{S}} \, .
\end{equation}
The method yields the algebra name of the template, the matched subquiver containing the explicit mapping, and the template quiver itself.

**Arguments:**
- `rank_limit` (`int`, default: `10`): The maximum gauge rank of the affine Dynkin templates to consider during the search.
- `algebra` (`Union[str, List[str]]`, default: `None`): Specifies particular algebra families (e.g., `['SU', 'SO']`) to restrict the template search.
- `keep_connected` (`bool`, default: `False`): If `True`, restricts the output to subtractions that do not disconnect the remaining parent quiver graph upon subtraction.

**Example Usage:**
```python
from mqtools.quiver import Quiver, QuiverNode
from mqtools.deformation.subtraction import QuiverSubtraction
from mqtools.generation.dynkin import AffineDynkinQuivers

# Construct an E6^(1) quiver and scale its ranks by 2
q = AffineDynkinQuivers("SU").get_e6()
for n in q.graph.nodes:
    q.graph.nodes[n]["data"].rank *= 2

subtractor = QuiverSubtraction(q)
subtractions = list(subtractor.find_subtractions())

print(f"Found subtractions: {len(subtractions)}")
for name, sub, template in subtractions:
    print(f"Algebra: {name}")
    print(f"Sub mapping: {sub.mapping}")
```
**Output:**
```text
Found subtractions: 1
Algebra: E6^(1)
Sub mapping: {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}
```


### QuiverSubtraction.apply_subtraction

The `apply_subtraction` method performs the quiver subtraction transition, mapping the parent quiver $\mathcal{Q}$ to a new quiver $\widetilde{\mathcal{Q}}$. The operation reduces the ranks of the nodes $v \in \mathcal{V}_{\mathcal{S}}$ by the corresponding template ranks $n_v$. To preserve the physical gauge anomalies (excesses) of the spectator nodes that are not fully removed, a new $\text{U}(1)$ rebalancing node is introduced. The algorithm computes the required number of bifundamental hypermultiplets between the spectator nodes and the $\text{U}(1)$ node to balance the excess.

Let $e_i$ denote the excess of the $i$-th node in the parent quiver $\mathcal{Q}$, and $\tilde{e}_i$ denote its excess in the intermediate quiver after the rank subtraction step. The number of bifundamental hypermultiplets (edges) $A_{i, \text{U}(1)}$ added between node $i$ and the rebalancing $\text{U}(1)$ node is determined by:
\begin{equation}
    A_{i, \text{U}(1)} = \max(0, e_i - \tilde{e}_i) \, .
\end{equation}
Finally, the connection components are recomputed and zero-rank nodes are dropped.

**Arguments:**
- `sub` (`SubQuiver`): The matched subquiver identified by `find_subtractions`, which contains the node mapping dictionary.
- `template` (`Quiver`): The affine Dynkin quiver template to subtract from the parent quiver.

**Example Usage:**
```python
from mqtools.quiver import Quiver, QuiverNode
from mqtools.deformation.subtraction import QuiverSubtraction
from mqtools.generation.dynkin import AffineDynkinQuivers

# Construct an E6^(1) quiver and scale its ranks by 2
q = AffineDynkinQuivers("SU").get_e6()
for n in q.graph.nodes:
    q.graph.nodes[n]["data"].rank *= 2

subtractor = QuiverSubtraction(q)
name, sub, template = next(subtractor.find_subtractions())

q_new = subtractor.apply_subtraction(sub, template)

print("Nodes in subtracted quiver:")
for n, data in q_new.graph.nodes(data=True):
    node = data["data"]
    print(f"Node {n}: rank={node.rank}, rebalancing={node.is_rebalancing}")
```
**Output:**
```text
Nodes in subtracted quiver:
Node 0: rank=1, rebalancing=False
Node 1: rank=2, rebalancing=False
Node 2: rank=3, rebalancing=False
Node 3: rank=2, rebalancing=False
Node 4: rank=1, rebalancing=False
Node 5: rank=2, rebalancing=False
Node 6: rank=1, rebalancing=False
Node 7: rank=1, rebalancing=True
```


### QuiverSubtraction._rebalance

The `_rebalance` method restores the excess invariants of the nodes surviving the quiver subtraction. An affine Dynkin subtraction reduces the ranks of selected gauge nodes, inherently altering the topological excess $e_i$ of the adjacent remaining nodes. A new rebalancing gauge node is introduced to strictly restore this original excess configuration.

The chosen gauge algebra depends on the overarching structure of the parent quiver. For standard unitary graphs, the algorithm attaches a $\text{U}(1)$ gauge node. For orthosymplectic (OS) quivers undergoing standard Kraft--Procesi transitions, preserving the OS algebra mandates the insertion of a $C_1 \simeq \text{USp}(2)$ gauge node. The method computes the rank-depleted excess and links weighted edges from the surviving nodes to the rebalancing node such that $\Delta e_i = 0$.

**Arguments:**
- `result` (`Quiver`): The active quiver undergoing subtraction.
- `remaining_nodes` (`List[int]`): The indices of the nodes that survive the subtraction.
- `original_excess` (`dict`): A mapping of node indices to their pre-subtraction excess values.

**Example Usage:**
```python
from mqtools.quiver import Quiver, QuiverNode
from mqtools.deformation.subtraction import QuiverSubtraction
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_dn(4)
subtractor = QuiverSubtraction(q)
subtractions = list(subtractor.find_subtractions())
name, subquiver, template = subtractions[0]

res = subtractor.apply_subtraction(subquiver, template)
rebalance_node = res.graph.nodes[res.n - 1]["data"]

print(
    f"Rebalancing Node: Rank {rebalance_node.rank}, Algebra {rebalance_node.algebra}, Is Rebalancing: {rebalance_node.is_rebalancing}"
)
```
**Output:**
```text
Rebalancing Node: Rank 1, Algebra U, Is Rebalancing: True
```

# Module `mqtools.deformation.deformer`

## Required Modules
**Required Modules:** `mqtools.deformation.deformer`, `mqtools.quiver`, `mqtools.core`

This module requires `mqtools.deformation.subquiver`, `mqtools.quiver`, and `mqtools.deformation.base`. These dependencies provide the foundational `Quiver` objects, the iterator routines for non-trivial subgraphs, and the base deformer structure.

*Note: All functions and classes include native Python docstrings accessible via the \`help()\` function.*

## Class `QuiverDeformer`

The `QuiverDeformer` computes quiver deformations (transitions). A valid transition identifies a finite or affine Dynkin subquiver, scales its ranks by a multiplier $m$, and subtracts it from the original quiver. A rebalancing $U(m)$ node is added to conserve the excess configurations.

### `find_subtractions`

The `find_subtractions` generator yields valid quiver deformations. It iterates over connected subquivers of the parent quiver and cross-references them against finite and affine Dynkin templates. The rank condition requires:
$$
r_{q_i} \geq m \cdot r_{t_i} \,, \tag{1}
$$
where $r_{q_i}$ denotes the rank of the $i$-th node in the parent quiver and $r_{t_i}$ is the rank of the homologous node in the Dynkin template, scaled uniformly by the multiplier $m$.

**Arguments:**
- `multiplicity` (`int`, optional): The multiplier. If `None`, sweeps from 1 up to the maximum rank in the parent quiver. Defaults to `None`.
- `rank_limit` (`int`): The maximum rank size of templates to consider. Defaults to `10`.
- `algebra` (`Union[str, List[str]]`, optional): Specific algebra families to restrict the search. Defaults to `None`.
- `keep_connected` (`bool`): If `True`, filters deformations that fragment the parent quiver into disconnected components. Defaults to `False`.
- `include_affine` (`bool`): Flags whether to include affine templates in the search. Defaults to `True`.
- `check_hb` (`bool`): If `True`, filters out transitions that change the Higgs branch dimension. Defaults to `True`.

**Example Usage:**
```python
from mqtools.quiver import Quiver
from mqtools.core import QuiverNode
from mqtools.deformation.deformer import QuiverDeformer

# Initialize an affine E6 quiver with scaled ranks
nodes = [QuiverNode(rank=r * 2) for r in [1, 2, 3, 2, 1, 2, 1]]
edges = [(2, 1, 1), (1, 0, 1), (2, 3, 1), (3, 4, 1), (2, 5, 1), (5, 6, 1)]
q = Quiver(nodes, edges)

deformer = QuiverDeformer(q)
subtractions = list(deformer.find_subtractions())
if subtractions:
    name, sub, temp, m, res = subtractions[0]
    print(f"Algebra: {name}, Multiplier: {m}, Resulting nodes: {res.n}")
```
Output:
```
Algebra: A3, Multiplier: 4, Resulting nodes: 6
```

### `apply_subtraction`

The `apply_subtraction` method executes the subtraction of the Dynkin template and rebalances the system. The resulting deformed ranks $r_{q_i}'$ are determined by:
$$
r_{q_i}' = r_{q_i} - m \cdot r_{t_i} \,. \tag{2}
$$
To rebalance the configuration, the edge weight $w_{i, m}$ connecting the $i$-th node to the added $U(m)$ node is extracted from the difference in the excess configurations:
$$
w_{i, m} = \frac{e_i(Q) - e_i(\widetilde{Q}_{\text{sub}})}{m} \,, \tag{3}
$$
where $e_i(Q)$ specifies the target original excess and $e_i(\widetilde{Q}_{\text{sub}})$ denotes the disrupted excess of the intermediate quiver configuration immediately following rank subtraction.

**Arguments:**
- `subquiver` (`SubQuiver`): The matched subquiver retaining the mapping signature.
- `template` (`Quiver`): The Dynkin template targeted for subtraction.
- `multiplicity` (`int`): The global scaling multiplier for the template ranks.
- `check_hb` (`bool`): If `True`, evaluates the conservation of the Higgs branch dimension; returns `None` if the condition is violated. Defaults to `True`.

**Example Usage:**
```python
# Continuing from the previous example
if subtractions:
    name, sub, temp, m, res = subtractions[0]
    res_applied = deformer.apply_subtraction(
        sub, temp, multiplicity=m, check_hb=True
    )
    if res_applied:
        print(
            f"Resulting nodes: {res_applied.n}, Ranks: {[res_applied.nodes[n].rank for n in range(res_applied.n)]}"
        )
```
Output:
```
Resulting nodes: 6, Ranks: [2, 2, 2, 4, 2, 4]
```

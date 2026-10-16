# `mqtools.hilbert_series.branches.coulomb.utils`

This module provides the core algebraic subroutines necessary for evaluating the Coulomb branch Hilbert series, specifically implementing the monopole dimension calculations, classical Casimir prefactors, and topological factorization criteria.

## Required Modules
**Required Modules:** `mqtools.hilbert_series.branches.coulomb.utils`, `mqtools.core`, `mqtools.quiver`, `sympy`


The module relies on the following components:
- `mqtools.core`: For underlying node configuration and data structures.
- `mqtools.quiver`: For the quiver graph representations.
- `mqtools.hilbert_series.utils.factorization`: For cut-vertex articulation protocols.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

---

### `prefactor`

Computes the classical Casimir prefactor $P(t, m)$ for a single gauge node in the presence of a magnetic flux configuration.

**Physical Description**

The insertion of magnetic flux $m = (m_1, \dots, m_N)$ breaks the gauge symmetry $G \to H_m \subset G$. For a unitary gauge node $U(N)$, if the flux breaks the group into a product $\prod_k U(n_k)$, the classical prefactor evaluates the Haar measure over the unbroken subgroup:

$$ P(t, m) = \prod_k P_{U(n_k)}(0) = \prod_k \prod_{j=1}^{n_k} \frac{1}{1 - t^j} $$

**Arguments:**
- `m_vec` (`tuple`): A tuple of integers representing the magnetic flux vector.
- `t` (`sympy.Symbol`): The fugacity variable scaling the dimension.

**Example Usage:**
```python
import sympy as sp
from mqtools.hilbert_series.branches.coulomb.utils import prefactor

t = sp.Symbol('t')
m_vec = (2, 2, 0, 0, -1)
print(prefactor(m_vec, t))
```
**Output:**
```
1/((1 - t)**3*(1 - t**2)**2)
```

---

### `delta_contribution`

Evaluates the exact conformal dimension $\Delta(m)$ of the monopole operators defined over the entire quiver gauge theory.

**Physical Description**

The conformal dimension isolates the one-loop shift induced by the BPS monopoles. The implementation exactly follows the split into vector multiplet and hypermultiplet contributions:

$$ \Delta(m) = \Delta_{\text{hyper}} - \Delta_{\text{vector}} $$

For hypermultiplets connecting nodes $u$ and $v$ with link multiplicity $w_{uv}$:
$$ \Delta_{\text{hyper}} = \frac{1}{2} \sum_{u, v} w_{uv} \sum_{i,j} \left( |m_{u,i} - m_{v,j}| + |m_{u,i} + m_{v,j}| \right) $$
Where the weights intrinsically sum over the signed root reflections for orthogonal/symplectic gauge groups, while restricting to $|m_{u,i} - m_{v,j}|$ for pure unitary components. It also properly evaluates the $\epsilon_u$ and $\epsilon_v$ parity indicators for $SO(\text{odd})$ interactions.

The negative vector multiplet contribution is isolated directly from the roots of the corresponding gauge algebra:
$$ \Delta_{\text{vector}} = \sum_u \sum_{\alpha \in \Phi^+_u} |\alpha(m_u)| $$

**Arguments:**
- `quiver` (`Quiver`): The Quiver object parameterizing the gauge theory.
- `m_map` (`dict`): A mapping from integer node indices to their respective magnetic flux tuples $m_u$.

**Example Usage:**
```python
from mqtools.quiver import Quiver
from mqtools.core import QuiverNode
from mqtools.hilbert_series.branches.coulomb.utils import delta_contribution

node_list = [
    QuiverNode(rank=2, algebra="U"),
    QuiverNode(rank=3, algebra="U"),
    QuiverNode(rank=1, algebra="U")
]
quiver = Quiver(node_list, [(0, 1), (1, 2)])
quiver.graph[0][1]['weight'] = 1
quiver.graph[1][2]['weight'] = 1

m_map = {
    0: (1, 0),
    1: (1, 0, -1),
    2: (0,)
}
print(delta_contribution(quiver, m_map))
```
**Output:**
```
-3/2
```

---

### `generate_fluxes`

Generates Weyl-ordered magnetic flux vectors constrained by a maximum cutoff limit.

**Physical Description**

The monopole summation over the weight lattice is truncated for numerical evaluation. To avoid double-counting equivalent sectors in the presence of Weyl symmetry, the generated flux configurations $m = (m_1, \dots, m_r)$ are strictly ordered:

$$ m_1 \geq m_2 \geq \dots \geq m_r \quad \text{with} \quad |m_i| \leq m_{\text{limit}} $$

**Arguments:**
- `rank` (`int`): The rank $r$ of the corresponding gauge node.
- `max_flux` (`int`): The absolute truncation bound $m_{\text{limit}}$.

**Example Usage:**
```python
from mqtools.hilbert_series.branches.coulomb.utils import generate_fluxes

print(list(generate_fluxes(rank=2, max_flux=1)))
```
**Output:**
```
[(1, 1), (1, 0), (1, -1), (0, 0), (0, -1), (-1, -1)]
```

---

### `mixing_dim_2x`

Computes the 2x rescaled mixing dimension contribution from a bifundamental hypermultiplet.

**Physical Description**

In local computations for dynamic programming evaluation, fractional exponents are avoided by universally rescaling the dimension by a factor of 2. The bifundamental mixing dimension between unitary nodes $u$ and $v$ is given by:

$$ 2 \Delta_{uv} = w_{uv} \sum_{i,j} |m_{u,i} - m_{v,j}| $$

**Arguments:**
- `m_u` (`tuple`): The integer magnetic flux at node $u$.
- `m_v` (`tuple`): The integer magnetic flux at node $v$.
- `edge_weight` (`int`): The multiplicity (number of edges) $w_{uv}$ between $u$ and $v$.

**Example Usage:**
```python
from mqtools.hilbert_series.branches.coulomb.utils import mixing_dim_2x

m_u = (1, 0)
m_v = (0, -1)
print(mixing_dim_2x(m_u, m_v, edge_weight=1))
```
**Output:**
```
4
```

---

### `prefactor_series_2x`

Generates the Taylor expansion of the Casimir prefactor $P(t, m)$ rescaled in terms of $t^2$.

**Physical Description**

To interface with the $2\Delta(m)$ dimension rescaling, the Casimir invariant $P(t, m)$ must be evaluated dynamically in terms of the $t^2$ parameterization. This algorithm isolates the unbroken gauge group contribution and constructs the respective series truncated at $k = \text{order}_{2x}$:

$$ P(t^2, m) = \sum_{k=0}^{\lfloor \text{order}_{2x}/2 \rfloor} c_{2k} (t^2)^{2k} $$

**Arguments:**
- `m_vec` (`tuple`): The magnetic fluxes defining the residual unbroken subgroup.
- `order_2x` (`int`): The maximum truncation order in terms of the $t^2$ expansion.
- `algebra` (`str`): The gauge algebra. Defaults to `"U"`.
- `N` (`int`, optional): The fundamental dimension for SO algebras. Defaults to `None`.

**Example Usage:**
```python
from mqtools.hilbert_series.branches.coulomb.utils import prefactor_series_2x

print(dict(prefactor_series_2x(m_vec=(1, 1, 0), order_2x=10, algebra="U")))
```
**Output:**
```
{0: 1, 2: 2, 4: 4, 6: 6, 8: 9, 10: 12}
```

---

### `local_monopole_dim_2x`

Evaluates the localized monopole conformal dimension contribution isolated to a specific gauge node `node_idx`, rescaled by 2.

**Physical Description**

This function localizes $\Delta(m)$ strictly to the terms structurally tied to node $u$, evaluating the negative vector contribution directly on the positive roots $\Phi^+_u$ and compiling the hypermultiplet contributions intersecting the node from adjacent flavors and self-loops:

$$ 2\Delta_u(m) = 2 \Delta_{\text{hyper}, u}(m) - 2 \Delta_{\text{vector}, u}(m) $$

**Arguments:**
- `quiver` (`Quiver`): The Quiver object defining the gauge theory structure.
- `node_idx` (`int`): The integer index of the target gauge node.
- `m_vec` (`tuple`): The tuple of integers representing the magnetic flux at node `node_idx`.
- `flavor_map` (`dict`): The dictionary mapping adjacent node indices to flavor configurations.

**Example Usage:**
```python
from mqtools.quiver import Quiver
from mqtools.core import QuiverNode
from mqtools.hilbert_series.branches.coulomb.utils import local_monopole_dim_2x

node_list = [
    QuiverNode(rank=2, algebra="U"),
    QuiverNode(rank=3, algebra="U"),
    QuiverNode(rank=1, algebra="U")
]
quiver = Quiver(node_list, [(0, 1), (1, 2)])

print(local_monopole_dim_2x(quiver, node_idx=0, m_vec=(1, 0), flavor_map={}))
```
**Output:**
```
-2
```

---

### `estimate_hs_complexity`

Estimates if the Coulomb branch Hilbert series computation will deploy the depth-first search (DFS) algorithm or the dynamic programming (DP) algorithm.

**Physical Description**

The choice of evaluation algorithm is structurally tied to the graph topology. By analyzing the maximum graph width constraint and traversing the total state parameter space limit, this function resolves the computational bounds enforcing either DFS (memory-efficient but computationally intensive) or DP (fast but memory-bounded) protocols.

**Arguments:**
- `quiver` (`Quiver`): The target quiver.
- `max_flux` (`int`): The imposed flux limit. Defaults to `10`.
- `force_dfs` (`bool`): Forces the deployment of DFS evaluation. Defaults to `False`.
- `decoupling_node` (`int` or `bool`, optional): Parameterizes the U(1) decoupled fixing node. Defaults to `None`.
- `dp_width_threshold` (`int`): Graph width limit triggering DP. Defaults to `5`.
- `dp_state_threshold` (`int`): Maximum memory state count limit triggering DP. Defaults to `1000000`.

**Example Usage:**
```python
from mqtools.quiver import Quiver
from mqtools.core import QuiverNode
from mqtools.hilbert_series.branches.coulomb.utils import estimate_hs_complexity

node_list = [
    QuiverNode(rank=2, algebra="U"),
    QuiverNode(rank=3, algebra="U"),
    QuiverNode(rank=1, algebra="U")
]
quiver = Quiver(node_list, [(0, 1), (1, 2)])
print(estimate_hs_complexity(quiver, max_flux=2, dp_state_threshold=10))
```
**Output:**
```
True
```

---

### `get_best_cut_vertex`

Identifies the optimal gauge node for articulation to dynamically factorize the Coulomb branch.

**Physical Description**

For generic star-shaped or dynamically reducible topologies, separating the graph at a specific node $u_{cut}$ systematically decomposes the partition function summation:

$$ HS(t) = \sum_{m} \prod_{k} Z_{\text{branch}_k}(t, m) $$

This function isolates the cut-vertex that maximizes disjoint component sub-quivers upon removal, thereby strictly minimizing evaluation bounds.

**Arguments:**
- `quiver` (`Quiver`): The Quiver object to analyze.

**Example Usage:**
```python
from mqtools.quiver import Quiver
from mqtools.core import QuiverNode
from mqtools.hilbert_series.branches.coulomb.utils import get_best_cut_vertex

star_node_list = [
    QuiverNode(rank=2), 
    QuiverNode(rank=1), 
    QuiverNode(rank=1), 
    QuiverNode(rank=1)
]
star_q = Quiver(star_node_list, [(0, 1), (0, 2), (0, 3)])
print(get_best_cut_vertex(star_q))
```
**Output:**
```
0
```

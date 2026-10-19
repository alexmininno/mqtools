# `mqtools.hilbert_series.branches.coulomb.core`

**Required Modules:** `mqtools.hilbert_series.branches.coulomb.core`, `mqtools.core`, `mqtools.quiver`
These modules provide the foundational data structures for quivers (`mqtools.core`, `mqtools.quiver`), the algorithms for evaluating conformal dimensions and classical factors (`mqtools.hilbert_series.branches.coulomb.utils`, `mqtools.hilbert_series.branches.coulomb.numba_compute`), and symmetry analysis utilities for wreathed series (`mqtools.analysis`).

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `hilbert_series_coulomb_branch`

Computes the unrefined and refined Coulomb branch Hilbert series of a 3d $\mathcal{N}=4$ quiver gauge theory by explicitly expanding the monopole formula. *(Note: `hilbert_series_coulomb` is retained as a backward-compatibility alias).* The algorithm evaluates the graph width of the quiver and dynamically selects either a Depth-First Search (DFS) or a Dynamic Programming (DP) approach to compute the series coefficients. For orthosymplectic quivers, it separates the evaluation into integer and half-integer GNO charge sectors.

The Coulomb branch Hilbert series is defined as
\begin{equation}
    H_C(t) = \sum_{m} t^{\Delta(m)} P(m, t) \, ,
\end{equation}
where the summation extends over the magnetic fluxes $m_v$ associated with each gauge node $v$. For a given configuration of fluxes, the conformal dimension $\Delta(m)$ is given by
\begin{equation}
    \Delta(m) = \frac{1}{2} \sum_{u, v} A_{uv} \sum_{i=1}^{r_u} \sum_{j=1}^{r_v} |m_{u,i} - m_{v,j}| - \sum_{v} \sum_{i < j}^{r_v} |m_{v,i} - m_{v,j}| \, ,
\end{equation}
where $r_v$ is the rank of the gauge group at node $v$, and $A_{uv}$ is the adjacency matrix recording the number of bifundamental hypermultiplets between nodes $u$ and $v$. The classical factor $P(m, t)$ is the product of the Casimir invariants of the residual gauge symmetry preserving the flux configuration $m$. For orthosymplectic quivers, the sum over fluxes incorporates the rank shift $\epsilon_v \in \{0, 1\}$ associated with $\text{SO}(2r_v + \epsilon_v)$ groups.

**Arguments:**
- `quiver` (`Quiver`): The quiver diagram object.
- `order` (`int | float | None`, optional): The maximum order of the $t$ expansion. Defaults to `10`.
- `refined` (`bool`, optional): If True, retains global symmetry (topological) fugacities. Defaults to `False`.
- `as_list` (`bool`, optional): If True, returns a list of coefficients. If False, returns a sympy expression. Defaults to `False`.
- `max_flux` (`int | None`, optional): The maximum flux value to truncate the infinite sum. Defaults to `order`.
- `decoupling_node` (`int | bool | None`, optional): Whether to apply $\text{U}(1)$ gauge fixing. Automatically determined if None.
- `double_charge` (`bool`, optional): Internal flag for doubling charges. Defaults to `False`.
- `max_mem_gb` (`float`, optional): Maximum memory in GB allowed for the DP state space (`0.0` disables the cap). Defaults to `0.0`.
- `dp_width_threshold` (`int`, optional): Max dependency width before switching to DFS. Defaults to `5`.
- `dp_state_threshold` (`int`, optional): Max expected DP states before switching to DFS. Defaults to `1000000`.
- `num_cpus` (`int`, optional): Number of CPU threads to use for parallel Numba execution. Defaults to `1`.
- `force_dfs` (`bool`, optional): If True, forces the use of the DFS algorithm. Defaults to `False`.

**Example Usage:**
```python
from mqtools.core import QuiverNode
from mqtools.quiver import Quiver
from mqtools.hilbert_series.branches.coulomb.core import (
    hilbert_series_coulomb_branch,
)

nodes = [
    QuiverNode(rank=1, is_flavor=False, algebra="U"),
    QuiverNode(rank=2, is_flavor=True, algebra="U"),
]
edges = [(0, 1)]
Q = Quiver(nodes, edges)

hs_coulomb = hilbert_series_coulomb_branch(Q, order=4, as_list=False)
print(hs_coulomb)
```
Output:
```
9*t**4 + 7*t**3 + 5*t**2 + 3*t + 1
```

### `hilbert_series_coulomb_branch_wreathed`

Computes the wreathed Coulomb branch Hilbert series for a 3d $\mathcal{N}=4$ quiver gauge theory admitting a discrete global symmetry $\Gamma$. *(Note: `hilbert_series_wreathed_coulomb` and `hilbert_series_coulomb_wreathed` are retained as backward-compatibility aliases).* The symmetry group acts by permuting the gauge nodes and their corresponding magnetic fluxes.

The wreathed Coulomb branch Hilbert series is given by the discrete gauging average
\begin{equation}
    H_{C}^{\Gamma}(t) = \frac{1}{|\Gamma|} \sum_{g \in \Gamma} H_C(g, t) \, ,
\end{equation}
where $H_C(g, t)$ is the Coulomb branch Hilbert series twisted by the group element $g \in \Gamma$. The twisted series restricts the flux summation to configurations that are invariant under the permutation $g$, identifying the variables associated with the gauge nodes in the same cycle of $g$. The topological fugacities are correspondingly transformed according to the action of $g$.

**Arguments:**
- `quiver` (`Quiver`): The quiver diagram object.
- `order` (`int | float | None`, optional): The maximum order of the $t$ expansion. Defaults to `10`.
- `refined` (`bool`, optional): If True, retains global symmetry fugacities. Defaults to `False`.
- `as_list` (`bool`, optional): If True, returns a list of coefficients. If False, returns a sympy expression. Defaults to `False`.
- `group` (`str | list | None`, optional): The explicit group elements (permutations) to average over. Defaults to `None`.
- `generators` (`list | None`, optional): Group generators to construct the group if not provided. Defaults to `None`.
- `max_flux` (`int | None`, optional): The maximum flux value. Defaults to `order`.
- `decoupling_node` (`int | bool | None`, optional): Whether to apply $\text{U}(1)$ gauge fixing. Automatically determined if None.
- `double_charge` (`bool`, optional): Internal flag for doubling charges. Defaults to `False`.
- `max_mem_gb` (`float`, optional): Maximum memory in GB allowed for the DP state space (`0.0` disables the cap). Defaults to `0.0`.
- `dp_width_threshold` (`int`, optional): Max dependency width before switching to DFS. Defaults to `5`.
- `dp_state_threshold` (`int`, optional): Max expected DP states before switching to DFS. Defaults to `1000000`.
- `num_cpus` (`int`, optional): Number of CPU threads to use for parallel execution. Defaults to `1`.
- `force_dfs` (`bool`, optional): If True, forces the use of the DFS algorithm. Defaults to `False`.

**Example Usage:**
```python
from mqtools.core import QuiverNode
from mqtools.quiver import Quiver
from mqtools.hilbert_series.branches.coulomb.core import (
    hilbert_series_coulomb_branch_wreathed,
)

nodes_A2 = [
    QuiverNode(rank=1, is_flavor=False, algebra="U"),
    QuiverNode(rank=1, is_flavor=False, algebra="U"),
    QuiverNode(rank=1, is_flavor=True, algebra="U"),
    QuiverNode(rank=1, is_flavor=True, algebra="U"),
]
edges_A2 = [(0, 1), (0, 2), (1, 3)]
Q_A2 = Quiver(nodes_A2, edges_A2)

hs_wreathed = hilbert_series_coulomb_branch_wreathed(
    Q_A2, order=4, as_list=False
)
print(hs_wreathed)
```
Output:
```
65*t**4 + 30*t**3 + 15*t**2 + 3*t + 1
```

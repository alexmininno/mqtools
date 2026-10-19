# Module: `mqtools.hilbert_series.branches.higgs.core`

**Required Modules:** `mqtools.hilbert_series.branches.higgs.core`, `mqtools.core`, `mqtools.quiver`
The `evaluation` module implements the character integration routines and the variable elimination scheme required to execute the dynamic programming calculation.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `hilbert_series_higgs_branch`

This function evaluates the Higgs branch Hilbert series of a quiver gauge theory by computing the plethystic exponential of the hypermultiplet generators, subtracting the vector multiplet characters, and integrating out the gauge group parameters using the Haar measure. *(Note: `hilbert_series_higgs` is retained as a backward-compatibility alias).* To control computational complexity, the integration proceeds via variable elimination. It sequentially selects a gauge node, evaluates the integrals over its gauge fugacities (e.g., $x_v$, $y_{v,i}$), and propagates the resulting polynomial to adjacent nodes, preventing the accumulation of large intermediate algebraic expressions.

Setting `refined=False` evaluates flavor fugacities to 1, while `refined=True` preserves the dependence on the global symmetry representations. For a quiver with gauge nodes $V_{\text{gauge}}$, flavor nodes $V_{\text{flavor}}$, and edges $E$, the calculation evaluates the contour integral over the gauge fugacities $z_{v} \in \{x_v\} \cup \{y_{v,i}\}$:

$$
\text{HS}_{\text{HB}}(t) = \left[ \prod_{v \in V_{\text{gauge}}} \oint d\mu(G_v) \right] \text{PE} \left[ \sum_{e=(u,v) \in E} t \, \chi_{e}^{\text{hyper}}(z_u, z_v) - \sum_{v \in V_{\text{gauge}}} t^2 \, \chi_v^{\text{adj}}(z_v) \right]
$$

where $\chi_{e}^{\text{hyper}}$ is the character of the bifundamental matter content associated to the edge $e$, and $\chi_v^{\text{adj}}$ is the adjoint character of the gauge group $G_v$ at node $v$. The integration measure $d\mu(G_v)$ is the Weyl-invariant Haar measure.

**Arguments:**
- `quiver` (Quiver): The quiver diagram object.
- `order` (int): The maximum order of the $t$ expansion. Defaults to `10`.
- `refined` (bool): If True, retains global symmetry fugacities (flavor parameters). If False, evaluates them to 1. Defaults to `False`.
- `as_list` (bool): If True, returns a list of coefficients per $t^n$. Defaults to `False`.
- `max_mem_gb` (float): Minimum free memory required to continue computation, in GB. Defaults to `0.0`.
- `max_terms` (int): Maximum number of terms allowed in PolySeries structures to prevent memory exhaustion. Defaults to `10_000_000`.
- `verbose` (bool): If True, logs progress. Defaults to `False`.
- `slansky` (bool): If True, uses Slansky numbering convention for flavor Dynkin labels. Defaults to `False`.

**Example Usage:**
```python
from mqtools.core import QuiverNode
from mqtools.quiver import Quiver
from mqtools.hilbert_series.branches.higgs.core import (
    hilbert_series_higgs_branch,
)

# Define a quiver with an SU(2) gauge node and an SU(4) global flavor node
nodes = [
    QuiverNode(rank=2, algebra="SU", is_flavor=False),
    QuiverNode(rank=4, algebra="U", is_flavor=True),
]
edges = [(0, 1)]
q = Quiver(nodes, edges)

# Compute the unrefined Higgs branch Hilbert series up to order t^4
res_expr = hilbert_series_higgs_branch(q, order=4, refined=False, as_list=False)
print("Unrefined HS:", res_expr)
```

**Output:**
```text
Unrefined HS: 8918*t**4 + 1925*t**3 + 300*t**2 + 28*t + 1
```

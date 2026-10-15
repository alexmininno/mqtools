# `mqtools.hilbert_series.core`

**Required Modules:** `mqtools.hilbert_series.core`, `mqtools.core`, `mqtools.quiver`

This module defines the top-level `hilbert_series` dispatcher, which evaluates the Coulomb branch Hilbert series ($\text{HS}_{\mathcal{C}}$), the Higgs branch Hilbert series ($\text{HS}_{\mathcal{H}}$), or both moduli space branches simultaneously for a $3\text{d}$ $\mathcal{N}=4$ quiver gauge theory $\mathcal{Q}$. It also provides `_CallableHilbertSeriesModule` so that `mqtools.hilbert_series` can be invoked directly as a function while retaining submodule attribute access.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `hilbert_series`

Dispatches the evaluation of the moduli space Hilbert series for a $3\text{d}$ $\mathcal{N}=4$ quiver gauge theory $\mathcal{Q}$ according to `branch`:

1. **Coulomb branch** (`branch="coulomb"` or `"cb"`): Evaluates the monopole formula
\begin{equation}
    \text{HS}_{\mathcal{C}}(t, z) = \sum_{\vec{m}} t^{2\Delta(\vec{m})} z^{\vec{J}(\vec{m})} P_{\text{G}}(\vec{m}; t) \, ,
\end{equation}
via `hilbert_series_coulomb_branch` when `group` and `generators` are `None`, or evaluates the discrete wreathing orbifold projection $\mathcal{C}(\mathcal{Q})/\Gamma$ via `hilbert_series_coulomb_branch_wreathed` when `group` or `generators` is specified.
2. **Higgs branch** (`branch="higgs"` or `"hb"`): Evaluates the Molien--Weyl plethystic integral over the hypermultiplet and vector multiplet characters via `hilbert_series_higgs_branch`.
3. **Both branches** (`branch="both"` or `"all"`): Evaluates and returns the ordered pair $(\text{HS}_{\mathcal{C}}, \text{HS}_{\mathcal{H}})$.

**Arguments:**
- `quiver` (`Quiver`): The quiver graph $\mathcal{Q}$ of the gauge theory.
- `branch` (`str`, optional): Target moduli space branch selector: `"coulomb"` (or `"cb"`), `"higgs"` (or `"hb"`), or `"both"` (or `"all"`). Case-insensitive. Defaults to `"coulomb"`.
- `order` (`int | float | None`, optional): Maximum truncation degree in the grading variable $t$. Defaults to `10`.
- `refined` (`bool`, optional): If True, retains topological fugacities $z_i$ on the Coulomb branch or flavor fugacities on the Higgs branch. Defaults to `False`.
- `as_list` (`bool`, optional): If True, returns the unrefined expansion coefficients as a dense list instead of a `sympy.Expr`. Defaults to `False`.
- `group` (`str | list | None`, optional): Discrete wreathing group identifier or list of permutation generators for wreathed Coulomb branch evaluations. Defaults to `None`.
- `generators` (`list | None`, optional): Explicit permutation generators for the discrete wreathing group $\Gamma$. Defaults to `None`.
- `max_flux` (`int | None`, optional): Explicit upper bound $M$ on the magnetic lattice truncation $[-M, M]^{r_i}$ on the Coulomb branch. Defaults to `None`.
- `decoupling_node` (`int | bool | None`, optional): Node index (or boolean selector) at which the overall $\text{U}(1)$ gauge factor is decoupled on the Coulomb branch. Defaults to `None`.
- `double_charge` (`bool`, optional): If True, rescales the monopole R-charge grading $t \to t^2$ so half-integer conformal dimensions map to integer powers. Defaults to `False`.
- `max_mem_gb` (`float`, optional): Maximum memory allocation cap in gigabytes for dynamic programming states or `PolySeries` caches (`0.0` disables the cap). Defaults to `0.0`.
- `dp_width_threshold` (`int`, optional): Maximum cutwidth threshold below which dynamic programming is selected over depth-first search on the Coulomb branch. Defaults to `5`.
- `dp_state_threshold` (`int`, optional): Maximum estimated state-space cardinality for dynamic programming on the Coulomb branch. Defaults to `1000000`.
- `num_cpus` (`int`, optional): Number of parallel worker threads for Numba DFS kernels. Defaults to `1`.
- `force_dfs` (`bool`, optional): If True, bypasses dynamic programming and forces depth-first search on the Coulomb branch. Defaults to `False`.
- `max_terms` (`int`, optional): Maximum intermediate term count allowed during Higgs branch `PolySeries` expansion. Defaults to `10_000_000`.
- `verbose` (`bool`, optional): If True, prints intermediate integration progress on the Higgs branch. Defaults to `False`.
- `slansky` (`bool`, optional): If True, orders flavor Dynkin labels in the Slansky convention on the Higgs branch. Defaults to `False`.
- `**kwargs`: Additional keyword arguments forwarded to the underlying branch evaluator.

**Example Usage:**
```python
import mqtools
from mqtools import Quiver, QuiverNode, hilbert_series

nodes = [
    QuiverNode(rank=1, is_flavor=False, algebra="U"),
    QuiverNode(rank=2, is_flavor=True, algebra="U"),
]
q = Quiver(nodes, [(0, 1)])

hs_cb, hs_hb = hilbert_series(q, branch="both", order=4)
print("Coulomb branch HS:", hs_cb)
print("Higgs branch HS:", hs_hb)
```
Output:
```text
Coulomb branch HS: 9*t**4 + 7*t**3 + 5*t**2 + 3*t + 1
Higgs branch HS: 9*t**4 + 7*t**3 + 5*t**2 + 3*t + 1
```

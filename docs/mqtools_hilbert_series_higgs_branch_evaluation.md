# Higgs Branch Evaluation

**Required Modules:** `mqtools.hilbert_series.branches.higgs.evaluation`, `mqtools.core`, `mqtools.quiver`, `sympy`
- `mqtools.hilbert_series.utils.plethystics`: Provides the `PolySeries` implementation for polynomial ring arithmetic and plethystic exponentials.
- `mqtools.hilbert_series.algebra.characters`: Computes the characters of fundamental, bifundamental, and adjoint representations, along with Haar measure integration.
- `mqtools.hilbert_series.branches.higgs.utils`: Supplies the utility structures for dynkin label extraction and polynomial residual extraction.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `_evaluate_hs_higgs`

Evaluates the Higgs branch Hilbert series of a quiver gauge theory via the Molien--Weyl integral. The function assigns fugacities to the gauge and flavor representations, isolating the abelian components for decoupling. Edges correspond to matter transforming in bifundamental or fundamental representations, while nodes dictate gauge vector multiplet contributions and Haar measures. The character for every multiplet is constructed from the specified algebra and rank, and the plethystic exponential evaluates the symmetric products up to a specified order in the highest weight fugacities. The un-gauging proceeds by projecting onto the gauge singlets via variable integration over the respective Haar measures.

The function `_evaluate_hs_higgs` computes the Molien--Weyl integral over the gauge group $G = \prod_{v \in V_{\text{gauge}}} G_v$, where $V_{\text{gauge}}$ are the gauge nodes, and $V_{\text{flavor}}$ are the flavor nodes. Using the low-level variables $x_v$ for the $\text{U}(1)$ factors and $y_{v, i}$ for the non-abelian roots, the Hilbert series is given by:

$$
\mathrm{HS}(t, \boldsymbol{y}) = \left[ \prod_{v \in V_{\text{gauge}}} \oint d\mu_{G_v}(\boldsymbol{x}_v, \boldsymbol{y}_v) \right] \text{PE} \left[ \sum_{u, v} A_{u, v} f_{\text{hyper}}^{(u, v)}(t, \boldsymbol{x}, \boldsymbol{y}) - \sum_{v \in V_{\text{gauge}}} f_{\text{vector}}^{(v)}(t, \boldsymbol{x}_v, \boldsymbol{y}_v) \right]
$$

where the hypermultiplet character $f_{\text{hyper}}^{(u, v)}$ for an edge $e = (u,v)$ with multiplicity $A_{u, v}$ between unitary groups evaluates to:
$$
f_{\text{hyper}}^{(u, v)}(t, \boldsymbol{x}, \boldsymbol{y}) = t \left( \frac{x_v}{x_u} \chi_{\text{fund}}^{G_u}(\boldsymbol{y}_u) \chi_{\text{antifund}}^{G_v}(\boldsymbol{y}_v) + \frac{x_u}{x_v} \chi_{\text{antifund}}^{G_u}(\boldsymbol{y}_u) \chi_{\text{fund}}^{G_v}(\boldsymbol{y}_v) \right)
$$

For SO/USp gauge nodes, the edge character takes the form:
$$
f_{\text{hyper}}^{(u, v)}(t, \boldsymbol{x}, \boldsymbol{y}) = t \left( x_u x_v \chi_{\text{fund}}^{G_u}(\boldsymbol{y}_u) \chi_{\text{fund}}^{G_v}(\boldsymbol{y}_v) \right)
$$

The vector multiplet character subtracts the adjoint representation of the gauge nodes:
$$
f_{\text{vector}}^{(v)}(t, \boldsymbol{x}_v, \boldsymbol{y}_v) = t^2 \chi_{\text{adj}}^{G_v}(\boldsymbol{x}_v, \boldsymbol{y}_v)
$$

and the Haar measure $d\mu_{G_v}$ incorporates the Weyl integration for each gauge algebra.

**Arguments:**
- `quiver` (`Quiver`): The quiver gauge theory.
- `order` (`int`): The polynomial expansion order. Defaults to `10`.
- `mem_limit` (`float`): Memory limit for Plethystic expansion. Defaults to `0.0`.
- `max_terms` (`int`): Maximum terms to keep in the polynomial series. Defaults to `10_000_000`.
- `refined` (`bool`): Whether to keep the flavor fugacities unrefined. Defaults to `True`.
- `as_list` (`bool`): Whether to return the series as a list of coefficients. Defaults to `False`.
- `verbose` (`bool`): Whether to print progress. Defaults to `False`.

**Example Usage:**
```python
import sympy as sp
from mqtools.core import QuiverNode
from mqtools.quiver import Quiver
from mqtools.hilbert_series.branches.higgs.evaluation import _evaluate_hs_higgs

# Ensure Required Modules are initialized 
# (mqtools.hilbert_series.utils.plethystics, mqtools.hilbert_series.algebra.characters)
# These are loaded internally by _evaluate_hs_higgs.

nodes = [
    QuiverNode(rank=2, algebra="SU", is_flavor=False, epsilon=0),
    QuiverNode(rank=4, algebra="U", is_flavor=True, epsilon=0)
]
q = Quiver(nodes, [(0, 1)])

# Compute unrefined and refined series
hs_unrefined = _evaluate_hs_higgs(q, order=3, refined=False)
hs_refined = _evaluate_hs_higgs(q, order=2, refined=True)

print(f"Unrefined HS: {hs_unrefined}")
print(f"Refined HS: {hs_refined}")
```

**Output:**
```text
Unrefined HS: 1925*t**3 + 300*t**2 + 28*t + 1
Refined HS: t**2*(yf1_1**4/yf1_2**2 + yf1_1**3/(yf1_3*yf1_4) + yf1_1**3*yf1_3/(yf1_2*yf1_4) + yf1_1**3*yf1_4/(yf1_2*yf1_3) + yf1_1**3/(yf1_2*yf1_3*yf1_4) + yf1_1**3*yf1_3*yf1_4/yf1_2**2 + yf1_1**3*yf1_3/(yf1_2**2*yf1_4) + yf1_1**3*yf1_4/(yf1_2**2*yf1_3) + yf1_1**3*yf1_3*yf1_4/yf1_2**3 + yf1_1**2*yf1_2**2/(yf1_3**2*yf1_4**2) + yf1_1**2*yf1_2/yf1_4**2 + yf1_1**2*yf1_2/yf1_3**2 + yf1_1**2*yf1_2/(yf1_3**2*yf1_4**2) + yf1_1**2*yf1_3**2/yf1_4**2 + 2*yf1_1**2 + 2*yf1_1**2/yf1_4**2 + yf1_1**2*yf1_4**2/yf1_3**2 + 2*yf1_1**2/yf1_3**2 + yf1_1**2/(yf1_3**2*yf1_4**2) + yf1_1**2*yf1_3**2/yf1_2 + yf1_1**2*yf1_3**2/(yf1_2*yf1_4**2) + yf1_1**2*yf1_4**2/yf1_2 + 5*yf1_1**2/yf1_2 + yf1_1**2/(yf1_2*yf1_4**2) + yf1_1**2*yf1_4**2/(yf1_2*yf1_3**2) + yf1_1**2/(yf1_2*yf1_3**2) + yf1_1**2*yf1_3**2*yf1_4**2/yf1_2**2 + 2*yf1_1**2*yf1_3**2/yf1_2**2 + yf1_1**2*yf1_3**2/(yf1_2**2*yf1_4**2) + 2*yf1_1**2*yf1_4**2/yf1_2**2 + 2*yf1_1**2/yf1_2**2 + yf1_1**2*yf1_4**2/(yf1_2**2*yf1_3**2) + yf1_1**2*yf1_3**2*yf1_4**2/yf1_2**3 + yf1_1**2*yf1_3**2/yf1_2**3 + yf1_1**2*yf1_4**2/yf1_2**3 + yf1_1**2*yf1_3**2*yf1_4**2/yf1_2**4 + yf1_1*yf1_2**2/(yf1_3*yf1_4) + yf1_1*yf1_2**2/(yf1_3*yf1_4**3) + yf1_1*yf1_2**2/(yf1_3**3*yf1_4) + yf1_1*yf1_2*yf1_3/yf1_4 + yf1_1*yf1_2*yf1_3/yf1_4**3 + yf1_1*yf1_2*yf1_4/yf1_3 + 5*yf1_1*yf1_2/(yf1_3*yf1_4) + yf1_1*yf1_2/(yf1_3*yf1_4**3) + yf1_1*yf1_2*yf1_4/yf1_3**3 + yf1_1*yf1_2/(yf1_3**3*yf1_4) + yf1_1*yf1_3*yf1_4 + 5*yf1_1*yf1_3/yf1_4 + yf1_1*yf1_3/yf1_4**3 + 5*yf1_1*yf1_4/yf1_3 + 5*yf1_1/(yf1_3*yf1_4) + yf1_1*yf1_4/yf1_3**3 + yf1_1*yf1_3**3/(yf1_2*yf1_4) + 5*yf1_1*yf1_3*yf1_4/yf1_2 + 5*yf1_1*yf1_3/(yf1_2*yf1_4) + yf1_1*yf1_4**3/(yf1_2*yf1_3) + 5*yf1_1*yf1_4/(yf1_2*yf1_3) + yf1_1/(yf1_2*yf1_3*yf1_4) + yf1_1*yf1_3**3*yf1_4/yf1_2**2 + yf1_1*yf1_3**3/(yf1_2**2*yf1_4) + yf1_1*yf1_3*yf1_4**3/yf1_2**2 + 5*yf1_1*yf1_3*yf1_4/yf1_2**2 + yf1_1*yf1_3/(yf1_2**2*yf1_4) + yf1_1*yf1_4**3/(yf1_2**2*yf1_3) + yf1_1*yf1_4/(yf1_2**2*yf1_3) + yf1_1*yf1_3**3*yf1_4/yf1_2**3 + yf1_1*yf1_3*yf1_4**3/yf1_2**3 + yf1_1*yf1_3*yf1_4/yf1_2**3 + yf1_2**3/(yf1_3**2*yf1_4**2) + yf1_2**2 + 2*yf1_2**2/yf1_4**2 + yf1_2**2/yf1_4**4 + 2*yf1_2**2/yf1_3**2 + 2*yf1_2**2/(yf1_3**2*yf1_4**2) + yf1_2**2/yf1_3**4 + yf1_2*yf1_3**2/yf1_4**2 + 5*yf1_2 + 5*yf1_2/yf1_4**2 + yf1_2*yf1_4**2/yf1_3**2 + 5*yf1_2/yf1_3**2 + yf1_2/(yf1_3**2*yf1_4**2) + 2*yf1_3**2 + 2*yf1_3**2/yf1_4**2 + 2*yf1_4**2 + 12 + 2/yf1_4**2 + 2*yf1_4**2/yf1_3**2 + 2/yf1_3**2 + yf1_3**2*yf1_4**2/yf1_2 + 5*yf1_3**2/yf1_2 + yf1_3**2/(yf1_2*yf1_4**2) + 5*yf1_4**2/yf1_2 + 5/yf1_2 + yf1_4**2/(yf1_2*yf1_3**2) + yf1_3**4/yf1_2**2 + 2*yf1_3**2*yf1_4**2/yf1_2**2 + 2*yf1_3**2/yf1_2**2 + yf1_4**4/yf1_2**2 + 2*yf1_4**2/yf1_2**2 + yf1_2**(-2) + yf1_3**2*yf1_4**2/yf1_2**3 + yf1_2**3/(yf1_1*yf1_3*yf1_4) + yf1_2**3/(yf1_1*yf1_3*yf1_4**3) + yf1_2**3/(yf1_1*yf1_3**3*yf1_4) + yf1_2**2*yf1_3/(yf1_1*yf1_4) + yf1_2**2*yf1_3/(yf1_1*yf1_4**3) + yf1_2**2*yf1_4/(yf1_1*yf1_3) + 5*yf1_2**2/(yf1_1*yf1_3*yf1_4) + yf1_2**2/(yf1_1*yf1_3*yf1_4**3) + yf1_2**2*yf1_4/(yf1_1*yf1_3**3) + yf1_2**2/(yf1_1*yf1_3**3*yf1_4) + yf1_2*yf1_3*yf1_4/yf1_1 + 5*yf1_2*yf1_3/(yf1_1*yf1_4) + yf1_2*yf1_3/(yf1_1*yf1_4**3) + 5*yf1_2*yf1_4/(yf1_1*yf1_3) + 5*yf1_2/(yf1_1*yf1_3*yf1_4) + yf1_2*yf1_4/(yf1_1*yf1_3**3) + yf1_3**3/(yf1_1*yf1_4) + 5*yf1_3*yf1_4/yf1_1 + 5*yf1_3/(yf1_1*yf1_4) + yf1_4**3/(yf1_1*yf1_3) + 5*yf1_4/(yf1_1*yf1_3) + 1/(yf1_1*yf1_3*yf1_4) + yf1_3**3*yf1_4/(yf1_1*yf1_2) + yf1_3**3/(yf1_1*yf1_2*yf1_4) + yf1_3*yf1_4**3/(yf1_1*yf1_2) + 5*yf1_3*yf1_4/(yf1_1*yf1_2) + yf1_3/(yf1_1*yf1_2*yf1_4) + yf1_4**3/(yf1_1*yf1_2*yf1_3) + yf1_4/(yf1_1*yf1_2*yf1_3) + yf1_3**3*yf1_4/(yf1_1*yf1_2**2) + yf1_3*yf1_4**3/(yf1_1*yf1_2**2) + yf1_3*yf1_4/(yf1_1*yf1_2**2) + yf1_2**4/(yf1_1**2*yf1_3**2*yf1_4**2) + yf1_2**3/(yf1_1**2*yf1_4**2) + yf1_2**3/(yf1_1**2*yf1_3**2) + yf1_2**3/(yf1_1**2*yf1_3**2*yf1_4**2) + yf1_2**2*yf1_3**2/(yf1_1**2*yf1_4**2) + 2*yf1_2**2/yf1_1**2 + 2*yf1_2**2/(yf1_1**2*yf1_4**2) + yf1_2**2*yf1_4**2/(yf1_1**2*yf1_3**2) + 2*yf1_2**2/(yf1_1**2*yf1_3**2) + yf1_2**2/(yf1_1**2*yf1_3**2*yf1_4**2) + yf1_2*yf1_3**2/yf1_1**2 + yf1_2*yf1_3**2/(yf1_1**2*yf1_4**2) + yf1_2*yf1_4**2/yf1_1**2 + 5*yf1_2/yf1_1**2 + yf1_2/(yf1_1**2*yf1_4**2) + yf1_2*yf1_4**2/(yf1_1**2*yf1_3**2) + yf1_2/(yf1_1**2*yf1_3**2) + yf1_3**2*yf1_4**2/yf1_1**2 + 2*yf1_3**2/yf1_1**2 + yf1_3**2/(yf1_1**2*yf1_4**2) + 2*yf1_4**2/yf1_1**2 + 2/yf1_1**2 + yf1_4**2/(yf1_1**2*yf1_3**2) + yf1_3**2*yf1_4**2/(yf1_1**2*yf1_2) + yf1_3**2/(yf1_1**2*yf1_2) + yf1_4**2/(yf1_1**2*yf1_2) + yf1_3**2*yf1_4**2/(yf1_1**2*yf1_2**2) + yf1_2**3/(yf1_1**3*yf1_3*yf1_4) + yf1_2**2*yf1_3/(yf1_1**3*yf1_4) + yf1_2**2*yf1_4/(yf1_1**3*yf1_3) + yf1_2**2/(yf1_1**3*yf1_3*yf1_4) + yf1_2*yf1_3*yf1_4/yf1_1**3 + yf1_2*yf1_3/(yf1_1**3*yf1_4) + yf1_2*yf1_4/(yf1_1**3*yf1_3) + yf1_3*yf1_4/yf1_1**3 + yf1_2**2/yf1_1**4) + t*(yf1_1**2/yf1_2 + yf1_1*yf1_2/(yf1_3*yf1_4) + yf1_1*yf1_3/yf1_4 + yf1_1*yf1_4/yf1_3 + yf1_1/(yf1_3*yf1_4) + yf1_1*yf1_3*yf1_4/yf1_2 + yf1_1*yf1_3/(yf1_2*yf1_4) + yf1_1*yf1_4/(yf1_2*yf1_3) + yf1_1*yf1_3*yf1_4/yf1_2**2 + yf1_2 + yf1_2/yf1_4**2 + yf1_2/yf1_3**2 + 4 + yf1_3**2/yf1_2 + yf1_4**2/yf1_2 + 1/yf1_2 + yf1_2**2/(yf1_1*yf1_3*yf1_4) + yf1_2*yf1_3/(yf1_1*yf1_4) + yf1_2*yf1_4/(yf1_1*yf1_3) + yf1_2/(yf1_1*yf1_3*yf1_4) + yf1_3*yf1_4/yf1_1 + yf1_3/(yf1_1*yf1_4) + yf1_4/(yf1_1*yf1_3) + yf1_3*yf1_4/(yf1_1*yf1_2) + yf1_2/yf1_1**2) + 1
```

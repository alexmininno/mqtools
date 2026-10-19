# Highest Weight Generating Function

The Highest Weight Generating (HWG) function acts as a projection that maps standard Lie algebra characters to scalar monomials spanned by highest weight fugacities $\mu_i$. Given a Hilbert series decomposed into irreducible representations $\mathcal{H}(t) = \sum_{k=0}^{\infty} \sum_{\lambda} c_{k,\lambda} \chi_\lambda t^k$, the HWG constructs the scalar polynomial generating function:
$$
\text{HWG}(t, \bm{\mu}) = \sum_{k=0}^{\infty} \sum_{\lambda} c_{k,\lambda} \left( \prod_{i=1}^{r} \mu_i^{\lambda_i} \right) t^k
$$
where $r$ is the algebra rank and $\lambda_i$ are the integer Dynkin labels. The resulting HWG is mathematically vital because executing the Plethystic Logarithm directly on this scalar polynomial trivially yields the highest weight representations governing the moduli space's free generators and relations without incurring the heavy combinatorial overhead of evaluating discrete algebraic tensor plethystics.

```python
from mqtools import (
    highest_weight_generating_function,
    decompose_series_characters,
    pl,
)
from mqtools.generation.dynkin import AffineDynkinQuivers
from mqtools.liealgebras.characters import (
    adjoint_character,
    find_fugacity_mapping,
)
from mqtools import hilbert_series_coulomb
import sympy as sp

# Generate Affine E6 quiver and compute Coulomb branch Hilbert series
q = AffineDynkinQuivers.get_e6()
t = sp.Symbol("t", positive=True)
hs = hilbert_series_coulomb(
    q, max_flux=2, order=2, refined=True, as_list=False, decoupling_node=True
)

# Extract polynomial representation order by order
hs_list = [sp.expand(hs.coeff(t, i)) for i in range(3)]
hs_leading = hs_list[1]

# Set up E6 fugacities
z_vars = sorted(list(hs_leading.free_symbols), key=lambda s: s.name)
y_vars = [sp.Symbol(f"y{i + 1}") for i in range(6)]

# Map from standard Coulomb branch variables to Lie algebra fugacities using the adjoint character
adj_e6 = adjoint_character("E6", y_vars)
m = find_fugacity_mapping(hs_leading, z_vars, adj_e6, y_vars)

# Rewrite polynomials and decompose into representations
hs_y = [c.subs(m) if hasattr(c, "subs") else c for c in hs_list]
hs_chars = decompose_series_characters(hs_y, y_vars, "E6")

# Generate the HWG polynomial
u_vars = [sp.Symbol(f"u{i + 1}") for i in range(6)]
hwg_poly = highest_weight_generating_function(hs_chars, u_vars, grading_var=t)
# Yields: hwg_poly = t**2*u2**2 + t*u2 + 1

hwg_pl = sp.expand(pl(hwg_poly, [t], order=2))
# Yields: hwg_pl = t*u2
```

## Inverse: HWG to Hilbert Series

Because the character homomorphism does not distribute multiplicatively ($\chi_{\lambda+\rho} \neq \chi_\lambda \chi_\rho$), reconstructing the physical Hilbert series requires isolating the exact tuple representation $\lambda = (\lambda_1, \ldots, \lambda_r)$ from the scalar HWG monomials $\prod \mu_i^{\lambda_i}$ before execution. The `hwg_to_hs` algorithm systematically partitions the combined exponents back into discrete Dynkin label tuples and evaluates them as standard Weyl character polynomials $\chi_{\lambda}(\bm{z})$ for the specified semisimple product algebras $\mathcal{G} = \bigotimes \mathcal{G}_a$.

```python
from mqtools import hwg_to_hs
import sympy as sp

t = sp.Symbol("t")
u1, u4 = sp.symbols("u1 u4")
y1, y2, y3, y4 = sp.symbols("y1 y2 y3 y4")

# Given an HWG for F4
hwg_expr = t**2 * u1**2 + t**2 * u4**2 + t * u1 + 1

# Convert back to character Hilbert Series
hs_reconstructed = hwg_to_hs(
    hwg_expr,
    "F4",
    hw_vars=[u1, sp.Symbol("u2"), sp.Symbol("u3"), u4],
    char_vars=[y1, y2, y3, y4],
    grading_var=t,
)
```

**Required Modules:** `mqtools`, `sympy`

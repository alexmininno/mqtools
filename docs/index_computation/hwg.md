# Highest Weight Generating Function

The highest weight generating function (HWG) rewrites the Hilbert series by trading the characters of representations for their Dynkin labels. Given a Hilbert series decomposed in terms of characters of a symmetry group $\mathcal{G}$, the highest weight generating function projects out the characters and substitutes highest weight fugacities $\mu_i$, raised to powers corresponding to the representation's Dynkin labels.

```python
from mqtools import highest_weight_generating_function, decompose_series_characters, PL
from mqtools.generation.dynkin import AffineDynkinQuivers
from mqtools.hilbert_series.algebra.characters import GetAdjointChar, FindWeylMapping
from mqtools import hilbert_series_coulomb
import sympy as sp

# Generate Affine E6 quiver and compute Coulomb branch Hilbert series
q = AffineDynkinQuivers.get_e6()
t = sp.Symbol("t", positive=True)
hs = hilbert_series_coulomb(q, max_flux=2, order=2, refined=True, as_list=False, decoupling_node=True)

# Extract polynomial representation order by order
hs_list = [sp.expand(hs.coeff(t, i)) for i in range(3)]
hs_leading = hs_list[1]

# Set up E6 fugacities
z_vars = sorted(list(hs_leading.free_symbols), key=lambda s: s.name)
y_vars = [sp.Symbol(f"y{i+1}") for i in range(6)]

# Map from standard Coulomb branch variables to Lie algebra fugacities using the adjoint character
adj_e6 = GetAdjointChar("E6", y_vars)
m = FindWeylMapping(hs_leading, z_vars, adj_e6, y_vars)

# Rewrite polynomials and decompose into representations
hs_y = [c.subs(m) if hasattr(c, 'subs') else c for c in hs_list]
hs_chars = decompose_series_characters(hs_y, y_vars, "E6")

# Generate the HWG polynomial
u_vars = [sp.Symbol(f"u{i+1}") for i in range(6)]
hwg_poly = highest_weight_generating_function(hs_chars, u_vars, grading_var=t)
# Yields: hwg_poly = t**2*u2**2 + t*u2 + 1

hwg_pl = sp.expand(PL(hwg_poly, [t], order=2))
# Yields: hwg_pl = t*u2
```

The HWG yields a polynomial capturing the spectrum of representations. The HWG itself is not a Hilbert series, meaning generators and relations of the moduli space cannot be directly read from it. Nevertheless, taking the Plethystic Logarithm of the HWG polynomial extracts the highest weight representations generating the variety.

**Required Modules:** `mqtools`, `sympy`

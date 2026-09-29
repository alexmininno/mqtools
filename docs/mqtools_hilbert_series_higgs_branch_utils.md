# `mqtools.hilbert_series.branches.higgs.utils`

**Required Modules:** `mqtools.hilbert_series.branches.higgs.utils`, `sympy`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### get_dynkin

Constructs the Dynkin labels for a specific representation of a simple Lie algebra.

For an algebra $G$ of rank $r$, the representation $R$ is identified by a highest weight $\lambda$, written in the basis of fundamental weights $\omega_i$:

$$ \lambda = \sum_{i=1}^{r} a_i \omega_i $$

where $a_i \ge 0$ are the Dynkin labels. This function constructs the array $a = [a_1, \dots, a_r]$ for the fundamental, antifundamental, or adjoint representations of the classical series $A_r, B_r, C_r, D_r$.

**Arguments:**
- `algebra_fam` (`str`): The Lie algebra family (`'A'`, `'B'`, `'C'`, `'D'`).
- `rank` (`int`): The rank $r$ of the algebra.
- `rep_type` (`str`, default: `"fundamental"`): The representation type (`"fundamental"`, `"antifundamental"`, or `"adjoint"`).

**Example Usage:**
```python
from mqtools.hilbert_series.branches.higgs.utils import get_dynkin

print("SU(3) fundamental (A2):", get_dynkin('A', 2, 'fundamental'))
print("SO(5) adjoint (B2):", get_dynkin('B', 2, 'adjoint'))
print("Sp(2) antifundamental (C2):", get_dynkin('C', 2, 'antifundamental'))
```
```text
SU(3) fundamental (A2): [1, 0]
SO(5) adjoint (B2): [0, 1]
Sp(2) antifundamental (C2): [1, 0]
```

### ResPoly

A dictionary-backed representation of multivariate polynomials over character fugacities. It stores polynomial expansions as mappings from exponent tuples to numerical coefficients, used to track terms prior to constant-term extraction in Higgs branch contour integrals.

For a multivariate polynomial $P(\mathbf{z})$ in complex character parameters $\mathbf{z} = (z_1, \dots, z_n)$ over the maximal torus $T \subset G$, it maps exponent vectors $\mathbf{k} = (k_1, \dots, k_n) \in \mathbb{Z}^n$ to coefficients $c_{\mathbf{k}} \in \mathbb{C}$:

$$ P(\mathbf{z}) = \sum_{\mathbf{k}} c_{\mathbf{k}} \prod_{i=1}^n z_i^{k_i} $$

**Arguments:**
- `data_dict` (`dict`): The mapping from exponent tuples $\mathbf{k}$ to numerical coefficients $c_{\mathbf{k}}$.
- `actual_vars` (`list`): The list of algebraic variables $\mathbf{z}$ corresponding to each exponent entry.

**Example Usage:**
```python
import sympy as sp
from mqtools.hilbert_series.branches.higgs.utils import ResPoly

x, y = sp.symbols('x y')
data = {
    (0, 0): 5.0 + 0j,       
    (1, 0): 2.0 + 1e-11j,   
    (0, 2): 3.0,            
    (1, 1): 1.5             
}
poly = ResPoly(data_dict=data, actual_vars=[x, y])
print("ResPoly initialized with data:", poly.data_dict)
```
```text
ResPoly initialized with data: {(0, 0): (5+0j), (1, 0): (2+1e-11j), (0, 2): 3.0, (1, 1): 1.5}
```

### get_constant_term

Extracts the constant term (zero-weight coefficient) of the polynomial, corresponding to the gauge-invariant residue evaluated over the maximal torus.

Evaluates the term at $\mathbf{k} = \mathbf{0}$, which mathematically evaluates the contour integral:

$$ c_{\mathbf{0}} = \oint_{|z_i|=1} \prod_{i=1}^n \frac{dz_i}{2 \pi i z_i} P(\mathbf{z}) $$

**Arguments:**
- `self`: The `ResPoly` instance.

**Example Usage:**
```python
print("Constant term:", poly.get_constant_term())
```
```text
Constant term: (5+0j)
```

### to_sympy

Converts the dictionary-based polynomial into a `sympy` algebraic expression, applying exact integer casting for numerical coefficients evaluated within machine precision bounds.

Constructs the algebraic expression:

$$ P_{\text{sym}} = \sum_{\mathbf{k}} c_{\mathbf{k}} \prod_{i=1}^n z_i^{k_i} $$

where $c_{\mathbf{k}}$ are exactly cast to $\mathbb{Z}$ or $\mathbb{R}$ when imaginary components satisfy $\text{Im}(c_{\mathbf{k}}) < 10^{-10}$ or when the absolute numerical deviation from integers drops below the threshold.

**Arguments:**
- `self`: The `ResPoly` instance.

**Example Usage:**
```python
print("Sympy expression:", poly.to_sympy())
```
```text
Sympy expression: 1.5*x*y + 2*x + 3.0*y**2 + 5
```

# `mqtools.hilbert_series.utils.utils`

## Required Modules
**Required Modules:** `mqtools.hilbert_series.utils.utils`, `mqtools.hilbert_series.utils.plethystics`, `sympy`

- `mqtools.hilbert_series.utils.plethystics`: Provides core plethystic exponential logic, specifically the `PL` function required by the `resume_it` implementation to extract algebraic generators from truncated series expansions.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### rewrite_in_fugacities
Applies a variable substitution mapping to a graded power series or a standalone polynomial expression, converting the sequence to a new basis of fugacities. The mapping dictates the precise algebraic replacement rules, such as substituting topological branch variables for fundamental character labels $y_i \to z_i$.

In the context of a Hilbert series $\mathcal{H}(t, \mathbf{x})$, evaluating the moduli space geometry typically requires extracting the coefficients at each polynomial order in $t$, yielding a sequence of expressions $\{c_k(\mathbf{x})\}_{k=0}^N$. This function systematically distributes the mapping over the entire sequence. It natively verifies the availability of substitution methods, thereby safely bypassing trivial constants (such as pure integers or identically zero coefficients).

**Arguments:**
- `series`: A sequence (e.g., `list`) of `sympy` expressions representing graded coefficients, or a single `sympy` expression.
- `fugacity_map` (`dict`): A dictionary specifying the substitution mapping from target variables to new expressions.

```python
import sympy as sp
import mqtools

# Suppose hs_list is a graded expansion of a Hilbert series
y1, y2, z = sp.symbols('y1 y2 z')
m = {z: y1 * y2}
hs_z = mqtools.rewrite_in_fugacities(hs_list, m)
```

### decompose_series_characters
Decomposes a graded series of polynomial characters into irreducible representations of a specified Lie algebra. It recursively invokes the fundamental `character_decomposition` routine to subtract highest weight contributions, mapping the algebraic expressions into linear combinations of standard Dynkin labels.

When extracting representations from the refined Coulomb or Higgs branch Hilbert series, the outcome is typically a graded sequence of high-degree polynomials in character variables. This function distributes the representation mapping across the entire sequence, safely preserving scalar coefficients and preventing execution failures on trivial polynomial orders.

**Arguments:**
- `series`: A sequence (e.g., `list`) of `sympy` expressions, or a single expanded polynomial `sympy` expression, formulated in terms of character variables.
- `fugacities` (`list`): The variables (fugacities) associated with the Cartan subalgebra of the target algebra.
- `algebra` (`str` or `RootSpace`): The target Lie algebra classification string (e.g., `"E6"`).
- `grading_var` (`sympy.Symbol`, optional): The variable used to grade the polynomial (e.g., $t$). If provided (or detected), the function will natively split the polynomial order by order up to the maximum degree, returning a list of character decompositions per graded coefficient.

```python
import sympy as sp
import mqtools

# Suppose hs_z is an expanded polynomial series in terms of E6 variables and grading t
t = sp.Symbol('t')
hs_reps = mqtools.decompose_series_characters(hs_z, y_vars, "E6", grading_var=t)
# Resulting format: [1, {(0, 1, 0, 0, 0, 0): 1}, {(0, 2, 0, 0, 0, 0): 1}]
```

### collect_expansion
Regroups the terms of a generic Hilbert series expansion with respect to a specific fugacity variable. The function resolves fractional powers over topological fugacities and simplifies the overall expression. 

For a series $\mathcal{H}(t, \mathbf{x})$, the implementation extracts the coefficients for each polynomial order in $t$, performing the decomposition:
\begin{equation}
\mathcal{H}(t, \mathbf{x}) = \sum_{k=0}^{\infty} c_k(\mathbf{x}) t^k
\end{equation}
where $c_k(\mathbf{x})$ are polynomials in the remaining fugacities $\mathbf{x}$.

**Arguments:**
- `expr`: The SymPy expression or polynomial to collect.
- `var`: The SymPy symbol with respect to which the expression should be collected (e.g., $t$).

```python
import sympy as sp
from mqtools.hilbert_series.utils.utils import collect_expansion

t, x = sp.symbols('t x')
expr = t**2 * x + t**2 * x**2 + t * x + t**(sp.Rational(1, 2)) * x
print(collect_expansion(expr, t))
```
**Output:**
```text
sqrt(t)*x + t**2*(x**2 + x) + t*x
```

### omega_Z2_replace
Implements a $\mathbb{Z}_2$ symmetry reduction on a polynomial expression by restricting integer powers of a selected parity fugacity, denoted as $\omega$. 

Physically, $\omega$ tracks a $\mathbb{Z}_2$ topological symmetry, such as the $\mathbb{Z}_2$ center of a gauge group. The function iteratively enforces the relation:
\begin{equation}
\omega^n \to \begin{cases} 1 & n \text{ is even} \\ \omega & n \text{ is odd} \end{cases}
\end{equation}

**Arguments:**
- `expr`: The SymPy expression on which to apply the reduction.
- `omega_var`: The SymPy symbol corresponding to the $\mathbb{Z}_2$ fugacity.

```python
import sympy as sp
from mqtools.hilbert_series.utils.utils import omega_Z2_replace

t, omega = sp.symbols('t omega')
expr2 = omega**4 + omega**3*t**2 + omega**2*t + omega*t**3
print(omega_Z2_replace(expr2, omega))
```
**Output:**
```text
omega*t**3 + omega*t**2 + t + 1
```

### to_latex
Converts a SymPy expression or polynomial into a LaTeX formatted string. The function ensures that numbered fugacity variables (e.g., $x_1, z_0$) are rendered with proper subscript formatting in the mathematical output.

**Arguments:**
- `expr`: The SymPy expression to convert to LaTeX.

```python
import sympy as sp
from mqtools.hilbert_series.utils.utils import to_latex

t, x_1, z_0 = sp.symbols('t x_1 z_0')
expr3 = t**2 * x_1 + 3 * z_0**2
print(to_latex(expr3))
```
**Output:**
```text
3 z_{0}^{2} + t^{2} x_{1}
```

### to_mathematica
Converts a SymPy expression or polynomial into a format directly parsable by Mathematica. The function transforms indexed fugacity variables into Mathematica array syntax (e.g., $z_0 \to z[0]$).

**Arguments:**
- `expr`: The SymPy expression to convert to Mathematica syntax.

```python
import sympy as sp
from mqtools.hilbert_series.utils.utils import to_mathematica

t, x_1, z_0 = sp.symbols('t x_1 z_0')
expr3 = t**2 * x_1 + 3 * z_0**2
print(to_mathematica(expr3))
```
**Output:**
```text
t^2*x[1] + 3*z[0]^2
```

### resume_it
Reconstructs the exact rational function representation of a truncated Hilbert series expansion. The algorithm relies on the assumption that the unrefined Hilbert series evaluates to a rational function whose numerator is palindromic.

The algorithm factors out the leading non-zero term and extracts the algebraic generators by computing the plethystic logarithm of the normalized series up to the truncation order. Letting the normalized, truncated series be $\mathcal{H}_{\text{trunc}}(t)$, the function tests candidate denominators constructed from subsets of the generators $\{(d_i, c_i)\}$, where $d_i$ is the degree and $c_i>0$ the coefficient in the plethystic logarithm. For a chosen set of denominator exponents $a_i$, it computes the tentative numerator:
\begin{equation}
\mathcal{N}_{\text{trunc}}(t) = \mathcal{H}_{\text{trunc}}(t) \prod_i \left( 1 - t^{d_i} \right)^{a_i}
\end{equation}
The algorithm searches for a palindromic (or anti-palindromic) prefix of degree $D$ within the coefficients of $\mathcal{N}_{\text{trunc}}(t)$. If such a structure is detected, it symbolically reconstructs the full rational function $\mathcal{H}(t)$.

**Arguments:**
- `poly`: A SymPy polynomial in `var` representing the truncated series.
- `var`: The SymPy symbol with respect to which the series is expanded.
- `max_order` (Default: `None`): The maximum order to which the polynomial is truncated. If `None`, the degree of the polynomial is used.
- `min_zeros` (Default: `0`): The minimum number of identically zero terms required at the tail of the polynomial to declare termination.
- `max_denom_power` (Default: `50`): The maximum sum of exponents in the trial denominator to restrict the combinatorial search space.

```python
import sympy as sp
from mqtools.hilbert_series.utils.utils import resume_it
from mqtools.hilbert_series.utils.plethystics import PL

t = sp.symbols('t')
f = (1 + t**3) / ((1 - t) * (1 - t**2))
poly = sp.series(f, t, 0, 10).removeO()

print(resume_it(poly, t, max_order=9))
```
**Output:**
```text
t + 1
```

# `mqtools.hilbert_series.utils.plethystics`

## Required Modules
**Required Modules:** `mqtools.hilbert_series.utils.plethystics`, `sympy`

There are no required modules for `mqtools.hilbert_series.utils.plethystics`.

## Functions and Methods
*Note: All functions and the `PolySeries` class include native Python docstrings accessible via the `help()` function.*

### `PE`
The function `PE` computes the plethystic exponential of a given function $f(t)$. The plethystic exponential is defined as:
\begin{equation}
\text{PE}[f(t)] = \exp\left( \sum_{k=1}^{\infty} \frac{1}{k} f(t^k) \right)
\end{equation}
The implementation supports multiple input types via single dispatch: lists of series coefficients, symbolic `sympy.Expr` functions, and `PolySeries` objects. For list inputs, the code uses a Newton--Girard recurrence relation on the coefficients $c_n$ to compute the plethystic exponential up to a given order $N$. For symbolic expressions, it extracts the Taylor series coefficients up to the desired order and delegates to the list implementation, subsequently recombining the series into a polynomial in the main variable. For `PolySeries`, it leverages sparse dictionary representations of multivariate polynomials and computes the recurrence relation on the coefficient dictionaries.

**Arguments:**
- `f` (list, `sympy.Expr`, or `PolySeries`): The input function $f(t)$ to transform.
- `vars_or_order` (list or int, default: `None`): If `f` is a symbolic `sympy.Expr`, this must be a list of `sympy` variables where the first element is the main expansion variable $t$. If `f` is a `PolySeries`, this can optionally specify the number of variables.
- `order` (int, default: `10`): The truncation order $N$ for the series expansion.
- `as_list` (bool, default: `False`): If `True` when `f` is a `sympy.Expr`, returns the list of coefficients instead of a recombined symbolic expression.
- `fugacities` (list, default: `None`): An optional list of fugacity variables to scale as $v \to v^k$ during the plethystic substitution. Automatically inferred from `sympy.Expr` free symbols if not provided.

```python
import sympy as sp
from mqtools.hilbert_series.utils.plethystics import PE

t = sp.Symbol("t")
f_list = [0, 1, 1, 1]
print("PE list:", PE(f_list))

f_expr = t + t**2
print("PE expr:", PE(f_expr, vars_or_order=[t], order=3, as_list=False))
```
Output:
```text
PE list: [1, 1, 2, 3]
PE expr: 2*t**3 + 2*t**2 + t + 1
```

### `PL`
The function `PL` evaluates the plethystic logarithm, which is the inverse of the plethystic exponential. The plethystic logarithm is given by:
\begin{equation}
\text{PL}[f(t)] = \sum_{k=1}^{\infty} \frac{\mu(k)}{k} \log(f(t^k))
\end{equation}
where $\mu(k)$ denotes the Möbius function. The implementation requires the constant term of the series to be non-zero (theoretically $1$). It computes the formal logarithm of the series using the recurrence $L_n = A_n - \frac{1}{n} \sum_{k=1}^{n-1} k L_k A_{n-k}$ and subsequently applies the Möbius inversion to obtain the plethystic logarithm coefficients. This operation applies across list, `sympy.Expr`, and `PolySeries` types.

**Arguments:**
- `f` (list, `sympy.Expr`, or `PolySeries`): The input function $f(t)$ to transform.
- `vars_or_order` (list or int, default: `None`): If `f` is a symbolic `sympy.Expr`, this must be a list of `sympy` variables where the first element is the main expansion variable $t$. If `f` is a `PolySeries`, this can optionally specify the number of variables.
- `order` (int, default: `10`): The truncation order $N$ for the series expansion.
- `as_list` (bool, default: `False`): If `True` when `f` is a `sympy.Expr`, returns the list of coefficients instead of a recombined symbolic expression.
- `fugacities` (list, default: `None`): An optional list of fugacity variables to scale as $v \to v^k$ during the plethystic substitution. Automatically inferred from `sympy.Expr` free symbols if not provided.

```python
import sympy as sp
from mqtools.hilbert_series.utils.plethystics import PE, PL

t = sp.Symbol("t")
f_list = [0, 1, 1, 1]
print("PL list:", PL(PE(f_list)))

f_expr = t + t**2
print(
    "PL expr:",
    PL(
        PE(f_expr, vars_or_order=[t], order=3, as_list=False),
        vars_or_order=[t],
        order=3,
        as_list=False,
    ),
)
```
Output:
```text
PL list: [0, 1, 1, 1]
PL expr: t**2 + t
```

### `PEF`
The function `PEF` computes the fermionic plethystic exponential of a function $f(t)$. The fermionic plethystic exponential is defined with an alternating sign:
\begin{equation}
\text{PEF}[f(t)] = \exp\left( \sum_{k=1}^{\infty} \frac{(-1)^{k+1}}{k} f(t^k) \right)
\end{equation}
The implementation mirrors that of `PE`, but weights the $k$-th term in the exponent by a factor of $(-1)^{k+1}$. This operation incorporates Fermi statistics, which dictate antisymmetrization, when enumerating invariants involving fermionic operators. The code supports lists, `sympy.Expr`, and `PolySeries` inputs.

**Arguments:**
- `f` (list, `sympy.Expr`, or `PolySeries`): The input function $f(t)$ to transform.
- `vars_or_order` (list or int, default: `None`): If `f` is a symbolic `sympy.Expr`, this must be a list of `sympy` variables where the first element is the main expansion variable $t$. If `f` is a `PolySeries`, this can optionally specify the number of variables.
- `order` (int, default: `10`): The truncation order $N$ for the series expansion.
- `as_list` (bool, default: `False`): If `True` when `f` is a `sympy.Expr`, returns the list of coefficients instead of a recombined symbolic expression.
- `fugacities` (list, default: `None`): An optional list of fugacity variables to scale as $v \to v^k$ during the plethystic substitution. Automatically inferred from `sympy.Expr` free symbols if not provided.

```python
import sympy as sp
from mqtools.hilbert_series.utils.plethystics import PEF

t = sp.Symbol("t")
f_list = [0, 1, 1, 1]
print("PEF list:", PEF(f_list))

f_expr = t + t**2
print("PEF expr:", PEF(f_expr, vars_or_order=[t], order=3, as_list=False))
```
Output:
```text
PEF list: [1, 1, 1, 2]
PEF expr: t**3 + t**2 + t + 1
```

### `PLF`
The function `PLF` evaluates the fermionic plethystic logarithm, which is the inverse of `PEF`. The formula for the fermionic plethystic logarithm is:
\begin{equation}
\text{PLF}[f(t)] = \sum_{k=1}^{\infty} \frac{\mu(k) (-1)^{k+1}}{k} \log(f(t^k))
\end{equation}
The code calculates the formal logarithm $L_n$ via the standard recurrence relation and subsequently applies the Möbius inversion equipped with the alternating sign factor $(-1)^{k+1}$. It supports inputs of type list, `sympy.Expr`, and `PolySeries`.

**Arguments:**
- `f` (list, `sympy.Expr`, or `PolySeries`): The input function $f(t)$ to transform.
- `vars_or_order` (list or int, default: `None`): If `f` is a symbolic `sympy.Expr`, this must be a list of `sympy` variables where the first element is the main expansion variable $t$. If `f` is a `PolySeries`, this can optionally specify the number of variables.
- `order` (int, default: `10`): The truncation order $N$ for the series expansion.
- `as_list` (bool, default: `False`): If `True` when `f` is a `sympy.Expr`, returns the list of coefficients instead of a recombined symbolic expression.
- `fugacities` (list, default: `None`): An optional list of fugacity variables to scale as $v \to v^k$ during the plethystic substitution. Automatically inferred from `sympy.Expr` free symbols if not provided.

```python
import sympy as sp
from mqtools.hilbert_series.utils.plethystics import PEF, PLF

t = sp.Symbol("t")
f_list = [0, 1, 1, 1]
print("PLF list:", PLF(PEF(f_list)))

f_expr = t + t**2
print(
    "PLF expr:",
    PLF(
        PEF(f_expr, vars_or_order=[t], order=3, as_list=False),
        vars_or_order=[t],
        order=3,
        as_list=False,
    ),
)
```
Output:
```text
PLF list: [0, 1, 1, 1]
PLF expr: t**2 + t
```

### `PolySeries.__init__`
The `PolySeries` class represents a truncated power series in a formal variable $t$, where the coefficient at order $n$ is a sparse multivariate polynomial. The series is represented as:
\begin{equation}
P(t; x_1, \dots, x_N) = \sum_{n=0}^{n_{\text{max}}} c_n(x_1, \dots, x_N) t^n
\end{equation}
where each coefficient $c_n(x_1, \dots, x_N)$ is stored as a dictionary mapping a tuple of exponents $(k_1, \dots, k_N)$ to its numerical coefficient. The `__init__` method instantiates the object with a list of these coefficient dictionaries, the maximum truncation order `max_order`, a memory guard parameter `min_free_gb`, and a maximum term limit `max_terms`.

**Arguments:**
- `coeffs` (list[dict]): A list of length $n_{\text{max}} + 1$, where the $n$-th element is a dictionary representing the sparse multivariate polynomial coefficient $c_n(x_1, \dots, x_N)$.
- `max_order` (int): The truncation order $n_{\text{max}}$.
- `min_free_gb` (float, default: `0.0`): The minimum free system RAM (in GB) required before raising a `MemoryError`.
- `max_terms` (int, default: `10_000_000`): The maximum allowed sum of all non-zero terms across all coefficient dictionaries before raising a `MemoryError`.

```python
from mqtools.hilbert_series.utils.plethystics import PolySeries

ps = PolySeries([{}, {(0,): 1.0, (1,): 2.0}], max_order=1)
print("PolySeries coeffs:", ps.coeffs)
```
Output:
```text
PolySeries coeffs: [{}, {(0,): 1.0, (1,): 2.0}]
```

### `PolySeries.zero`
The `zero` class method instantiates a `PolySeries` object representing the zero series up to a specified maximum order. The mathematical definition is:
\begin{equation}
P(t; x_1, \dots, x_N) = \sum_{n=0}^{n_{\text{max}}} 0 \cdot t^n = 0
\end{equation}
The code constructs a list of `max_order + 1` empty dictionaries and returns the corresponding `PolySeries` instance.

**Arguments:**
- `max_order` (int, default: `10`): The truncation order $n_{\text{max}}$.
- `min_free_gb` (float, default: `0.0`): Memory guard parameter.
- `max_terms` (int, default: `10_000_000`): Memory guard parameter.

```python
from mqtools.hilbert_series.utils.plethystics import PolySeries

ps_zero = PolySeries.zero(max_order=2)
print("ps_zero:", ps_zero.coeffs)
```
Output:
```text
ps_zero: [{}, {}, {}]
```

### `PolySeries.from_scalar`
The `from_scalar` class method initializes a `PolySeries` object representing a constant scalar value. The generated series takes the form:
\begin{equation}
P(t; x_1, \dots, x_N) = c_0 + \sum_{n=1}^{n_{\text{max}}} 0 \cdot t^n
\end{equation}
where the coefficient $c_0$ is mapped to the zero-exponent tuple $(0, \dots, 0)$ of length `num_vars`.

**Arguments:**
- `scalar` (float/complex): The constant value $c_0$.
- `num_vars` (int): The number of formal variables $N$ in the polynomial ring.
- `max_order` (int, default: `10`): The truncation order $n_{\text{max}}$.
- `min_free_gb` (float, default: `0.0`): Memory guard parameter.
- `max_terms` (int, default: `10_000_000`): Memory guard parameter.

```python
from mqtools.hilbert_series.utils.plethystics import PolySeries

ps_scalar = PolySeries.from_scalar(1.5, num_vars=2, max_order=2)
print("ps_scalar:", ps_scalar.coeffs)
```
Output:
```text
ps_scalar: [{(0, 0): 1.5}, {}, {}]
```

### `PolySeries.check_memory`
The `check_memory` method ensures that the memory footprint of the `PolySeries` object remains within specified boundaries. It evaluates the total number of non-zero terms across all coefficient dictionaries, $\sum_{n=0}^{n_{\text{max}}} |c_n|$, and checks it against `max_terms`. It also queries the system for available RAM and ensures it exceeds `min_free_gb`. If either condition is violated, a `MemoryError` is raised.

**Arguments:** None.

```python
from mqtools.hilbert_series.utils.plethystics import PolySeries

ps = PolySeries.from_scalar(1.5, num_vars=2, max_order=2)
ps.check_memory()  # Returns silently if memory is sufficient
print("Memory check passed.")
```
Output:
```text
Memory check passed.
```

### `PolySeries.prune_tol`
The `prune_tol` method truncates elements from the sparse coefficient dictionaries whose absolute values are below a given threshold $\text{tol}$. For a given coefficient tuple $k = (k_1, \dots, k_N)$ at order $n$, the element is removed if:
\begin{equation}
|c_n(k_1, \dots, k_N)| < \text{tol}
\end{equation}
This procedure removes negligible floating-point artifacts during algebraic manipulations.

**Arguments:**
- `tol` (float, default: `1e-12`): The numerical tolerance threshold.

```python
from mqtools.hilbert_series.utils.plethystics import PolySeries

ps = PolySeries([{(0,): 1.0, (1,): 1e-15}], order=0)
ps.prune_tol(tol=1e-12)
print("ps pruned:", ps.coeffs)
```
Output:
```text
ps pruned: [{(0,): 1.0}]
```

### `PolySeries.integrate_vars`
The `integrate_vars` method extracts the constant term of the series with respect to a specified subset of variables. Given a subset of variable indices $I = \{i_1, \dots, i_m\}$, the integration corresponds to extracting terms where the respective exponents $k_i$ are zero:
\begin{equation}
c_n'(x_1, \dots, x_N) = \oint \left( \prod_{i \in I} \frac{dx_i}{2 \pi i x_i} \right) c_n(x_1, \dots, x_N)
\end{equation}
In the implementation, this is achieved by filtering the sparse dictionaries at each order, retaining only the keys $(k_1, \dots, k_N)$ satisfying $k_i = 0$ for all $i \in I$.

**Arguments:**
- `var_indices` (list[int]): A list of integer indices corresponding to the variables $x_i$ to integrate over (i.e., extracting the zero-exponent terms).

```python
import sympy as sp
from mqtools.hilbert_series.utils.plethystics import PolySeries

x = sp.Symbol("x")
ps_sympy = PolySeries.from_sympy(
    x**2 + 2 * x + 1, variables=[x], t_power=1, num_vars=1, max_order=2
)
ps_integrated = ps_sympy.integrate_vars([0])
print("ps_integrated:", ps_integrated.coeffs)
```
Output:
```text
ps_integrated: [{}, {(0,): (1+0j)}, {}]
```

### `PolySeries.get_constant_term_series`
The `get_constant_term_series` method extracts the fully unrefined Hilbert series from the `PolySeries` object. It isolates the coefficients associated with the zero-exponent tuple for all variables:
\begin{equation}
c_n' = c_n(0, \dots, 0)
\end{equation}
The method returns a list of these scalar coefficients $[c_0', c_1', \dots, c_{n_{\text{max}}}']$.

**Arguments:** None.

```python
import sympy as sp
from mqtools.hilbert_series.utils.plethystics import PolySeries

x = sp.Symbol("x")
ps_sympy = PolySeries.from_sympy(
    x**2 + 2 * x + 1, variables=[x], t_power=1, num_vars=1, max_order=2
)
print("ps_constant_term_series:", ps_sympy.get_constant_term_series())
```
Output:
```text
ps_constant_term_series: [0.0, (1+0j), 0.0]
```

### `PolySeries.from_sympy`
The `from_sympy` class method converts a symbolic `sympy` expression into a sparse dictionary representation within a `PolySeries` object. Given an expression $E(x_1, \dots, x_N)$, the method decomposes it into monomials:
\begin{equation}
E(x_1, \dots, x_N) = \sum_{k_1, \dots, k_N} a_{k_1, \dots, k_N} \prod_{i=1}^{N} x_i^{k_i}
\end{equation}
It assigns this polynomial as the coefficient of $t^{n_{\text{power}}}$ in the constructed `PolySeries`.

**Arguments:**
- `expr` (`sympy.Expr`): The symbolic polynomial $E(x_1, \dots, x_N)$.
- `variables` (list): The list of `sympy` variables corresponding to $x_1, \dots, x_N$.
- `t_power` (int): The exponent $n_{\text{power}}$ of $t$ for which this polynomial is the coefficient.
- `num_vars` (int): The total number of variables $N$.
- `max_order` (int, default: `10`): The truncation order $n_{\text{max}}$.
- `min_free_gb` (float, default: `0.0`): Memory guard parameter.
- `max_terms` (int, default: `10_000_000`): Memory guard parameter.

```python
import sympy as sp
from mqtools.hilbert_series.utils.plethystics import PolySeries

x = sp.Symbol("x")
ps_sympy = PolySeries.from_sympy(
    x**2 + 2 * x + 1, variables=[x], t_power=1, num_vars=1, max_order=2
)
print("ps_sympy:", ps_sympy.coeffs)
```
Output:
```text
ps_sympy: [{}, {(0,): (1+0j), (2,): (1+0j), (1,): (2+0j)}, {}]
```

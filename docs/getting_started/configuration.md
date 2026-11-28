# Configuration, Symbolic Variables & Display Protocols

This guide covers the global conventions used across `mqtools`: root namespace hoisting, positive SymPy fugacity instantiation (`symbols` and `var`), dual plain-text and rich Jupyter display protocols (`__repr__`, `__str__`, `_repr_html_`, `_repr_latex_`), headless Matplotlib output controls, and the three-tier diagnostic warning system (`MqtoolsWarning`, `mute_warnings`, and `set_warnings`).

---

## 1. Root Namespace Hoisting

Every public class, function, warning, and constant in `mqtools` is hoisted to `mqtools/__init__.py`. You do not need to memorize internal submodule paths (`mqtools.hilbert_series.branches.coulomb`, `mqtools.liealgebras.branching_rules`, etc.); a single top-level import exposes the entire API:

```python
import mqtools as mq
from mqtools import RootSpace, t_su


print(
    f"mqtools v{mq.__version__}",
    "| T[SU(2)] dim_CB:",
    t_su(2).dim_cb,
    "| E6 rank:",
    mq.rank_of(RootSpace("E6")),
)
```

```text
mqtools v0.8.0 | T[SU(2)] dim_CB: 1 | E6 rank: 6
```

All `240` public Python symbols (`51` classes, comprising `50` domain classes plus `MqtoolsWarning`, `185` functions, and `4` constants: `EXCEPTIONAL_ORBITS`, `MQDB_FORMAT_VERSION`, `MQDB_MAGIC`, and `MQDB_SCHEMA`) together with all public methods and properties of the `50` domain classes are cataloged in [`docs/llms.txt`](../llms.txt).

---

## 2. Symbolic Fugacities & Grading Variables (`symbols` and `var`)

Refined Hilbert series, highest weight generating functions (HWGs), and Weyl characters depend on symbolic grading variables $t$ and Cartan fugacities $\vec{z} = (z_1, \dots, z_r), \vec{x} = (x_1, \dots, x_f)$. In SymPy, standard symbols created via `sympy.Symbol("z")` carry no sign assumptions, which prevents automatic simplification of fractional power expressions such as $(z^2)^{1/2} \mapsto z$ during Weyl character and plethystic evaluations.

To enforce consistent branch-cut simplifications on the positive real torus $(\mathbb{R}_{>0})^r \subset (\mathbb{C}^*)^r$, `mqtools.symbols` and its alias `mqtools.var` instantiate SymPy symbols with `positive=True` by default:

```python
import mqtools as mq


t = mq.symbols("t")
z1, z2 = mq.symbols("z1 z2")
x0, x1, x2 = mq.var("x0:3")

print(
    "Symbols:",
    (t, z1, z2),
    "positive:",
    (t.is_positive, z1.is_positive, z2.is_positive),
)
print("Range slice:", (x0, x1, x2))
```

```text
Symbols: (t, z1, z2) positive: (True, True, True)
Range slice: (x0, x1, x2)
```

> [!NOTE]
> Unlike `sympy.var`, `mqtools.var` is a pure function alias for `mqtools.symbols`: it returns the created `sympy.Symbol` (or tuple of symbols) without mutating `globals()`. Pass `positive=False` if unconstrained complex variables are required.

---

## 3. Terminal & Jupyter Rich Display Protocols

Core `mqtools` domain objects implement complementary display methods so that terminal scripts receive compact ASCII summaries while Jupyter notebooks format structured HTML tables or typeset LaTeX equations:

| Class | `repr(obj)` | `str(obj)` / `print(obj)` | Jupyter Rich Display |
| :--- | :--- | :--- | :--- |
| [`Quiver`](../reference/quiver.md) | Single-line node/edge/dimension summary | Two-line ASCII quiver chain + moduli dimensions and node excesses | `_repr_html_()`: HTML table of node IDs, labels, roles, Cartan ranks $r_i$, dimensions $N_i$, excesses $e_i$, and incident edges |
| [`SeriesResult`](../reference/series_result.md) | `SeriesResult(expr=..., order=...)` | Plain-text polynomial / rational expression | `_repr_latex_()`: MathJax-typeset polynomial in ascending powers of $t$ (or rational Padé fraction) |
| `Representation` / `RepSum` | Dynkin label / direct-sum string | Dynkin label string `[a_1, ..., a_r] (dim)` | `_repr_latex_()`: Typeset highest-weight and dimension decomposition $\bigoplus_i m_i [a_1,\dots,a_r]_{(\dim)}$ |
| `SymmetryGroup` / `SubgroupList` | Group isomorphism name, order, and disjoint cycles | Multi-line summary via `.summary()` | `_repr_html_()`: HTML table of permutation cycle elements and orders |
| `SubtractionMatchList` | List of `SubtractionMatch` summaries | Multi-line table of slice names, mappings, and target dimensions | `_repr_html_()`: HTML table of available quiver subtractions or deformations |

```python
import mqtools as mq


q = mq.t_su(3)
print("repr(q):", repr(q))
print("\nstr(q):")
print(q)
```

```text
repr(q): Quiver(nodes=[0:U(1), 1:U(2), 2:[U(3)]], edges=[0-1, 1-2], dim_cb=3, dim_hb=3, balance='Good')

str(q):
(1) - (2) - [U(3)]
dim_CB = 3 | dim_HB = 3 | balance = Good (excess: {0:0, 1:0})
```

---

## 4. Headless & Interactive Matplotlib Plotting

Plotting functions such as `mq.plot_quiver`, `mq.plot_quivers`, `RootSpace.plot_roots`, `Representation.plot_weights`, and `HasseDiagram.plot` accept three output-control parameters:

- `show` (`bool`, default `True`): Calls `plt.show()` when a standalone figure is created (`ax=None`). Under a non-interactive file backend (`MPLBACKEND=Agg`, `pdf`, `svg`), `mqtools` suppresses Matplotlib's non-interactive backend warning and closes the figure handle to prevent memory leaks during batch generation.
- `filename` / `save_to` (`str | None`, default `None`): Saves the generated figure to disk (supporting `.png`, `.pdf`, and `.svg`) with `bbox_inches="tight"` at resolution `dpi` (default `300`).
- `return_fig` (`bool`, default `False`): Returns the `matplotlib.figure.Figure` object for further customization.

```python
import matplotlib.pyplot as plt
import mqtools as mq


q = mq.affine_dynkin_quiver("E6")
fig = mq.plot_quiver(
    q,
    label="algebra",
    title="Affine E_6^(1) Quiver",
    show=False,
    return_fig=True,
)
print("Figure:", type(fig).__name__, "| axes:", len(fig.axes))
plt.close(fig)
```

```text
Figure: Figure | axes: 1
```

---

## 5. Diagnostic Warning Controls (`MqtoolsWarning`)

Physical evaluators in `mqtools` validate whether a requested quantity is well-defined before returning a result. For example:

- Evaluating the Higgs branch dimension `dim_hb(q)` or Hilbert series `hilbert_series_higgs_branch(q)` on a non-simply-laced quiver with non-unit charge attached to a non-abelian gauge node (such as $G_2^{(1)}$ or $F_4^{(1)}$), or on a quiver where naive complete Higgsing gives $n_H - n_V < 0$, returns `None` and emits an `MqtoolsWarning` explaining the physical obstruction.
- Evaluating a Coulomb branch Hilbert series on an `'Ugly'` ($\Delta_{\min} = 1/2$) or `'Bad'` ($\Delta_{\min} \le 0$) quiver emits an `MqtoolsWarning` noting the presence of free or non-conformal monopole operators.

`MqtoolsWarning` is a subclass of Python's built-in `UserWarning` and can be controlled at three granularity levels without affecting return values (`None`, `SeriesResult`, etc.) or masking warnings from external libraries:

### 5.1 Per-Call `warn=False` Keyword

Every moduli-space dimension, Hilbert series, plethystic, and deformation function accepts `warn=False`:

```python
import mqtools as mq


q_g2 = mq.affine_dynkin_quiver("G2")
print("dim_hb with warn=False:", mq.dim_hb(q_g2, warn=False))
```

```text
dim_hb with warn=False: None
```

### 5.2 Scoped Context Manager `mute_warnings()`

Use `with mq.mute_warnings():` to silence all `MqtoolsWarning` diagnostics inside a `with` block and restore the previous state upon exit:

```python
import mqtools as mq


q_g2 = mq.affine_dynkin_quiver("G2")
with mq.mute_warnings():
    d_hb = q_g2.higgs_dim
    hs_hb = q_g2.higgs_hs(order=4)
print("Scoped results:", d_hb, hs_hb)
```

```text
Scoped results: None None
```

### 5.3 Session-Wide Toggle `set_warnings(enabled)`

In large-scale catalog scans or automated test pipelines, disable diagnostic warnings across the entire Python session via `mq.set_warnings(False)` (or `mq.mute_warnings(permanent=True)`), and re-enable them with `mq.set_warnings(True)`:

```python
import warnings
import mqtools as mq


with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    mq.set_warnings(False)
    _ = mq.affine_dynkin_quiver("F4").higgs_dim
    suppressed = len(caught)
    mq.set_warnings(True)
    _ = mq.affine_dynkin_quiver("F4").higgs_dim
    restored_cls = caught[0].category.__name__
print("Suppressed count:", suppressed, "| Restored warning:", restored_cls)
```

```text
Suppressed count: 0 | Restored warning: MqtoolsWarning
```

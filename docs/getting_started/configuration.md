# Configuration, Symbolic Variables & Display Protocols

In this guide, we describe the global conventions used throughout `mqtools`. In particular, we cover the top-level package namespace, positive SymPy fugacities (`symbols` and `var`), plain-text and Jupyter display methods, Matplotlib figure options, and warning controls (`MqtoolsWarning`, `mute_warnings`, and `set_warnings`).

---

## 1. Root Namespace Hoisting

All public classes, functions, warnings, and constants in `mqtools` are imported into `mqtools/__init__.py`, so one does not need to import internal submodules such as `mqtools.hilbert_series.branches.coulomb` or `mqtools.liealgebras.branching_rules`; a single top-level import provides the full interface:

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

A complete list of all `240` public top-level symbols is given in [`docs/llms.txt`](../llms.txt). This list covers `50` domain classes plus `MqtoolsWarning` (`51` classes in total), `185` functions, and the `4` constants `EXCEPTIONAL_ORBITS`, `MQDB_FORMAT_VERSION`, `MQDB_MAGIC`, and `MQDB_SCHEMA`, together with the public methods of each class.

---

## 2. Symbolic Fugacities & Grading Variables (`symbols` and `var`)

Refined Hilbert series, highest weight generating functions (HWGs), and Weyl characters depend on a grading variable $t$ and Cartan fugacities $\vec{z} = (z_1, \dots, z_r)$ and $\vec{x} = (x_1, \dots, x_f)$. In SymPy, variables created with `sympy.Symbol("z")` carry no sign assumptions. As a result, fractional powers such as $(z^2)^{1/2}$ do not simplify to $z$ when computing Weyl characters or plethystic exponentials.

In order to simplify fractional powers unambiguously on the positive real torus $(\mathbb{R}_{>0})^r \subset (\mathbb{C}^*)^r$, `mqtools.symbols` and its alias `mqtools.var` create SymPy symbols with `positive=True` unless overridden:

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
> Unlike `sympy.var`, `mqtools.var` is a pure function alias for `mqtools.symbols`: it returns the created `sympy.Symbol` (or tuple of symbols) without modifying `globals()`. Pass `positive=False` when unconstrained complex variables are needed.

---

## 3. Terminal & Jupyter Rich Display Protocols

The main classes in `mqtools` define both plain-text and rich Jupyter display methods. Terminal scripts receive compact ASCII summaries, whereas notebooks render HTML tables or MathJax formulas:

| Class | `repr(obj)` | `str(obj)` / `print(obj)` | Jupyter Rich Display |
| :--- | :--- | :--- | :--- |
| [`Quiver`](../reference/quiver.md) | Single-line node/edge/dimension summary | Two-line ASCII quiver chain + moduli dimensions and node excesses | `_repr_html_()`: HTML table of node IDs, labels, roles, Cartan ranks $r_i$, dimensions $N_i$, excesses $e_i$, and incident edges |
| [`SeriesResult`](../reference/series_result.md) | `SeriesResult(expr=..., order=...)` | Plain-text polynomial / rational expression | `_repr_latex_()`: MathJax-typeset polynomial in ascending powers of $t$ (or rational Padé fraction) |
| `Representation` / `RepSum` | Dynkin label / direct-sum string | Dynkin label string `[a_1, ..., a_r] (dim)` | `_repr_latex_()`: Typeset highest-weight and dimension decomposition $\bigoplus_i m_i [a_1,\dots,a_r]_{(\dim)}$ |
| `SymmetryGroup` / `SubgroupList` | Group isomorphism name, order, and disjoint cycles | Multi-line output from `.summary()` | `_repr_html_()`: HTML table of permutation cycle elements and orders |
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

Plotting routines such as `mq.plot_quiver`, `mq.plot_quivers`, `RootSpace.plot_roots`, `Representation.plot_weights`, and `HasseDiagram.plot` accept three output arguments:

- `show` (`bool`, default `True`): Calls `plt.show()` whenever a standalone figure is created (`ax=None`). In non-interactive file modes (`MPLBACKEND=Agg`, `pdf`, or `svg`), `mqtools` suppresses the display warning and closes the figure handle to avoid accumulating open figures.
- `filename` / `save_to` (`str | None`, optional): Saves the generated figure to disk (in `.png`, `.pdf`, or `.svg` format) with `bbox_inches="tight"` at resolution `dpi` (`300` unless specified otherwise).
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

## 5. Warning Controls (`MqtoolsWarning`)

Before computing a moduli-space invariant, `mqtools` checks whether the requested quantity is well-defined for the input quiver. Let us note two common situations in which a warning is raised:

- Computing `dim_hb(q)` or `hilbert_series_higgs_branch(q)` on a non-simply-laced quiver with non-unit charge on a non-abelian node (such as $G_2^{(1)}$ or $F_4^{(1)}$) returns `None` and issues an `MqtoolsWarning`. The same holds when complete Higgsing fails ($n_H - n_V < 0$).
- Computing a Coulomb branch Hilbert series on an `'Ugly'` ($\Delta_{\min} = 1/2$) or `'Bad'` ($\Delta_{\min} \le 0$) quiver issues an `MqtoolsWarning` indicating free or unitarity-violating monopole operators.

`MqtoolsWarning` inherits from Python's built-in `UserWarning`, so we can control it at three levels without changing return values (`None`, `SeriesResult`, and so on) or hiding messages from external packages.

### 5.1 Per-Call `warn=False` Keyword

Every moduli-space dimension, Hilbert series, plethystic, and deformation function accepts the keyword `warn=False`:

```python
import mqtools as mq


q_g2 = mq.affine_dynkin_quiver("G2")
print("dim_hb with warn=False:", mq.dim_hb(q_g2, warn=False))
```

```text
dim_hb with warn=False: None
```

### 5.2 Scoped Context Manager `mute_warnings()`

Using `with mq.mute_warnings():` silences all `MqtoolsWarning` messages inside the `with` block and restores the previous warning state upon exit:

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

In large quiver scans or unit tests, one can disable `MqtoolsWarning` messages for the entire session with `mq.set_warnings(False)` (or `mq.mute_warnings(permanent=True)`), and restore them later with `mq.set_warnings(True)`:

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

# Configuration, Symbolic Variables & Display

In this guide, we describe the top-level imports and display conventions of `mqtools`. We first review positive Cartan fugacities (`symbols`) and terminal or MathJax formatting, before summarizing Matplotlib figure arguments and `MqtoolsWarning` filters.

---

## 1. Top-Level Namespace

Every public symbol in `mqtools`—286 public symbols in `v1.0.0b1`, comprising 62 classes (61 domain classes together with `MqtoolsWarning`), 220 functions, and 4 constants—is exported in `mqtools/__init__.py`, allowing scripts to combine Coulomb-branch monopole sums with Lie-algebra branching rules or Hasse diagrams without importing nested submodules.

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
mqtools v1.0.0b1 | T[SU(2)] dim_CB: 1 | E6 rank: 6
```

The reference index [`docs/llms.txt`](../llms.txt) lists the call signatures of all 286 public symbols (62 classes, 220 functions, and 4 constants) in `v1.0.0b1`.

---

## 2. Symbolic Fugacities & Grading Variables (`symbols` and `var`)

Refined Hilbert series and Weyl characters depend on a grading variable $t$ together with Cartan fugacities $\vec{z} = (z_1, \dots, z_r)$ on the maximal torus. Plain variables created by `sympy.Symbol` carry no sign assumptions on $\mathbb{C}$. Without positivity, fractional powers such as $(z^2)^{1/2}$ do not simplify to $z$, which obstructs plethystic substitutions $\mathrm{PE}[f(t, \vec{z})]$ whenever monopole operators or orthogonal spinor characters enter with half-integer exponents. We avoid this branch-cut ambiguity by restricting fugacities to $(\mathbb{R}_{>0})^r$ through `mqtools.symbols` (or its alias `mqtools.var`), where `positive=True` holds unless overridden. Whitespace or commas declare several positive variables at once, while slice strings such as `"x0:3"` return an ordered tuple of fugacities for summing Weyl characters over a rank-$r$ lattice.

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

!!! note
    Unlike `sympy.var`, `mqtools.var` is an alias for `mqtools.symbols` that returns the created symbol (or tuple of symbols) without modifying `globals()`. Pass `positive=False` when complex variables without sign restrictions are needed.

---

## 3. Terminal & Jupyter Notebook Display

Let us next compare terminal output with Jupyter notebook formatting. Command-line scripts print ASCII quiver chains and plain polynomials, whereas Jupyter sessions call `_repr_html_()` or `_repr_latex_()` to display HTML tables of node excesses and MathJax series ordered in ascending powers of $t$.

| Class | `repr(obj)` | `str(obj)` / `print(obj)` | Jupyter Notebook Display |
| :--- | :--- | :--- | :--- |
| [`Quiver`](../reference/quiver.md) | Single-line summary of nodes, edges, and dimensions | Two-line ASCII quiver chain with branch dimensions and node excesses | `_repr_html_()`: HTML table of node IDs, labels, roles, Cartan ranks $r_i$, dimensions $N_i$, excesses $e_i$, and incident edges |
| [`SeriesResult`](../reference/series_result.md) | `SeriesResult(expr=..., order=...)` | Plain-text polynomial or rational expression | `_repr_latex_()`: MathJax polynomial in ascending powers of $t$ (or rational Padé fraction) |
| `Representation` / `RepSum` | Dynkin label or direct-sum string | Dynkin label string `[a_1, ..., a_r] (dim)` | `_repr_latex_()`: Typeset highest-weight decomposition $\bigoplus_i m_i [a_1,\dots,a_r]_{(\dim)}$ |
| `SymmetryGroup` / `SubgroupList` | Group name and disjoint permutation cycles with orders | Multi-line output from `.summary()` | `_repr_html_()`: HTML table of permutation cycles and element orders |
| `SubtractionMatchList` | List of `SubtractionMatch` entries | Table of subtracted slices, node maps, and branch dimensions | `_repr_html_()`: HTML table of available quiver subtractions or deformations |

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

## 4. Interactive & File-Based Matplotlib Plotting

Plotting functions in `mqtools` (such as `plot_quiver` and `HasseDiagram.plot`) share three output arguments:

- `show` (`bool`, `True` unless overridden): Calls `plt.show()` when creating a standalone figure; under non-interactive backends such as `MPLBACKEND=Agg`, the figure handle is closed instead so open figures do not accumulate.
- `filename` / `save_to` (`str | None`, optional): Writes the figure to disk in PNG, PDF, or SVG format with tight bounding boxes (at `dpi=300` unless specified otherwise).
- `return_fig` (`bool`, `False` unless requested): Returns the Matplotlib `Figure` object for further customization.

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

Before computing a moduli-space dimension or Hilbert series, `mqtools` checks whether the formula applies to the edge charges and Gaiotto--Witten node excesses of $Q$, raising `MqtoolsWarning` in two physical regimes:

- On non-simply-laced quivers with multiple arrows on a non-abelian node (such as $G_2^{(1)}$ or $F_4^{(1)}$), or under incomplete Higgsing ($n_H - n_V < 0$), `dim_hb(q)` and `hilbert_series_higgs_branch(q)` return `None` and issue `MqtoolsWarning`.
- Computing the monopole formula on an `'Ugly'` ($\Delta_{\min} = 1/2$) or `'Bad'` ($\Delta_{\min} \le 0$) quiver raises `MqtoolsWarning` to indicate decoupled free hypermultiplets or unitarity-violating monopole operators.

Since `MqtoolsWarning` inherits from Python's `UserWarning`, muting it leaves return values (such as `None` or a `SeriesResult`) unchanged and does not affect warnings raised by external packages. Here, three scopes of control are available in Python. Per-call keywords and `with` blocks handle local checks on one quiver, whereas a session switch silences repeated messages when scanning thousands of candidate multigraphs during catalog generation.

### 5.1 Per-Call `warn=False` Keyword

We can pass `warn=False` to any dimension, Hilbert series, or subtraction routine for a single call:

```python
import mqtools as mq


q_g2 = mq.affine_dynkin_quiver("G2")
print("dim_hb with warn=False:", mq.dim_hb(q_g2, warn=False))
```

```text
dim_hb with warn=False: None
```

### 5.2 Scoped Context Manager `mute_warnings()`

Inside a `with mq.mute_warnings():` block, `MqtoolsWarning` is suppressed and the previous filter is restored on exit:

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

When scanning multigraph catalogs that include Bad ($\Delta_{\min} \le 0$) or non-simply-laced quivers such as $F_4^{(1)}$, setting `mq.set_warnings(False)` disables `MqtoolsWarning` throughout the Python session while preserving `None` outputs on ill-defined branches. Passing `mq.set_warnings(True)` restores standard warning output afterward.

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

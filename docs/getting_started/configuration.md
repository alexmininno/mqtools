# Configuration, Symbolic Variables & Display Protocols

In this guide, we set out the package-wide conventions of `mqtools`. Imports at the package root and positive fugacities (`symbols`) are treated first, followed by terminal or MathJax display methods and `MqtoolsWarning` controls.

---

## 1. Root Namespace Hoisting

Every public class and function in `mqtools` is re-exported in `mqtools/__init__.py`, avoiding imports from nested submodules when combining Coulomb branch monopole sums with Lie-algebra branching rules or Hasse diagram reductions in a single script. One top-level import provides the full interface.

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

The reference file [`docs/llms.txt`](../llms.txt) indexes all 240 public symbols exported at the root. In v0.8.0, the top-level namespace comprises 51 classes (50 domain classes plus `MqtoolsWarning`) together with 185 functions and 4 global constants.

---

## 2. Symbolic Fugacities & Grading Variables (`symbols` and `var`)

Refined Hilbert series and Weyl characters depend on a conformal grading variable $t$ together with gauge or flavor Cartan fugacities $\vec{z} = (z_1, \dots, z_r)$ and $\vec{x} = (x_1, \dots, x_f)$ parametrizing the maximal torus. In SymPy, plain variables created with `sympy.Symbol("z")` carry no sign assumptions on the complex plane. As a consequence, fractional powers such as $(z^2)^{1/2}$ do not simplify to $z$ on general branches of the complex plane, which obstructs plethystic substitutions $\mathrm{PE}[f(t, \vec{z})]$ whenever monopole operators enter at half-integral conformal dimension $\Delta \in \frac{1}{2}\mathbb{Z}$. We resolve this branch-cut ambiguity by restricting fugacities to the positive real locus $(\mathbb{R}_{>0})^r \subset (\mathbb{C}^*)^r$. `mqtools.symbols` and its alias `mqtools.var`, in particular, construct SymPy variables with `positive=True` unless overridden, allowing square-root fugacities in monopole weights and spinor characters of orthogonal groups to simplify without manual declarations of the domain in user scripts. Here, whitespace or comma delimiters declare several positive variables. When indexing a rank-$r$ Cartan torus, slice syntax such as `"x0:3"` returns an ordered tuple of positive symbols ready for multiplication of Laurent polynomials or Weyl character summation over weight lattices. Let us check both single-symbol declarations and range slices in Python below.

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
> Unlike `sympy.var`, `mqtools.var` is a function alias for `mqtools.symbols`: it returns the created `sympy.Symbol` (or tuple of symbols) without modifying `globals()`. Pass `positive=False` when complex variables without sign restrictions are needed.

---

## 3. Terminal & Jupyter Rich Display Protocols

Domain classes provide display methods for both plain text and notebooks. While command-line scripts print ASCII chains for quivers and unformatted polynomials, Jupyter sessions invoke `_repr_html_()` or `_repr_latex_()` to display HTML tables of node excesses and MathJax series ordered in ascending powers of the grading variable $t$.

| Class | `repr(obj)` | `str(obj)` / `print(obj)` | Jupyter Rich Display |
| :--- | :--- | :--- | :--- |
| [`Quiver`](../reference/quiver.md) | Single-line node/edge/dimension summary | Two-line ASCII quiver chain + moduli dimensions and node excesses | `_repr_html_()`: HTML table of node IDs, labels, roles, Cartan ranks $r_i$, dimensions $N_i$, excesses $e_i$, and incident edges |
| [`SeriesResult`](../reference/series_result.md) | `SeriesResult(expr=..., order=...)` | Plain-text polynomial / rational expression | `_repr_latex_()`: MathJax-typeset polynomial in ascending powers of $t$ (or rational Padé fraction) |
| `Representation` / `RepSum` | Dynkin label / direct-sum string | Dynkin label string `[a_1, ..., a_r] (dim)` | `_repr_latex_()`: Typeset highest-weight and dimension decomposition $\bigoplus_i m_i [a_1,\dots,a_r]_{(\dim)}$ |
| `SymmetryGroup` / `SubgroupList` | Group isomorphism name and disjoint permutation cycles with orders | Multi-line output from `.summary()` | `_repr_html_()`: HTML table of permutation cycle elements and orders |
| `SubtractionMatchList` | List of `SubtractionMatch` summaries | Multi-line table of slice names and node mappings with target dimensions | `_repr_html_()`: HTML table of available quiver subtractions or deformations |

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

Figure routines in `mqtools` (including `plot_quiver` and `HasseDiagram.plot`) share three output keywords:

- `show` (`bool`, `True` unless overridden): Calls `plt.show()` whenever a standalone figure is created (`ax=None`). In non-interactive file modes such as `MPLBACKEND=Agg`, `mqtools` suppresses the display warning and closes the figure handle so open figures do not accumulate.
- `filename` / `save_to` (`str | None`, optional): Saves the generated figure to disk in raster (`.png`) or vector (`.pdf` and `.svg`) format with `bbox_inches="tight"` at resolution `dpi` (`300` unless specified otherwise).
- `return_fig` (`bool`, `False` unless requested): Returns the `matplotlib.figure.Figure` object for further customization.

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

Before computing a moduli-space invariant, `mqtools` checks whether the requested dimension or Hilbert series is well-defined for the edge charges and Gaiotto--Witten node excesses of $Q$. Let us note two physical regimes that raise `MqtoolsWarning`:

- On non-simply-laced quivers carrying non-unit charge on a non-abelian node (such as $G_2^{(1)}$ or $F_4^{(1)}$), `dim_hb(q)` and `hilbert_series_higgs_branch(q)` return `None` and issue `MqtoolsWarning`. Incomplete Higgsing ($n_H - n_V < 0$) behaves in the same way.
- Evaluating the monopole formula on an `'Ugly'` ($\Delta_{\min} = 1/2$) or `'Bad'` ($\Delta_{\min} \le 0$) quiver raises `MqtoolsWarning` to flag decoupled free hypermultiplets or unitarity-violating monopole operators.

Since `MqtoolsWarning` subclasses Python's built-in `UserWarning`, silencing it never alters function return values (such as `None` or `SeriesResult`) and leaves unrelated warnings raised by external libraries untouched. We can control these warning messages at three scopes. Per-call keywords and scoped `with` blocks handle local checks on single quivers, whereas a toggle for the session suppresses repeated messages when iterating over thousands of candidate multigraphs during breadth-first catalog or deformation scans. Let us examine each of the three warning controls in turn below.

### 5.1 Per-Call `warn=False` Keyword

Dimension and Hilbert series functions (as well as subtraction helpers) accept `warn=False` for a single call:

```python
import mqtools as mq


q_g2 = mq.affine_dynkin_quiver("G2")
print("dim_hb with warn=False:", mq.dim_hb(q_g2, warn=False))
```

```text
dim_hb with warn=False: None
```

### 5.2 Scoped Context Manager `mute_warnings()`

Wrapping a block in `with mq.mute_warnings():` suppresses `MqtoolsWarning` inside the block and restores the previous state of the filter on exit:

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

When scanning multigraph catalogs that contain Bad ($\Delta_{\min} \le 0$) or non-simply-laced quivers such as $F_4^{(1)}$, setting `mq.set_warnings(False)` disables `MqtoolsWarning` throughout the Python session while preserving `None` outputs on ill-defined Higgs or Coulomb branches. Restoring standard warning output afterward requires only `mq.set_warnings(True)`.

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

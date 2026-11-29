# 3. Hilbert Series & `SeriesResult` Workflows

The Hilbert series of a $3\text{d}\ \mathcal{N}=4$ gauge theory counts chiral ring operators on its vacuum moduli space graded by their $\mathrm{SU}(2)_C$ or $\mathrm{SU}(2)_H$ $R$-symmetry spin and global symmetry charges. `mqtools` provides unified evaluators for both the Coulomb branch (via the Cremonesi--Hanany--Zaffaroni monopole formula) and the Higgs branch (via the Molien--Weyl plethystic contour integral), returning [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) containers that support symbolic indexing, fugacity refinement, plethystic calculus, character decompositions, and LaTeX or Mathematica export.

---

## 1. Entry Points for Coulomb & Higgs Branches

Hilbert series can be evaluated either through top-level functions ([`hilbert_series`](../reference/hilbert_series.md#mqtools.hilbert_series), [`hilbert_series_coulomb_branch`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch), [`hilbert_series_higgs_branch`](../reference/hilbert_series.md#mqtools.hilbert_series_higgs_branch)) or through methods on a [`Quiver`](../reference/quiver.md#mqtools.Quiver) instance (`q.coulomb_hs()`, `q.higgs_hs()`, `q.hilbert_series()`).

### 1.1 Evaluating Coulomb and Higgs Series on $T[\mathrm{SU}(3)]$

For the self-mirror linear quiver $T[\mathrm{SU}(3)]: \mathfrak{u}(1) - \mathfrak{u}(2) - [3]$, the Coulomb and Higgs branches are both isomorphic to the maximal nilpotent orbit closure $\overline{\mathcal{O}}_{[3]} \subset \mathfrak{sl}_3^*$ and share the same unrefined Hilbert series.

```python
import mqtools as mq

q_tsu3 = mq.Quiver("1-2-[3]")
hs_c = mq.hilbert_series(q_tsu3, order=4, branch="coulomb")
hs_h = q_tsu3.higgs_hs(order=4)
print("Coulomb HS:", hs_c)
print("Higgs HS  :", hs_h)
print("3d Mirror Symmetry Match:", hs_c == hs_h)
```

```text
Coulomb HS: 1 + 8*t + 35*t**2 + 111*t**3 + 286*t**4
Higgs HS  : 1 + 8*t + 35*t**2 + 111*t**3 + 286*t**4
3d Mirror Symmetry Match: True
```

### 1.2 Raw Coefficient Lists (`as_list=True` vs. `SeriesResult.to_list`)

Passing `as_list=True` bypasses symbolic `SeriesResult` construction and returns the half-integer $2\Delta$-graded array $[c_0, c_{1/2}, c_1, \dots, c_{\text{order}}]$ of length $2\,\text{order} + 1$, whereas calling `.to_list()` on an integer-graded `SeriesResult` returns the integer-degree coefficients $[c_0, c_1, \dots, c_{\text{order}}]$.

```python
import mqtools as mq

q_tsu3 = mq.Quiver("1-2-[3]")
raw_2delta = q_tsu3.coulomb_hs(order=4, as_list=True)
int_coeffs = q_tsu3.coulomb_hs(order=4).to_list()
print("Raw 2*Delta list (as_list=True):", raw_2delta)
print("Integer-degree to_list()       :", int_coeffs)
```

```text
Raw 2*Delta list (as_list=True): [1, 0, 8, 0, 35, 0, 111, 0, 286]
Integer-degree to_list()       : [1, 8, 35, 111, 286]
```

---

## 2. Inspecting `SeriesResult` Metadata

Every [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) stores the symbolic SymPy expression together with grading and fugacity metadata:

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `hs.expr` | `sympy.Expr` | Underlying symbolic polynomial or rational function |
| `hs.grading_var` | `sympy.Symbol` | $R$-charge grading variable ($t$) |
| `hs.order` | `int \| None` | Truncation order $N$ in $t$ |
| `hs.branch` | `str \| None` | `"coulomb"`, `"higgs"`, `"wreathed_coulomb"`, or `"wreathed_higgs"` |
| `hs.double_charge` | `bool` | Whether exponents use doubled $R$-charge ($t^{2\Delta}$) |
| `hs.fugacities` | `tuple[Symbol, ...]` | Active topological or flavor fugacities |
| `hs.node_fugacities` | `dict[int, tuple]` | Mapping from quiver node IDs to assigned fugacity symbols |

### 2.1 Grading, Branch, and Fugacity Attributes

On refined Coulomb-branch evaluations, `hs.node_fugacities` records the topological $\mathrm{U}(1)_J$ fugacity tuple assigned to each unitary gauge vertex.

```python
import mqtools as mq

hs_ref = mq.Quiver("1-2-[3]").coulomb_hs(order=2, refined=True)
print("branch & order :", (hs_ref.branch, hs_ref.order, hs_ref.grading_var))
print("double_charge  :", hs_ref.double_charge)
print("fugacities     :", hs_ref.fugacities)
print("node_fugacities:", hs_ref.node_fugacities)
```

```text
branch & order : ('coulomb', 2, t)
double_charge  : False
fugacities     : (z0, z1)
node_fugacities: {0: (z0,), 1: (z1,)}
```

---

## 3. Refinement & Fugacity Customization

On the Coulomb branch, each unitary gauge node $\mathfrak{u}(N_i)$ carries a $\mathfrak{u}(1)_J$ topological symmetry with fugacity $z_i^{m_i}$, where $m_i = \sum_{a=1}^{N_i} m_{i,a}$ is the magnetic flux sum on node $i$, so the refined series reads

$$
\mathrm{HS}_{\mathcal{C}}(t, \mathbf{z}) = \sum_{\mathbf{m} \in \Lambda_w / \mathcal{W}} P_{\mathrm{G}}(\mathbf{m}; t)\, t^{\Delta(\mathbf{m})} \prod_{i \in V_{\text{gauge}}} z_i^{\sum_a m_{i,a}} \, . \tag{1}
$$

### 3.1 Partial Node Unrefinement (`unrefine_nodes`)

Passing `unrefine_nodes=[...]` fixes $z_i = 1$ on selected gauge nodes during monopole summation while keeping the remaining topological fugacities active.

```python
import mqtools as mq

q_tsu3 = mq.Quiver("1-2-[3]")
hs_partial = q_tsu3.coulomb_hs(order=2, refined=True, unrefine_nodes=[0])
print("Partial refinement (z0=1) at O(t^1):", hs_partial[1])
```

```text
Partial refinement (z0=1) at O(t^1): 2*z1 + 4 + 2/z1
```

### 3.2 Custom Cartan Fugacity Maps (`fugacities`)

Passing `fugacities={node_id: expr}` substitutes custom SymPy expressions for the simple-root topological fugacities, mapping `{0: x1 / x2, 1: x2 / x3}` on $T[\mathrm{SU}(3)]$ into the symmetric $\mathrm{SU}(3)$ torus basis.

```python
import sympy as sp
import mqtools as mq

x1, x2, x3 = sp.symbols("x1 x2 x3")
hs_cartan = mq.Quiver("1-2-[3]").coulomb_hs(
    order=2, refined=True, fugacities={0: x1 / x2, 1: x2 / x3}
)
print("SU(3) Cartan adjoint at O(t^1):", sp.expand(hs_cartan[1]))
```

```text
SU(3) Cartan adjoint at O(t^1): x1/x3 + x1/x2 + x2/x3 + 2 + x3/x2 + x2/x1 + x3/x1
```

### 3.3 Higgs Branch Flavor Fugacities

On the Higgs branch, setting `refined=True` introduces fundamental Cartan fugacities on all flavor nodes, tracking both non-abelian $\mathrm{SU}(N_{f,k})$ and relative baryonic $\mathrm{U}(1)$ charges on split flavor nodes. When a unitary flavor node `[N_f]` couples only to a pseudoreal `SU(2)` gauge node, its fundamental hypermultiplets enhance to $\mathrm{SO}(2 N_f)$ half-hypermultiplets parameterized by `(yf{k}_1, ..., yf{k}_{N_f})`. On non-Lagrangian or incompletely Higgsed quivers, `higgs_hs` emits an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) and returns `None`; when `q.free_hypers = k_free > 0`, the $2 k_{\text{free}}$ decoupled complex half-hypermultiplets contribute the unrefined factor $(1 - t^{1/2})^{-2 k_{\text{free}}}$ (or $(1 - t)^{-2 k_{\text{free}}}$ when `double_charge=True`) even under `refined=True`, avoiding extra $\mathrm{USp}(2 k_{\text{free}})$ fugacities that would overload the flavor fugacity tuple of the interacting quiver.

![Split-Flavor SQED(4) and Pseudoreal SU(2) SQCD](../assets/images/split_flavor_sqed4.png)

```python
import mqtools as mq

q_split = mq.Quiver("[2]-1-[2]")
hs_h_split = q_split.higgs_hs(order=2, refined=True)
print("Split-flavor node_fugacities:", hs_h_split.node_fugacities)
print("Unrefined check at O(t^1)   :", hs_h_split.unrefine()[1])
```

```text
Split-flavor node_fugacities: {0: (yf0_1, xf0), 2: (yf2_1, xf2)}
Unrefined check at O(t^1)   : 15
```

---

## 4. Unframed Quivers & `decoupling_node`

In an unframed unitary quiver (where every vertex is a gauge node), the diagonal subgroup $\mathrm{U}(1)_{\text{diag}} \subset \prod_i \mathrm{U}(N_i)$ acts with zero charge on all bifundamental hypermultiplets and must be decoupled so the monopole sum converges.

### 4.1 Long-Root vs. Short-Root Ungauging on $C_2^{(1)}$

By default (`decoupling_node=None`), `mqtools` selects a primitive long $\mathfrak{u}(N)$ node ($\lvert L_u \rvert = 1$) per unframed unitary component, preferring the optimal cut-vertex and highest rank, and fixes a Cartan flux coordinate to zero. On non-simply-laced quivers such as affine $C_2^{(1)}$ ($\mathfrak{u}(1)_0 \Rightarrow \mathfrak{u}(2)_1 \Leftarrow \mathfrak{u}(1)_2$), ungauging a long $\mathfrak{u}(1)$ node (`0` or `2`) gives $\overline{\mathcal{O}}_{\text{min}}(\mathfrak{usp}(4))$ ($\dim_{\mathbb{C}} = 4$, adjoint dimension $10$), whereas ungauging the short middle $\mathfrak{u}(2)$ node (`1`) gives the $\mathbb{Z}_2$ quotient series.

```python
import mqtools as mq

q_c2 = mq.affine_dynkin_quiver("C2", k=1)
hs_long = q_c2.coulomb_hs(order=3, decoupling_node=0)
hs_short = q_c2.coulomb_hs(order=3, decoupling_node=1)
print("Ungauge node 0 (long U(1)) :", hs_long)
print("Ungauge node 1 (short U(2)):", hs_short)
```

```text
Ungauge node 0 (long U(1)) : 1 + 10*t + 35*t**2 + 84*t**3
Ungauge node 1 (short U(2)): 1 + 6*t + 19*t**2 + 44*t**3
```

On the Higgs branch, non-simply-laced edges `(mult, q_u, q_v)` with $\lvert q_u \rvert \neq \lvert q_v \rvert$ attached to a non-abelian node ($N \ge 2$, as in $C_2^{(1)}$ at $\mathrm{U}(2)_1$, $F_4^{(1)}$, or $G_2^{(1)}$) have no $3\text{d}\ \mathcal{N}=4$ Lagrangian hypermultiplet representation, so `higgs_hs` emits an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) and returns `None`; when both endpoints are abelian $\mathrm{U}(1)$ nodes (such as $B_2^{(1)}$ with unit Kac comarks), `(mult, q_u, q_v)` is evaluated on the Higgs branch as an abelian hypermultiplet of charge $(q_u, -q_v)$.

---

## 5. Grading Conventions, Half-Integer Charges & Orthogonal Global Forms

![SQED(3), Shifted Coset SO(2)-USp(4), and O+(4)-USp(6)](../assets/images/half_int_and_osp_parity.png)

### 5.1 Conformal Dimension vs. Doubled $R$-Charge (`double_charge`)

With `double_charge=False` (default), `mqtools` grades operators by their conformal dimension $t^{\Delta(\mathbf{m})}$, where $\Delta = J_{C/H}$; in $\mathrm{SQED}(3)$ ($\mathrm{U}(1) - [3]$), odd fluxes $m \equiv 1 \pmod 2$ carry $\Delta(m) = \frac{3}{2}\lvert m \rvert \in \mathbb{Z} + \frac{1}{2}$ and appear with fractional powers $t^{3/2}, t^{5/2}, \dots$. Setting `double_charge=True` substitutes $t \mapsto t^2$ ($t^{2\Delta}$), grading by integer $R$-charge $2J_{C/H} \in \mathbb{Z}_{\ge 0}$.

```python
import mqtools as mq

q_sqed3 = mq.Quiver("1-[3]")
print(
    "SQED(3) default (t^Delta) :",
    q_sqed3.coulomb_hs(order=3, double_charge=False),
)
print(
    "SQED(3) doubled (t^2Delta):",
    q_sqed3.coulomb_hs(order=3, double_charge=True),
)
```

```text
SQED(3) default (t^Delta) : 1 + t + 2*t**(3/2) + t**2 + 2*t**(5/2) + 3*t**3
SQED(3) doubled (t^2Delta): 1 + t**2 + 2*t**3 + t**4 + 2*t**5 + 3*t**6
```

### 5.2 Shifted Half-Integer Magnetic Cosets (`half_integer`)

On quivers whose orthosymplectic gauge nodes admit shifted magnetic weight cosets $\mathbf{m} \in (\mathbb{Z} + \frac{1}{2})^r$ (such as $\mathrm{SO}(2) - [\mathrm{USp}(4)]$, `arXiv:2007.04667`), `half_integer=True` (or default `None`) sums over both the integer lattice and the half-integer coset, whereas `half_integer=False` restricts the sum to $\mathbf{m} \in \mathbb{Z}^r$. When `refined=True`, the half-integer coset carries the discrete $\mathbb{Z}_2$ magnetic-parity fugacity `w` ($w^2 = 1$, reduced in algebraic products via [`omega_z2_replace`](../reference/hilbert_series.md#mqtools.omega_z2_replace)); on mixed orthosymplectic-unitary quivers, `coulomb_hs` emits an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) noting that refinement is evaluated only via `w` without continuous unitary `z_i` fugacities.

```python
import mqtools as mq

q_osp = mq.Quiver("SO(2)-[USp(4)]")
print(
    "SO(2)-[USp(4)] half_integer=True :",
    q_osp.coulomb_hs(order=3, half_integer=True),
)
print(
    "SO(2)-[USp(4)] half_integer=False:",
    q_osp.coulomb_hs(order=3, half_integer=False),
)
```

```text
SO(2)-[USp(4)] half_integer=True : 1 + 3*t + 5*t**2 + 7*t**3
SO(2)-[USp(4)] half_integer=False: 1 + t + 3*t**2 + 3*t**3
```

### 5.3 Orthogonal Global Forms (`SO(2N)`, `O+(2N)`, and `O-(2N)`)

Specifying `"SO(2N)"`, `"O+(2N)"`, or `"O-(2N)"` on an even-orthogonal gauge node selects between the connected $\mathrm{SO}(2N)$ Weyl chamber and the $\mathbb{Z}_2$-gauged $\mathrm{O}(2N)_\pm$ magnetic parity sectors (see [Guide 16](16_exotic_gauge_groups.md)).

```python
import mqtools as mq

for spec in ["SO(4)-[USp(6)]", "O+(4)-[USp(6)]", "O-(4)-[USp(6)]"]:
    print(f"{spec:<16} -> {mq.Quiver(spec).coulomb_hs(order=3)}")
```

```text
SO(4)-[USp(6)]   -> 1 + t + 7*t**2 + 10*t**3
O+(4)-[USp(6)]   -> 1 + t + 3*t**2 + 4*t**3
O-(4)-[USp(6)]   -> 1 + 3*t**2 + 2*t**3
```

---

## 6. Per-Node Flux Cutoffs & Disconnected Quivers

### 6.1 Per-Node Magnetic Flux Cutoffs (`max_flux`)

For ugly or bad quivers (or convergence checks on balanced quivers), `max_flux` accepts either a global integer $M$ ($\lvert m_{i,a} \rvert \le M$) or a dictionary `{node_id: M_i}` assigning distinct bounds per gauge node.

```python
import mqtools as mq

q_tsu3 = mq.Quiver("1-2-[3]")
hs_custom_flux = q_tsu3.coulomb_hs(order=3, max_flux={0: 4, 1: 3})
print("Custom per-node max_flux:", hs_custom_flux)
```

```text
Custom per-node max_flux: 1 + 8*t + 35*t**2 + 111*t**3
```

### 6.2 Product Moduli Spaces of Disconnected Quivers

When a quiver consists of $k$ disconnected components $Q = Q_1 \sqcup \dots \sqcup Q_k$, its moduli space is the Cartesian product $\mathcal{M}(Q) = \prod_{r=1}^k \mathcal{M}(Q_r)$, and `mqtools` evaluates and multiplies the component series (with independent $\mathfrak{u}(1)$ decoupling per unframed component).

![Single SQED(2) vs Disconnected Product](../assets/images/disconnected_product_quivers.png)

```python
import mqtools as mq

hs_single = mq.Quiver("1-[2]").coulomb_hs(order=4)
hs_prod = mq.Quiver([1, "[2]", 1, "[2]"], [(0, 1, 1), (2, 3, 1)]).coulomb_hs(
    order=4
)
print("Single SQED(2)   :", hs_single)
print("Product Quiver HS:", hs_prod)
print("Matches (HS_1)^2 :", hs_prod == (hs_single * hs_single).truncate(4))
```

```text
Single SQED(2)   : 1 + 3*t + 5*t**2 + 7*t**3 + 9*t**4
Product Quiver HS: 1 + 6*t + 19*t**2 + 44*t**3 + 85*t**4
Matches (HS_1)^2 : True
```

---

## 7. `SeriesResult` Manipulation, Algebra & Export

### 7.1 Indexing, Slicing, and Coefficient Dictionaries

A [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) `hs` supports Python degree indexing (`hs[k]`), slicing (`hs[start:stop]`), monomial extraction (`hs.coeff(var_or_deg, n)`), and sparse exponent-to-coefficient dictionaries (`hs.coefficients()`).

```python
import mqtools as mq

hs_ref = mq.Quiver("1-2-[3]").coulomb_hs(order=3, refined=True)
print("O(t^1) character :", hs_ref[1])
print("Slice [0:3]      :", hs_ref.unrefine()[0:3])
print("Degree dict      :", hs_ref.unrefine().coefficients())
```

```text
O(t^1) character : z0*z1 + z0 + z1 + 2 + 1/z1 + 1/z0 + 1/(z0*z1)
Slice [0:3]      : [1, 8, 35]
Degree dict      : {0: 1, 1: 8, 2: 35, 3: 111}
```

### 7.2 Unrefinement, Substitution, and Series Arithmetic

`hs.unrefine()` specializes all fugacities to $1$, `hs.unrefine(node_id)` specializes only the fugacities of `node_id`, `hs.subs(...)` applies SymPy substitutions, and `+`, `-`, `*`, `**`, and `.truncate(order)` preserve `SeriesResult` metadata.

```python
import mqtools as mq

hs_ref = mq.Quiver("1-2-[3]").coulomb_hs(order=2, refined=True)
hs_no_z0 = hs_ref.unrefine(0)
hs_unref = hs_ref.unrefine()
print("z0 -> 1 at O(t^1):", hs_no_z0[1])
print("Squared truncated:", (hs_unref * hs_unref).truncate(2))
```

```text
z0 -> 1 at O(t^1): 2*z1 + 4 + 2/z1
Squared truncated: 1 + 16*t + 134*t**2
```

### 7.3 Collecting Terms and Exporting to LaTeX or Mathematica

`hs.collect()` (or [`collect_expansion`](../reference/hilbert_series.md#mqtools.collect_expansion)) groups refined Laurent polynomials by powers of $t$, while `hs.to_latex()` and `hs.to_mathematica()` format ascending power series for manuscripts and notebooks.

```python
import mqtools as mq

hs_small = mq.Quiver("1-[2]").coulomb_hs(order=2, refined=True).collect()
print("LaTeX      :", hs_small.to_latex())
print("Mathematica:", hs_small.to_mathematica())
```

```text
LaTeX      : 1 + \left(z_{0} + 1 + \frac{1}{z_{0}}\right) t + \left(z_{0}^{2} + z_{0} + 1 + \frac{1}{z_{0}} + \frac{1}{z_{0}^{2}}\right) t^{2}
Mathematica: 1 + (z[0] + 1 + z[0]^(-1))*t + (z[0]^2 + z[0] + 1 + z[0]^(-1) + z[0]^(-2))*t^2
```

---

## 8. Multi-Core Parallel Evaluation (`num_cpus > 1`)

### 8.1 Thread-Parallel Coulomb-Branch Evaluation

Passing `num_cpus > 1` to [`hilbert_series`](../reference/hilbert_series.md#mqtools.hilbert_series), [`hilbert_series_coulomb_branch`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch), [`hilbert_series_coulomb_branch_wreathed`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch_wreathed), `q.coulomb_hs()`, or `q.wreathed_hs()` parallelizes Coulomb-branch monopole evaluation over `num_cpus` in-process Numba worker threads (`numba.prange`), covering both Dynamic Programming (DP) and Depth-First Search (DFS) on full quivers and cut-vertex branches (see [Guide 18: Parallel Hilbert Series Verification](18_parallel_hilbert_series.md)).

```python
import mqtools as mq

q_tsu3 = mq.Quiver("1-2-[3]")
hs_seq = q_tsu3.coulomb_hs(order=4, refined=True, num_cpus=1)
hs_par = q_tsu3.coulomb_hs(order=4, refined=True, num_cpus=4)
print("Parallel match (num_cpus=1 == num_cpus=4):", hs_seq == hs_par)
```

```text
Parallel match (num_cpus=1 == num_cpus=4): True
```

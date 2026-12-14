# 3. Hilbert Series & `SeriesResult` Calculations

The Hilbert series of a $3\text{d}\ \mathcal{N}=4$ gauge theory counts half-BPS chiral-ring operators on its vacuum moduli space, graded by their $\mathrm{SU}(2)_C$ or $\mathrm{SU}(2)_H$ $R$-symmetry spin together with topological or flavor symmetry charges. Both branches require distinct summation methods. We compute the Coulomb-branch series through the monopole formula (`arXiv:1309.2657`), which sums classical dressing factors times bare-monopole weights $t^{\Delta(\mathbf{m})}$ over dominant magnetic fluxes in the GNO weight lattice of the dynamical gauge group. On the Higgs branch, by contrast, the series follows from the Molien--Weyl plethystic contour integral once hypermultiplet polynomials are projected onto gauge singlets modulo $\mathcal{N}=4$ complex moment-map relations. Each calculation returns a [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) instance. That object records active fugacities and truncation degree while providing coefficient slicing, plethystic logarithms, and export routines for LaTeX manuscripts or Wolfram Mathematica notebooks. Let us start with the main entry points on a self-mirror quiver.

---

## 1. Entry Points for Coulomb & Higgs Branches

Package-level calculations go through [`hilbert_series`](../reference/hilbert_series.md#mqtools.hilbert_series), [`hilbert_series_coulomb_branch`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch), and [`hilbert_series_higgs_branch`](../reference/hilbert_series.md#mqtools.hilbert_series_higgs_branch). Every [`Quiver`](../reference/quiver.md#mqtools.Quiver) object also provides convenience methods for both branches.

### 1.1 Computing Coulomb and Higgs Series on $T[\mathrm{SU}(3)]$

Let us consider the self-mirror tail $T[\mathrm{SU}(3)]$, i.e., $\mathfrak{u}(1) - \mathfrak{u}(2) - [3]$. Both its Coulomb branch and its Higgs branch are isomorphic to the maximal nilpotent orbit closure $\overline{\mathcal{O}}_{[3]} \subset \mathfrak{sl}_3^*$ of complex dimension six. As expected from $3\text{d}$ mirror symmetry, the two unrefined expansions agree term by term.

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

Passing `as_list=True` skips SymPy construction and returns the $2\Delta$-graded array of length $2\,\text{order} + 1$. By contrast, `.to_list()` keeps only integer-degree coefficients.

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

A [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) pairs its SymPy polynomial or rational expression with grading metadata and fugacity maps:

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

We can inspect these fields on a refined Coulomb-branch result. In particular, `hs.node_fugacities` maps each unitary gauge vertex to its topological $\mathrm{U}(1)_J$ symbol tuple.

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

Each unitary gauge vertex $\mathfrak{u}(N_i)$ carries a topological $\mathfrak{u}(1)_J$ symmetry weighted by $z_i^{m_i}$, where $m_i = \sum_{a=1}^{N_i} m_{i,a}$ is the sum of its GNO magnetic fluxes. Summing over dominant Weyl chambers $\Lambda_w / \mathcal{W}$ with classical dressing factors $P_{\mathrm{G}}(\mathbf{m}; t)$, the refined Coulomb-branch Hilbert series reads

$$
\mathrm{HS}_{\mathcal{C}}(t, \mathbf{z}) = \sum_{\mathbf{m} \in \Lambda_w / \mathcal{W}} P_{\mathrm{G}}(\mathbf{m}; t)\, t^{\Delta(\mathbf{m})} \prod_{i \in V_{\text{gauge}}} z_i^{\sum_a m_{i,a}} \, . \tag{1}
$$

### 3.1 Partial Node Unrefinement (`unrefine_nodes`)

We can turn off selected topological fugacities during summation with `unrefine_nodes=[...]`. This sets $z_i = 1$ on the listed vertices while leaving all other fugacities active.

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

By default, topological variables correspond to simple-root fugacities $z_i$. Passing a dictionary `fugacities={node_id: expr}` substitutes arbitrary SymPy monomials for $z_i$ so one can match another root or torus convention without post-processing. On $T[\mathrm{SU}(3)]$, mapping node `0` to $x_1 / x_2$ and node `1` to $x_2 / x_3$ rewrites the $\mathcal{O}(t)$ character in symmetric $\mathrm{SU}(3)$ Cartan coordinates.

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

We refine the Higgs-branch Molien--Weyl integral by passing `refined=True` to `higgs_hs`, which assigns fundamental Cartan variables for $\mathrm{SU}(N_{f,k})$ to every unitary flavor vertex $[N_{f,k}]$ together with a relative baryonic $\mathrm{U}(1)$ phase whenever flavor framing splits into separate boxes. Pseudoreal couplings enhance this flavor group further. Indeed, a unitary flavor box $[N_f]$ attached only to an $\mathrm{SU}(2)$ gauge vertex combines its fundamental and antifundamental fields into $2N_f$ half-hypermultiplets of $\mathrm{SO}(2N_f)$ parameterized by $N_f$ orthogonal torus coordinates. Not every quiver admits a Higgs-branch integral, however. Whenever non-Lagrangian directed bonds or incomplete gauge breaking occur at generic vacuum expectation values, the contour solver issues an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) and returns `None`. Decoupled free hypermultiplets recorded in `q.free_hypers` ($k_{\text{free}} > 0$) multiply the interacting series by the unrefined prefactor $(1 - t^{1/2})^{-2 k_{\text{free}}}$, or $(1 - t)^{-2 k_{\text{free}}}$ when doubled $R$-charge exponents are active. Here, leaving the decoupled factor unrefined avoids spurious $\mathrm{USp}(2 k_{\text{free}})$ variables. Let us check split-flavor refinement below.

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

In an unframed unitary quiver, the diagonal subgroup $\mathrm{U}(1)_{\text{diag}} \subset \prod_i \mathrm{U}(N_i)$ acts trivially on every bifundamental hypermultiplet. One must decouple it so the monopole sum converges.

### 4.1 Long-Root vs. Short-Root Ungauging on $C_2^{(1)}$

Leaving `decoupling_node=None` tells `mqtools` to pick one primitive long $\mathfrak{u}(N)$ vertex ($\lvert L_u \rvert = 1$) per unframed unitary component (favoring highest-rank cut-vertices) and freeze one of its magnetic fluxes to zero. On non-simply-laced diagrams, however, different vertex choices decouple distinct $\mathrm{U}(1)$ subgroups up to a finite discrete quotient. Let us check this effect on the affine quiver $C_2^{(1)}$, namely $\mathfrak{u}(1)_0 \Rightarrow \mathfrak{u}(2)_1 \Leftarrow \mathfrak{u}(1)_2$. Ungauging either outer long $\mathfrak{u}(1)$ vertex (`0` or `2`) reproduces the minimal nilpotent orbit closure $\overline{\mathcal{O}}_{\text{min}}(\mathfrak{usp}(4))$ of complex dimension four, whose $\mathcal{O}(t)$ coefficient matches $\dim \mathfrak{usp}(4) = 10$. If we instead ungauge the short middle $\mathfrak{u}(2)$ node (`1`), we quotient that moduli space by $\mathbb{Z}_2$. Notice how the $\mathcal{O}(t)$ dimension drops from $10$ to $6$ below.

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

Non-simply-laced bonds behave quite differently on the Higgs branch. Whenever an asymmetric charge pair $\lvert q_u \rvert \neq \lvert q_v \rvert$ attaches to a non-abelian node ($N \ge 2$, as in $C_2^{(1)}$ at $\mathrm{U}(2)_1$ or in $F_4^{(1)}$), no $3\text{d}\ \mathcal{N}=4$ Lagrangian hypermultiplet representation exists, so `higgs_hs` issues an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) and returns `None`. By contrast, if both endpoints are abelian $\mathrm{U}(1)$ vertices (as in $B_2^{(1)}$ at unit Kac scale), the bond defines a valid abelian hypermultiplet of gauge charge $(q_u, -q_v)$.

---

## 5. Grading Conventions, Half-Integer Charges & Orthogonal Global Forms

![SQED(3), Shifted Coset SO(2)-USp(4), and O+(4)-USp(6)](../assets/images/half_int_and_osp_parity.png)

### 5.1 Conformal Dimension vs. Doubled $R$-Charge (`double_charge`)

Operators are weighted by $t^{\Delta(\mathbf{m})}$ with $\Delta = J_{C/H}$ whenever `double_charge=False`. In $\mathrm{SQED}(3)$, i.e., $\mathrm{U}(1) - [3]$, odd magnetic fluxes $m \equiv 1 \pmod 2$ carry half-odd-integer conformal dimension $\Delta(m) = \frac{3}{2}\lvert m \rvert \in \mathbb{Z} + \frac{1}{2}$ and enter the expansion with fractional powers such as $t^{3/2}$ and $t^{5/2}$. Sometimes integer exponents are more convenient. Passing `double_charge=True` rescales $t \mapsto t^2$ so that every monopole or meson operator is weighted by its integer $\mathrm{SU}(2)_R$ spin $2\Delta = 2J_{C/H} \in \mathbb{Z}_{\ge 0}$ instead.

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

Orthosymplectic quivers whose gauge group $G$ of $\mathrm{SO}(2N)$ and $\mathrm{USp}(2M)$ factors is replaced by the central quotient $G/\mathbb{Z}_2^{\text{diag}}$ admit shifted GNO magnetic weight cosets $\mathbf{m} \in (\mathbb{Z} + \frac{1}{2})^r$ on top of the integer lattice $\mathbb{Z}^r$ whenever all incident hypermultiplets respect the central $\mathbb{Z}_2$ quotient (on framed quivers, after combining it with the center of the $\mathrm{USp}$ flavor nodes), as happens for $\mathrm{SO}(2) - [\mathrm{USp}(4)]$ (`arXiv:2007.04667`). By default (or with `half_integer=True`), the monopole solver sums over both the integer lattice $\mathbb{Z}^r$ and the shifted half-integer coset to recover the full chiral ring of $G/\mathbb{Z}_2^{\text{diag}}$. Restricting to integer fluxes requires setting that flag to false. Under refinement, the shifted coset is weighted by a discrete $\mathbb{Z}_2$ magnetic-parity variable $w$ satisfying $w^2 = 1$, which polynomial products reduce through [`omega_z2_replace`](../reference/hilbert_series.md#mqtools.omega_z2_replace). Note that on mixed quivers combining orthosymplectic and unitary gauge nodes, `coulomb_hs` issues an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) because refinement keeps only the discrete parity variable $w$ while setting continuous unitary fugacities $z_i$ to unity. Let us compare both lattice sums below.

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

Even-orthogonal nodes distinguish `"SO(2N)"` from the $\mathbb{Z}_2$-gauged forms `"O+(2N)"` and `"O-(2N)"`. Each choice selects a distinct Weyl-folding and magnetic-parity sector (see [Guide 16](16_exotic_gauge_groups.md)).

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

We bound magnetic fluxes on ugly or bad quivers by passing `max_flux`. It accepts either one uniform bound $M$ or a node-to-cutoff dictionary.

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

Since a disconnected quiver $Q = Q_1 \sqcup \dots \sqcup Q_k$ describes non-interacting subsectors, its vacuum moduli space factorizes into the Cartesian product $\mathcal{M}(Q) = \prod_{r=1}^k \mathcal{M}(Q_r)$. Each connected component is solved on its own (decoupling one overall $\mathfrak{u}(1)$ per component without flavor nodes). Multiplying those component series and truncating at the target degree then gives the full product Hilbert series.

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

A [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) supports degree lookup with `hs[k]` or range slicing. Meanwhile, `hs.coefficients()` builds a sparse degree-to-character dictionary.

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

After computing a refined expansion, we can set all fugacities to unity with `hs.unrefine()`, whereas passing a single vertex index as in `hs.unrefine(0)` collapses only the topological or flavor variables attached to that node while preserving all remaining symmetries. Custom SymPy variable changes run through `hs.subs(...)`. Standard polynomial arithmetic preserves metadata, and `.truncate(order)` drops higher powers of $t$.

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

`hs.collect()` (like [`collect_expansion`](../reference/hilbert_series.md#mqtools.collect_expansion)) groups Laurent characters by powers of $t$. We export ascending series strings through `hs.to_latex()` and `hs.to_mathematica()`.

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

## 8. Multi-Core Parallel Computation (`num_cpus > 1`)

### 8.1 Thread-Parallel Coulomb-Branch Computation

Passing `num_cpus > 1` to [`hilbert_series`](../reference/hilbert_series.md#mqtools.hilbert_series) or `q.coulomb_hs()` distributes the Coulomb-branch monopole sum over multiple Numba worker threads, accelerating both Dynamic Programming (DP) on tree-like diagrams and Depth-First Search (DFS) on cyclic cores or cut-vertex branches (see [Guide 18](18_parallel_hilbert_series.md)). Both thread counts return identical polynomials.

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

# 03. Hilbert Series & `SeriesResult` Workflows

The Hilbert series of a $3\mathrm{d}\ \mathcal{N}=4$ gauge theory counts chiral ring operators on its vacuum moduli space graded by their $\mathrm{SU}(2)_C$ or $\mathrm{SU}(2)_H$ $R$-symmetry spin and global symmetry charges. `mqtools` provides unified evaluators for both the **Coulomb branch** (via the Cremonesi--Hanany--Zaffaroni monopole formula) and the **Higgs branch** (via the Molien--Weyl plethystic contour integral), returning rich [`SeriesResult`](../reference/hilbert_series.md#mqtools.SeriesResult) containers that support symbolic indexing, fugacity refinement, plethystic calculus, character decompositions, and LaTeX/Mathematica export.

---

## 1. Entry Points for Coulomb & Higgs Branches

You can evaluate Hilbert series either through top-level functions ([`hilbert_series`](../reference/hilbert_series.md#mqtools.hilbert_series), [`hilbert_series_coulomb_branch`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch), [`hilbert_series_higgs_branch`](../reference/hilbert_series.md#mqtools.hilbert_series_higgs_branch)) or as methods on a [`Quiver`](../reference/core.md#quiver) instance (`q.coulomb_hs()`, `q.higgs_hs()`, `q.hs()`).

For the self-mirror linear quiver $T[\mathrm{SU}(3)]: \mathfrak{u}(1) - \mathfrak{u}(2) - [3]$, the Coulomb and Higgs branches are both isomorphic to the maximal nilpotent orbit closure $\overline{\mathcal{O}}_{[3]} \subset \mathfrak{sl}_3^*$:

```python
import mqtools as mq

q_tsu3 = mq.Quiver("1-2-[3]")

# 1. Unified dispatcher (branch="coulomb" or "higgs")
hs_c1 = mq.hilbert_series(q_tsu3, order=4, branch="coulomb")
hs_h1 = mq.hilbert_series(q_tsu3, order=4, branch="higgs")

# 2. Explicit branch functions
hs_c2 = mq.hilbert_series_coulomb_branch(q_tsu3, order=4)
hs_h2 = mq.hilbert_series_higgs_branch(q_tsu3, order=4)

# 3. Quiver convenience methods
hs_c3 = q_tsu3.coulomb_hs(order=4)
hs_h3 = q_tsu3.higgs_hs(order=4)

print("Coulomb HS:", hs_c3)
print("Higgs HS:  ", hs_h3)
print("3d Mirror Symmetry Match:", hs_c3 == hs_h3)
```

```text
Coulomb HS: 1 + 8*t + 35*t**2 + 111*t**3 + 286*t**4
Higgs HS:   1 + 8*t + 35*t**2 + 111*t**3 + 286*t**4
3d Mirror Symmetry Match: True
```

### Raw List Output (`as_list=True`) vs. `SeriesResult.to_list()`

For high-throughput machine learning or catalog pipelines where only integer Taylor coefficients $[c_0, c_1, \dots, c_N]$ are needed, pass `as_list=True` to bypass symbolic `SeriesResult` wrapping, or call `.to_list()` on an existing `SeriesResult`:

```python
coeffs_direct = q_tsu3.coulomb_hs(order=4, as_list=True)
coeffs_from_sr = hs_c3.to_list()
print("Coefficients:", coeffs_direct)  # [1, 8, 36, 120, 330]
```

---

## 2. Inspecting `SeriesResult` Metadata

Every [`SeriesResult`](../reference/hilbert_series.md#mqtools.SeriesResult) stores the symbolic SymPy expression alongside grading metadata:

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `hs.expr` | `sympy.Expr` | Underlying symbolic polynomial or rational function |
| `hs.grading_var` | `sympy.Symbol` | R-charge grading variable ($t$) |
| `hs.order` | `int \| None` | Truncation order $N$ in $t$ |
| `hs.branch` | `str \| None` | `"coulomb"` or `"higgs"` |
| `hs.double_charge` | `bool` | Whether exponents use doubled $R$-charge ($t^{2\Delta}$) |
| `hs.fugacities` | `list[Symbol]` | Active topological or flavor fugacities |
| `hs.node_fugacities` | `dict[int, Any]` | Mapping from quiver node IDs to assigned fugacity symbols |

```python
hs_ref = q_tsu3.coulomb_hs(order=2, refined=True)
print("branch:         ", hs_ref.branch)
print("grading_var:    ", hs_ref.grading_var)
print("order:          ", hs_ref.order)
print("double_charge:  ", hs_ref.double_charge)
print("fugacities:     ", hs_ref.fugacities)
print("node_fugacities:", hs_ref.node_fugacities)
```

```text
branch:          coulomb
grading_var:     t
order:           2
double_charge:   False
fugacities:      (z0, z1)
node_fugacities: {0: (z0,), 1: (z1,)}
```

---

## 3. Refinement & Fugacity Customization

### Coulomb Branch Topological Fugacities

On the Coulomb branch, each unitary gauge node $\mathfrak{u}(N_i)$ carries a $\mathfrak{u}(1)_J$ topological symmetry with fugacity $z_i^{m_i}$, where $m_i = \sum_{a=1}^{N_i} m_{i,a}$ is the total magnetic flux on node $i$, so the refined series takes the form

$$
\mathrm{HS}_{\mathcal{C}}(t, \mathbf{z}) = \sum_{\mathbf{m} \in \Lambda_w / \mathcal{W}} P_{\mathrm{G}}(\mathbf{m}; t)\, t^{\Delta(\mathbf{m})} \prod_{i \in V_{\text{gauge}}} z_i^{\sum_a m_{i,a}}.
$$

You can control refinement via:

- `refined=True`: Assigns default fugacities $z_i$ to each unitary gauge node $i$.
- `unrefine_nodes=[...]`: Sets $z_i = 1$ on specific gauge nodes during evaluation.
- `fugacities={node_id: expr}` or `fugacities=[...]`: Injects custom SymPy expressions or symbol names per node.

```python
import sympy as sp

# 1. Partial unrefinement during evaluation (sets z0 = 1, keeps z1)
hs_partial = q_tsu3.coulomb_hs(order=2, refined=True, unrefine_nodes=[0])
print("Partial refinement (z0=1):", hs_partial[1])

# 2. Custom Cartan fugacity substitution {0: x1 / x2, 1: x2 / x3}
x1, x2, x3 = sp.symbols("x1 x2 x3")
hs_cartan = q_tsu3.coulomb_hs(
    order=2, refined=True, fugacities={0: x1 / x2, 1: x2 / x3}
)
print("SU(3) Cartan adjoint at O(t^1):", sp.expand(hs_cartan[1]))
```

```text
Partial refinement (z0=1): 2*z1 + 4 + 2/z1
SU(3) Cartan adjoint at O(t^1): x1/x3 + x1/x2 + x2/x3 + 2 + x3/x2 + x2/x1 + x3/x1
```

### Higgs Branch Flavor Fugacities

On the Higgs branch, setting `refined=True` introduces fundamental Cartan fugacities on all flavor nodes (e.g., $\mathrm{SU}(N_f)$ fugacities $x_1, \dots, x_{N_f}$ constrained by $\prod_a x_a = 1$ for a single flavor node, or independent $\mathrm{U}(N_{f,k})$ fugacities across split flavor nodes):

![Split-Flavor SQED(4) and Affine A2 Necklace](../assets/images/split_flavor_sqed4.png)

```python
q_split = mq.Quiver("[2] - 1 - [2]")
hs_h_split = q_split.higgs_hs(order=2, refined=True)
print("Split-flavor node_fugacities:", hs_h_split.node_fugacities)
```

---

## 4. Unframed Quivers & `decoupling_node`

In an unframed unitary quiver (where every node is a gauge node), the overall diagonal $\mathrm{U}(1)_{\text{diag}} \subset \prod_i \mathrm{U}(N_i)$ acts trivially on all bifundamental hypermultiplets and must be decoupled so the monopole sum converges.

- By default (`decoupling_node=None`), `mqtools` selects a gauge node of minimal rank (such as $\mathfrak{u}(1)$) and fixes its magnetic flux to $m_1 = 0$.
- For non-simply-laced quivers such as the affine $C_2^{(1)}$ quiver $\mathfrak{u}(1)_0 \Rightarrow \mathfrak{u}(2)_1 \Leftarrow \mathfrak{u}(1)_2$, the choice of which node is ungauged changes the global form of the Coulomb branch (ungauging a short $\mathfrak{u}(1)$ node yields $\overline{\mathcal{O}}_{\text{min}}(\mathfrak{usp}_4)$, whereas ungauging the middle $\mathfrak{u}(2)$ node fixes one of its two fluxes to zero):

```python
q_c2 = mq.affine_dynkin_quiver("C2", k=1)

# Default: ungauges short U(1) node 0 -> minimal nilpotent orbit of C2 (dim = 4, adjoint = 10)
hs_short = q_c2.coulomb_hs(order=3, decoupling_node=0)

# Ungauging middle U(2) node 1 (sets first flux m_{1,0} = 0)
hs_long = q_c2.coulomb_hs(order=3, decoupling_node=1)

print("Ungauge node 0 (short U(1)):", hs_short)
print("Ungauge node 1 (long U(2)): ", hs_long)
```

```text
Ungauge node 0 (short U(1)): 1 + 10*t + 35*t**2 + 84*t**3
Ungauge node 1 (long U(2)):  1 + 6*t + 19*t**2 + 44*t**3
```

---

## 5. Grading Conventions, Half-Integer Charges & Parity Projection

### Grading Conventions (`double_charge`) vs. Shifted Flux Cosets (`half_integer`)

In $3\mathrm{d}\ \mathcal{N}=4$ theories, the parameter `double_charge` controls the exponent of $t$, whereas `half_integer` in `coulomb_hs` controls whether shifted half-integer magnetic flux cosets $\mathbf{m} \in (\mathbb{Z} + \frac{1}{2})^r$ are summed:

![SQED(3) and Orthosymplectic SO(2)-USp(4)](../assets/images/half_int_and_osp_parity.png)

- **`double_charge=False` (default) vs. `double_charge=True`**: By default (`double_charge=False`), `mqtools` grades operators by their conformal dimension $t^{\Delta(\mathbf{m})}$, where $\Delta = J_{C/H}$. In theories with odd-charged hypermultiplets such as $\mathrm{SQED}(3)$ ($\mathrm{U}(1) - [3]$), odd magnetic fluxes $m \equiv 1 \pmod 2$ carry half-integer conformal dimension $\Delta(m) = \frac{3}{2}|m| \in \mathbb{Z} + \frac{1}{2}$ and appear with fractional powers $t^{3/2}, t^{5/2}, \dots$. Setting `double_charge=True` substitutes $t \mapsto t^2$ (`t^{2\Delta}`), grading by the integer R-charge $2J_{C/H} \in \mathbb{Z}_{\ge 0}$ up to degree $2 \times \text{order}$.
- **`half_integer=True` (default) vs. `half_integer=False`**: On quivers whose gauge ranks or orthosymplectic nodes admit half-integer shifted magnetic weight cosets $\mathbf{m} \in (\mathbb{Z} + \frac{1}{2})^r$ (such as $\mathrm{SO}(2) - [\mathrm{USp}(4)]$, `arXiv:2007.04667`), `half_integer=True` sums over both the integer magnetic lattice and the shifted half-integer coset, whereas `half_integer=False` restricts the sum to the integer magnetic lattice $\mathbf{m} \in \mathbb{Z}^r$.

```python
q_sqed3 = mq.Quiver("1-[3]")

# Default grading t^Delta vs. doubled R-charge grading t^(2*Delta) on C^2 / Z_3
hs_default = q_sqed3.coulomb_hs(order=3, double_charge=False)
hs_doubled = q_sqed3.coulomb_hs(order=3, double_charge=True)

print("SQED(3) default (t^Delta):  ", hs_default)
print("SQED(3) doubled (t^2Delta): ", hs_doubled)

# Including vs. excluding the shifted half-integer magnetic coset m in Z + 1/2
q_osp = mq.Quiver("SO(2)-[USp(4)]")
print("SO(2)-[USp(4)] half_integer=True :", q_osp.coulomb_hs(order=3, half_integer=True))
print("SO(2)-[USp(4)] half_integer=False:", q_osp.coulomb_hs(order=3, half_integer=False))
```

```text
SQED(3) default (t^Delta):   1 + t + 2*t**(3/2) + t**2 + 2*t**(5/2) + 3*t**3
SQED(3) doubled (t^2Delta):  1 + t**2 + 2*t**3 + t**4 + 2*t**5 + 3*t**6
SO(2)-[USp(4)] half_integer=True : 1 + 3*t + 5*t**2 + 7*t**3
SO(2)-[USp(4)] half_integer=False: 1 + t + 3*t**2 + 3*t**3
```

### Orthosymplectic $\mathbb{Z}_2$ Parity (`osp_parity`)

For orthosymplectic quivers containing $\mathrm{SO}(2N)$ gauge nodes (such as $\mathrm{SO}(2) - [\mathrm{USp}(4)]$), the parameter `osp_parity` selects the $\mathbb{Z}_2$ magnetic parity sector:

- `osp_parity=None` (default): Sums over the full $\mathrm{SO}(2N)$ Weyl chamber.
- `osp_parity=1` or `osp_parity=-1`: Projects onto the $\mathrm{O}(2N)_+$ (even) or $\mathrm{O}(2N)_-$ (odd) parity sector.

---

## 6. Per-Node Flux Cutoffs & Disconnected Quivers

### Per-Node `max_flux`

For ugly or bad quivers (or diagnostic checks on good quivers), `max_flux` accepts either a global integer $M$ ($|m_{i,a}| \le M$) or a dictionary `{node_id: M_i}` specifying distinct flux bounds per gauge node:

```python
hs_custom_flux = q_tsu3.coulomb_hs(order=3, max_flux={0: 4, 1: 3})
print("Custom per-node max_flux:", hs_custom_flux)
```

### Disconnected Quivers

When a quiver consists of $k$ disconnected components $Q = Q_1 \sqcup \dots \sqcup Q_k$, its moduli space is the Cartesian product $\mathcal{M}(Q) = \prod_{r=1}^k \mathcal{M}(Q_r)$, and `mqtools` evaluates and multiplies the component Hilbert series (with independent $\mathfrak{u}(1)$ decoupling per unframed component):

![Single SQED(2) vs Disconnected Product](../assets/images/disconnected_product_quivers.png)

```python
q_sqed2 = mq.Quiver("1-[2]")
q_prod = mq.Quiver([1, "[2]", 1, "[2]"], [(0, 1, 1), (2, 3, 1)])

hs_single = q_sqed2.coulomb_hs(order=4)
hs_prod = q_prod.coulomb_hs(order=4)

print("Single SQED(2):    ", hs_single)
print("Product Quiver HS: ", hs_prod)
print("Matches (HS_1)^2:  ", hs_prod == (hs_single * hs_single).truncate(4))
```

```text
Single SQED(2):     1 + 3*t + 5*t**2 + 7*t**3 + 9*t**4
Product Quiver HS:  1 + 6*t + 19*t**2 + 44*t**3 + 85*t**4
Matches (HS_1)^2:   True
```

---

## 7. `SeriesResult` Manipulation, Algebra & Export

### Indexing, Slicing & Coefficient Extraction

A [`SeriesResult`](../reference/hilbert_series.md#mqtools.SeriesResult) `hs` supports Python indexing by $t$-degree:

- `hs[k]` (or `hs.at_degree(k)`): Returns the SymPy coefficient of $t^k$ (a number for unrefined series, or a Laurent polynomial in fugacities for refined series).
- `hs[start:stop:step]`: Returns a list of coefficients $[c_{\text{start}}, \dots, c_{\text{stop}-1}]$.
- `hs.coeff(var_or_deg, n=None)`: Extracts the coefficient of $t^n$ or of a specific fugacity power.
- `hs.coefficients(as_sympy=False, order=None)`: Returns the dense coefficient list $[c_0, c_1, \dots, c_{\text{order}}]$.

```python
hs_ref = q_tsu3.coulomb_hs(order=3, refined=True)

print("O(t^1) character:  ", hs_ref[1])
print("Slice hs_ref[0:3]: ", hs_ref.unrefine()[0:3])
```

### Unrefinement, Substitution & Arithmetic

- `hs.unrefine()` sets all topological/flavor fugacities to $1$.
- `hs.unrefine(0)` or `hs.unrefine("z0")` sets only node `0` (or `z0`) to $1$, keeping remaining fugacities active.
- `hs.subs({z0: z1})` performs arbitrary SymPy substitutions while preserving `SeriesResult` metadata.
- Standard arithmetic (`hs1 + hs2`, `hs1 - hs2`, `hs1 * hs2`, `hs1 ** 2`, `hs.truncate(order)`) operates on `SeriesResult` instances while preserving their grading metadata.

```python
# Unrefine only node 0
hs_no_z0 = hs_ref.unrefine(0)
# Unrefine all fugacities
hs_unref = hs_ref.unrefine()
print("Fully unrefined:", hs_unref)
```

### Collecting by $t$ & Exporting to LaTeX / Mathematica

Use `hs.collect()` (or [`collect_expansion`](../reference/hilbert_series.md#mqtools.collect_expansion)) to group refined Laurent polynomials by powers of $t$, and export to LaTeX (`hs.to_latex()` / [`to_latex`](../reference/hilbert_series.md#mqtools.to_latex)) or Wolfram Mathematica (`hs.to_mathematica()` / [`to_mathematica`](../reference/hilbert_series.md#mqtools.to_mathematica)):

```python
hs_small = mq.Quiver("1-[2]").coulomb_hs(order=2, refined=True)
print("LaTeX:      ", hs_small.to_latex())
print("Mathematica:", hs_small.to_mathematica())
```

```text
LaTeX:       1 + \left(z_{0} + 1 + \frac{1}{z_{0}}\right) t + \left(z_{0}^{2} + z_{0} + 1 + \frac{1}{z_{0}} + \frac{1}{z_{0}^{2}}\right) t^{2}
Mathematica: 1 + (z[0] + 1 + z[0]^(-1))*t + (z[0]^2 + z[0] + 1 + z[0]^(-1) + z[0]^(-2))*t^2
```

---

## 8. Multi-Core Parallel Evaluation (`num_cpus > 1`)

Passing `num_cpus > 1` to [`hilbert_series`](../reference/hilbert_series.md#mqtools.hilbert_series), [`hilbert_series_coulomb_branch`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch), [`hilbert_series_coulomb_branch_wreathed`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch_wreathed), `q.coulomb_hs()`, `q.wreathed_hs()`, or `q.hilbert_series()` parallelizes the Coulomb-branch monopole evaluation across `num_cpus` in-process Numba worker threads (`numba.prange`), covering both **Dynamic Programming (DP)** and **Depth-First Search (DFS)** across full quivers and cut-vertex branches (for both `refined=False` and `refined=True`; see [Guide 18: Parallel Hilbert Series Verification](18_parallel_hilbert_series.md)):

```python
hs_seq = q_tsu3.coulomb_hs(order=4, refined=True, num_cpus=1)
hs_par = q_tsu3.coulomb_hs(order=4, refined=True, num_cpus=4)
print("Parallel match (num_cpus=1 == num_cpus=4):", hs_seq == hs_par)
```

```text
Parallel match (num_cpus=1 == num_cpus=4): True
```

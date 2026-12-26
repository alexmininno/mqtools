# 3. Coulomb and Higgs Branch Hilbert Series

The Hilbert series of a 3d $\mathcal{N}=4$ quiver $Q$ counts $\frac{1}{2}$-BPS operators in the chiral ring of $\mathcal{M}_C(Q)$ or $\mathcal{M}_H(Q)$, weighted by their $\mathrm{SU}(2)_{C/H}$ R-charge and global symmetry fugacities. On a good or ugly quiver, we compute the Coulomb-branch series from the monopole formula ([arXiv:1309.2657](https://arxiv.org/abs/1309.2657)), summing Casimir factors $P_{\mathrm{G}}(t; \mathbf{m})\, t^{\Delta(\mathbf{m})}$ over dominant fluxes in the Goddard--Nuyts--Olive (GNO) magnetic lattice. On the Higgs branch $\mathcal{M}_H(Q) = \mu_\mathbb{C}^{-1}(0) \sslash G_\mathbb{C}$, the series follows instead from the Molien--Weyl contour integral over the maximal torus $T_G$. Every computation returns a [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) object. From this object, one can extract homogeneous degrees or specialize fugacities while exporting expressions in ascending powers of $t$ to LaTeX or Mathematica.

---

## 1. Coulomb and Higgs Branch Computations

We compute Hilbert series through [`hilbert_series`](../reference/hilbert_series.md#mqtools.hilbert_series) (or [`hilbert_series_coulomb_branch`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch) and [`hilbert_series_higgs_branch`](../reference/hilbert_series.md#mqtools.hilbert_series_higgs_branch)), as well as `q.coulomb_hs` and `q.higgs_hs` on any [Quiver](../reference/quiver.md#mqtools.Quiver).

Let us consider the self-mirror quiver $T[\mathrm{SU}(3)] = \mathrm{U}(1) - \mathrm{U}(2) - [\mathrm{U}(3)]$. Both $\mathcal{M}_C$ and $\mathcal{M}_H$ coincide with the principal nilpotent orbit closure $\overline{\mathcal{O}}_{[3]} \subset \mathfrak{sl}_3^*$ of complex dimension $6$, so their unrefined series agree order by order (passing `num_cpus > 1` runs the Coulomb-branch monopole sum in parallel on multiple cores; see [Guide 18](18_parallel_hilbert_series.md)).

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

---

## 2. Grading and Fugacity Attributes of `SeriesResult`

Each [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) records its SymPy expression together with its R-charge grading convention and active fugacities.

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `hs.expr` | `sympy.Expr` | Symbolic polynomial or rational function |
| `hs.grading_var` | `sympy.Symbol` | R-charge grading variable ($t$) |
| `hs.order` | `int \| None` | Truncation order $N$ in $t$ |
| `hs.branch` | `str \| None` | `"coulomb"`, `"higgs"`, `"wreathed_coulomb"`, or `"wreathed_higgs"` |
| `hs.double_charge` | `bool` | Whether exponents use doubled R-charge ($t^{2\Delta}$) |
| `hs.fugacities` | `tuple[Symbol, ...]` | Active topological or flavor fugacities |
| `hs.node_fugacities` | `dict[int, tuple]` | Mapping from quiver node IDs to assigned fugacity symbols |

---

## 3. Topological and Flavor Refinement

For a good or ugly quiver $Q$ with gauge group $G = \prod_{i \in V_{\text{gauge}}} G_i$, the monopole formula reads

$$
\mathrm{HS}_{\mathcal{C}}(t, \mathbf{z}) = \sum_{\mathbf{m} \in \Lambda_w / \mathcal{W}} P_{\mathrm{G}}(\mathbf{m}; t)\, t^{\Delta(\mathbf{m})} \prod_{i \in V_{\text{gauge}}} z_i^{\sum_a m_{i,a}} \, , \tag{1}
$$

where $\Lambda_w / \mathcal{W}$ is the dominant chamber of the GNO magnetic lattice and $P_{\mathrm{G}}(\mathbf{m}; t)$ is the Casimir factor of the residual gauge subgroup fixing $\mathbf{m}$. Here, each fugacity $z_i$ grades the topological charge $J_i(\mathbf{m}_i) = \sum_{a=1}^{N_i} m_{i,a}$ on unitary gauge nodes.

### 3.1 Partial Unrefinement (`unrefine_nodes`)

When only part of the topological symmetry is needed, passing `unrefine_nodes=[...]` fixes $z_i = 1$ on the chosen vertices during summation while keeping all remaining fugacities refined.

```python
import mqtools as mq

q_tsu3 = mq.Quiver("1-2-[3]")
hs_partial = q_tsu3.coulomb_hs(order=2, refined=True, unrefine_nodes=[0])
print("Partial refinement (z0=1) at O(t^1):", hs_partial[1])
```

```text
Partial refinement (z0=1) at O(t^1): 2*z1 + 4 + 2/z1
```

### 3.2 Changing Topological Fugacity Coordinates (`fugacities`)

We assign simple-root fugacities $z_i$ to topological variables by default, whereas passing `fugacities={node_id: expr}` substitutes custom Laurent monomials; for instance, setting $z_0 = x_1 / x_2$ and $z_1 = x_2 / x_3$ on $T[\mathrm{SU}(3)]$ writes the $\mathcal{O}(t)$ adjoint character in $\mathrm{SU}(3)$ Cartan coordinates.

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

### 3.3 Flavor Fugacities on the Higgs Branch

The option `refined=True` in `higgs_hs` assigns $\mathrm{SU}(N_{f,k})$ Cartan fugacities to each unitary flavor node $[\mathrm{U}(N_{f,k})]$, together with a baryonic $\mathrm{U}(1)$ fugacity whenever the framing splits into separate boxes. Pseudoreal couplings enhance this flavor group further: a unitary flavor box $[\mathrm{U}(N_f)]$ attached only to an $\mathrm{SU}(2)$ gauge node forms $2N_f$ half-hypermultiplets of $\mathrm{SO}(2N_f)$ parametrized by $N_f$ Cartan variables.

If directed charges on non-abelian nodes or incomplete Higgsing obstruct a 3d Lagrangian quotient, `higgs_hs` issues an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) and returns `None`. Free hypermultiplets recorded in `q.free_hypers` ($h_{\text{free}} > 0$) multiply the series by the unrefined factor $(1 - t^{1/2})^{-2 h_{\text{free}}}$ (or $(1 - t)^{-2 h_{\text{free}}}$ under `double_charge=True`).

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

### 3.4 Hall--Littlewood Tail Gluing and Orthosymplectic Refinement

Coulomb-branch computations select their summation strategy through `method="auto" | "monopole" | "hall_littlewood"` on `coulomb_hs` and [`hilbert_series_coulomb_branch`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch), while `q.hall_littlewood_hs(...)` invokes the Hall--Littlewood engine without repeating `method="hall_littlewood"`. Here, `method="monopole"` sums `(1)` over every gauge vertex. When `method="hall_littlewood"` is active, recognized $T_\rho[G]$ tails are replaced by closed-form Hall--Littlewood blocks ([arXiv:1403.0585](https://arxiv.org/abs/1403.0585)), whereas the default `method="auto"` substitutes those legs whenever doing so shrinks the residual GNO lattice or introduces Cartan fugacities on orthosymplectic tails. For standalone dual-lattice blocks and punctured star gluings, see [Hall--Littlewood Gluing and Slodowy Slices](21_hall_littlewood_and_slodowy_slices.md).

Let us illustrate the refinement options on the orthosymplectic magnetic quiver of $A_3^{\mathfrak{so}(6)}([3, 1^3], [3, 1^3])$ ([arXiv:2504.03830](https://arxiv.org/abs/2504.03830), Section 5), where two $T_{[3, 1^3]}[\mathrm{SO}(6)]$ tails $\mathrm{SO}(2) - \mathrm{USp}(2)$ attach to an $\mathrm{SO}(6)$ node coupled to $\mathrm{USp}(8)$ with an antisymmetric hypermultiplet. Passing `refined="w"` keeps only the discrete $\mathbb{Z}_2$ fugacity $w$ ($w^2 = 1$) of $\mathrm{SO}(6)$, whereas `refined=True` includes the continuous $\mathrm{SU}(2)$ Cartan fugacities $(x_1, x_3)$ of the two tails so that setting $x_1 = x_3 = 1$ recovers $1 + (7 + 8w)t + (77 + 72w)t^2$.

```python
import sympy as sp
import mqtools as mq

q_e6 = mq.Quiver.affine("E6")
print(
    "E6 monopole == HL:",
    q_e6.coulomb_hs(order=2, refined=True, method="monopole")
    == q_e6.hall_littlewood_hs(order=2, refined=True),
)

q_osp = mq.Quiver(
    ["SO(2)", "USp(2)", "SO(6)", "USp(2)", "SO(2)", "USp(8)"],
    [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (2, 5),
        (5, 5, (1, 1, "antisymmetric")),
    ],
)
hs_hl = q_osp.hall_littlewood_hs(order=2, refined=True)
hs_w = q_osp.coulomb_hs(order=2, refined="w", method="monopole")
x_subs = {s: 1 for s in hs_hl.fugacities if s.name != "w"}
print("Active fugacities:", hs_hl.fugacities)
print("O(t^1) character :", hs_hl[1])
print('refined="w" HS   :', hs_w)
print("x -> 1 matches w :", sp.expand(hs_hl.expr.subs(x_subs) - hs_w.expr) == 0)
```

```text
E6 monopole == HL: True
Active fugacities: (w, x1, x3)
O(t^1) character : 2*w*x1*x3 + 2*w*x1/x3 + 2*w*x3/x1 + 2*w/(x1*x3) + x1**2 + x3**2 + 3 + x3**(-2) + x1**(-2)
refined="w" HS   : 1 + (8*w + 7)*t + (72*w + 77)*t**2
x -> 1 matches w : True
```

---

## 4. Unframed Quivers and `decoupling_node`

Since the diagonal subgroup $\mathrm{U}(1)_{\text{diag}} \subset \prod_i \mathrm{U}(N_i)$ acts as the identity on all bifundamental fields of an unframed quiver of unitary nodes, we must decouple one $\mathrm{U}(1)$ factor so that (1) converges. Leaving `decoupling_node=None` instructs `coulomb_hs` to select one long $\mathrm{U}(N)$ vertex per unframed component of unitary nodes and fix one of its Cartan fluxes to zero. On a simply-laced quiver, any unit-comark vertex gives the same Coulomb branch. Ungauging a short root on a non-simply-laced quiver, however, differs by a discrete quotient from ungauging a long root ([arXiv:2002.05716](https://arxiv.org/abs/2002.05716)). Let us check this on the affine quiver $C_2^{(1)}$, namely $\mathrm{U}(1)_0 \Rightarrow \mathrm{U}(2)_1 \Leftarrow \mathrm{U}(1)_2$. Decoupling either outer long $\mathrm{U}(1)$ node (`0` or `2`) gives the minimal nilpotent orbit closure $\overline{\mathcal{O}}_{\text{min}}(\mathfrak{usp}(4))$ of complex dimension $4$ with $[t^1]\,\mathrm{HS}_C = \dim \mathfrak{usp}(4) = 10$. Decoupling the middle $\mathrm{U}(2)$ node (`1`) on the short root instead takes a $\mathbb{Z}_2$ quotient and lowers the $\mathcal{O}(t)$ coefficient to $6$.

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

Whenever directed charges $\lvert q_u \rvert \neq \lvert q_v \rvert$ attach to a non-abelian vertex ($N \ge 2$, as in $C_2^{(1)}$ or $F_4^{(1)}$), no $3\text{d}$ Lagrangian Higgs branch exists; in this case, `higgs_hs` issues an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) and returns `None`, whereas on two abelian $\mathrm{U}(1)$ endpoints (such as $B_2^{(1)}$ at $k = 1$) the bond defines a hypermultiplet of charge $(q_u, -q_v)$.

---

## 5. R-Charge Grading, Fractional Flux Cosets, Global Forms, and Baryonic Sectors

![SQED(3), Shifted Coset SO(2)-USp(4), and O+(4)-USp(6)](../assets/images/half_int_and_osp_parity.png)

### 5.1 R-Charge Conventions (`double_charge`)

Under the default setting `double_charge=False`, chiral-ring operators carry weights $t^{\Delta}$, so that odd magnetic fluxes on $\mathrm{SQED}(3) = \mathrm{U}(1) - [\mathrm{U}(3)]$ with half-integer conformal dimension $\Delta(m) = \frac{3}{2}\lvert m \rvert$ enter with fractional powers $t^{3/2}$ and $t^{5/2}$. Here, `order=N` always truncates at $\Delta \le N$. Passing `double_charge=True` instead substitutes $t \mapsto t^2$ to grade operators by integer spin $t^{2\Delta}$ up to $t^{2N}$.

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

### 5.2 Half-Integer GNO Cosets (`half_integer`)

Whenever the diagonal center $\mathbb{Z}_2^{\text{diag}}$ of an $\mathrm{SO}(2r)$ and $\mathrm{USp}(2r)$ quiver acts as the identity on all matter fields (after pairing with the center of any $\mathrm{USp}$ flavor nodes), `half_integer=True` implements the quotient $G/\mathbb{Z}_2^{\text{diag}}$ by summing over both $\mathbb{Z}^{r_v}$ and the half-integer coset $(\mathbb{Z} + \frac{1}{2})^{r_v}$ ([arXiv:2007.04667](https://arxiv.org/abs/2007.04667)). On $\mathrm{SO}(2) - [\mathrm{USp}(4)]$, adding $m \in \mathbb{Z} + \frac{1}{2}$ increases the number of $\Delta = 1$ currents from $1$ to $3$, whereas `half_integer=False` restricts the sum to integer fluxes. Under refinement, the half-integer coset carries a $\mathbb{Z}_2$ fugacity $w$ with $w^2 = 1$ (reduced through [`omega_z2_replace`](../reference/hilbert_series.md#mqtools.omega_z2_replace)); on quivers mixing orthosymplectic and unitary gauge nodes, `coulomb_hs` issues an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) and keeps only $w$ while setting $z_i = 1$.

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

### 5.3 Even-Orthogonal Global Forms (`SO(2N)`, `O+(2N)`, and `O-(2N)`)

Even-orthogonal nodes $\mathfrak{so}(2r)$ distinguish the connected group `"SO(2N)"` from the disconnected forms `"O+(2N)"` and `"O-(2N)"` obtained by gauging $\mathbb{Z}_2^{\mathcal{C}}$ charge conjugation, which project the Casimir prefactor onto distinct magnetic-parity sectors ([Guide 16](16_exotic_gauge_groups.md)).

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

### 5.4 Fractional $\mathbb{Z}_k$ Flux Cosets (`cyclic_quotient` and `PSU(N)` / `SU(N)/Zd`)

For unitary and special-unitary quivers whose center subgroup $\mathbb{Z}_k$ acts as the identity on all matter fields, `coulomb_hs` sums over all Dirac-admissible fractional cosets $m_{u,a} \in \mathbb{Z} + r_u/k$ when we either pass `cyclic_quotient` or set `"PSU(N)"` and `"SU(N)/Zd"` on the gauge vertices ([arXiv:2203.16550](https://arxiv.org/abs/2203.16550)). Let us first inspect the $3\text{d}$ reduction of the $(A_3, E_6)$ Argyres--Douglas theory ([arXiv:2203.16550](https://arxiv.org/abs/2203.16550), Section 4.1.3). With a central $\mathrm{SU}(3)$ node, its Coulomb branch reproduces the orbifold $\mathbb{H}^9/\mathbb{Z}_3$ (`mq.free_hypers_hilbert_series(9, order=2, quotient=3)`), whereas replacing that hub by $\mathrm{PSU}(3)$ adds the two $\mathbb{Z}_3$ cosets with $18\,t^{1/2}$ twisted hypermultiplet generators and restores free $\mathbb{H}^9$. In the $(A_5, E_6)$ reduction ([arXiv:2203.16550](https://arxiv.org/abs/2203.16550), Section 4.1.2 and Appendix B), passing `cyclic_quotient=2` gives the same $\mathbb{Z}_2$-gauged series as labeling the central and outer special-unitary nodes `"SU(4)/Z2"` and `"PSU(2)"`.

```python
import mqtools as mq

edges_a3e6 = [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)]
q_a3e6_su = mq.Quiver(["1", "2", "SU(3)", "2", "1", "1"], edges_a3e6)
q_a3e6_psu = mq.Quiver(["1", "2", "PSU(3)", "2", "1", "1"], edges_a3e6)
print("(A3, E6) SU(3) :", q_a3e6_su.coulomb_hs(order=2))
print("H^9 / Z_3      :", mq.free_hypers_hilbert_series(9, order=2, quotient=3))
print("(A3, E6) PSU(3):", q_a3e6_psu.coulomb_hs(order=2))

edges_a5e6 = [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5), (5, 6), (6, 7)]
q_a5e6 = mq.Quiver(
    ["1", "2", "SU(4)", "SU(2)", "3", "2", "SU(2)", "1"], edges_a5e6
)
q_a5e6_z2 = mq.Quiver(
    ["1", "2", "SU(4)/Z2", "PSU(2)", "3", "2", "PSU(2)", "1"], edges_a5e6
)
print("(A5, E6) int   :", q_a5e6.coulomb_hs(order=1.5))
print("(A5, E6) Z_2   :", q_a5e6.coulomb_hs(order=1.5, cyclic_quotient=2))
print(
    "Intrinsic match:",
    q_a5e6_z2.coulomb_hs(order=1.5)
    == q_a5e6.coulomb_hs(order=1.5, cyclic_quotient=2),
)
```

```text
(A3, E6) SU(3) : 1 + 81*t + 330*t**(3/2) + 2025*t**2
H^9 / Z_3      : 1 + 81*t + 330*t**(3/2) + 2025*t**2
(A3, E6) PSU(3): 1 + 18*t**(1/2) + 171*t + 1140*t**(3/2) + 5985*t**2
(A5, E6) int   : 1 + 58*t + 256*t**(3/2)
(A5, E6) Z_2   : 1 + 8*t**(1/2) + 82*t + 616*t**(3/2)
Intrinsic match: True
```

### 5.5 Baryonic $\mathrm{U}(1)_B$ Sectors on the Coulomb and Higgs Branches

Special-unitary gauge nodes carry baryonic $\mathrm{U}(1)_B$ charges on both branches. On $\mathcal{M}_C$, passing `baryonic_flux={u: m_B}` to `coulomb_hs` restricts an $\mathrm{SU}(N_u)$ node $u$ to the background trace sector $\sum_{a=1}^{N_u} m_{u,a} = N_u m_B$, whereas `baryonic_flux=True` sums over all $m_B \in \mathbb{Z}$ weighted by $b_u^{m_B}$. On $\mathcal{M}_H$, whenever an unframed $\mathrm{SU}(N)$ quiver has $\mathrm{U}(1)_B$ symmetries not already covered by gauged $\mathrm{U}(N)$ or flavor $[\mathrm{U}(M)]$ nodes, `higgs_hs(refined=True)` selects an independent basis by reduced row-echelon reduction (RREF) and assigns baryonic fugacities `b{u}`, such as the baryon/antibaryon pair $20\,(b_0^3 + b_0^{-3})\,t^{3/2}$ of `(SU(3))=4=(SU(3))`.

```python
import mqtools as mq

q_su2 = mq.Quiver("(SU(2))-[4]")
print("SU(2)-[4] m_B=1:", q_su2.coulomb_hs(order=3, baryonic_flux={0: 1}))
print(
    "SU(2)-[4] b0   :",
    q_su2.coulomb_hs(order=3, baryonic_flux=True).collect(),
)

q_unfr_su = mq.Quiver("(SU(3))=4=(SU(3))")
hs_b_ref = q_unfr_su.higgs_hs(order=2, refined=True)
print("RREF fugacities:", hs_b_ref.node_fugacities)
print("O(t^(3/2)) term:", hs_b_ref[1.5])
```

```text
SU(2)-[4] m_B=1: t**2 + t**3
SU(2)-[4] b0   : 1 + (b0 + 2 + 1/b0)*t**2 + (b0 + 1 + 1/b0)*t**3
RREF fugacities: {0: (b0,)}
O(t^(3/2)) term: 20*b0**3 + 20/b0**3
```

---

## 6. Product Moduli Spaces and Decoupled Free Sectors

### 6.1 Disconnected Quivers

Since a disconnected quiver $Q = Q_1 \sqcup \dots \sqcup Q_k$ describes non-interacting sectors, its moduli space factorizes into $\mathcal{M}(Q) = \prod_{r=1}^k \mathcal{M}(Q_r)$. Computing each connected component on its own (decoupling one $\mathrm{U}(1)_{\text{diag}}$ per unframed component of unitary nodes) and multiplying the truncated polynomials gives the product Hilbert series.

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

### 6.2 Decoupled Free Sectors (`free_hypers_hilbert_series` and `convolve_free_hypers`)

We compute the Hilbert series of $H$ free hypermultiplets (or of an abelian symplectic orbifold $\mathbb{H}^H / \Gamma \cong \mathbb{C}^{2H} / \Gamma$) with `mq.free_hypers_hilbert_series(H, quotient=...)`, and multiply any interacting `SeriesResult` by a decoupled free sector using `hs.convolve_free_hypers(H, quotient=...)`. Let us check $\mathbb{H}^4 / \mathbb{Z}_2$ as an example ([arXiv:2105.08064](https://arxiv.org/abs/2105.08064), Section 5.3). Its expansion agrees with the Higgs branch of `(O+(1))-[USp(8)]` ($\dim \mathfrak{usp}(8) = 36$ at $\mathcal{O}(t)$), and convolving it onto $\mathrm{SQED}(2)$ reproduces `(1)-[2] + 4 free / Z2`.

```python
import mqtools as mq

hs_h4_z2 = mq.free_hypers_hilbert_series(4, order=3, quotient=2)
hs_o1_usp8 = mq.Quiver("(O+(1))-[USp(8)]").higgs_hs(order=3)
print("H^4 / Z_2            :", hs_h4_z2)
print("(O+(1))-[USp(8)] HB  :", hs_o1_usp8)
hs_conv = (
    mq.Quiver("1-[2]").higgs_hs(order=2).convolve_free_hypers(4, quotient=2)
)
print("SQED(2) x (H^4 / Z_2):", hs_conv)
```

```text
H^4 / Z_2            : 1 + 36*t + 330*t**2 + 1716*t**3
(O+(1))-[USp(8)] HB  : 1 + 36*t + 330*t**2 + 1716*t**3
SQED(2) x (H^4 / Z_2): 1 + 39*t + 443*t**2
```

---

## 7. Manipulating and Exporting `SeriesResult` Objects

### 7.1 Degree Lookup, Slicing, and Coefficient Dictionaries

A [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) supports degree lookup with `hs[k]` or range slicing, while `hs.coefficients()` returns a dictionary mapping each degree in $t$ to its character.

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

### 7.2 Unrefinement, Substitution, and Polynomial Arithmetic

We set all fugacities to $1$ with `hs.unrefine()`, whereas passing a node index as in `hs.unrefine(0)` sets only the fugacities of that vertex to $1$. Symbolic substitutions use `hs.subs(...)`, while polynomial operations preserve the grading convention and `.truncate(order)` drops powers above `order`.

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

### 7.3 Grouping Powers of $t$ and Exporting to LaTeX or Mathematica

`hs.collect()` ([`collect_expansion`](../reference/hilbert_series.md#mqtools.collect_expansion)) groups Laurent characters by ascending powers of $t$, and `hs.to_latex()` or `hs.to_mathematica()` formats the series.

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

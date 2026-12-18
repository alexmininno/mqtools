# 06. Gauging, Haar Measures & Weyl Integration

We can gauge continuous or finite flavor symmetries on any refined [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) through [`integrate_series`](../reference/hilbert_series.md#mqtools.integrate_series) (or `hs.integrate()`). For a compact Lie group $G$, Molien--Weyl integration extracts constant terms over the maximal torus against the positive-root Haar kernel $\Delta_+(z)$, while inserting the $F$-term factor $\mathrm{PE}[-\chi_{\mathrm{adj}(G)}\, t]$ whenever dynamical vector multiplets are present ([arXiv:hep-th/0608050](https://arxiv.org/abs/hep-th/0608050); [arXiv:1007.0992](https://arxiv.org/abs/1007.0992)). Finite subgroups of $\mathrm{SU}(2)$ and permutation groups are instead projected by character-weighted Molien sums over conjugacy classes.

---

## 1. Reduced Weyl Haar Measures

Weyl integration reduces the integral of any class function $f(z)$ over a compact Lie group $G$ of rank $r$ to constant-term extraction over its maximal torus $T = \mathrm{U}(1)^r$ weighted by the positive-root Haar kernel,

$$
\oint_{T} \prod_{i=1}^{r} \frac{\mathrm{d}z_i}{2\pi \mathrm{i} z_i} \, \Delta_+(z)\, f(z) = \mathrm{CT}_{\mathbf{z}}\!\Big[ \Delta_+(z)\, f(z) \Big] \, , \qquad \Delta_+(z) = \prod_{\alpha \in \Phi^+(G)} \left(1 - z^{\alpha}\right) \, , \tag{1}
$$

where $\mathrm{CT}_{\mathbf{z}}[\,\cdot\,]$ extracts the constant term $z_1^0 \cdots z_r^0$ in the torus fugacities.

### 1.1 Classical Unitary, Symplectic, and Orthogonal Haar Measures

[`haar_measure`](../reference/hilbert_series.md#mqtools.haar_measure) returns `(measure_series, variables_list)` in fundamental-weight coordinates. For $\mathrm{U}(1)$ we have $\Delta_+(z) = 1$, whereas non-abelian groups factorize over $\Phi^+(G)$.

```python
import mqtools as mq

for grp in ["U(1)", "SU(2)", "SU(3)", "USp(4)", "SO(4)"]:
    mu, z = mq.haar_measure(grp)
    print(f"{grp:6s} | fugacities = {str(z):10s} | Delta_+(z) = {mu}")
```

```text
U(1)   | fugacities = [z_1]      | Delta_+(z) = 1
SU(2)  | fugacities = [z_1]      | Delta_+(z) = 1 - z_1**2
SU(3)  | fugacities = [z_1, z_2] | Delta_+(z) = (1 - z_2**2/z_1)*(-z_1*z_2 + 1)*(-z_1**2/z_2 + 1)
USp(4) | fugacities = [z_1, z_2] | Delta_+(z) = (1 - z_1**2)*(1 - z_2)*(1 - z_2**2/z_1**2)*(-z_1**2/z_2 + 1)
SO(4)  | fugacities = [z_1, z_2] | Delta_+(z) = (1 - z_1**2)*(1 - z_2**2)
```

### 1.2 Exceptional Haar Measures and Root Conventions

[`haar_measure`](../reference/hilbert_series.md#mqtools.haar_measure) numbers simple roots in the Bourbaki ordering by default. On the exceptional Lie groups ($G_2$ and $F_4$ together with $E_{6,7,8}$), this choice fixes the integer exponents of $z_1, \dots, z_r$ inside every root factor $1 - z^\alpha$ ($\alpha \in \Phi^+$), whereas `slansky=True` switches to the Slansky convention (swapping the short and long simple roots of $G_2$) without changing $\Delta_+(1) = 0$.

```python
import mqtools as mq

mu_g2_b, z_b = mq.haar_measure("G2", slansky=False)
mu_g2_s, z_s = mq.haar_measure("G2", slansky=True)
mu_f4, z_f4 = mq.haar_measure("F4", fugacity_prefix="y")
print("G2 (Bourbaki):", z_b, "->", mu_g2_b)
print("G2 (Slansky) :", z_s, "->", mu_g2_s)
print(
    "F4 rank & roots:",
    len(z_f4),
    "Cartan vars, Delta_+(1) =",
    mu_f4.subs(dict.fromkeys(z_f4, 1)),
)
```

```text
G2 (Bourbaki): [z_1, z_2] -> (1 - z_1)*(1 - z_2)*(1 - z_2**2/z_1**3)*(1 - z_2/z_1)*(-z_1**2/z_2 + 1)*(-z_1**3/z_2 + 1)
G2 (Slansky) : [z_1, z_2] -> (1 - z_1)*(1 - z_2)*(1 - z_2**2/z_1)*(1 - z_2**3/z_1)*(-z_1/z_2 + 1)*(-z_1**2/z_2**3 + 1)
F4 rank & roots: 4 Cartan vars, Delta_+(1) = 0
```

---

## 2. Highest-Weight Lookups & Schur Orthogonality

Irreducible characters of a compact Lie group $G$ are orthonormal with respect to (1) and satisfy the Schur relation

$$
\langle \chi_\lambda, \overline{\chi_\mu} \rangle_G = \oint_T \prod_{i=1}^{r} \frac{\mathrm{d}y_i}{2\pi \mathrm{i} y_i} \, \Delta_+(y)\, \chi_\lambda(y)\, \chi_{\bar{\mu}}(y) = \delta_{\lambda\mu} \, , \tag{2}
$$

which we verify below with [`get_dynkin`](../reference/hilbert_series.md#mqtools.get_dynkin), [`irrep_character`](../reference/lie_algebras.md#mqtools.irrep_character), and [`integrate_series`](../reference/hilbert_series.md#mqtools.integrate_series) on the fundamental pair ($\mathbf{3} = [1, 0]$, $\overline{\mathbf{3}} = [0, 1]$) and the adjoint representation $\mathbf{8} = [1, 1]$ of $\mathrm{SU}(3)$.

```python
import mqtools as mq

_, y = mq.haar_measure("SU(3)", fugacity_prefix="y")
hw_fund = mq.get_dynkin("SU(3)", irrep="fundamental")
hw_anti = mq.get_dynkin("SU(3)", irrep="antifundamental")
hw_adj = mq.get_dynkin("SU(3)", irrep="adjoint")
chi_3 = mq.irrep_character("SU(3)", hw_fund, y)
chi_3b = mq.irrep_character("SU(3)", hw_anti, y)
chi_8 = mq.irrep_character("SU(3)", hw_adj, y)
print("SU(3) Dynkin labels (fund, anti, adj):", hw_fund, hw_anti, hw_adj)
print(
    "<chi_8 * chi_8>_{SU(3)}    =",
    mq.integrate_series(chi_8 * chi_8, "SU(3)", fugacities=y),
)
print(
    "<chi_3 * chi_3bar>_{SU(3)} =",
    mq.integrate_series(chi_3 * chi_3b, "SU(3)", fugacities=y),
)
print(
    "<chi_3 * chi_8>_{SU(3)}    =",
    mq.integrate_series(chi_3 * chi_8, "SU(3)", fugacities=y),
)
```

```text
SU(3) Dynkin labels (fund, anti, adj): [1, 0] [0, 1] [1, 1]
<chi_8 * chi_8>_{SU(3)}    = 1
<chi_3 * chi_3bar>_{SU(3)} = 1
<chi_3 * chi_8>_{SU(3)}    = 0
```

---

## 3. Assembling the Higgs-Branch Molien--Weyl Integral

In a 3d $\mathcal{N}=4$ gauge theory with gauge group $G$ and half-hypermultiplet representation $\mathcal{R}_H$, imposing the $\mathfrak{g}_{\mathbb{C}}$-valued complex moment-map ($F$-term) relations weighted by $t^{2\Delta}$ (`double_charge=True`) gives the Higgs-branch Hilbert series

$$
\mathrm{HS}_{\mathcal{H}}(t, \mathbf{x}) = \oint_{T_G} \mathrm{d}\mu_G(\mathbf{z}) \, \mathrm{PE}\!\Big[\chi_{\mathcal{R}_H}(\mathbf{z}, \mathbf{x})\, t - \chi_{\mathrm{adj}(G)}(\mathbf{z})\, t^2\Big] \, . \tag{3}
$$

### 3.1 Unrefined Molien--Weyl Integration with $F$-Term Subtraction

[`SeriesResult.integrate`](../reference/series_result.md#mqtools.SeriesResult) inserts the moment-map factor $\mathrm{PE}[-\chi_{\mathrm{adj}(G)}(\mathbf{z})\, t^p]$ when `vector_factor=True`, taking $p = 1$ for weights $t^{\Delta}$ and $p = 2$ for weights $t^{2\Delta}$. When we construct a half-hypermultiplet character with [`higgs_bifundamental_character`](../reference/hilbert_series.md#mqtools.higgs_bifundamental_character) and take its Plethystic Exponential at order $t^1$, passing `vector_power=2` places the $\mathfrak{g}_{\mathbb{C}}$-valued $F$-term constraints at $t^2$ as in (3). Let us check this integral on $\mathrm{SU}(2) - [\mathrm{U}(4)]$. We obtain full agreement with `higgs_hs` for the closure $\overline{\mathcal{O}}_{\text{min}}(\mathfrak{so}_8)$ of the minimal nilpotent orbit, where the $\mathbf{28}$ of $\mathfrak{so}_8$ appears at $t^2$.

```python
import mqtools as mq

_, z_vars = mq.haar_measure("SU(2)", fugacity_prefix="z")
chi_hyp = mq.higgs_bifundamental_character("SU(2)", "SU(4)", z_vars, 1)
hs_manual = chi_hyp.pe(order=6).integrate(
    "SU(2)", fugacities=z_vars, vector_factor=True, vector_power=2
)
hs_builtin = mq.Quiver("SU(2) - [4]").higgs_hs(order=3, double_charge=True)
print("Manual Molien-Weyl HS:", hs_manual)
print("Built-in q.higgs_hs():", hs_builtin)
print("Exact agreement:      ", hs_manual == hs_builtin)
```

```text
Manual Molien-Weyl HS: 1 + 28*t**2 + 300*t**4 + 1925*t**6
Built-in q.higgs_hs(): 1 + 28*t**2 + 300*t**4 + 1925*t**6
Exact agreement:       True
```

### 3.2 Flavor-Refined Molien--Weyl Integration

Symbolic flavor fugacities $\mathbf{x}$ keep the global symmetry characters explicit in (3), so integrating $\mathrm{U}(1) - [\mathrm{U}(3)]$ over $\mathrm{U}(1)$ gives the $\mathbf{8}$ of $\mathfrak{su}(3)$ at $t^2$ and dimension $27$ at $t^4$.

```python
import mqtools as mq

_, z_u1 = mq.haar_measure("U(1)", fugacity_prefix="z")
_, x_su3 = mq.haar_measure("SU(3)", fugacity_prefix="x")
chi_sqed = mq.higgs_bifundamental_character("U(1)", "SU(3)", z_u1, x_su3)
hs_sqed = chi_sqed.pe(order=4).integrate(
    "U(1)", fugacities=z_u1, vector_factor=True, vector_power=2
)
print("Refined U(1)-[3] O(t^2) coeff:", hs_sqed[2])
print("Unrefined U(1)-[3] Higgs HS:  ", hs_sqed.unrefine())
```

```text
Refined U(1)-[3] O(t^2) coeff: x_1**2/x_2 + x_1*x_2 + x_1/x_2**2 + 2 + x_2**2/x_1 + 1/(x_1*x_2) + x_2/x_1**2
Unrefined U(1)-[3] Higgs HS:   1 + 8*t**2 + 27*t**4
```

---

## 4. Gauging Flavor Nodes on the Coulomb & Higgs Branches

![Gauging and Unframing Quivers](../assets/images/gauging_unframing_quivers.png)

### 4.1 Coulomb-Branch Unframing (`Quiver.unframe`)

On a [`Quiver`](../reference/quiver.md#mqtools.Quiver), `q.unframe(decouple_node=node_id)` converts a flavor node $[\mathrm{U}(N)]$ into a gauge node $\mathrm{U}(N)$ while fixing one Cartan flux for $\mathrm{U}(1)_{\text{diag}}$ decoupling. For `[1]-2-[3]`, unframing node $0$ gives the balanced quiver $T[\mathrm{SU}(3)] = \mathrm{U}(1) - \mathrm{U}(2) - [\mathrm{U}(3)]$ and increases the $\mathcal{O}(t)$ Coulomb-branch currents from $3$ to $8$.

```python
import mqtools as mq

q_framed = mq.Quiver("[1]-2-[3]")
q_unframed = q_framed.unframe(decouple_node=0)
print("Unframed quiver:             ", q_unframed)
print("Framed [1]-2-[3] Coulomb HS: ", q_framed.coulomb_hs(order=3))
print("Unframed 1-2-[3] Coulomb HS: ", q_unframed.coulomb_hs(order=3))
```

```text
Unframed quiver:              (1) - (2) - [U(3)]
dim_CB = 3 | dim_HB = 3 | balance = Good (excess: {0:0, 1:0})
Framed [1]-2-[3] Coulomb HS:  1 + 3*t + 9*t**2 + 18*t**3
Unframed 1-2-[3] Coulomb HS:  1 + 8*t + 35*t**2 + 111*t**3
```

### 4.2 Higgs-Branch Flavor Gauging (`SeriesResult.integrate`)

We can likewise gauge a flavor node on the Higgs branch: integrating a node-refined [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) over $\mathrm{U}(N)$ with `vector_factor=True` matches `q.unframe()`, whereas setting its baryonic $\mathrm{U}(1)$ fugacity to $1$ first gauges $\mathrm{SU}(N)$.

```python
import mqtools as mq

q_flav = mq.Quiver("[2]-2-[4]")
hs_h_ref = q_flav.higgs_hs(order=3, refined=[0])
yf0_1, xf0_u2 = hs_h_ref.node_fugacities[0]
hs_gauged_u2 = hs_h_ref.integrate("U(2)", fugacities=0, vector_factor=True)
hs_gauged_su2 = hs_h_ref.subs({xf0_u2: 1}).integrate(
    "SU(2)", fugacities=[yf0_1], vector_factor=True
)
q_u2 = q_flav.unframe(decouple_node=0)
q_su2 = mq.Quiver("SU(2)-2-[4]")
print(
    "Integrated U(2) == q_u2.higgs_hs():  ",
    hs_gauged_u2 == q_u2.higgs_hs(order=3),
)
print(
    "Integrated SU(2) == q_su2.higgs_hs():",
    hs_gauged_su2 == q_su2.higgs_hs(order=3),
)
```

```text
Integrated U(2) == q_u2.higgs_hs():   True
Integrated SU(2) == q_su2.higgs_hs(): True
```

---

## 5. Discrete Gauging & McKay ADE Kleinian Singularities $\mathbb{C}^2/\Gamma$

Molien's formula projects the Hilbert series of a polynomial ring under the action $\{g(\gamma)\}_{\gamma \in \Gamma}$ of a finite group $\Gamma$ of matrices onto its $\rho$-isotypic component by averaging over conjugacy classes,

$$
\mathrm{HS}^{\Gamma}_{\rho}(t) = \frac{1}{\lvert \Gamma \rvert} \sum_{C \subset \Gamma} \lvert C \rvert\, \overline{\chi_{\rho}(C)}\, \mathrm{HS}\big(g(C)\cdot \mathbf{z};\, t\big) \, . \tag{4}
$$

[`integrate_series`](../reference/hilbert_series.md#mqtools.integrate_series) provides tables of conjugacy classes for all finite McKay subgroups $\Gamma \subset \mathrm{SU}(2)$:

| `group` string | Finite Subgroup $\Gamma \subset \mathrm{SU}(2)$ | Order $\lvert \Gamma \rvert$ | McKay Singularity $\mathbb{C}^2/\Gamma$ |
| :--- | :--- | :---: | :---: |
| `"Zn"` (e.g., `"Z3"`) | Cyclic $\mathbb{Z}_n$ ($z_1 \mapsto \omega^k$ on $z_1 + z_1^{-1}$) | $n$ | $A_{n-1}$ |
| `"BDn"` (e.g., `"BD2"`) | Binary dihedral $\mathrm{BD}_n = \mathrm{Dic}_n$ | $4n$ | $D_{n+2}$ |
| `"BT"` | Binary tetrahedral $2T$ | $24$ | $E_6$ |
| `"BO"` | Binary octahedral $2O$ | $48$ | $E_7$ |
| `"BI"` | Binary icosahedral $2I$ | $120$ | $E_8$ |

Each matrix $g \in \Gamma \subset \mathrm{SU}(2)$ acts on a series in two fugacities $(z_1, z_2)$ through its fundamental eigenvalues $(\lambda_1, \lambda_2)$. Single-fugacity characters require specifying how $z_1$ transforms. Under a non-abelian subgroup ($\mathrm{BD}_n$ through $\mathrm{BI}$), `representation="fundamental"` sets $z_1 = \lambda_1$ so that $z_1 + z_1^{-1} = \operatorname{tr}_{\mathbf{2}}(g)$, while `representation="torus"` sets $z_1 = \lambda_1 / \lambda_2 = \lambda_1^2$ on center-invariant polynomials such as $z_1 + 1 + z_1^{-1}$ to factor the action through $\Gamma / \{\pm \mathbf{1}_2\} \subset \mathrm{SO}(3)$. Abelian groups do not distinguish between the two options, since $z_1$ takes the root-of-unity value $\omega^k$ for both `"Zn"` and `"Z2 x Z2"`.

### 5.1 Cyclic and Binary Dihedral Quotients ($A_{n-1}$ and $D_{n+2}$)

Let us project $\mathbb{C}^2$ over $\mathbb{Z}_3$ and $\mathrm{BD}_2 = Q_8$ to obtain the Kleinian surface singularities $A_2$ ($uv = w^3$) and $D_4$ ($x^2 + y^2 z + z^3 = 0$).

```python
import mqtools as mq

c2_cartan = mq.pe("(z_1 + 1/z_1) * t", order=12)
c2_fund = mq.pe("(z_1 + z_2) * t", order=12)
hs_a2 = c2_cartan.integrate("Z3", fugacities="z_1")
hs_d4 = c2_fund.integrate(
    "BD2", fugacities="z_1, z_2", representation="fundamental"
)
print("C^2 / Z3  (A2): PL =", hs_a2.pl())
print("C^2 / BD2 (D4): PL =", hs_d4.pl())
```

```text
C^2 / Z3  (A2): PL = t**2 + 2*t**3 - t**6
C^2 / BD2 (D4): PL = 2*t**4 + t**6 - t**12
```

### 5.2 Exceptional Binary Polyhedral Quotients ($E_6$ and $E_7$)

Molien averaging over $\mathrm{BT}$ (order $24$) and $\mathrm{BO}$ (order $48$) up to degree $t^{12}$ isolates the three Klein invariants of $\mathbb{C}^2/\mathrm{BT}$ at degrees $(6, 8, 12)$ and the first two invariants of $\mathbb{C}^2/\mathrm{BO}$ at degrees $(8, 12)$.

```python
import mqtools as mq

c2_fund = mq.pe("(z_1 + z_2) * t", order=12)
hs_e6 = c2_fund.integrate(
    "BT", fugacities="z_1, z_2", representation="fundamental"
)
hs_e7 = c2_fund.integrate(
    "BO", fugacities="z_1, z_2", representation="fundamental"
)
print("C^2 / BT (E6) HS:", hs_e6, "| PL:", hs_e6.pl())
print("C^2 / BO (E7) HS:", hs_e7, "| PL:", hs_e7.pl())
```

```text
C^2 / BT (E6) HS: 1 + t**6 + t**8 + 2*t**12 | PL: t**6 + t**8 + t**12
C^2 / BO (E7) HS: 1 + t**8 + t**12 | PL: t**8 + t**12
```

---

## 6. Permutation Symmetries and Character Projections

[`integrate_series`](../reference/hilbert_series.md#mqtools.integrate_series) also averages series in $n$ fugacities $z_1, \dots, z_n$ over symmetric groups `"Sn"` or alternating groups `"Altn"`, supporting projections onto non-trivial representations via `irrep_chi` as well as custom lists of conjugacy classes.

### 6.1 Symmetric, Alternating, and Sign Projections

The alternating subgroup $\mathrm{Alt}_3 \cong \mathbb{Z}_3$ has index two inside $S_3$. This restriction decomposes the $\mathrm{Alt}_3$-invariant ring into the trivial $S_3$ singlet `[1, 1, 1]` and the sign representation (`irrep_chi=[1, -1, 1]`), where the sign sector is generated at degree three by the Vandermonde determinant.

```python
import mqtools as mq

poly3 = mq.pe("(z_1 + z_2 + z_3) * t", order=4)
hs_s3_triv = poly3.integrate("S3", fugacities="z_1, z_2, z_3")
hs_s3_sign = poly3.integrate(
    "S3", fugacities="z_1, z_2, z_3", irrep_chi=[1, -1, 1]
)
hs_alt3 = poly3.integrate("Alt3", fugacities="z_1, z_2, z_3")
print("S3 singlet (trivial):     ", hs_s3_triv)
print("S3 sign isotypic:         ", hs_s3_sign)
print("Alt3 == S3_triv + S3_sign:", hs_alt3 == hs_s3_triv + hs_s3_sign)
```

```text
S3 singlet (trivial):      1 + t + 2*t**2 + 3*t**3 + 4*t**4
S3 sign isotypic:          t**3 + t**4
Alt3 == S3_triv + S3_sign: True
```

### 6.2 Custom Finite Matrix Groups (`conjugacy_classes`)

The `conjugacy_classes` keyword accepts `(class_size, eigenvalues)` tuples for any finite group of diagonalizable matrices, such as $\mathbb{Z}_4 \subset \mathrm{SU}(2)$ acting on $\mathbb{C}^2$ to give the $A_3$ singularity ($\mathrm{PL} = t^2 + 2t^4 - t^8$).

```python
import sympy as sp
import mqtools as mq

c2_fund = mq.pe("(z_1 + z_2) * t", order=8)
z4_classes = [
    (1, [1, 1]),
    (1, [-1, -1]),
    (1, [sp.I, -sp.I]),
    (1, [-sp.I, sp.I]),
]
hs_custom_z4 = mq.integrate_series(
    c2_fund, fugacities="z_1, z_2", conjugacy_classes=z4_classes
)
print("Custom Z4 on C^2 (A3): HS =", hs_custom_z4)
print("Custom Z4 on C^2 (A3): PL =", hs_custom_z4.pl())
```

```text
Custom Z4 on C^2 (A3): HS = 1 + t**2 + 3*t**4 + 3*t**6 + 5*t**8
Custom Z4 on C^2 (A3): PL = t**2 + 2*t**4 - t**8
```

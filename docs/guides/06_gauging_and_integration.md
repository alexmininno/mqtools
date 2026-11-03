# 06. Gauging, Haar Measures & Weyl Integration

Gauging a continuous or discrete symmetry projects a refined Hilbert series onto its gauge-invariant subsector (or onto a specific non-trivial representation isotypic component). `mqtools` provides both **continuous Molien--Weyl contour integration** across all classical and exceptional Lie groups and **discrete Molien averaging** over finite subgroups of $\mathrm{SU}(2)$ and symmetric/alternating permutation groups.

---

## 1. Reduced Weyl Haar Measures (`haar_measure`)

For a compact reductive Lie group $G$ of rank $r$, the Weyl integration formula reduces integration over the group manifold $G$ to a multi-contour integral over the maximal torus $T = \mathrm{U}(1)^r$. Using the Weyl symmetry of the integrand, `mqtools` employs the **reduced (positive-root) Haar measure**:

$$
\oint_{T} \prod_{i=1}^{r} \frac{\mathrm{d}z_i}{2\pi \mathrm{i} z_i} \, \Delta_+(z)\, f(z) = \mathrm{CT}_{\mathbf{z}}\!\Big[ \Delta_+(z)\, f(z) \Big], \qquad \Delta_+(z) = \prod_{\alpha \in \Phi^+(G)} \left(1 - z^{\alpha}\right),
$$

where $\mathrm{CT}_{\mathbf{z}}[\,\cdot\,]$ extracts the constant term ($z_1^0 \cdots z_r^0$).

The function [`haar_measure(algebra, rank=None, epsilon=0, fugacity_prefix="z", slansky=False)`](../reference/hilbert_series.md#mqtools.haar_measure) returns `(measure_series, variables_list)` in fundamental-weight (Dynkin) coordinates:

```python
import mqtools as mq

for grp in ["U(1)", "SU(2)", "SU(3)", "USp(4)", "SO(4)", "G2"]:
    mu, z = mq.haar_measure(grp)
    print(f"{grp:6s} | fugacities = {str(z):12s} | Delta_+(z) = {mu}")
```

```text
U(1)   | fugacities = [z_1]        | Delta_+(z) = 1
SU(2)  | fugacities = [z_1]        | Delta_+(z) = 1 - z_1**2
SU(3)  | fugacities = [z_1, z_2]   | Delta_+(z) = (1 - z_2**2/z_1)*(-z_1*z_2 + 1)*(-z_1**2/z_2 + 1)
USp(4) | fugacities = [z_1, z_2]   | Delta_+(z) = (1 - z_1**2)*(1 - z_2)*(1 - z_2**2/z_1**2)*(-z_1**2/z_2 + 1)
SO(4)  | fugacities = [z_1, z_2]   | Delta_+(z) = (1 - z_1**2)*(1 - z_2**2)
G2     | fugacities = [z_1, z_2]   | Delta_+(z) = (1 - z_1)*(1 - z_2)*(1 - z_2**2/z_1**3)*(1 - z_2/z_1)*(-z_1**2/z_2 + 1)*(-z_1**3/z_2 + 1)
```

---

## 2. Highest-Weight Lookups, Bifundamental Characters & Schur Orthogonality

To construct matter and adjoint integrands, `mqtools` provides:

- [`get_dynkin(algebra, rank=None, irrep="fundamental", slansky=False)`](../reference/hilbert_series.md#mqtools.get_dynkin): Returns the highest-weight Dynkin label list `[a_1, ..., a_r]` for `"fundamental"`, `"antifundamental"`, or `"adjoint"` representations.
- [`higgs_bifundamental_character(u_algebra, u_highest_weight="fundamental", v_algebra=None, v_highest_weight=None, u_fugacities=None, v_fugacities=None, slansky=False)`](../reference/hilbert_series.md#mqtools.higgs_bifundamental_character): Evaluates the full hypermultiplet character $(Q, \tilde{Q}) \in (R_U \otimes \bar{R}_V) \oplus (\bar{R}_U \otimes R_V)$, supporting both 4-argument shorthand `(u_alg, v_alg, u_fugs, v_fugs)` and 6-argument explicit representation forms.

You can verify **Schur character orthogonality** $\langle \chi_\lambda, \chi_\mu \rangle_G = \delta_{\lambda\mu}$ directly via [`integrate_series`](../reference/hilbert_series.md#mqtools.integrate_series):

```python
haar_su3, y_su3 = mq.haar_measure("SU(3)", fugacity_prefix="y")
hw_fund = mq.get_dynkin("SU(3)", irrep="fundamental")
hw_anti = mq.get_dynkin("SU(3)", irrep="antifundamental")
hw_adj = mq.get_dynkin("SU(3)", irrep="adjoint")

chi_3 = mq.irrep_character("SU(3)", hw_fund, y_su3)
chi_3b = mq.irrep_character("SU(3)", hw_anti, y_su3)
chi_8 = mq.irrep_character("SU(3)", hw_adj, y_su3)

norm_adj = mq.integrate_series(chi_8 * chi_8, "SU(3)", fugacities=y_su3)
singlet_3_3b = mq.integrate_series(chi_3 * chi_3b, "SU(3)", fugacities=y_su3)

print("SU(3) Dynkin labels (fund, anti, adj):", hw_fund, hw_anti, hw_adj)
print("<chi_8 * chi_8>_{SU(3)}    =", norm_adj)
print("<chi_3 * chi_3bar>_{SU(3)} =", singlet_3_3b)
```

```text
SU(3) Dynkin labels (fund, anti, adj): [1, 0] [0, 1] [1, 1]
<chi_8 * chi_8>_{SU(3)}    = 1
<chi_3 * chi_3bar>_{SU(3)} = 1
```

---

## 3. Manual Assembly of the Higgs Branch Molien--Weyl Integral

In a $3\mathrm{d}\ \mathcal{N}=4$ gauge theory with gauge group $G$, hypermultiplet representation $\mathcal{R}_H$, and complexified moment-map ($F$-term) relations valued in $\mathfrak{g}_{\mathbb{C}}$, the Higgs branch Hilbert series in half-hypermultiplet grading (`double_charge=True`) is given by the Molien--Weyl integral

$$
\mathrm{HS}_{\mathcal{H}}(t, \mathbf{x}) = \oint_{T_G} \mathrm{d}\mu_G(\mathbf{z}) \, \mathrm{PE}\!\Big[\chi_{\mathcal{R}_H}(\mathbf{z}, \mathbf{x})\, t - \chi_{\mathrm{adj}(G)}(\mathbf{z})\, t^2\Big].
$$

Setting `vector_factor=True` in [`integrate_series`](../reference/hilbert_series.md#mqtools.integrate_series) (or `hs.integrate(..., vector_factor=True)`) automatically supplies the $F$-term subtraction factor $\mathrm{PE}[-\chi_{\mathrm{adj}(G)}(\mathbf{z})\, t^{p_{\text{vec}}}]$.

Let us assemble the Higgs branch of $\mathrm{SU}(2) - [4]$ from scratch using `higgs_bifundamental_character`, `pe`, and `.integrate(..., vector_factor=True)`, and compare it with `q.higgs_hs()`:

```python
_, z_vars = mq.haar_measure("SU(2)", fugacity_prefix="z")

# 1. Bifundamental hypermultiplet character for SU(2) - [4] (unrefined flavor = 1)
chi_hyp = mq.higgs_bifundamental_character("SU(2)", "SU(4)", z_vars, 1)

# 2. Free hypermultiplet Plethystic Exponential PE[chi_hyp * t] up to t^6
pe_matter = chi_hyp.pe(order=6)

# 3. Weyl integration over SU(2) with vector_factor=True (F-terms at t^2)
hs_manual = pe_matter.integrate("SU(2)", fugacities=z_vars, vector_factor=True, vector_power=2)

q_sqcd = mq.Quiver("SU(2) - [4]")
hs_builtin = q_sqcd.higgs_hs(order=3, double_charge=True)

print("Manual Molien-Weyl HS: ", hs_manual)
print("Built-in q.higgs_hs(): ", hs_builtin)
print("Exact agreement:       ", hs_manual == hs_builtin)
```

```text
Manual Molien-Weyl HS:  1 + 28*t**2 + 300*t**4 + 1925*t**6
Built-in q.higgs_hs():  1 + 28*t**2 + 300*t**4 + 1925*t**6
Exact agreement:        True
```

---

## 4. Gauging Flavor Nodes on the Coulomb & Higgs Branches

![Gauging and Unframing Quivers](../assets/images/gauging_unframing_quivers.png)

### Coulomb Branch Unframing (`q.unframe`)

On the Coulomb branch, converting a flavor node $[N]$ into a unitary gauge node $\mathrm{U}(N)$ via `q.unframe(decouple_node=node_id)` promotes the background flavor mass parameters into dynamical magnetic fluxes:

```python
q_framed = mq.Quiver("[1]-2-[3]")
q_unframed = q_framed.unframe(decouple_node=0)  # Converts [1]_0 into gauge U(1)_0 -> 1-2-[3]

print("Framed [1]-2-[3] Coulomb HS:  ", q_framed.coulomb_hs(order=3))
print("Unframed 1-2-[3] Coulomb HS:  ", q_unframed.coulomb_hs(order=3))
```

```text
Framed [1]-2-[3] Coulomb HS:   1 + 3*t + 9*t**2 + 18*t**3
Unframed 1-2-[3] Coulomb HS:   1 + 8*t + 35*t**2 + 111*t**3
```

### Higgs Branch Flavor Gauging via `hs.integrate(..., vector_factor=True)`

Conversely, on the Higgs branch, starting from a theory with a flavor node $[N]$ and gauging that flavor symmetry into a dynamical $\mathrm{U}(N)$ or $\mathrm{SU}(N)$ gauge node is achieved directly on the refined Higgs branch Hilbert series by calling `hs.integrate("U(N)", fugacities=node_id, vector_factor=True)`:

```python
q_flav = mq.Quiver("[2]-2-[4]")
hs_h_ref = q_flav.higgs_hs(order=3, refined=[0])
yf0_1, xf0_u2 = hs_h_ref.node_fugacities[0]

# 1. Gauge full U(2) = SU(2) x U(1) on node 0
hs_gauged_u2 = hs_h_ref.integrate("U(2)", fugacities=0, vector_factor=True)

# 2. Gauge only the SU(2) subgroup on node 0 (specializing the U(1) fugacity xf0_u2 = 1)
hs_gauged_su2 = hs_h_ref.subs({xf0_u2: 1}).integrate("SU(2)", fugacities=[yf0_1], vector_factor=True)

q_u2 = q_flav.unframe(decouple_node=0)
q_su2 = mq.Quiver("SU(2)-2-[4]")

print("Integrated U(2) == q_u2.higgs_hs():  ", hs_gauged_u2 == q_u2.higgs_hs(order=3))
print("Integrated SU(2) == q_su2.higgs_hs():", hs_gauged_su2 == q_su2.higgs_hs(order=3))
```

```text
Integrated U(2) == q_u2.higgs_hs():   True
Integrated SU(2) == q_su2.higgs_hs(): True
```

---

## 5. Discrete Gauging & McKay ADE Kleinian Singularities $\mathbb{C}^2/\Gamma$

Given a finite group $\Gamma$ acting on a polynomial ring via matrices $\{g(\gamma)\}_{\gamma \in \Gamma}$, the Molien formula computes the invariant Hilbert series by averaging over the conjugacy classes $C \subset \Gamma$:

$$
\mathrm{HS}^{\Gamma}(t) = \frac{1}{|\Gamma|} \sum_{C \subset \Gamma} |C|\, \overline{\chi_{\rho}(C)}\, \mathrm{HS}\big(g(C)\cdot \mathbf{z};\, t\big).
$$

`integrate_series` has built-in discrete subgroup tables for all **McKay ADE finite subgroups $\Gamma \subset \mathrm{SU}(2)$**:

| `group` string | Finite Subgroup $\Gamma \subset \mathrm{SU}(2)$ | Order $|\Gamma|$ | McKay Singularity $\mathbb{C}^2/\Gamma$ |
| :--- | :--- | :---: | :---: |
| `"Zn"` (e.g., `"Z3"`) | Cyclic $\mathbb{Z}_n$ (`representation="torus"` on $z_1 + z_1^{-1}$) | $n$ | $A_{n-1}$ |
| `"BDn"` (e.g., `"BD2"`) | Binary dihedral $\mathrm{BD}_n = \mathrm{Dic}_n$ | $4n$ | $D_{n+2}$ |
| `"BT"` | Binary tetrahedral $2T$ | $24$ | $E_6$ |
| `"BO"` | Binary octahedral $2O$ | $48$ | $E_7$ |
| `"BI"` | Binary icosahedral $2I$ | $120$ | $E_8$ |

```python
c2_cartan = mq.pe("(z_1 + 1/z_1) * t", order=12)
c2_fund = mq.pe("(z_1 + z_2) * t", order=12)

hs_a2 = c2_cartan.integrate("Z3", fugacities="z_1", representation="torus")
hs_d4 = c2_fund.integrate("BD2", fugacities="z_1, z_2", representation="fundamental")
hs_e6 = c2_fund.integrate("BT", fugacities="z_1, z_2", representation="fundamental")

print("C^2 / Z3  (A2): PL =", hs_a2.pl())
print("C^2 / BD2 (D4): PL =", hs_d4.pl())
print("C^2 / BT  (E6): PL =", hs_e6.pl())
```

```text
C^2 / Z3  (A2): PL = t**2 + 2*t**3 - t**6
C^2 / BD2 (D4): PL = 2*t**4 + t**6 - t**12
C^2 / BT  (E6): PL = t**6 + t**8 + t**12
```

---

## 6. Permutation Symmetries ($S_n, \mathrm{Alt}_n$) & Isotypic Projections (`irrep_chi`)

When a series depends on $n$ interchangeable fugacities $z_1, \dots, z_n$, `integrate_series` supports:

- Symmetric groups `"Sn"` (e.g., `"S3"`, `"S4"`) and alternating groups `"Altn"` (e.g., `"Alt3"`).
- **Isotypic projection** (`irrep_chi=[...]`): Projects onto a non-trivial irreducible representation $\rho$ of $\Gamma$ (such as the sign representation `[1, -1, 1]` of $S_3$) instead of the trivial singlet `[1, 1, 1]`.
- **Custom finite groups** (`conjugacy_classes=[(size, [lambda_1, ..., lambda_k]), ...]`).

```python
poly3 = mq.pe("(z_1 + z_2 + z_3) * t", order=4)

hs_s3_triv = poly3.integrate("S3", fugacities="z_1, z_2, z_3")
hs_s3_sign = poly3.integrate("S3", fugacities="z_1, z_2, z_3", irrep_chi=[1, -1, 1])
hs_alt3 = poly3.integrate("Alt3", fugacities="z_1, z_2, z_3")

print("S3 singlet (trivial): ", hs_s3_triv)
print("S3 sign isotypic:     ", hs_s3_sign)
print("Alt3 singlet:         ", hs_alt3)
print("Alt3 == S3_triv + S3_sign:", hs_alt3 == hs_s3_triv + hs_s3_sign)
```

```text
S3 singlet (trivial):  1 + t + 2*t**2 + 3*t**3 + 4*t**4
S3 sign isotypic:      t**3 + t**4
Alt3 singlet:          1 + t + 2*t**2 + 4*t**3 + 5*t**4
Alt3 == S3_triv + S3_sign: True
```

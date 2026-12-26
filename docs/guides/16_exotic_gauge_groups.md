# 16. Exotic Gauge Groups, Global Forms & Generalized Matter

In this guide, we extend [`Quiver`](../reference/quiver.md#mqtools.Quiver) and [`QuiverNode`](../reference/core.md#mqtools.QuiverNode) beyond connected unitary and orthosymplectic quivers to general 3d $\mathcal{N}=4$ gauge groups and matter representations (see [`tutorials/16_exotic_gauge_groups_global_forms_and_generalized_matter.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/16_exotic_gauge_groups_global_forms_and_generalized_matter.py)). We first compare the connected forms $\mathrm{SO}(N)$ and $\mathrm{Spin}(N)$ with the disconnected groups $\mathrm{O}^\pm(N)$ and $\mathrm{Pin}^\pm(N)$, including rank-zero $\mathrm{O}^\pm(1) \cong \mathbb{Z}_2$ nodes coupled to $\mathrm{USp}(2n)$ half-hypermultiplets. All five exceptional Lie algebras ($G_2, F_4, E_6, E_7, E_8$) are supported as well. Finally, we introduce rank-$2$ tensor or determinant loops and signed or multi-node hyperedges on [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult), together with fixed-charge ungauging and linear constraints on the magnetic lattice.

---

## 1. Orthogonal, Spin & Pin Global Gauge Forms

A 3d $\mathcal{N}=4$ gauge node with Lie algebra $\mathfrak{so}(N)$ ($B_r$ for $N = 2r + 1$ and $D_r$ for $N = 2r$) admits global forms distinguished by its magnetic lattice and by a discrete theta angle $\theta \in \{0, \pi\}$. Gauging charge conjugation $\mathbb{Z}_2^{\mathcal{C}}$ with parity sign $\eta = e^{i\theta} = \pm 1$ on odd-sum monopole sectors gives

$$
\mathrm{HS}_{\mathcal{C}}\bigl(\mathrm{O}^\pm(N)\bigr) = \frac{1}{2}\Bigl(\mathrm{HS}_{\mathcal{C}}^{+}\bigl(\mathrm{SO}(N), \eta = \pm 1\bigr) + \mathrm{HS}_{\mathcal{C}}^{-}\bigl(\mathrm{SO}(N)\bigr)\Bigr) \, . \tag{1}
$$

### 1.1 Connected $\mathrm{SO}(N)$ vs. Simply Connected $\mathrm{Spin}(N)$ Gauge Nodes

An $\mathrm{SO}(N)$ gauge node sums over the coweight lattice $P^\vee(\mathrm{SO}(N)) = \mathbb{Z}^r$ (and over spinor cosets in $\mathbb{Z} + \tfrac{1}{2}$ when `half_integer=True`), carrying a nontrivial second Stiefel--Whitney class $w_2$. Passing `"Spin(N)"` restricts the monopole sum to the coroot sublattice $\sum_{a=1}^r m_a \in 2\mathbb{Z}$ and projects out monopole operators charged under the magnetic $\mathbb{Z}_2$ symmetry. In particular, $\mathrm{Spin}(3) \cong \mathrm{SU}(2)$. Therefore, `Spin(3)-[USp(6)]` reproduces the Coulomb branch of `SU(2)-[SO(6)]`, whereas its Higgs branch agrees with `SO(3)-[USp(6)]` since the center $\mathbb{Z}_2 \subset \mathrm{Spin}(3)$ acts trivially on gauge-invariant mesons built from vector hypermultiplets.

```python
import mqtools as mq

q_so3 = mq.Quiver("SO(3)-[USp(6)]")
q_spin3 = mq.Quiver("Spin(3)-[USp(6)]")
q_su2 = mq.Quiver("SU(2)-[SO(6)]")
print("SO(3)-[USp(6)]   CB:", q_so3.coulomb_hs(order=6))
print("Spin(3)-[USp(6)] CB:", q_spin3.coulomb_hs(order=6))
print(
    "Matches SU(2) CB & SO(3) HB:",
    q_spin3.coulomb_hs(order=6) == q_su2.coulomb_hs(order=6),
    q_spin3.higgs_hs(order=4) == q_so3.higgs_hs(order=4),
)
```

```text
SO(3)-[USp(6)]   CB: 1 + 2*t**2 + t**3 + 3*t**4 + 2*t**5 + 4*t**6
Spin(3)-[USp(6)] CB: 1 + t**2 + 2*t**4 + t**5 + 2*t**6
Matches SU(2) CB & SO(3) HB: True True
```

### 1.2 Disconnected $\mathrm{O}^\pm(N)$, $\mathrm{Pin}^\pm(N)$ & Rank-Zero $\mathrm{O}^\pm(1)$ Global Forms

Disconnected orthogonal and pin labels ($\mathrm{O}(N)$, $\mathrm{O}^\pm(N)$, $\mathrm{Pin}^\pm(N)$) in [`Quiver`](../reference/quiver.md#mqtools.Quiver) set `QuiverNode.global_form` and `QuiverNode.discrete_theta` before applying (1), while rank-zero $\mathrm{O}^\pm(1)$ nodes gauge $\mathbb{Z}_2$ on half-hypermultiplets of adjacent $\mathrm{USp}(2n)$ nodes. For odd $N = 2r + 1$, $-\mathbb{1}_N \in \mathrm{O}(N) \setminus \mathrm{SO}(N)$ acts as the identity on $\mathfrak{so}(N)$ and removes all odd-$m$ Casimir invariants at $\theta = \pi$, so $\mathrm{O}^-(3)$ agrees with $\mathrm{Spin}(3)$ and $\mathrm{Pin}^\pm(3)$ on $\mathcal{M}_C$.

```python
import mqtools as mq

for gf in ["O+(3)", "O-(3)", "Pin+(3)", "Pin-(3)"]:
    q_str = f"{gf}-[USp(6)]"
    q = mq.Quiver(q_str)
    nd0 = q.nodes[0]
    print(
        f"{q_str:<16} | form={nd0.global_form:<4} theta={nd0.discrete_theta} | CB = {q.coulomb_hs(order=6)}"
    )
print(
    "O+(1) vs O-(1) CB:",
    mq.Quiver("O+(1)-USp(2)-[SO(6)]").coulomb_hs(order=4, warn=False),
    "|",
    mq.Quiver("O-(1)-USp(2)-[SO(6)]").coulomb_hs(order=4, warn=False),
)
```

```text
O+(3)-[USp(6)]   | form=O+   theta=+ | CB = 1 + 2*t**2 + t**3 + 3*t**4 + 2*t**5 + 4*t**6
O-(3)-[USp(6)]   | form=O-   theta=- | CB = 1 + t**2 + 2*t**4 + t**5 + 2*t**6
Pin+(3)-[USp(6)] | form=Pin+ theta=+ | CB = 1 + t**2 + 2*t**4 + t**5 + 2*t**6
Pin-(3)-[USp(6)] | form=Pin- theta=- | CB = 1 + t**2 + 2*t**4 + t**5 + 2*t**6
O+(1) vs O-(1) CB: 1 + t**2 + t**3 + 2*t**4 | 1 + t**(3/2) + t**2 + t**(5/2) + t**3 + t**(7/2) + 2*t**4
```

### 1.3 Parity-Anomaly Checks on Half-Hypermultiplets

At zero Chern--Simons level, half-hypermultiplets cancel the 3d $\mathbb{Z}_2$ parity anomaly on a continuous gauge group $G_v$ if and only if the Dynkin index sum $I_{\text{half}}(v) = \sum_{j \in \text{half}} I_{\text{long}}(G_v, \mathcal{R}_j|_{G_v})$ is even. Whenever $I_{\text{half}}(v)$ is odd, `mqtools` issues an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning). `USp(2)-[SO(7)]`, for instance, has $I_{\text{half}} = 7$ and triggers this warning, whereas coupling $\mathrm{O}^+(1)$ in `O+(1)-USp(2)-[SO(5)]` shifts the sum to $I_{\text{half}} = 1 + 5 = 6$. Likewise, `E7-[SO(6)]` is free of the parity anomaly since $I_{\text{long}}(E_7, \mathbf{56}) = 12$.

```python
import warnings
import mqtools as mq

for spec in ["USp(2)-[SO(7)]", "O+(1)-USp(2)-[SO(5)]", "E7-[SO(6)]"]:
    q = mq.Quiver(spec)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hs = q.coulomb_hs(order=4)
    msgs = [
        str(w.message)
        for w in caught
        if issubclass(w.category, mq.MqtoolsWarning)
    ]
    print(f"{spec:<20} | warnings={len(msgs)} | CB = {hs}")
    if msgs:
        print("  warning:", msgs[0])
```

```text
USp(2)-[SO(7)]       | warnings=1 | CB = 1 + t**(3/2) + t**2 + t**(5/2) + t**3 + t**(7/2) + 2*t**4
  warning: Nodes #0 (USp(2), I_half=7) carry an odd half-hypermultiplet Dynkin index sum, inducing a 3d Z_2 parity anomaly at zero Chern--Simons level. Proceeding with formal moduli-space evaluation...
O+(1)-USp(2)-[SO(5)] | warnings=0 | CB = 1 + 2*t**2 + t**3 + 3*t**4
E7-[SO(6)]           | warnings=0 | CB = 1 + 2*t**2 + t**3 + 4*t**4
```

### 1.4 Cyclic Unitary Center Quotients ($\mathrm{PSU}$, $\mathrm{SU}/\mathbb{Z}_d$, $\mathrm{U}/\mathbb{Z}_k$)

Beyond orthogonal $\mathrm{Spin}$, $\mathrm{O}^\pm$, and $\mathrm{Pin}^\pm$ forms (and the centerless groups $E_6/\mathbb{Z}_3$ or $E_7/\mathbb{Z}_2$ in Section 2.1), unitary nodes admit cyclic quotients by a subgroup of their center, written `"PSU"`, `"SU/Z{d}"`, and `"U/Z{k}"`. Here, $d$ divides $N$ while $k \ge 1$. Notice that $\mathrm{SU}(N)/\mathbb{Z}_1$ reduces to $\mathrm{SU}(N)$, whereas $\mathrm{SU}(N)/\mathbb{Z}_N$ coincides with $\mathrm{PSU}(N)$ on both branches. On [`QuiverNode`](../reference/core.md#mqtools.QuiverNode), `cyclic_quotient_order` stores the divisor $d$ or $k$, so that `coulomb_hs` sums over all fractional cosets $m_{u,a} \in \mathbb{Z} + r_u / k$ allowed by Dirac quantization ([arXiv:2203.16550](https://arxiv.org/abs/2203.16550)) modulo the continuous matter kernel. Framing by fundamental flavors pins adjacent gauge fluxes back to the integer lattice $\mathbb{Z}$. When matter charges vanish modulo $k$ (or along unframed trees of bifundamentals), however, fractional sectors enter at $\Delta \in \frac{1}{2}\mathbb{Z}$ and contribute extra spin-$\frac{1}{2}$ and spin-$1$ generators to the chiral ring on $\mathcal{M}_C$. These fractional cosets arise on unframed 3d mirrors of Argyres--Douglas SCFTs whenever a central $\mathrm{SU}(N)$ junction is replaced by $\mathrm{PSU}(N)$ or $\mathrm{SU}(N)/\mathbb{Z}_d$, matching an overall `cyclic_quotient` divisor on the parent quiver. Let us compare $\mathrm{U}(2)/\mathbb{Z}_3$ with $\mathrm{U}(2)$ on a charge-$(3, -3)$ hypermultiplet below.

```python
import mqtools as mq

for spec in ["PSU(3)", "SU(4)/Z2", "U(3)/Z3", "E6_Ad", "E7_Ad"]:
    nd = mq.QuiverNode(spec)
    print(
        f"{spec:<8} | alg={nd.algebra:<2} form={str(nd.global_form):<5} "
        f"q_order={nd.cyclic_quotient_order}"
    )
q_u_z3 = mq.Quiver(["U(1)", "U(2)/Z3"], [(0, 1, ((1, 3, -3),))])
q_u = mq.Quiver(["U(1)", "U(2)"], [(0, 1, ((1, 3, -3),))])
print(
    "U(2)/Z3 vs U(2) CB:",
    q_u_z3.coulomb_hs(order=2, warn=False),
    "|",
    q_u.coulomb_hs(order=2, warn=False),
)
```

```text
PSU(3)   | alg=SU form=PSU   q_order=3
SU(4)/Z2 | alg=SU form=SU/Z2 q_order=2
U(3)/Z3  | alg=U  form=U/Z3  q_order=3
E6_Ad    | alg=E6 form=Ad    q_order=1
E7_Ad    | alg=E7 form=Ad    q_order=1
U(2)/Z3 vs U(2) CB: 1 + 4*t**(1/2) + 10*t + 20*t**(3/2) + 35*t**2 | 1 + 2*t**(1/2) + 4*t + 8*t**(3/2) + 13*t**2
```

---

## 2. Exceptional Simple Gauge Groups ($G_2, F_4, E_6, E_7, E_8$)

We support all five exceptional Lie algebras ($G_2, F_4, E_6, E_7, E_8$) in `mqtools`. With Cartan ranks $r \in \{2, 4, 6, 7, 8\}$ and minimal representations of dimension $N \in \{7, 26, 27, 56, 248\}$, the Gaiotto--Witten excess of an exceptional node $v$ coupled to $N_f$ minimal hypermultiplets reads

$$
e_v = T(\mathcal{R}_{\text{min}})\, N_f - 2 h^\vee(\mathfrak{g}_v) \, . \tag{2}
$$

### 2.1 Coulomb-Branch Monopole Series for $G_2, F_4, E_6, E_7, E_8$

`Quiver.coulomb_hs` sums dominant fluxes $m$ over the Weyl chamber using the root pairings $\langle \alpha, m \rangle \in \mathbb{Z}$ and the weights $\langle w, m \rangle$ of the minimal representation together with the Casimir prefactor $P_{\mathfrak{g}}(t; m)$ of each stabilizer. Both balanced ($e_v = 0$) and overbalanced ($e_v \ge 1$) exceptional nodes keep positive conformal dimensions on all nonzero fluxes. Note that $\mathfrak{e}_6$ and $\mathfrak{e}_7$ also admit centerless quotients. We select them with `global_form="Ad"` (or by parsing `"E6_Ad"` and `"E7_Ad"` from quiver strings), which enlarges the magnetic lattice to $P^\vee(\mathfrak{g})$ so that Dirac quantization permits adjoint hypermultiplets while rejecting minimal $\mathbf{27}$ or $\mathbf{56}$ matter charged under the center.

```python
import mqtools as mq

for q_str in [
    "G2-[USp(8)]",
    "G2-[USp(10)]",
    "F4-[U(3)]",
    "E6-[U(4)]",
    "E7-[SO(6)]",
    "E8-[U(2)]",
]:
    q = mq.Quiver(q_str)
    nd0 = q.nodes[0]
    hs = q.coulomb_hs(order=4, warn=False)
    print(
        f"{q_str:<12} | r={nd0.rank}, N={nd0.N:<3}, e={nd0.excess_number:+g} | CB = {hs}"
    )
```

```text
G2-[USp(8)]  | r=2, N=7  , e=+0 | CB = 1 + 2*t**2 + t**3 + 4*t**4
G2-[USp(10)] | r=2, N=7  , e=+1 | CB = 1 + t**2 + 2*t**4
F4-[U(3)]    | r=4, N=26 , e=+0 | CB = 1 + 2*t**2 + t**3 + 4*t**4
E6-[U(4)]    | r=6, N=27 , e=+0 | CB = 1 + 2*t**2 + t**3 + 4*t**4
E7-[SO(6)]   | r=7, N=56 , e=+0 | CB = 1 + 2*t**2 + t**3 + 4*t**4
E8-[U(2)]    | r=8, N=248, e=+0 | CB = 1 + t**2 + t**4
```

### 2.2 Higgs-Branch Molien--Weyl Integration & Wreathing on Exceptional Nodes

On the Higgs branch, `Quiver.higgs_hs` integrates the plethystic integrand against the Haar kernel of $\mathfrak{g}$ (as in `[U(3)]-G2` with seven-dimensional $G_2$ fundamentals), while `Quiver.wreathed_hs` folds symmetric quivers containing exceptional nodes.

```python
import mqtools as mq

q_g2_u3 = mq.Quiver("[U(3)]-G2")
hb_unr = q_g2_u3.higgs_hs(order=3, refined=False)
hb_ref = q_g2_u3.higgs_hs(order=2, refined=True)
cb_g2_z2 = mq.Quiver("G2 - [USp(10)] - G2").wreathed_hs(
    "Z2", branch="coulomb", order=4
)
print("[U(3)]-G2 HB (unrefined):", hb_unr)
print(
    "[U(3)]-G2 HB unrefines  :",
    hb_ref.unrefine() == q_g2_u3.higgs_hs(order=2, refined=False),
)
print("G2-[USp(10)]-G2 / Z2 CB :", cb_g2_z2)
```

```text
[U(3)]-G2 HB (unrefined): 1 + 21*t + 20*t**(3/2) + 231*t**2 + 350*t**(5/2) + 1855*t**3
[U(3)]-G2 HB unrefines  : True
G2-[USp(10)]-G2 / Z2 CB : 1 + t**2 + 3*t**4
```

---

## 3. Generalized Single-Node Matter (`add_matter` & `@` Qualifiers)

Single-node tensor and determinant hypermultiplets can be attached with [`add_matter`](../reference/core.md#mqtools.add_matter) or through the `@adj`, `@asym`, `@sym`, and `@det` suffixes in quiver strings. Their contributions to the monopole conformal dimension are of the following form:

$$
\Delta_{\mathcal{R}}(m) = \begin{cases}
\frac{1}{2}\sum_{\alpha \in \Phi} \lvert \langle \alpha, m \rangle \rvert & \text{for } \mathcal{R} = \text{adjoint } (\texttt{@adj}), \\
\frac{1}{2}\sum_{a < b} \lvert m_a + m_b \rvert & \text{for } \mathcal{R} = \Lambda^2 V \ (\texttt{@asym}), \\
\frac{1}{2}\sum_{a \le b} \lvert m_a + m_b \rvert & \text{for } \mathcal{R} = \mathrm{Sym}^2 V \ (\texttt{@sym}), \\
\frac{1}{2}\bigl\lvert q \sum_{a=1}^N m_a \bigr\rvert & \text{for } \mathcal{R} = \det(V)^q \ (\texttt{@det}) \, .
\end{cases} \tag{3}
$$

![Exotic Gauge and Generalized Matter Quivers](../assets/images/exotic_gauge_and_matter_quivers.png)

### 3.1 Antisymmetric & Determinant Matter (`add_matter` and `@` Notation)

We can attach multiple single-node channels with `q.add_matter(0, rep=...)` or [`mq.add_matter`](../reference/core.md#mqtools.add_matter), which merge into a self-loop tuple `(0, 0)` matching quiver strings such as `"(2)@asym@det-[4]"` on both branches.

```python
import mqtools as mq

q_matter = mq.Quiver("(2)").add_matter(0, rep="antisymmetric", count=1)
mq.add_matter(q_matter, 0, rep="determinant", count=1, charge=1)
q_matter.add_matter(0, rep="fundamental", count=4)
q_str = mq.Quiver.from_string("(2)@asym@det-[4]")
print("Edges:", q_matter.edges(data=True))
print("Excess match:", q_matter.excess == q_str.excess, q_matter.excess)
print("CB HS (order=3):", q_matter.coulomb_hs(order=3, decoupling_node=False))
print("HB HS (order=4):", q_matter.higgs_hs(order=4, refined=False))
```

```text
Edges: [(0, 0, {'weight': ((1, 1, 'antisymmetric'), (1, 1, 'determinant'))}), (0, 1, {'weight': 1})]
Excess match: True {0: 2}
CB HS (order=3): 1 + t + 5*t**2 + 8*t**3
HB HS (order=4): 1 + 19*t + 24*t**(3/2) + 173*t**2 + 328*t**(5/2) + 1162*t**3 + 2312*t**(7/2) + 6130*t**4
```

### 3.2 Symmetric & Traceless Rank-2 Tensor Loops

Rank-two tensors often contain a gauge-singlet trace. The option `traceless=True` in `add_matter` removes that singlet mode from symmetric tensors on $\mathrm{SO}(N)$ as well as from antisymmetric tensors on $\mathrm{USp}(2n)$ and adjoints on $\mathrm{U}(N)$, whereas $\mathrm{Sym}^2(\mathbf{N})$ on $\mathrm{SU}(N)$ is already irreducible. On `(SO(3))-[USp(4)]`, removing the $t^{1/2}$ trace lowers $\dim_{\mathbb{H}}\mathcal{M}_H$ from $9$ to $8$.

```python
import mqtools as mq

q_so3_full = mq.Quiver("(SO(3))-[USp(4)]").add_matter(
    0, rep="symmetric", count=1, traceless=False
)
q_so3_tr = mq.Quiver("(SO(3))-[USp(4)]").add_matter(
    0, rep="symmetric", count=1, traceless=True
)
print(
    "Full Sym^2(SO(3))     : dim_HB =",
    q_so3_full.dim_hb,
    "| HB =",
    q_so3_full.higgs_hs(order=2),
)
print(
    "Traceless Sym^2(SO(3)): dim_HB =",
    q_so3_tr.dim_hb,
    "| HB =",
    q_so3_tr.higgs_hs(order=2),
)
```

```text
Full Sym^2(SO(3))     : dim_HB = 9 | HB = 1 + 2*t**(1/2) + 16*t + 58*t**(3/2) + 261*t**2
Traceless Sym^2(SO(3)): dim_HB = 8 | HB = 1 + 13*t + 28*t**(3/2) + 161*t**2
```

---

## 4. Signed Edges, Multi-Node Hyperedges & Lattice Constraints

In Sicilian and generalized 3d $\mathcal{N}=4$ quivers, hypermultiplets or half-hypermultiplets can couple $p \ge 2$ gauge and flavor nodes in a tensor product $\bigotimes_{k=1}^p R_k^{(q_k)}$. Their contribution to the monopole conformal dimension reads

$$
\Delta_{\text{hyper}}(m) = \frac{m_{\text{eff}}}{2} \sum_{w_1 \in \Omega(R_1)} \cdots \sum_{w_p \in \Omega(R_p)} \left\lvert \sum_{k=1}^p q_k \langle w_k, m^{(k)} \rangle \right\rvert \, , \tag{4}
$$

where $m_{\text{eff}} = \frac{1}{2}$ when `matter="half"` (`half=True`) on pseudoreal or real tensor products.

### 4.1 Parallel Signed Unitary Edges

Whereas an ordinary bifundamental edge between $\mathfrak{u}(N_1)$ and $\mathfrak{u}(N_2)$ has charges $(+1, -1)$, we can attach several `(u, v, (mult, q_u, q_v))` tuples to the same pair of vertices to build a multi-channel bond. On $\mathrm{U}(1) - \mathrm{U}(1)$, for instance, pairing `(1, 1, 1)` with `(1, 1, -1)` recovers the integer-flux sector of $\mathrm{SO}(2) - \mathrm{SO}(2)$ on $\mathcal{M}_C$.

```python
import mqtools as mq

q_par = mq.Quiver(
    ["U(1)", "U(1)", "[U(2)]"],
    [(0, 1, (1, 1, 1)), (0, 1, (1, 1, -1)), (0, 2, 1), (1, 2, 1)],
)
q_so2 = mq.Quiver(
    ["SO(2)", "SO(2)", "[USp(2)]"], [(0, 1, 1), (0, 2, 1), (1, 2, 1)]
)
cb_par = q_par.coulomb_hs(order=6, decoupling_node=False)
cb_so2 = q_so2.coulomb_hs(order=6, decoupling_node=False, half_integer=False)
print("Merged edge (0, 1)  :", q_par.edges(data=True)[0])
print("Parallel U(1)-U(1)  :", cb_par)
print("Matches SO(2)-SO(2) :", cb_par == cb_so2)
```

```text
Merged edge (0, 1)  : (0, 1, {'weight': ((1, 1, 1), (1, 1, -1))})
Parallel U(1)-U(1)  : 1 + 2*t + 7*t**2 + 16*t**3 + 29*t**4 + 50*t**5 + 79*t**6
Matches SO(2)-SO(2) : True
```

### 4.2 Multi-Node Hyperedges (`add_hyperedge` & `hyperedges`)

We attach $p$-node hypermultiplets (`matter="full"`) or half-hypermultiplets (`matter="half"`) for $p \ge 3$ with `Quiver.add_hyperedge` or `hyperedges`. Both enter node-excess and collective monopole checks (flagging the $\Delta = 0$ diagonal monopole on $\mathrm{SU}(2)^2 \times [\mathrm{USp}(4)]$ below even though each node has $e_v = 1$) as well as wreathed [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) computations.

```python
import mqtools as mq

q_half = mq.Quiver(["SU(2)", "SU(2)", "[USp(4)]"], []).add_hyperedge(
    [0, 1, 2], multiplicity=1, matter="half", reps=["fundamental"] * 3
)
he = [{"nodes": [0, 1, 2], "multiplicity": 1, "charges": [1, 1, -1]}]
q_tri = mq.Quiver(
    ["U(1)", "U(1)", "[U(2)]"], [(0, 2, 1), (1, 2, 1)], hyperedges=he
)
print("Half-trifund excess:", q_half.excess, "| status:", q_half.classification)
print("Wreathed trifund CB:", q_tri.wreathed_hs("Z2", branch="coulomb", order=3))
print("Wreathed trifund HB:", q_tri.wreathed_hs("Z2", branch="higgs", order=3))
```

```text
Half-trifund excess: {0: 1, 1: 1} | status: Bad
Wreathed trifund CB: 1 + t + 5*t**2 + 8*t**3
Wreathed trifund HB: 1 + 7*t + 12*t**(3/2) + 32*t**2 + 68*t**(5/2) + 145*t**3
```

### 4.3 Fixed-Charge Ungauging, Magnetic Trace Constraints & Discrete Gauging

The option `ungauge_mode="fixed-charge"` pins one flux entry $0 \in m_{u_0}$ inside the Weyl chamber of the decoupling node while removing its $(1 - t)^{-1}$ Casimir factor. Through `lattice_constraints`, we can also impose homogeneous relations $\sum_k c_k \sum_a m_{u_k, a} = 0$ on unitary fluxes without decoupling an extra $\mathrm{U}(1)$ vector multiplet, whereas `discrete_gauging` gauges $\mathbb{Z}_2^{\mathcal{C}}$ charge conjugation or reflection on the chosen nodes.

```python
import mqtools as mq

q_fc = mq.Quiver(["U(2)", "U(2)"], [(0, 1, 3)])
cb_fc = q_fc.coulomb_hs(
    3, decoupling_node=0, ungauge_mode="fixed-charge", warn=False
)
q_lc = mq.Quiver(["U(2)", "U(2)"], [(0, 1, ((2, 1, 1), (1, 1, -1)))])
lc = [{"nodes": [0, 1], "coefficients": [1, -1]}]
cb_lc = q_lc.coulomb_hs(
    3, decoupling_node=False, lattice_constraints=lc, warn=False
)
q_dg = mq.Quiver("(SO(2)) - (USp(2))([SO(2)]) - (SO(2))")
cb_dg = q_dg.coulomb_hs(3, discrete_gauging=[0, 2], warn=False)
print("Fixed-charge U(2)===U(2) CB:", cb_fc)
print("Constrained m_0 - m_1 = 0  :", cb_lc)
print("Discrete gauging [0, 2] CB :", cb_dg)
```

```text
Fixed-charge U(2)===U(2) CB: 1 + 3*t + 17*t**2 + 43*t**3
Constrained m_0 - m_1 = 0  : 1 + t + 6*t**2 + 12*t**3
Discrete gauging [0, 2] CB : 1 + 7*t + 44*t**2 + 148*t**3
```

### 4.4 Trifundamental Quivers With Trivial Higgs Branches and Beyond

Quivers with multi-node hyperedges often have a central kernel $K = \ker\rho \cong \mathrm{U}(1)^k \times \mathbb{Z}_2^m$ acting trivially on every hypermultiplet (`arXiv:2612.00127`, Sections 4.2 and 5.1). Let us consider the trifundamental quiver $\mathrm{U}(2) \times (\mathrm{U}(3) - [\mathrm{U}(1)]) \times \mathrm{U}(3)$ ($\mathrm{Tri}_{233}$) coupled by a $(\mathbf{2}, \mathbf{3}, \mathbf{3})$ hypermultiplet. Framing node $1$ leaves an invariant subgroup $K \cong \mathrm{U}(1)$ generated by $(e^{i\theta}\mathbb{1}_2, \mathbb{1}_3, e^{-i\theta}\mathbb{1}_3)$, which `mqtools` decouples over $\mathbb{Q}$ to obtain $(\dim_{\mathbb{H}}\mathcal{M}_C, \dim_{\mathbb{H}}\mathcal{M}_H) = (7, 0)$ and $\mathrm{HS}_{\mathcal{H}}(t) = 1$. Refining the Coulomb-branch series allows `identify_algebra` to strip one free hypermultiplet ($\mathfrak{usp}(2)_{\text{free}}$) and identify $\mathfrak{g}_F = B_2 \cong \mathfrak{so}(5) \cong \mathfrak{usp}(4)$ on the six-dimensional interacting cone, whose series reads

$$
\mathrm{HS}_{\mathcal{C}}^{\text{int}}(t, \mathbf{z}) = \mathrm{PE}\!\bigl[-t\,\chi_{\text{free}}(\mathbf{z})\bigr] \, \mathrm{HS}_{\mathcal{C}}(t, \mathbf{z}) \, , \tag{5}
$$

where `double_charge=True` grades monopole operators by $t^{2\Delta}$.

```python
import mqtools as mq

t = mq.symbols("t", positive=True)
q_233 = mq.Quiver([2, 3, 3, "[1]"], [(1, 3, 1)]).add_hyperedge(
    [0, 1, 2], charges=[1, 1, 1], matter="full"
)
hs_233 = q_233.coulomb_hs(order=3, double_charge=True, refined=True)
m_233 = hs_233.identify_algebra()
hs_int = hs_233 * mq.pe(-t * m_233["free_hyper_character"], order=6).expr
print(
    "Tri233 dims & HB :",
    (int(q_233.dim_cb), int(q_233.dim_hb)),
    "| HB =",
    q_233.higgs_hs(order=2),
)
print("Interacting CB   :", hs_int.unrefine())
print("Symmetry & B2 HWG:", m_233["algebra"], "|", hs_int.to_hwg("B2"))
```

```text
Tri233 dims & HB : (7, 0) | HB = 1
Interacting CB   : 1 + 10*t**2 + 20*t**3 + 85*t**4 + 180*t**5 + 569*t**6
Symmetry & B2 HWG: B2 | 1 + m1_2**2*t**2 + m1_2**3*t**3 + (m1_1**3 + m1_1**2 + m1_1 + m1_2**4 + 1)*t**4 + (m1_1**2*m1_2 + m1_1*m1_2**3 + m1_2**5 + m1_2**3)*t**5 + (m1_1**3*m1_2**2 + m1_1**3 + 2*m1_1**2*m1_2**2 + m1_1*m1_2**2 + 2*m1_2**6 + 2*m1_2**2)*t**6
```

On orthosymplectic half-hyperedges such as $\mathrm{OOC}_{134}$ ($\mathrm{USp}(2) \times \mathrm{SO}(3) \times \mathrm{SO}(4)$ with $K \cong \mathbb{Z}_2$) and its quadrifundamental presentation $\mathrm{USp}(2)^3 \times \mathrm{SO}(3)$ ($K \cong \mathbb{Z}_2^2$), `coulomb_hs` sums over all $2^m$ half-integer cosets of $K$ by default. Applying `.resum()` recovers the rational function with palindromic numerator of degree $24$ in (`arXiv:2612.00127`, (5.2)), while replacing $\mathrm{SO}(4)$ by `"Spin(4)"` or `"O+(4)"` probes the global forms of the third node.

```python
import mqtools as mq

q_ooc = mq.Quiver(["USp(2)", "SO(3)", "SO(4)"], []).add_hyperedge(
    [0, 1, 2], matter="half"
)
q_quad = mq.Quiver(["USp(2)", "USp(2)", "USp(2)", "SO(3)"], []).add_hyperedge(
    [0, 1, 2, 3], matter="half"
)
hs_ooc = q_ooc.coulomb_hs(order=3, double_charge=True)
print(
    "OOC134 == Quad CB:",
    hs_ooc == q_quad.coulomb_hs(order=3, double_charge=True),
    "|",
    hs_ooc,
)
print("OOC134 resummed  :", q_ooc.coulomb_hs(order=14, double_charge=True).resum())
for gf in ["Spin(4)", "O+(4)"]:
    q_gf = mq.Quiver(["USp(2)", "SO(3)", gf], []).add_hyperedge(
        [0, 1, 2], matter="half"
    )
    print(f"OOC134 {gf:<7} CB:", q_gf.coulomb_hs(order=3, double_charge=True))
```

```text
OOC134 == Quad CB: True | 1 + 3*t**2 + 23*t**4 + 81*t**6
OOC134 resummed  : (1 + t**2 + 14*t**4 + 32*t**6 + 68*t**8 + 96*t**10 + 125*t**12 + 96*t**14 + 68*t**16 + 32*t**18 + 14*t**20 + t**22 + t**24)/((1 - t**2)**2*(1 - t**4)**4*(1 - t**6)**2)
OOC134 Spin(4) CB: 1 + 8*t**4 + 18*t**6
OOC134 O+(4)   CB: 1 + t**2 + 7*t**4 + 19*t**6
```

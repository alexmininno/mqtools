# 16. Exotic Gauge Groups, Global Forms & Generalized Matter

This guide covers orthogonal/Pin global gauge forms ($\mathrm{SO}(N), \mathrm{Spin}(N), \mathrm{O}^\pm(N), \mathrm{Pin}^\pm(N)$), exceptional simple gauge groups ($G_2, F_4, E_6, E_7, E_8$), single-node tensor/determinant matter (`add_matter`, `@adj`, `@asym`, `@sym`, `@det`), parallel signed edges, and multi-node hyperedges in `mqtools`, corresponding to [`tutorials/16_exotic_gauge_groups_global_forms_and_generalized_matter.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/16_exotic_gauge_groups_global_forms_and_generalized_matter.py).

---

## 1. Orthogonal, Spin & Pin Global Gauge Forms

In 3d $\mathcal{N}=4$ orthosymplectic gauge theories, a node with Lie algebra $\mathfrak{so}(N)$ ($B_r$ for $N=2r+1$, $D_r$ for $N=2r$) can be gauged with different global forms depending on:

1. **Fundamental group / magnetic lattice ($\mathrm{Spin}(N)$ vs. $\mathrm{SO}(N)$)**:
   - $\mathrm{SO}(N)$ has coweight lattice $P^\vee(\mathrm{SO}(N)) = \mathbb{Z}^r$ (or half-integer spinor fluxes when `half_integer=True`), allowing non-trivial second Stiefel--Whitney class $w_2$.
   - $\mathrm{Spin}(N)$ restricts the magnetic flux lattice to the coroot sublattice $Q^\vee(\mathfrak{so}(N)) \subset \mathbb{Z}^r$ where $\sum_{a=1}^r m_a \in 2\mathbb{Z}$.
2. **Charge conjugation $\mathbb{Z}_2^C$ & discrete theta angle $\theta \in \{0, \pi\}$ ($\mathrm{O}^\pm(N), \mathrm{Pin}^\pm(N)$)**:
   - Gauging the outer/inner charge conjugation $\mathbb{Z}_2^C$ projects the Casimir dressing factor onto $\mathbb{Z}_2^C$-invariant polynomials (folding the root system where applicable) and weights monopole sectors with odd magnetic flux $\sum_a m_a \equiv 1 \pmod 2$ by a sign $\eta = \pm 1$ according to

$$
\mathrm{HS}_{\mathcal{C}}\bigl(\mathrm{O}^\pm(N)\bigr) = \frac{1}{2}\Bigl(\mathrm{HS}_{\mathcal{C}}^{+}\bigl(\mathrm{SO}(N), \eta=\pm 1\bigr) + \mathrm{HS}_{\mathcal{C}}^{-}\bigl(\mathrm{SO}(N)\bigr)\Bigr).
$$

`mqtools` parses `"SO(N)"`, `"Spin(N)"`, `"O(N)"`, `"O+(N)"`, `"O-(N)"`, `"Pin+(N)"`, and `"Pin-(N)"` in quiver strings:

```python
import mqtools as mq

for gf in ["SO(3)", "Spin(3)", "O+(3)", "O-(3)", "Pin+(3)", "Pin-(3)"]:
    q_str = f"{gf}-[USp(6)]"
    q = mq.Quiver(q_str)
    nd0 = q.nodes[0]
    hs = q.coulomb_hs(order=6)
    print(f"{q_str:<16} | form={str(nd0.global_form):<5} theta={str(nd0.discrete_theta):<4} | CB HS = {hs}")
```

```text
SO(3)-[USp(6)]   | form=None  theta=None | CB HS = 1 + 2*t**2 + t**3 + 3*t**4 + 2*t**5 + 4*t**6
Spin(3)-[USp(6)] | form=Spin  theta=None | CB HS = 1 + t**2 + 2*t**4 + t**5 + 2*t**6
O+(3)-[USp(6)]   | form=O+    theta=+    | CB HS = 1 + 2*t**2 + t**3 + 3*t**4 + 2*t**5 + 4*t**6
O-(3)-[USp(6)]   | form=O-    theta=-    | CB HS = 1 + t**2 + 2*t**4 + t**5 + 2*t**6
Pin+(3)-[USp(6)] | form=Pin+  theta=+    | CB HS = 1 + t**2 + 2*t**4 + t**5 + 2*t**6
Pin-(3)-[USp(6)] | form=Pin-  theta=-    | CB HS = 1 + t**2 + 2*t**4 + t**5 + 2*t**6
```

---

## 2. Exceptional Simple Gauge Groups ($G_2, F_4, E_6, E_7, E_8$)

`mqtools` supports all five exceptional simple Lie algebras (`"G2"`, `"F4"`, `"E6"`, `"E7"`, `"E8"`) as gauge or flavor nodes on both the Coulomb and Higgs branches:

- On the **Coulomb branch**, magnetic fluxes $m$ are summed over the fundamental Weyl chamber of the coroot lattice using exact root pairings $\langle \alpha, m \rangle$, fundamental matter weights $\langle w, m \rangle$, and Weyl stabilizer Casimir degrees $P_{\mathfrak{g}}(t; m)$.
- On the **Higgs branch**, the Molien--Weyl integrand uses the exact positive-root Haar measure and fundamental representation weights (such as the $7$-dimensional representation of $G_2$, the $26$-dimensional representation of $F_4$, and the $27$-dimensional representation of $E_6$):

```python
for q_str, ord_k in [("G2-[USp(8)]", 5), ("G2-[USp(10)]", 4), ("F4-[U(3)]", 4), ("E6-[U(4)]", 4), ("E7-[SO(6)]", 4)]:
    q = mq.Quiver(q_str)
    nd0 = q.nodes[0]
    hs = q.coulomb_hs(order=ord_k, warn=False)
    print(f"{q_str:<12} | r={nd0.rank}, excess={nd0.excess_number:+g} ({q.classification}) | CB HS = {hs}")
```

```text
G2-[USp(8)]  | r=2, excess=+0 (Good) | CB HS = 1 + 2*t**2 + t**3 + 4*t**4 + 3*t**5
G2-[USp(10)] | r=2, excess=+1 (Good) | CB HS = 1 + t**2 + 2*t**4
F4-[U(3)]    | r=4, excess=+0 (Good) | CB HS = 1 + 2*t**2 + t**3 + 4*t**4
E6-[U(4)]    | r=6, excess=+0 (Good) | CB HS = 1 + 2*t**2 + t**3 + 4*t**4
E7-[SO(6)]   | r=7, excess=+0 (Good) | CB HS = 1 + 2*t**2 + t**3 + 4*t**4
```

---

## 3. Generalized Single-Node Matter (`add_matter` & `@` Qualifiers)

Beyond standard bifundamental hypermultiplets, a gauge node $u$ can carry hypermultiplets in single-node tensor representations $\mathcal{R} \in \{\text{adjoint}, \text{antisymmetric}, \text{symmetric}, \text{determinant}\}$ via [`Quiver.add_matter`](../reference/core.md#mqtools.Quiver.add_matter) (or top-level [`add_matter`](../reference/core.md#mqtools.add_matter)) or string qualifiers `@adj`, `@asym`, `@sym`, and `@det`:

- **`@adj` (`rep="adjoint"`)**: Adjoint hypermultiplet; contributes $\frac{1}{2}\sum_{\alpha \in \Phi} |\langle \alpha, m \rangle|$ to $\Delta(m)$.
- **`@asym` (`rep="antisymmetric"`)**: Rank-2 antisymmetric tensor $\Lambda^2 V$; contributes $\frac{1}{2}\sum_{a < b} |m_a + m_b|$ to $\Delta(m)$.
- **`@sym` (`rep="symmetric"`)**: Rank-2 symmetric tensor $\mathrm{Sym}^2 V$ (with optional `traceless=True`); contributes $\frac{1}{2}\sum_{a \le b} |m_a + m_b|$ to $\Delta(m)$.
- **`@det` (`rep="determinant"`)**: Determinant representation $\det(V)^q$ of $\mathrm{U}(N)$; contributes $\frac{1}{2}|q \sum_{a=1}^N m_a|$ to $\Delta(m)$.

![Exotic Gauge and Generalized Matter Quivers](../assets/images/exotic_gauge_and_matter_quivers.png)

```python
q_matter = mq.Quiver("(2)")
q_matter.add_matter(0, rep="antisymmetric", count=1)
mq.add_matter(q_matter, 0, rep="determinant", count=1, charge=1)
q_matter.add_matter(0, rep="fundamental", count=4)
q_matter_str = mq.Quiver.from_string("(2)@asym@det-[4]")
print("Edges:", q_matter.edges(data=True))
print("Excess match:", q_matter.excess == q_matter_str.excess, q_matter.excess)
print("CB HS (order=3):", q_matter.coulomb_hs(order=3, decoupling_node=False))
print("HB HS (order=4):", q_matter.higgs_hs(order=4, refined=False))
```

```text
Edges: [(0, 0, {'weight': ((1, 1, 'antisymmetric'), (1, 1, 'determinant'))}), (0, 1, {'weight': 1})]
Excess match: True {0: 2}
CB HS (order=3): 1 + t + 5*t**2 + 8*t**3
HB HS (order=4): 1 + 19*t + 24*t**(3/2) + 173*t**2 + 328*t**(5/2) + 1162*t**3 + 2312*t**(7/2) + 6130*t**4
```

---

## 4. Parallel Signed Unitary Edges & Multi-Node Hyperedges

### Parallel Signed Unitary Edges
A standard bifundamental edge between $\mathfrak{u}(N_1)$ and $\mathfrak{u}(N_2)$ transforms in $(\mathbf{N}_1, \overline{\mathbf{N}}_2)$ with charges $(q_1, q_2) = (+1, -1)$ and monopole dimension $\frac{1}{2}\sum_{a,b} |m_{1,a} - m_{2,b}|$. Passing `[(u, v, (mult, q_u, q_v))]` attaches generalized signed edges of charge $(q_u, q_v)$, which merge into a multi-channel tuple when parallel edges are added between the same pair of nodes. For instance, combining a $(+1, +1)$ and a $(+1, -1)$ edge between two $\mathfrak{u}(1)$ nodes reproduces the $\mathrm{SO}(2) - \mathrm{SO}(2)$ orthosymplectic bifundamental:

```python
q_par_signed = mq.Quiver(
    ["U(1)", "U(1)", "[U(2)]"],
    [(0, 1, (1, 1, 1)), (0, 1, (1, 1, -1)), (0, 2, 1), (1, 2, 1)],
)
q_so2_pair = mq.Quiver(
    ["SO(2)", "SO(2)", "[USp(2)]"],
    [(0, 1, 1), (0, 2, 1), (1, 2, 1)],
)
print("Merged edge (0, 1):", q_par_signed.edges(data=True)[0])
print("CB HS (parallel U(1)-U(1)):", q_par_signed.coulomb_hs(order=6, decoupling_node=False))
print("Matches SO(2)-SO(2):", q_par_signed.coulomb_hs(order=6, decoupling_node=False) == q_so2_pair.coulomb_hs(order=6, decoupling_node=False, half_integer=False))

q_half_trifund = mq.Quiver(["SU(2)", "SU(2)", "[USp(4)]"], []).add_hyperedge(
    [0, 1, 2],
    multiplicity=1,
    matter="half",
    reps=["fundamental", "fundamental", "fundamental"],
)
print("SU(2)xSU(2)x[USp(4)] half-trifund excess:", [q_half_trifund[i].excess_number for i in (0, 1)])
```

```text
Merged edge (0, 1): (0, 1, {'weight': ((1, 1, 1), (1, 1, -1))})
CB HS (parallel U(1)-U(1)): 1 + 2*t + 7*t**2 + 16*t**3 + 29*t**4 + 50*t**5 + 79*t**6
Matches SO(2)-SO(2): True
SU(2)xSU(2)x[USp(4)] half-trifund excess: [1, 1]
```

### Multi-Node Hyperedges (`add_hyperedge`)
In 3d $\mathcal{N}=4$ theories (such as Sicilian or Class $\mathcal{S}$ fixtures), a single hypermultiplet or half-hypermultiplet can transform in the tensor product $\bigotimes_{k=1}^p R_k$ of $p \ge 3$ gauge or flavor groups. Use [`Quiver.add_hyperedge`](../reference/core.md#mqtools.Quiver.add_hyperedge) (or `hyperedges=[...]`) to attach $p$-uniform hyperedges; on the Coulomb branch, a hyperedge contributes

$$
\Delta_{\text{hyper}}(m) = \frac{m_{\text{eff}}}{2} \sum_{w_1 \in \Omega(R_1)} \cdots \sum_{w_p \in \Omega(R_p)} \left| \sum_{k=1}^p q_k \langle w_k, m^{(k)} \rangle \right|,
$$

where $m_{\text{eff}} = \frac{1}{2}$ for `matter="half"` (`half=True`) on pseudoreal/real tensor products.

# 15. Global Lie Groups, Centers & Discrete Anomalies

In this guide, we use [`LieGroupCenter`](../reference/lie_algebras.md#mqtools.LieGroupCenter) and [`GlobalLieGroup`](../reference/lie_algebras.md#mqtools.GlobalLieGroup) to compare connected compact Lie groups $G = \widetilde{G}/Z_{\text{quot}}$ with the same Lie algebra $\mathfrak{g}$. Each subgroup $Z_{\text{quot}} \subset Z(\widetilde{G})$ fixes $\pi_1(G) \cong Z_{\text{quot}}$. We show how $Z_{\text{quot}}$ selects the highest-weight representations of $\mathfrak{g}$ that descend to single-valued bundles on $G$, and how the generalized Stiefel--Whitney class in $H^2(B\mathbb{Z}_m, \pi_1(G))$ obstructs gauging an order-$m$ inner automorphism.

---

## 1. Universal-Cover Centers from the Smith Normal Form

Let us consider a simply connected compact Lie group $\widetilde{G}$ of rank $r$ with Cartan matrix $A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle$. Simple coroots expand in fundamental coweights as $\alpha_j^\vee = \sum_{i=1}^r A_{ij}\omega_i^\vee$. Hence, the center $Z(\widetilde{G})$ is given by the quotient of the coweight lattice $P^\vee \cong \mathbb{Z}^r$ by the coroot sublattice $Q^\vee = A\mathbb{Z}^r$, namely

$$
Z(\widetilde{G}) \cong P^\vee / Q^\vee \cong \mathbb{Z}^r / A \mathbb{Z}^r \, . \tag{1}
$$

We diagonalize $A$ over $\mathbb{Z}$ using [`LieGroupCenter`](../reference/lie_algebras.md#mqtools.LieGroupCenter) and [`mq.center_of`](../reference/lie_algebras.md#mqtools.center_of). From the integer **Smith normal form** $U A V = S = \mathrm{diag}(d_1, \dots, d_r)$, each invariant factor $d_q \ge 2$ contributes a cyclic summand $\mathbb{Z}_{d_q}$ through the projection $[c] = (U c) \bmod \mathrm{diag}(S)$, while the minuscule nodes ($a_i = 1$) generate all nontrivial elements of the center. Central characters follow from the same unimodular matrices. On an irreducible module of highest weight $\Lambda$, any element $z \in Z(\widetilde{G})$ lifted to a coweight representative $\mu_z^\vee$ acts as a rational root of unity whose phase is given by

$$
\chi_\Lambda(z) = \exp\bigl(2\pi i \langle \Lambda, \mu_z^\vee \rangle\bigr) = e^{2\pi i \phi(\Lambda, z)} \, , \qquad \phi(\Lambda, z) = (\Lambda^T V) S^{-1} (U c_z) \bmod 1 \in \mathbb{Q}/\mathbb{Z} \, . \tag{2}
$$

### 1.1 Universal-Cover Centers & Minuscule Nodes (`center_of`)

[`mq.center_of`](../reference/lie_algebras.md#mqtools.center_of) returns the center $Z(\widetilde{G})$ and the minuscule Dynkin indices for any simple Lie algebra (giving $\mathbb{Z}_2 \times \mathbb{Z}_2$ on $\mathrm{Spin}(8)$).

```python
import mqtools as mq

for alg in ["A3", "B3", "D4", "E6", "E8"]:
    c = mq.center_of(alg)
    print(
        f"{alg:3s} | Z(G_sc) = {c.group_name:7s} | order = {c.order} | "
        f"minuscule = {c.minuscule_nodes}"
    )
```

```text
A3  | Z(G_sc) = Z4      | order = 4 | minuscule = (1, 2, 3)
B3  | Z(G_sc) = Z2      | order = 2 | minuscule = (1,)
D4  | Z(G_sc) = Z2 x Z2 | order = 4 | minuscule = (1, 3, 4)
E6  | Z(G_sc) = Z3      | order = 3 | minuscule = (1, 6)
E8  | Z(G_sc) = 1       | order = 1 | minuscule = ()
```

### 1.2 Central Character Phases & Coweight Representatives

Let us inspect the central characters on $\mathrm{Spin}(8)$ next. [`LieGroupCenter.coweight_representative`](../reference/lie_algebras.md#mqtools.LieGroupCenter.coweight_representative) lifts each central element $z \in Z(\widetilde{G})$ to a minimal coweight in the fundamental basis, while [`LieGroupCenter.character_phase`](../reference/lie_algebras.md#mqtools.LieGroupCenter.character_phase) computes the rational phase $\phi(\Lambda, z) \in [0, 1)$ defined in `(2)` for any highest-weight tuple $\Lambda$. Triality permutes the three eight-dimensional modules of $D_4$. Because the center $\mathbb{Z}_2 \times \mathbb{Z}_2$ contains three elements of order two, each nontrivial element acts trivially on one of the three modules ($\mathbf{8}_v$ or one of the two chiral spinors $\mathbf{8}_s$ and $\mathbf{8}_c$) while multiplying the remaining two representations by $-1$. This pairing between central $\mathbb{Z}_2$ subgroups and representation kernels explains why quotienting $\mathrm{Spin}(8)$ by different $\mathbb{Z}_2$ factors produces three topologically isomorphic yet representation-distinct global groups. Only representations with $\phi(\Lambda, z) \in \mathbb{Z}$ survive in the quotient. Adjoint states, by contrast, carry zero phase under every central element and descend to all global forms of $D_4$.

```python
import mqtools as mq

c_d4 = mq.center_of("D4")
reps_d4 = {"8_v": (1, 0, 0, 0), "8_s": (0, 0, 1, 0), "8_c": (0, 0, 0, 1)}
for z in c_d4.elements[1:]:
    phases = {k: str(c_d4.character_phase(w, z)) for k, w in reps_d4.items()}
    print(
        f"z={z} (coweight {c_d4.coweight_representative(z)}) -> phases={phases}"
    )
```

```text
z=(0, 1) (coweight (0, 0, 0, 1)) -> phases={'8_v': '1/2', '8_s': '1/2', '8_c': '0'}
z=(1, 0) (coweight (1, 0, 0, 0)) -> phases={'8_v': '0', '8_s': '1/2', '8_c': '1/2'}
z=(1, 1) (coweight (0, 0, 1, 0)) -> phases={'8_v': '1/2', '8_s': '0', '8_c': '1/2'}
```

---

## 2. Global Compact Lie Groups $G = \widetilde{G}/Z_{\text{quot}}$

Every connected compact Lie group $G$ with Lie algebra $\mathfrak{g}$ takes the form

$$
G = \widetilde{G} / Z_{\text{quot}} \, , \qquad Z_{\text{quot}} \subset Z(\widetilde{G}) \, , \tag{3}
$$

with fundamental group $\pi_1(G) \cong Z_{\text{quot}}$ and center $Z(G) = Z(\widetilde{G}) / Z_{\text{quot}}$.

### 2.1 Enumerating Connected Global Forms (`global_forms`, `lie_group`)

[`mq.lie_group`](../reference/lie_algebras.md#mqtools.lie_group) constructs a [`GlobalLieGroup`](../reference/lie_algebras.md#mqtools.GlobalLieGroup) from standard labels such as $\mathrm{SU}(4)$ or $\mathrm{PSU}(4)$, including the semispinor quotients $\mathrm{Ss}(8)$ and $\mathrm{Sc}(8)$ together with $\mathrm{Spin}(8)$ and $\mathrm{SO}(8)$. [`mq.global_forms`](../reference/lie_algebras.md#mqtools.global_forms) enumerates every connected quotient of $\widetilde{G}$. [`mq.simply_connected_group`](../reference/lie_algebras.md#mqtools.simply_connected_group) returns the universal cover $\widetilde{G}$ at the top of the quotient lattice, whereas [`mq.adjoint_group`](../reference/lie_algebras.md#mqtools.adjoint_group) returns the centerless adjoint form $G_{\text{ad}}$ at the bottom (such as $\mathrm{PSO}(8)$ for $D_4$, where $Z_{\text{quot}} = \mathbb{Z}_2 \times \mathbb{Z}_2$).

```python
import mqtools as mq

for g in mq.global_forms("D4"):
    print(
        f"{g.standard_name:8s} | pi_1 = {g.fundamental_group_name:7s} | "
        f"Z(G) = {g.center_name:7s} | quotient = {g.quotient_subgroup}"
    )
```

```text
Spin(8)  | pi_1 = 1       | Z(G) = Z2 x Z2 | quotient = ((0, 0),)
Sc(8)    | pi_1 = Z2      | Z(G) = Z2      | quotient = ((0, 0), (0, 1))
SO(8)    | pi_1 = Z2      | Z(G) = Z2      | quotient = ((0, 0), (1, 0))
Ss(8)    | pi_1 = Z2      | Z(G) = Z2      | quotient = ((0, 0), (1, 1))
PSO(8)   | pi_1 = Z2 x Z2 | Z(G) = 1       | quotient = ((0, 0), (0, 1), (1, 0), (1, 1))
```

### 2.2 Representation Selection Rules (`admits_representation`)

An irreducible representation $V(\Lambda)$ of $\mathfrak{g}$ descends from $\widetilde{G}$ to a single-valued representation of $G = \widetilde{G}/Z_{\text{quot}}$ if and only if $Z_{\text{quot}}$ acts as the identity on $V(\Lambda)$, i.e.,

$$
\phi(\Lambda, z) = 0 \pmod 1 \qquad \forall\, z \in Z_{\text{quot}} \, . \tag{4}
$$

We test `(4)` on weight tuples or [`Representation`](../reference/lie_algebras.md#mqtools.Representation) and [`RepSum`](../reference/lie_algebras.md#mqtools.RepSum) objects with [`GlobalLieGroup.admits_representation`](../reference/lie_algebras.md#mqtools.GlobalLieGroup.admits_representation). For $D_6 = \mathfrak{so}(12)$, $\mathrm{Ss}(12)$ keeps $\mathbf{32}_s$ while projecting out $\mathbf{12}_v$ and $\mathbf{32}_c$, whereas $\mathrm{Sc}(12)$ exchanges the two spinor chiralities.

```python
import mqtools as mq

reps_d6 = {
    "12_v": (1, 0, 0, 0, 0, 0),
    "32_s": (0, 0, 0, 0, 1, 0),
    "32_c": (0, 0, 0, 0, 0, 1),
    "66_adj": (0, 1, 0, 0, 0, 0),
}
for form_name in ["Spin(12)", "SO(12)", "Ss(12)", "Sc(12)", "PSO(12)"]:
    g = mq.lie_group(form_name)
    allowed = [k for k, hw in reps_d6.items() if g.admits_representation(hw)]
    print(f"{form_name:8s} admits: {allowed}")
```

```text
Spin(12) admits: ['12_v', '32_s', '32_c', '66_adj']
SO(12)   admits: ['12_v', '66_adj']
Ss(12)   admits: ['32_s', '66_adj']
Sc(12)   admits: ['32_c', '66_adj']
PSO(12)  admits: ['66_adj']
```

---

## 3. Stiefel--Whitney Lifting Obstructions & Discrete 't Hooft Anomalies

Suppose we gauge an inner automorphism $\sigma \in \mathrm{Inn}(\mathfrak{g})$ of finite order $m$, parametrized on $\widetilde{G}$ by the fractional coweight $\mu_\sigma^\vee = \frac{1}{m}\sum_{i=1}^r s_i \omega_i^\vee$. Taking the $m$-th power on $\widetilde{G}$ gives the central element

$$
z_{\text{obs}} = \exp\bigl(2\pi i m \mu_\sigma^\vee\bigr) \in Z(\widetilde{G}) \, . \tag{5}
$$

For $\sigma$ to descend to an order-$m$ (or divisor-order) transformation inside $G = \widetilde{G}/Z_{\text{quot}}$, $z_{\text{obs}}$ must lie inside the quotient subgroup $Z_{\text{quot}} = \pi_1(G)$, as checked by `lands_in_group`. Otherwise, $\sigma^m$ remains a nontrivial element of $Z(G)$. When $z_{\text{obs}} \in Z_{\text{quot}}$, lifting a background $\mathbb{Z}_m \to G$ bundle to $\widetilde{G}$ is obstructed by the generalized **Stiefel--Whitney class** (`obstruction_class`)

$$
[z_{\text{obs}}] \in H^2\bigl(B\mathbb{Z}_m, \pi_1(G)\bigr) \cong \pi_1(G) / m\,\pi_1(G) \, . \tag{6}
$$

Whenever $[z_{\text{obs}}] \neq 0$, gauging $\mathbb{Z}_m$ carries a discrete 't Hooft anomaly unless $G$ is further quotiented so that $z_{\text{obs}} \in m\,\pi_1(G)$.

### 3.1 Kac Automorphism Lifting Obstructions (`lifting_obstruction`)

We compute both the descent condition and the cohomology class `(6)` using [`mq.lifting_obstruction`](../reference/lie_algebras.md#mqtools.lifting_obstruction) (aliased as [`mq.stiefel_whitney_obstruction`](../reference/lie_algebras.md#mqtools.stiefel_whitney_obstruction)). Each call returns a [`LiftingObstruction`](../reference/lie_algebras.md#mqtools.LiftingObstruction) summary. Let us trace this check on the inner order-$2$ Kac involution $\mathbf{s} = (1, 1, 0, 0, 0, 0)$ of $D_5 = \mathfrak{so}(10)$, which fixes the subalgebra $D_4 \oplus \mathfrak{u}(1)$ and produces the central square $z_{\text{obs}} = (2,) \in \mathbb{Z}_4 \cong Z(\mathrm{Spin}(10))$. In $\mathrm{Spin}(10)$, the quotient subgroup $Z_{\text{quot}}$ is trivial, so the lifted transformation has order $4$ rather than $2$ and fails to close as an involution. The intermediate quotient $\mathrm{SO}(10) = \mathrm{Spin}(10)/\mathbb{Z}_2$ absorbs $z_{\text{obs}}$ into $Z_{\text{quot}} \cong \mathbb{Z}_2$, allowing the involution to close at order $2$ in the quotient group while generating a nonvanishing second Stiefel--Whitney obstruction $[w_2] = (1,) \in H^2(B\mathbb{Z}_2, \mathbb{Z}_2)$ against lifting background bundles back to $\mathrm{Spin}(10)$. That cohomology class signals an anomaly for $\mathbb{Z}_2$ bundles in $\mathrm{SO}(10)$. Once we pass to the adjoint quotient $\mathrm{PSO}(10) = \mathrm{Spin}(10)/\mathbb{Z}_4$, however, the element $z_{\text{obs}} = (2,)$ is a double inside $2\mathbb{Z}_4$ and its cohomology class vanishes in $\mathbb{Z}_4 / 2\mathbb{Z}_4$. Gauging $\sigma$ is therefore free of this group-extension obstruction in $\mathrm{PSO}(10)$.

```python
import mqtools as mq

kac_d5 = mq.kac_automorphism("D5", (1, 1, 0, 0, 0, 0), twist=1)
for g_name in ["Spin(10)", "SO(10)", "PSO(10)"]:
    obs = mq.lifting_obstruction(kac_d5, g_name)
    print(
        f"{g_name:8s} | lands_in_G={str(obs.lands_in_group):5s} | "
        f"H^2={obs.cohomology_group_name:2s} | class={obs.obstruction_class} | "
        f"anomaly_free={obs.is_anomaly_free}"
    )
```

```text
Spin(10) | lands_in_G=False | H^2=1  | class=None | anomaly_free=None
SO(10)   | lands_in_G=True  | H^2=Z2 | class=(1,) | anomaly_free=False
PSO(10)  | lands_in_G=True  | H^2=Z2 | class=(0,) | anomaly_free=True
```

### 3.2 Torsion Homomorphisms & Affine Diagram Subgroup Pullbacks

[`GlobalLieGroup.torsion_homomorphisms`](../reference/lie_algebras.md#mqtools.GlobalLieGroup.torsion_homomorphisms) classifies all $G$-conjugacy classes of homomorphisms $\mathbb{Z}_m \to G$ of order $m$ in $G$ (with `adjoint_faithful=True` restricting to elements that keep order $m$ in $G_{\text{ad}}$). When given a subgroup $H \subseteq \mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$ of diagram automorphisms, [`mq.lifting_obstruction`](../reference/lie_algebras.md#mqtools.lifting_obstruction) intersects $H$ with $\Omega(\mathfrak{g})$ and tests each nontrivial element of $H \cap \Omega(\mathfrak{g})$ in `.cyclic_obstructions` to determine whether it descends to $G$ without obstruction.

```python
import mqtools as mq

g_so8 = mq.lie_group("SO(8)")
homs = g_so8.torsion_homomorphisms(order=2)
aff_in = mq.affine_diagram_automorphisms("D4", inner_only=True)
obs_sub = mq.lifting_obstruction(aff_in, g_so8, warn=False)
print(
    "SO(8) order-2 homomorphisms:",
    [(h.kac_labels, h.fixed_subalgebra) for h in homs],
)
print(
    f"Omega(D4) -> SO(8): inner_order={obs_sub.inner_subgroup_order}, "
    f"anomaly_free={obs_sub.is_anomaly_free}"
)
print(
    "Cyclic element classes:",
    [
        (c.raw_center_element, c.obstruction_class)
        for c in obs_sub.cyclic_obstructions
    ],
)
```

```text
SO(8) order-2 homomorphisms: [((1, 1, 0, 0, 0), 'A3 + U1'), ((0, 0, 1, 0, 0), 'A1 + A1 + A1 + A1'), ((0, 0, 0, 2, 0), 'D4'), ((0, 0, 0, 1, 1), 'A3 + U1')]
Omega(D4) -> SO(8): inner_order=4, anomaly_free=None
Cyclic element classes: [((1, 0), (1,)), ((1, 1), None), ((0, 1), None)]
```

> **Scope & Physical Interpretation (`arXiv:1412.5148`, `arXiv:1712.09542`, `arXiv:2105.08724`, `arXiv:2305.08185`, `arXiv:2609.20917`)**:
>
> 1. **Group-Extension Obstruction vs. QFT Anomalies**: `lifting_obstruction` computes the group-cohomological pullback $\varphi^*\widetilde{w}_2 \in H^2(B\mathbb{Z}_m, \pi_1(G)) \cong Z_{\text{quot}} / (m\,Z_{\text{quot}})$ associated with the central extension $1 \to \pi_1(G) \to \widetilde{G} \to G \to 1$. Spin-bordism anomalies in $\mathrm{Hom}(\Omega_{d+1}^{\mathrm{Spin}}(B\mathbb{Z}_m), \mathrm{U}(1))$ are not computed here, nor does this group-theoretic class depend on the matter content of a 3d quiver. Physically, $\varphi^*\widetilde{w}_2 \neq 0$ indicates either a projective phase on matter charged under $Z_{\text{quot}}$ (giving a mixed 0-form/1-form anomaly upon gauging $G$) or a mixed anomaly $\int_{M_6} w_2(G)\,(c_2(R) \bmod n)$ with $\mathrm{SU}(2)_R$ in 5d $\mathcal{N}=1$ SCFTs (`arXiv:2305.08185`, `arXiv:2609.20917`).
> 2. **Outer Automorphisms & Non-Cyclic Diagram Subgroups**: Stiefel--Whitney obstructions into a connected group $G = \widetilde{G}/Z_{\text{quot}}$ apply only to inner automorphisms (`twist=1`). On a subgroup $H \subseteq \mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$ of diagram automorphisms, `lifting_obstruction` restricts to $H_{\text{inn}} = H \cap \Omega(\mathfrak{g})$ and drops the outer quotient $H/H_{\text{inn}}$. For non-cyclic subgroups such as $\mathbb{Z}_2 \times \mathbb{Z}_2$ in $D_{2n}$, it inspects cyclic pullbacks one by one in `cyclic_obstructions` and raises an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) unless `warn=False`.

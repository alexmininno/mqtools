# 15. Global Lie Groups, Centers & Discrete Anomalies

This guide covers universal-cover centers, global compact Lie group forms $G = \widetilde{G}/Z_{\text{quot}}$, representation selection rules, and Stiefel--Whitney discrete 't Hooft anomaly lifting obstructions in `mqtools`, corresponding to [`tutorials/15_global_lie_groups_centers_and_discrete_anomalies.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/15_global_lie_groups_centers_and_discrete_anomalies.py).

---

## 1. Universal-Cover Centers via Smith Normal Form

For a simply-connected compact Lie group $\widetilde{G}$ with Lie algebra $\mathfrak{g}$ and Cartan matrix $A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle$, simple coroots expand in fundamental coweights as $\alpha_j^\vee = \sum_{i=1}^r A_{ij}\omega_i^\vee$, so the center $Z(\widetilde{G})$ is isomorphic to the quotient of the coweight lattice $P^\vee \cong \mathbb{Z}^r$ by the coroot lattice $Q^\vee = A\mathbb{Z}^r$, namely

$$
Z(\widetilde{G}) \cong P^\vee / Q^\vee \cong \mathbb{Z}^r / A \mathbb{Z}^r.
$$

[`LieGroupCenter`](../reference/lie_algebras.md#mqtools.LieGroupCenter) (or [`center_of`](../reference/lie_algebras.md#mqtools.center_of)) computes the invariant factors of $A$ via its integer **Smith normal form** $U A V = S = \mathrm{diag}(d_1, \dots, d_r)$, identifying the cyclic components $\bigoplus_{d_q > 1}\mathbb{Z}_{d_q}$ via $[c] = (U c) \bmod \mathrm{diag}(S)$, minuscule coweight generators (corresponding to affine Dynkin nodes with $a_i = 1$), and rational central character phases given by

$$
\chi_\Lambda(z) = \exp\bigl(2\pi i \langle \Lambda, \mu_z^\vee \rangle\bigr) = e^{2\pi i \phi(\Lambda, z)}, \qquad \phi(\Lambda, z) = (\Lambda^T V) S^{-1} (U c_z) \bmod 1 \in \mathbb{Q}/\mathbb{Z}.
$$

```python
import mqtools as mq

for alg in ["A3", "B3", "C3", "D4", "D5", "E6", "E7", "E8"]:
    c = mq.center_of(alg)
    print(f"{alg:3s} | Z(G~) = {c.group_name:8s} | order = {c.order:2d} | minuscule nodes = {c.minuscule_nodes}")
```

```text
A3  | Z(G~) = Z4       | order =  4 | minuscule nodes = (1, 2, 3)
B3  | Z(G~) = Z2       | order =  2 | minuscule nodes = (1,)
C3  | Z(G~) = Z2       | order =  2 | minuscule nodes = (3,)
D4  | Z(G~) = Z2 x Z2  | order =  4 | minuscule nodes = (1, 3, 4)
D5  | Z(G~) = Z4       | order =  4 | minuscule nodes = (1, 4, 5)
E6  | Z(G~) = Z3       | order =  3 | minuscule nodes = (1, 6)
E7  | Z(G~) = Z2       | order =  2 | minuscule nodes = (7,)
E8  | Z(G~) = 1        | order =  1 | minuscule nodes = ()
```

Notice that for $D_4 = \mathfrak{so}(8)$, the universal cover $\mathrm{Spin}(8)$ has center $\mathbb{Z}_2 \times \mathbb{Z}_2$ with three non-trivial elements `(1, 0)`, `(0, 1)`, and `(1, 1)`, corresponding to the vector ($\omega_1$), spinor ($\omega_3$), and cospinor ($\omega_4$) minuscule nodes.

---

## 2. Global Compact Lie Groups $G = \widetilde{G}/Z_{\text{quot}}$

Every connected compact Lie group $G$ with Lie algebra $\mathfrak{g}$ takes the form

$$
G = \widetilde{G} / Z_{\text{quot}}, \qquad Z_{\text{quot}} \subset Z(\widetilde{G}),
$$

with fundamental group $\pi_1(G) \cong Z_{\text{quot}}$ and center $Z(G) = Z(\widetilde{G}) / Z_{\text{quot}}$.

Use [`lie_group`](../reference/lie_algebras.md#mqtools.lie_group) (or [`GlobalLieGroup`](../reference/lie_algebras.md#mqtools.GlobalLieGroup)) to construct global forms by physics name (`"SU(4)"`, `"PSU(4)"`, `"Spin(8)"`, `"SO(8)"`, `"Ss(8)"`, `"Sc(8)"`, `"PSO(8)"`, `"E6_sc"`, `"E6_adj"`), or use [`global_forms`](../reference/lie_algebras.md#mqtools.global_forms) to enumerate every connected global form of a semisimple Lie algebra:

```python
for g in mq.global_forms("D4"):
    print(
        f"{g.standard_name:10s} | pi_1 = {g.fundamental_group_name:8s} | "
        f"Z(G) = {g.center_name:8s} | quotient = {g.quotient_subgroup}"
    )
```

```text
Spin(8)    | pi_1 = 1        | Z(G) = Z2 x Z2  | quotient = ((0, 0),)
Sc(8)      | pi_1 = Z2       | Z(G) = Z2       | quotient = ((0, 0), (0, 1))
SO(8)      | pi_1 = Z2       | Z(G) = Z2       | quotient = ((0, 0), (1, 0))
Ss(8)      | pi_1 = Z2       | Z(G) = Z2       | quotient = ((0, 0), (1, 1))
PSO(8)     | pi_1 = Z2 x Z2  | Z(G) = 1        | quotient = ((0, 0), (0, 1), (1, 0), (1, 1))
```

### Representation Selection Rules

An irreducible representation $V(\Lambda)$ of $\mathfrak{g}$ descends from $\widetilde{G}$ to a genuine single-valued representation of $G = \widetilde{G}/Z_{\text{quot}}$ if and only if $Z_{\text{quot}}$ acts trivially on $V(\Lambda)$, i.e.,

$$
\phi(\Lambda, z) = 0 \pmod 1 \qquad \forall\, z \in Z_{\text{quot}}.
$$

[`GlobalLieGroup.admits_representation`](../reference/lie_algebras.md#mqtools.GlobalLieGroup.admits_representation) tests this selection rule on any highest weight, [`Representation`](../reference/lie_algebras.md#mqtools.Representation), or [`RepSum`](../reference/lie_algebras.md#mqtools.RepSum):

```python
reps_d6 = {
    "12_v": (1, 0, 0, 0, 0, 0),
    "32_s": (0, 0, 0, 0, 1, 0),
    "32_c": (0, 0, 0, 0, 0, 1),
    "66_adj": (0, 1, 0, 0, 0, 0),
}
for form_name in ["Spin(12)", "SO(12)", "Ss(12)", "Sc(12)", "PSO(12)"]:
    g = mq.lie_group(form_name)
    allowed = [name for name, hw in reps_d6.items() if g.admits_representation(hw)]
    print(f"{form_name:10s} admits: {allowed}")
```

```text
Spin(12)   admits: ['12_v', '32_s', '32_c', '66_adj']
SO(12)     admits: ['12_v', '66_adj']
Ss(12)     admits: ['32_s', '66_adj']
Sc(12)     admits: ['32_c', '66_adj']
PSO(12)    admits: ['66_adj']
```

Notice the chirality flip between the two semispinor groups $\mathrm{Ss}(12)$ and $\mathrm{Sc}(12)$: $\mathrm{Ss}(12)$ admits the positive-chirality Weyl spinor $\mathbf{32}_s$ while projecting out the vector $\mathbf{12}_v$ and conjugate spinor $\mathbf{32}_c$.

---

## 3. Stiefel--Whitney Lifting Obstructions & Discrete 't Hooft Anomalies

Suppose a quantum field theory has global symmetry group $G = \widetilde{G}/Z_{\text{quot}}$, and we wish to gauge a finite subgroup or finite-order automorphism $\sigma$ of order $m$. In the presence of a background $\mathbb{Z}_m$ gauge bundle, a homomorphism $\mathbb{Z}_m \to G$ lifts to $\widetilde{G}$ only if its $m$-th power in $\widetilde{G}$ vanishes modulo $Z_{\text{quot}}$.

For an inner Kac automorphism $\sigma$ with coweight $\mu_\sigma^\vee = \frac{1}{m}\sum_{i=1}^r s_i \omega_i^\vee$, its $m$-th power in $\widetilde{G}$ evaluates to the central element

$$
z_{\text{obs}} = \exp\bigl(2\pi i m \mu_\sigma^\vee\bigr) \in Z(\widetilde{G}).
$$

1. **Descent Check (`lands_in_group`)**: For $\sigma$ to define an element of order dividing $m$ inside $G = \widetilde{G}/Z_{\text{quot}}$, $z_{\text{obs}}$ must lie in $Z_{\text{quot}} = \pi_1(G)$.
2. **Cohomological Anomaly Class (`obstruction_class`)**: When $z_{\text{obs}} \in Z_{\text{quot}}$, the obstruction to lifting the $\mathbb{Z}_m \to G$ bundle to $\widetilde{G}$ is governed by the generalized **Stiefel--Whitney class**

$$
[z_{\text{obs}}] \in H^2\bigl(B\mathbb{Z}_m, \pi_1(G)\bigr) \cong \pi_1(G) / m\,\pi_1(G).
$$

If $[z_{\text{obs}}] \neq 0$, gauging $\mathbb{Z}_m$ suffers from a discrete 't Hooft anomaly unless the global group is further quotiented to trivialize $[z_{\text{obs}}]$.

Use [`lifting_obstruction`](../reference/lie_algebras.md#mqtools.lifting_obstruction) (or [`stiefel_whitney_obstruction`](../reference/lie_algebras.md#mqtools.stiefel_whitney_obstruction)) to evaluate these obstructions for both [`KacAutomorphism`](../reference/lie_algebras.md#mqtools.KacAutomorphism) instances and [`AffineDiagramHomomorphism`](../reference/lie_algebras.md#mqtools.AffineDiagramHomomorphism) subgroups:

```python
# Inner order-2 involution of D5 = so(10) with Kac labels (1, 1, 0, 0, 0, 0) -> fixed D4+U1
kac_d5 = mq.kac_automorphism("D5", (1, 1, 0, 0, 0, 0), twist=1)

for g_name in ["Spin(10)", "SO(10)", "PSO(10)"]:
    obs = mq.lifting_obstruction(kac_d5, g_name)
    print(
        f"{g_name:8s} | lands_in_G={str(obs.lands_in_group):5s} | "
        f"H^2={obs.cohomology_group_name:4s} | class={obs.obstruction_class} | "
        f"anomaly_free={obs.is_anomaly_free}"
    )
```

```text
Spin(10) | lands_in_G=False | H^2=1    | class=None | anomaly_free=None
SO(10)   | lands_in_G=True  | H^2=Z2   | class=(1,) | anomaly_free=False
PSO(10)  | lands_in_G=True  | H^2=Z2   | class=(0,) | anomaly_free=True
```

Here, the involution has raw center element $z_{\text{obs}} = (2,) \in \mathbb{Z}_4 = Z(\mathrm{Spin}(10))$:
- In $\mathrm{Spin}(10)$ ($\pi_1 = 1$, $H^2 = 1$), $z_{\text{obs}} \neq 0$, so the order-$2$ adjoint involution lifts to an element of order $4$ rather than $2$ (`lands_in_group=False`, `lifts_to_simply_connected=False`). Because no order-$2$ subgroup of $\mathrm{Spin}(10)$ is defined by this lift, both `obstruction_class` and `is_anomaly_free` evaluate to `None` (`obs.has_cohomological_obstruction` is `False`).
- In $\mathrm{SO}(10) = \mathrm{Spin}(10)/\mathbb{Z}_2$, the involution closes at order $2$ (`lands_in_group=True`) and $z_{\text{obs}}$ is the generator of $\pi_1(\mathrm{SO}(10)) \cong \mathbb{Z}_2$, producing a genuine Stiefel--Whitney lifting obstruction $[w_2] = (1,) \in H^2(B\mathbb{Z}_2, \mathbb{Z}_2)$ (`obs.has_cohomological_obstruction` is `True`, `is_anomaly_free=False`).
- Passing to the adjoint group $\mathrm{PSO}(10) = \mathrm{Spin}(10)/\mathbb{Z}_4$, $z_{\text{obs}} = (2,) \in 2\mathbb{Z}_4$ becomes a coboundary, trivializing the obstruction (`class=(0,)`, `anomaly_free=True`).

> **Scope & Physical Interpretation (`arXiv:1412.5148`, `arXiv:1712.09542`, `arXiv:2105.08724`, `arXiv:2305.08185`, `arXiv:2609.20917`)**:
> 1. **Group-Extension Obstruction vs. QFT Anomalies**: `lifting_obstruction` evaluates the group-cohomological pullback $\varphi^*\widetilde{w}_2 \in H^2(B\mathbb{Z}_m, \pi_1(G)) \cong Z_{\text{quot}} / (m\,Z_{\text{quot}})$ for the central extension $1 \to \pi_1(G) \to \widetilde{G} \to G \to 1$. It does not compute pure spin-bordism anomalies in $\mathrm{Hom}(\Omega_{d+1}^{\mathrm{Spin}}(B\mathbb{Z}_m), \mathrm{U}(1))$ or inspect 3d quiver matter content. In physical applications, $\varphi^*\widetilde{w}_2 \neq 0$ diagnoses a projective representation phase on matter charged under $Z_{\text{quot}}$, a mixed 0-form/1-form anomaly when $G$ is gauged, or (in 5d $\mathcal{N}=1$ SCFTs, `arXiv:2305.08185`, `arXiv:2609.20917`) a mixed anomaly $\int_{M_6} w_2(G)\,(c_2(R) \bmod n)$ with $\mathrm{SU}(2)_R$.
> 2. **Outer Automorphisms & Non-Cyclic Diagram Subgroups**: Stiefel--Whitney lifting obstructions into connected $G = \widetilde{G}/Z_{\text{quot}}$ apply only to inner automorphisms (`twist=1`). When passed an affine diagram symmetry subgroup $H \subseteq \mathrm{Aut}(\hat{D}_{\mathfrak{g}})$, `lifting_obstruction` restricts to the inner shift subgroup $H_{\text{inn}} = H \cap \Omega(\mathfrak{g})$ (ignoring the outer quotient $H/H_{\text{inn}}$) and, for non-cyclic $H_{\text{inn}}$ (such as $\mathbb{Z}_2 \times \mathbb{Z}_2$ in $D_{2n}$), checks cyclic element pullbacks one by one (`cyclic_obstructions`), emitting an `MqtoolsWarning` in both cases (suppressible via `warn=False` or `with mqtools.mute_warnings():`).

# 20. Quiver Polymerization, Decay & Fission

Three classes of diagrammatic operations act on $3\text{d}\ \mathcal{N}=4$ quivers in this guide without attaching rebalancing vertices. In Section 1, we glue balanced legs of two magnetic quivers $Q_1$ and $Q_2$ (or two disjoint legs of one quiver $Q$) to gauge a diagonal subgroup $G$ of the symmetry on $\mathcal{M}_C$ ([arXiv:2406.11561](https://arxiv.org/abs/2406.11561); [arXiv:2601.10826](https://arxiv.org/abs/2601.10826); [arXiv:2608.06451](https://arxiv.org/abs/2608.06451); [arXiv:2608.11482](https://arxiv.org/abs/2608.11482)). In Section 2, we decompose the Higgs branch $\mathcal{M}_H$ of electric chains mixing $\mathrm{U}$ and $\mathrm{SU}$ nodes into intersecting magnetic cones through NS5/D3 brane locking ([arXiv:2111.04745](https://arxiv.org/abs/2111.04745)) and take cyclic $\mathbb{Z}_q$ orbifolds on $\mathcal{M}_C(Q)$ ([arXiv:2311.02773](https://arxiv.org/abs/2311.02773)). Section 3 then stratifies $\mathcal{M}_C(Q)$ into its symplectic leaves on the rank vector $\mathbf{N}$ of $Q$ by decay and fission ([arXiv:2312.05304](https://arxiv.org/abs/2312.05304); [arXiv:2401.08757](https://arxiv.org/abs/2401.08757); [arXiv:2412.15202](https://arxiv.org/abs/2412.15202)), tests whether $\mathcal{M}_C(Q)$ is an isolated singularity ([arXiv:2504.05373](https://arxiv.org/abs/2504.05373)), and reconstructs parent quivers bottom-up ([arXiv:2411.14531](https://arxiv.org/abs/2411.14531); [arXiv:2510.14489](https://arxiv.org/abs/2510.14489)).

---

## 1. Quiver Polymerization & Diagonal Hyperkähler Quotients

Let us consider two magnetic quivers $Q_1$ and $Q_2$ carrying balanced legs for $T[G]$ of a compact Lie group $G$. On a unitary leg $(1) - (2) - \dots - (k-1) - (k)$, we separate the lower nodes $(1) - \dots - (k-1)$ of the tail from the peak vertex $(k)$. Since $\mathcal{M}_C(Q_1) \times \mathcal{M}_C(Q_2)$ carries a $G \times G$ symmetry, deleting the lower nodes of both tails and superimposing their peak vertices gauges $G_{\text{diag}} \subset G \times G$ so that $\mathcal{M}_C(Q_1 \otimes_G Q_2)$ is given by

$$
\mathcal{M}_C(Q_1 \otimes_G Q_2) = \bigl(\mathcal{M}_C(Q_1) \times \mathcal{M}_C(Q_2)\bigr) \sslash G \, , \qquad \dim_{\mathbb{H}}\mathcal{M}_C(Q_1 \otimes_G Q_2) = \dim_{\mathbb{H}}\mathcal{M}_C(Q_1) + \dim_{\mathbb{H}}\mathcal{M}_C(Q_2) - \dim G \, . \tag{1}
$$

Here, $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = -\dim G$ relative to $\mathcal{M}_C(Q_1) \times \mathcal{M}_C(Q_2)$ ($-(k^2 - 1)$ for $\mathrm{SU}(k)$ and $-k^2$ for $\mathrm{U}(k)$).

### 1.1 Unitary & Non-Simply-Laced Chain Polymerization

We locate balanced staircases with [`mq.find_maximal_legs`](../reference/deformations.md#mqtools.find_maximal_legs), while [`mq.available_polymerizations`](../reference/deformations.md#mqtools.available_polymerizations) lists all compatible pairs of legs. Chain gluing in (1) is computed by [`mq.chain_polymerize`](../reference/deformations.md#mqtools.chain_polymerize) or [`mq.polymerize_quivers`](../reference/deformations.md#mqtools.polymerize_quivers) (and by [`mq.hk_quotient`](../reference/deformations.md#mqtools.hk_quotient) when a second quiver is passed). On non-simply-laced quivers, superimposing the two peak vertices rescales the root lengths at the shared cut-vertex so that the charges on oriented edges remain consistent ([arXiv:2406.11561](https://arxiv.org/abs/2406.11561); [arXiv:2608.06451](https://arxiv.org/abs/2608.06451)). Two copies of $F_4^{(1)}$, each of dimension eight with a long-root $\mathrm{SU}(3)$ leg $(1) - (2) - (3)$, glue along $\mathrm{SU}(3)$ to $\dim_{\mathbb{H}}\mathcal{M}_C = 8$ and match $E_6^{(1)} \sslash \mathrm{SO}(3)$ ([arXiv:2406.11561](https://arxiv.org/abs/2406.11561)). Gluing two free-hypermultiplet blocks with non-simply-laced bonds along $\mathrm{SU}(2)$ likewise gives $\mathfrak{g}\mathrm{SO}(5) \cong gb_2$ of dimension four ([arXiv:2608.06451](https://arxiv.org/abs/2608.06451)). We verify both Hilbert series below.

```python
import mqtools as mq

e6 = mq.affine_dynkin_quiver("E6")
f4 = mq.affine_dynkin_quiver("F4")
legs_e6 = mq.find_maximal_legs(e6)
groups_e6 = sorted({m["group"] for m in mq.available_polymerizations(e6, e6)})
q_f4_su3 = mq.chain_polymerize(f4, f4, "SU(3)")
q_e6_so3 = mq.hk_quotient(e6, "SO(3)")
hs_f4 = q_f4_su3.coulomb_hs(order=2)
q_nsl_l = mq.Quiver([2, 2, 1], [(0, 1, (1, 3, 1)), (1, 2, 1)])
q_nsl_r = mq.Quiver([1, 2, 1], [(0, 1, 1), (1, 2, (1, 2, 1))])
q_gb2 = mq.polymerize_quivers(q_nsl_l, q_nsl_r, "SU(2)")
hs_gb2_ok = q_gb2.coulomb_hs(order=2) == mq.elementary_slice_quiver(
    "gb_2"
).coulomb_hs(order=2)
print(
    f"E6^(1) maximal legs: {len(legs_e6)}x {legs_e6[0].group} | "
    f"chain groups: {groups_e6}"
)
print(
    f"(F4^(1) x F4^(1)) /// SU(3) == E6^(1) /// SO(3): "
    f"iso={q_f4_su3.is_isomorphic(q_e6_so3, include_rebalancing=False)}, "
    f"hs_match={hs_f4 == q_e6_so3.coulomb_hs(order=2)}, HS={hs_f4}"
)
print(
    f"NSL SU(2) gluing -> slice={q_gb2.identify_slice()}, "
    f"dim_CB={q_gb2.dim_cb}, hs_match={hs_gb2_ok}"
)
```

```text
E6^(1) maximal legs: 3x SU(3) | chain groups: ['SU(2)', 'SU(3)']
(F4^(1) x F4^(1)) /// SU(3) == E6^(1) /// SO(3): iso=True, hs_match=True, HS=1 + 16*t + 207*t**2
NSL SU(2) gluing -> slice=gb_2, dim_CB=4, hs_match=True
```

### 1.2 Cyclic Polymerization, Hub Extension & Flavor Fusion

When a single quiver $Q$ contains two disjoint $\mathrm{U}(k)$ legs sharing the same lacing ratio (such as the two forks of $D_5^{(1)}$), superimposing their peak vertices with [`mq.cyclic_polymerize`](../reference/deformations.md#mqtools.cyclic_polymerize) gauges $\mathrm{U}(k)$ on $\mathcal{M}_C(Q)$ and closes the intervening bond into an adjoint loop, with $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = -k^2$. If both legs end on the same central $\mathrm{U}(k)$ hub, as on $D_4^{(1)}$ at $k = 2$, naive self-gluing suffers from incomplete Higgsing ([arXiv:2406.11561](https://arxiv.org/abs/2406.11561), Section 2.5.3). Stretching that hub into a $\mathrm{U}(k) - \mathrm{U}(k)$ bond with [`mq.quiver_extend`](../reference/deformations.md#mqtools.quiver_extend) moves one $(1) - \dots - (k-1)$ tail onto the new $\mathrm{U}(k)$ vertex, whose ugly excess $e = -1$ decouples a factor $\mathbb{H}^k$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = +k$, sending $5 \to 7$ on $D_4^{(1)}$) before cyclic $\mathrm{U}(k)$ polymerization subtracts $k^2$ ($7 \to 3$). On framed electric quivers, [`mq.fuse_quivers`](../reference/deformations.md#mqtools.fuse_quivers) instead gauges a shared flavor symmetry $[G] \mapsto (G)$ on the Higgs branch $\mathcal{M}_H(Q_1 \times Q_2) \sslash G$.

```python
import mqtools as mq

d5_cyc = mq.cyclic_polymerize(mq.affine_dynkin_quiver("D5"), "U(2)")
d4 = mq.affine_dynkin_quiver("D4")
d4_ext = mq.quiver_extend(d4)
d4_cyc = mq.cyclic_polymerize(d4, "U(2)", extend=True)
q_fused = mq.fuse_quivers("(1)-[2]", "[2]-(3)-[4]", 1, 0)
print(
    f"D5^(1) cyclic U(2): {str(d5_cyc).splitlines()[0]} "
    f"(CB={d5_cyc.dim_cb}, HB={d5_cyc.dim_hb})"
)
print(
    f"D4^(1) extended CB: {d4.dim_cb} -> {d4_ext.dim_cb} -> "
    f"cyclic U(2) CB={d4_cyc.dim_cb}"
)
print(
    f"Fused [U(2)] chain: {str(q_fused).splitlines()[0]} "
    f"(CB={q_fused.dim_cb})"
)
```

```text
D5^(1) cyclic U(2): (1) - (2)@ - (1) (CB=3, HB=3)
D4^(1) extended CB: 5 -> 7 -> cyclic U(2) CB=3
Fused [U(2)] chain: (1) - (2) - (3) - [U(4)] (CB=6)
```

### 1.3 Orthosymplectic, $\mathrm{ON}^0$ & $\mathrm{Spin}(K)$ Polymerization

We can also glue three further families of legs in [`mq.chain_polymerize`](../reference/deformations.md#mqtools.chain_polymerize) with $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = -\dim G$ relative to $\mathcal{M}_C(Q_1) \times \mathcal{M}_C(Q_2)$. Alternating $\mathrm{SO}$--$\mathrm{USp}$ legs for $T[\mathrm{SO}(N)]$ or $T[\mathrm{USp}(2r)]$ superimpose along their peak node, whereas framed $\mathrm{ON}^0$ arms `(1)-(2)-[1]` merge the flavor boxes at their peaks into `[2]` under $\mathrm{U}(2)$ polymerization ([arXiv:2601.10826](https://arxiv.org/abs/2601.10826)). Free-spinor blocks $Q_{n_1}$ and $Q_{n_2}$ from [`mq.spinor_free_quiver`](../reference/generation.md#mqtools.spinor_free_quiver) likewise polymerize along $\mathrm{Spin}(K)$ ($2 \le K \le 6$, [arXiv:2608.11482](https://arxiv.org/abs/2608.11482)): since each $Q_{n_i}$ carries $n_i$ doublet half-hypermultiplets under $\mathrm{Spin}(3) \cong \mathrm{SU}(2)$, gluing $Q_4$ and $Q_8$ along $\mathrm{Spin}(3)$ combines $4 + 8 = 12$ half-hypermultiplets into $n_s = 6$ doublet spinors of [`mq.spin_magnetic_quiver`](../reference/generation.md#mqtools.spin_magnetic_quiver) at $\dim_{\mathbb{H}}\mathcal{M}_C = 4 + 8 - 3 = 9$.

```python
import mqtools as mq

t_so6 = mq.t_so_even([1] * 6)
q_os_so4 = mq.chain_polymerize(t_so6, t_so6, "SO(4)")
q_on0 = mq.chain_polymerize("(1)-(2)-[1]", "(1)-(2)-[1]", "U(2)")
b4 = mq.spinor_free_quiver(4)
b8 = mq.spinor_free_quiver(8)
q_spin3 = mq.chain_polymerize(b4, b8, "Spin(3)")
print(f"T[SO(6)] x T[SO(6)] /// SO(4): CB {2 * t_so6.dim_cb} -> {q_os_so4.dim_cb}")
print(f"ON^0 twin U(2) gluing: {str(q_on0).splitlines()[0]} (CB={q_on0.dim_cb})")
print(
    f"Spin(3) gluing Q_4 x Q_8: CB={q_spin3.dim_cb}, "
    f"matches catalog={q_spin3.is_isomorphic(mq.spin_magnetic_quiver(3, 6))}"
)
```

```text
T[SO(6)] x T[SO(6)] /// SO(4): CB 12 -> 6
ON^0 twin U(2) gluing: (2) - [U(2)] (CB=2)
Spin(3) gluing Q_4 x Q_8: CB=9, matches catalog=True
```

---

## 2. Brane Locking & Diagrammatic Coulomb-Branch Orbifolds

### 2.1 Multi-Cone $\mathrm{U}/\mathrm{SU}$ Higgs Branches from Brane Locking

In a linear quiver mixing $\mathrm{U}(N_i)$ and $\mathrm{SU}(N_i)$ gauge nodes, ungauging the center-of-mass $\mathrm{U}(1)$ of an $\mathrm{SU}(N_i)$ factor freezes the distance between its bounding NS5-branes in Type IIB ([arXiv:2111.04745](https://arxiv.org/abs/2111.04745)). Each maximal subset of locked NS5-branes generates a cone $\mathcal{C}_\alpha \subset \mathcal{M}_H$. We decompose $\mathcal{M}_H$ into a [`QuiverUnion`](../reference/core.md#mqtools.QuiverUnion) of magnetic quivers (together with their intersection quivers) using [`mq.brane_lock_cones`](../reference/deformations.md#mqtools.brane_lock_cones). Whenever the electric quiver carries decoupled hypermultiplets (`free_hypers` and `free_hypers_quotient`), 3d mirror symmetry transfers them into `free_twisted_hypers` (`free_twisted_hypers_quotient`, with `free_hypers = 0`) on every magnetic cone and intersection. On $\mathrm{SU}(3)$ SQCD with four flavors, `[4]-(SU(3))`, brane locking produces two cones of dimension four intersecting along $a_3$, while `[2]-(SU(3))-(U(2))([1])-(SU(3))-[1]` splits into five cones whose inclusion--exclusion Coulomb series matches the Molien--Weyl Higgs series.

```python
import mqtools as mq

q_4su3 = mq.Quiver("[4]-(SU(3))")
u_4su3 = mq.brane_lock_cones(q_4su3)
inter_slice = u_4su3.intersections()[frozenset({0, 1})].identify_slice()
q_mix = mq.Quiver.linear(["SU(3)", "U(2)", "SU(3)"], flavors={0: 2, 1: 1, 2: 1})
u_mix = q_mix.brane_lock_cones()
q_free = mq.Quiver("[2]-(SU(2))", free_hypers=2, free_hypers_quotient=2)
u_free = mq.brane_lock_cones(q_free)
c0 = u_free.cones[0]
print(
    f"[4]-(SU(3)): {u_4su3.n_cones} cones, intersection={inter_slice}, "
    f"CB==HB HS: {u_4su3.coulomb_hs(order=2) == q_4su3.higgs_hs(order=2)}"
)
print(
    f"Mixed U/SU chain: {u_mix.n_cones} cones, "
    f"dims={sorted(c.dim_cb for c in u_mix.cones)}, "
    f"HS={u_mix.coulomb_hs(order=2)}"
)
print(
    f"With 2 free / Z2: cone0 free=(H={c0.free_hypers}, "
    f"C={c0.free_twisted_hypers}/Z_{c0.free_twisted_hypers_quotient}), "
    f"CB==HB HS: {u_free.coulomb_hs(order=2) == q_free.higgs_hs(order=2)} "
    f"({u_free.coulomb_hs(order=2)})"
)
```

```text
[4]-(SU(3)): 2 cones, intersection=a3, CB==HB HS: True
Mixed U/SU chain: 5 cones, dims=[3, 3, 3, 4, 4], HS=1 + 7*t + 6*t**(3/2) + 34*t**2
With 2 free / Z2: cone0 free=(H=0, C=2/Z_2), CB==HB HS: True (1 + 16*t + 105*t**2)
```

### 2.2 Diagrammatic Abelian Orbifolds on the Coulomb Branch

Gauging a cyclic subgroup $\mathbb{Z}_q$ of the topological $\mathrm{U}(1)_J$ symmetry supported on a cycle of a quiver of unitary nodes without framing quotients $\mathcal{M}_C(Q)$ to $\mathcal{M}_C(Q) / \mathbb{Z}_q$ at fixed dimension ([arXiv:2311.02773](https://arxiv.org/abs/2311.02773)). [`mq.coulomb_orbifold_quiver`](../reference/deformations.md#mqtools.coulomb_orbifold_quiver) implements this action on the graph by rescaling the edge multiplicities or oriented charges around the cycle. Taking $q = 3$ on $A_1 = (1) \stackrel{2}{=} (1)$ gives $A_5 = (1) \stackrel{6}{=} (1)$, whereas $q = 2$ on $A_2^{(1)}$ produces $a_2 / \mathbb{Z}_2$, matching the $\mathbb{Z}_2$ Molien projection from [`mq.integrate_series`](../reference/hilbert_series.md#mqtools.integrate_series).

```python
import mqtools as mq

q_a1 = mq.Quiver("(1)=2=(1)")
q_a5 = mq.coulomb_orbifold_quiver(q_a1, 3)
q_a2 = mq.affine_dynkin_quiver("A2")
q_a2_z2 = mq.coulomb_orbifold_quiver(q_a2, 2)
hs_ref = q_a2.coulomb_hs(order=2, refined=True)
z1, z2 = hs_ref.fugacities
molien_z2 = mq.integrate_series(
    hs_ref,
    fugacities=[z1, z2],
    conjugacy_classes=[(1, [1, 1]), (1, [-1, 1])],
).unrefine()
print(f"A1 / Z_3 -> {str(q_a5).splitlines()[0]} (slice={q_a5.identify_slice()})")
print(
    f"A2^(1) / Z_2: HS={q_a2_z2.coulomb_hs(order=2)}, "
    f"Molien match={q_a2_z2.coulomb_hs(order=2) == molien_z2}"
)
```

```text
A1 / Z_3 -> (1) =6= (1) (slice=A5)
A2^(1) / Z_2: HS=1 + 4*t + 15*t**2, Molien match=True
```

---

## 3. Decay and Fission of $3\text{d}\ \mathcal{N}=4$ Magnetic Quivers

Rather than subtracting affine templates and attaching rebalancing vertices, the decay-and-fission procedure stratifies $\mathcal{M}_C(Q)$ on the vertex set $V_{\text{gauge}}(Q)$ itself ([arXiv:2312.05304](https://arxiv.org/abs/2312.05304); [arXiv:2401.08757](https://arxiv.org/abs/2401.08757); [arXiv:2412.15202](https://arxiv.org/abs/2412.15202)). Each covering degeneration of $\mathcal{M}_C(Q)$ takes the form

$$
\mathbf{N} \longrightarrow \mathbf{N}' \quad (\text{decay, } \mathbf{N}' < \mathbf{N}) \qquad \text{or} \qquad \mathbf{N} \longrightarrow \mathbf{N}^{(1)} + \mathbf{N}^{(2)} \quad (\text{fission, } \mathbf{N}^{(1)} + \mathbf{N}^{(2)} = \mathbf{N}) \, , \tag{2}
$$

where every child component carries non-negative balance (good or ugly) and no intermediate non-bad split sits between parent and child.

### 3.1 Elementary Decays, Multi-Component Fissions & Generalized Quivers

Single-component rank drops in (2) are listed by [`mq.available_decays`](../reference/deformations.md#mqtools.available_decays), whereas two-component splits (describing product strata $\mathcal{M}_C(Q^{(1)}) \times \mathcal{M}_C(Q^{(2)}) \subset \mathcal{M}_C(Q)$) are returned by [`mq.available_fissions`](../reference/deformations.md#mqtools.available_fissions). Iterating both operations inside [`mq.decay_and_fission`](../reference/deformations.md#mqtools.decay_and_fission) constructs the full [`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram) ([arXiv:2312.05304](https://arxiv.org/abs/2312.05304); [arXiv:2401.08757](https://arxiv.org/abs/2401.08757)). Let us trace $2 \cdot D_4^{(1)}$ first. Its root quiver admits no connected decay at codimension one and instead fissions along $A_1$ into $D_4^{(1)} \sqcup D_4^{(1)}$; since $\mathbb{Z}_2$ exchanges the two identical $D_4^{(1)}$ components, decaying either copy collapses into one doubled transition $2d_4$ before the second factor reaches the origin through $d_4$. The same rules handle non-simply-laced diagrams ($2 \cdot F_4^{(1)}$) and $(p, q)$-charged edges, together with adjoint loops and multi-node hyperedges.

```python
import mqtools as mq

q_2d4 = mq.Quiver.star(4, [[2], [2], [2], [2]])
hd_2d4 = mq.decay_and_fission(q_2d4)
fiss_f4 = mq.available_fissions(mq.affine_dynkin_quiver("F4", k=2))
dec_pq = mq.available_decays(mq.Quiver("(2)=2x(2,1)=(1)"))
dec_loop = mq.available_decays(mq.Quiver("(2)@1-[U(2)]"))
q_hyp = mq.Quiver([2, 2, 2]).add_hyperedge([0, 1, 2], multiplicity=2)
fiss_hyp = mq.available_fissions(q_hyp)
print(
    "2*D4^(1) decay_and_fission:",
    [d["types"][0] for _, _, d in hd_2d4.edges],
)
print(
    f"2*F4^(1) fission={[t.slice for t in fiss_f4]} | "
    f"(p,q) decay={[t.slice for t in dec_pq]} | "
    f"loop decays={len(dec_loop)}"
)
print(f"Hyperedge fission={(fiss_hyp[0].slice, len(fiss_hyp[0].children))}")
```

```text
2*D4^(1) decay_and_fission: ['A1', '2d4', 'd4']
2*F4^(1) fission=['A1'] | (p,q) decay=['A1'] | loop decays=2
Hyperedge fission=('slice_d2', 2)
```

On alternating $\mathrm{SO}$--$\mathrm{USp}$ quivers ([arXiv:2412.15202](https://arxiv.org/abs/2412.15202)), fractional balance rules on orthogonal hubs of low rank govern both connected decays (such as $T[\mathrm{SO}(6)]$) and $\mathfrak{so}(6) \to \mathfrak{usp}(2) \oplus \mathfrak{u}(2)$ recombination fissions; on the $\mathrm{SO}(6)$ star with four $\mathrm{USp}(2) - \mathrm{SO}(2)$ tails and one $\mathrm{USp}(2)$ leaf ([arXiv:2412.15202](https://arxiv.org/abs/2412.15202), (2.3)), `collapse_equivalences=True` merges equivalent orthosymplectic and unitary strata from $11$ leaves down to $8$.

```python
import mqtools as mq

dec_tso6 = mq.available_decays(mq.t_so_even(6))
q_so6_star = mq.Quiver.star(
    "SO(6)",
    [["USp(2)", "SO(2)"]] * 4 + [["USp(2)"]],
    graph_type="OS",
)
hd_raw = mq.DecayAndFission(
    q_so6_star, collapse_equivalences=False
).build_hasse_diagram()
hd_col = mq.decay_and_fission(q_so6_star)
print("OS T[SO(6)] decays:", [t.slice for t in dec_tso6])
print(
    f"SO(6) star leaves : uncollapsed={len(hd_raw)} -> collapsed={len(hd_col)} | "
    f"slices={sorted({d['types'][0] for _, _, d in hd_col.edges})}"
)
```

```text
OS T[SO(6)] decays: ['A1', 'A1', 'A3']
SO(6) star leaves : uncollapsed=11 -> collapsed=8 | slices=['2d4', 'A1', 'A3', 'd4', 'm']
```

![Quiver Polymerization and Decay-and-Fission Hasse Stratification](../assets/images/polymerization_and_decay_fission.png)

### 3.2 Quiver Stability & Inverse Growth and Fusion

A good quiver $Q$ with $\dim_{\mathbb{H}}\mathcal{M}_C(Q) > 0$ realizes an **isolated conical symplectic singularity (ICSS)** if and only if its Hasse diagram has no intermediate leaves, i.e., if $Q$ admits neither decays nor fissions ([arXiv:2504.05373](https://arxiv.org/abs/2504.05373)). We test this stability condition with [`mq.is_quiver_stable`](../reference/deformations.md#mqtools.is_quiver_stable) (aliased by [`mq.is_isolated_singularity`](../reference/deformations.md#mqtools.is_isolated_singularity)), confirming that both $E_6^{(1)}$ and $gb_2$ ([arXiv:2608.06451](https://arxiv.org/abs/2608.06451)) are stable ICSS quivers whereas $2 \cdot D_4^{(1)}$ is unstable.

Conversely, [`mq.growth_and_fusion`](../reference/deformations.md#mqtools.growth_and_fusion) inverts (2) bottom-up ([arXiv:2411.14531](https://arxiv.org/abs/2411.14531); [arXiv:2510.14489](https://arxiv.org/abs/2510.14489)). Given one or two child quivers and a target slice, it searches over rank vectors of good parents bounded by `max_rank_sum` whose single-step decay or fission reproduces the children.

```python
import mqtools as mq

stable_checks = {
    lbl: mq.is_quiver_stable(q)
    for lbl, q in [
        ("E6^(1)", mq.affine_dynkin_quiver("E6")),
        ("gb_2", mq.elementary_slice_quiver("gb_2")),
        ("2*D4^(1)", mq.Quiver.star(4, [[2], [2], [2], [2]])),
    ]
}
parents = mq.growth_and_fusion(
    [mq.affine_dynkin_quiver("A2")], target_slice="A1", max_rank_sum=5
)
print("Stability (ICSS criterion):", stable_checks)
print(
    f"Parents decaying to A2^(1) via A1: {len(parents)} -> "
    f"{str(parents[0]).splitlines()[0]}"
)
```

```text
Stability (ICSS criterion): {'E6^(1)': True, 'gb_2': True, '2*D4^(1)': False}
Parents decaying to A2^(1) via A1: 1 -> 0:U(1) - 1:U(1), 0:U(1) - 2:U(1), 0:U(1) - 3:U(1), 1:U(1) - 2:U(1), 1:U(1) - 3:U(1)
```

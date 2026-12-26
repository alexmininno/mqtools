"""Tutorial 20: Quiver polymerization, spinor blocks, and decay and fission."""

# %% [markdown]
# # Tutorial 20: Quiver Polymerization, Spinor Blocks, and Decay & Fission
#
# In Tutorials 12 and 13, we stratified $3\text{d}\ \mathcal{N}=4$ Coulomb
# branches $\mathcal{M}_C(Q)$ by subtracting affine subquivers and attaching a
# $\mathfrak{u}(1)$ rebalancing node at each step. Many geometric operations on
# magnetic quivers, however, act on the gauge graph without external
# rebalancing vertices.
#
# Let us divide these constructions into two parts. In Sections 1--6, we glue
# balanced legs by gauging a shared subgroup $G$ (either between two quivers
# with `chain_polymerize` or on one quiver with `cyclic_polymerize`) for
# unitary and orthosymplectic theories as well as $\mathrm{Spin}(N)$ gauge
# theories with spinor matter. Within the same multi-cone setting, 5-brane
# locking (`brane_lock_cones`) expresses linear $\mathrm{U}/\mathrm{SU}$ Higgs
# branches as unions of unitary Coulomb branches, while
# `coulomb_orbifold_quiver` takes cyclic $\mathbb{Z}_q$ quotients on
# $\mathcal{M}_C(Q)$. In Sections 7--10, we turn to `decay_and_fission`, which
# stratifies $\mathcal{M}_C(Q)$ in place by rank reductions on the parent graph
# itself. We use this partial order to test whether a quiver defines an
# isolated singularity or collapses equivalent leaves in orthosymplectic
# diagrams, and we also invert transitions from the bottom up.
#
# ## 1. Maximal Legs and $\mathrm{SU}(k)$ Chain Polymerization
#
# Let us start with chain polymerization (arXiv:2406.11561). A balanced tail of
# unitary ranks $(1, 2, \dots, k-1)$ ending on a peak vertex of rank $k$
# generates an $\mathrm{SU}(k)$ symmetry on $\mathcal{M}_C(Q)$, which
# `find_maximal_legs` returns as a `PolymerizationLeg` carrying
# `leg.lacing_ratio` (the normalized scale of root lengths on the leg, equal to
# $1$ on simply-laced tails of short roots and $> 1$ on long-root branches
# beyond non-simply-laced bonds). Given two quivers $Q_1$ and $Q_2$ carrying
# legs for $G \in \{\mathrm{SU}(k), \mathrm{U}(k)\}$, `chain_polymerize` removes
# both $(1, \dots, k-1)$ tails and identifies the two peaks of rank $k$ so that
# the Coulomb branch satisfies
# $$
# \mathcal{M}_C(Q_1 \oplus_G Q_2)
# = \bigl(\mathcal{M}_C(Q_1) \times \mathcal{M}_C(Q_2)\bigr)
# \mathbin{///} G \, , \tag{1}
# $$
# where the quaternionic dimension drops by $\dim G$. For $G = \mathrm{SU}(k)$,
# overall $\mathrm{U}(1)$ ungauging removes $\dim \mathrm{SU}(k) = k^2 - 1$
# quaternionic dimensions. For $G = \mathrm{U}(k)$, attaching one
# $[\mathrm{U}(1)]$ flavor node to the merged peak removes $\dim \mathrm{U}(k)
# = k^2$ instead.
#
# We check a duality from arXiv:2406.11561 using `(1)` and `hk_quotient`.
# Gluing two copies of $F_4^{(1)}$ ($\dim_{\mathbb{H}}\mathcal{M}_C = 8$ each)
# along $\mathrm{SU}(3)$ produces an eight-dimensional Coulomb branch that
# coincides with the $\mathrm{SO}(3)$ hyperkähler quotient of $E_6^{(1)}$,
# namely
# $$
# \mathrm{HS}_{\mathcal{M}_C}\!\left(
# \bigl(F_4^{(1)} \times F_4^{(1)}\bigr) \mathbin{///} \mathrm{SU}(3);\, t
# \right)
# = \mathrm{HS}_{\mathcal{M}_C}\!\left(
# E_6^{(1)} \mathbin{///} \mathrm{SO}(3);\, t
# \right)
# = 1 + 16 t + 207 t^2 + \mathcal{O}(t^3) \, . \tag{2}
# $$

# %%
import matplotlib.pyplot as plt
import sympy as sp
from IPython.display import display

import mqtools as mq


e6_aff = mq.affine_dynkin_quiver("E6")
f4_aff = mq.affine_dynkin_quiver("F4")
e6_legs = mq.find_maximal_legs(e6_aff)
f4_legs = f4_aff.maximal_legs()
f4_pairs = mq.available_polymerizations(f4_aff, f4_aff)

q_f4_su3 = mq.chain_polymerize(f4_aff, f4_aff, "SU(3)")
q_f4_disp = mq.polymerize_quivers(f4_aff, f4_aff, "SU(3)")
q_f4_hk = mq.hk_quotient(f4_aff, "SU(3)", other=f4_aff)
q_e6_so3 = mq.hk_quotient(e6_aff, "SO(3)")
hs_f4_su3 = q_f4_su3.coulomb_hs(order=2)
hs_e6_so3 = q_e6_so3.coulomb_hs(order=2)

print(
    f"E6^(1) maximal legs ({len(e6_legs)}):",
    [(leg.group, leg.ranks, float(leg.lacing_ratio)) for leg in e6_legs],
)
print(
    f"F4^(1) maximal legs ({len(f4_legs)}):",
    [(leg.group, leg.ranks, float(leg.lacing_ratio)) for leg in f4_legs],
)
print(
    "F4^(1) x F4^(1) groups:",
    sorted({item["group"] for item in f4_pairs}),
    "| chain == polymerize == hk_quotient:",
    q_f4_su3.is_isomorphic(q_f4_disp) and q_f4_su3.is_isomorphic(q_f4_hk),
)
print(
    f"(F4^(1) x F4^(1)) /// SU(3) [dim_CB={int(q_f4_su3.dim_cb)}]:",
    hs_f4_su3,
)
print(
    f"E6^(1) /// SO(3)            [dim_CB={int(q_e6_so3.dim_cb)}]:",
    hs_e6_so3,
)
print("Hilbert series match:", hs_f4_su3 == hs_e6_so3)

mq.plot_quivers(
    {
        "F4^(1) Building Block": f4_aff,
        "(F4^(1) x F4^(1)) /// SU(3)": q_f4_su3,
        "E6^(1) /// SO(3)": q_e6_so3,
    },
    node_size=340,
    font_size=7,
    title="SU(3) Chain Polymerization of F4^(1) vs. E6^(1) /// SO(3)",
)
display(q_f4_su3)

# %% [markdown]
# ## 2. Non-Simply-Laced Gluing of $g\mathrm{SO}(5)$ and $g\mathrm{SO}(6)$
#
# Since chain gluing joins two separate quivers, their $\mathrm{SU}(2)$ legs do
# not need to share the same scale of root lengths. Following
# arXiv:2608.06451, we glue a triple-laced quiver for $\mathbb{H}^4$ along
# $\mathrm{SU}(2)$ either to a double-laced quiver for $\mathbb{H}^3$ or to a
# $D$-shaped quiver for $\mathbb{H}^4$ to construct the isolated singularities
# $g\mathrm{SO}(5) \equiv gb_2$ and $g\mathrm{SO}(6) \equiv gd_3$. Both quivers
# match `elementary_slice_quiver`, and their $t^1$ coefficients reproduce $\dim
# \mathfrak{so}_5 = 10$ and $\dim \mathfrak{so}_6 = 15$ as
# $$
# \mathrm{HS}_{\mathcal{M}_C}\bigl(g\mathrm{SO}(5);\, t\bigr)
# = 1 + 10 t + 80 t^2 + \mathcal{O}(t^3) \, , \qquad
# \mathrm{HS}_{\mathcal{M}_C}\bigl(g\mathrm{SO}(6);\, t\bigr)
# = 1 + 15 t + 155 t^2 + \mathcal{O}(t^3) \, . \tag{3}
# $$

# %%
q_h4_nsl = mq.Quiver([2, 2, 1], [(0, 1, (1, 3, 1)), (1, 2, 1)])
q_h3_b = mq.Quiver([1, 2, 1], [(0, 1, 1), (1, 2, (1, 2, 1))])
q_h4_d = mq.Quiver([1, 2, 1, 1], [(0, 1, 1), (1, 2, 1), (1, 3, 1)])

gso5 = mq.chain_polymerize(q_h4_nsl, q_h3_b, "SU(2)")
gso6 = q_h4_nsl.chain_polymerize(q_h4_d, "SU(2)")
cat_gso5 = mq.elementary_slice_quiver("gSO(5)")
cat_gso6 = mq.elementary_slice_quiver("gSO(6)")

print(
    f"gSO(5) (gb_2): dim_CB={int(gso5.dim_cb)}, status={gso5.status!r}, "
    f"matches catalog={gso5.is_isomorphic(cat_gso5)}"
)
print("  HS_CB(gSO(5)):", gso5.coulomb_hs(order=2))
print(
    f"gSO(6) (gd_3): dim_CB={int(gso6.dim_cb)}, status={gso6.status!r}, "
    f"matches catalog={gso6.is_isomorphic(cat_gso6)}"
)
print("  HS_CB(gSO(6)):", gso6.coulomb_hs(order=2))

mq.plot_quivers(
    {
        "Triple-Laced H^4 Block": q_h4_nsl,
        "gSO(5) = gb_2 (dim_CB=4)": gso5,
        "gSO(6) = gd_3 (dim_CB=5)": gso6,
    },
    node_size=360,
    font_size=7,
    title="Non-Simply-Laced SU(2) Chain Polymerization of gSO(5) and gSO(6)",
)
display(gso6)

# %% [markdown]
# ## 3. Cyclic $\mathrm{U}(k)$ Polymerization and Quiver Extension
#
# Suppose instead that two disjoint $\mathrm{U}(k)$ legs belong to the *same*
# quiver $Q$ (arXiv:2406.11561). Whenever both legs share the same lacing
# ratio, `cyclic_polymerize` gauges the diagonal $\mathrm{U}(k)$ symmetry on
# $\mathcal{M}_C(Q)$ and merges the two peaks of rank $k$ into a single
# $\mathrm{U}(k)$ node with an adjoint loop. Here, the dimensions shift by
# $$
# \Delta\dim_{\mathbb{H}}\mathcal{M}_C = -k^2 \, , \qquad
# \Delta\dim_{\mathbb{H}}\mathcal{M}_H = +k \, . \tag{4}
# $$
# Different ratios, such as $1$ and $2$ on the two $\mathrm{U}(2)$ ends of
# $F_4^{(1)}$, are forbidden because identifying roots of different lengths
# breaks the quotient. On $D_4^{(1)}$, by contrast, all four $\mathrm{U}(1)$
# leaves end on the same central $\mathrm{U}(2)$ node, signaling incomplete
# Higgsing. Before taking the cyclic quotient, `quiver_extend` splits that hub
# into a $\mathrm{U}(2) - \mathrm{U}(2)$ bond forming
# $\mathcal{M}_C(Q_{\mathrm{ext}}) = \mathcal{M}_C(Q) \times \mathbb{H}^k$
# ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = +k$, sending $5 \to 7$ for $k = 2$),
# after which cyclic $\mathrm{U}(2)$ gluing subtracts $k^2 = 4$ (`extend=True`)
# to reach $\dim_{\mathbb{H}}\mathcal{M}_C = 3$.

# %%
d5_aff = mq.affine_dynkin_quiver("D5")
d5_cyc = mq.cyclic_polymerize(d5_aff, "U(2)")
d5_cyc_hk = mq.hk_quotient(d5_aff, "U(2)", mode="cyclic")

d4_aff = mq.affine_dynkin_quiver("D4")
d4_ext = mq.quiver_extend(d4_aff)
d4_cyc = mq.cyclic_polymerize(d4_aff, "U(2)", extend=True)

f4_u2_ratios = [leg.lacing_ratio for leg in f4_aff.maximal_legs("U(2)")]

print(
    f"D5^(1) -> cyclic U(2): "
    f"dim_CB {int(d5_aff.dim_cb)} -> {int(d5_cyc.dim_cb)}, "
    f"dim_HB {int(d5_aff.dim_hb)} -> {int(d5_cyc.dim_hb)}, "
    f"hk_quotient match={d5_cyc.is_isomorphic(d5_cyc_hk)}"
)
print(
    f"D4^(1) -> quiver_extend -> cyclic U(2): "
    f"dim_CB {int(d4_aff.dim_cb)} -> {int(d4_ext.dim_cb)} "
    f"-> {int(d4_cyc.dim_cb)}"
)
print("F4^(1) U(2) leg lacing ratios:", f4_u2_ratios)

mq.plot_quivers(
    {
        "D4^(1) (Shared Hub)": d4_aff,
        "Extended D4^(1) (dim_CB=7)": d4_ext,
        "Cyclic U(2) Quotient (dim_CB=3)": d4_cyc,
    },
    node_size=360,
    font_size=7,
    title="Quiver Extension and Cyclic U(2) Polymerization on D4^(1)",
)
display(d4_cyc)

# %% [markdown]
# ## 4. Orthosymplectic and $\mathrm{ON}^0$ Twin-Leg Polymerization
#
# Alternating $\mathrm{SO}/\mathrm{USp}$ staircases extend `(1)` to
# $G \in \{\mathrm{SO}(N), \mathrm{USp}(2r)\}$. Gluing two copies of
# $T[\mathrm{SO}(6)]$ along $\mathrm{SO}(4)$ or $\mathrm{SO}(5)$ lowers
# $\dim_{\mathbb{H}}\mathcal{M}_C$ by $6$ or $10$, whereas two copies of the
# odd staircase $T[\mathrm{SO}(7)]$ ($\dim_{\mathbb{H}}\mathcal{M}_C = 9$ each)
# glue along $\mathrm{USp}(4)$ with
# $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = -10$.
#
# We also encounter two mixed brane configurations (arXiv:2601.10826). When two
# framed $\mathrm{ON}^0$ legs carry flavor nodes at their rank-$k$ peaks,
# $\mathrm{U}(k)$ gluing sums the framing ranks ($[N_{f,1}] + [N_{f,2}] \to
# [N_{f,1} + N_{f,2}]$), while $\mathrm{SU}(2) \cong \mathrm{USp}(2)$ allows us
# to glue a unitary $(1)-(2)$ leg on $D_4^{(1)}$ to an
# $\mathrm{SO}(2)-\mathrm{USp}(2)$ leg with
# $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = -3$.

# %%
t_so6 = mq.t_so_even([1, 1, 1, 1, 1, 1])
q_so4_poly = mq.chain_polymerize(t_so6, t_so6, "SO(4)")
q_so5_poly = t_so6.chain_polymerize(t_so6, "SO(5)")

t_odd6 = mq.t_so_odd([1, 1, 1, 1, 1, 1])
q_usp4_poly = mq.polymerize_quivers(t_odd6, t_odd6, group="USp(4)")

on0_arm = mq.Quiver("(1)-(2)-[1]")
on0_glued = mq.chain_polymerize(on0_arm, on0_arm, "U(2)")

q_os_su2 = mq.Quiver(
    [
        mq.QuiverNode(N=2, algebra="SO"),
        mq.QuiverNode(N=2, algebra="USp"),
        mq.QuiverNode(N=4, algebra="SO", is_flavor=True),
    ],
    [(0, 1, 1), (1, 2, 1)],
    graph_type="OS",
)
q_mixed_su2 = mq.chain_polymerize(d4_aff, q_os_su2, "SU(2)")

print(
    f"T[SO(6)] (CB={int(t_so6.dim_cb)}): "
    f"SO(4)={int(q_so4_poly.dim_cb)}, SO(5)={int(q_so5_poly.dim_cb)} | "
    f"T[SO(7)] (CB={int(t_odd6.dim_cb)}): USp(4)={int(q_usp4_poly.dim_cb)}"
)
print(
    "ON^0 peak framing == (2)-[2]:",
    on0_glued.is_isomorphic(mq.Quiver("(2)-[2]")),
    f"| Mixed SU(2) type={q_mixed_su2.graph_type!r}, "
    f"CB={int(q_mixed_su2.dim_cb)}",
)
mq.plot_quivers(
    {
        "T[SO(6)]^2 /// SO(4) (CB=6)": q_so4_poly,
        "T[SO(7)]^2 /// USp(4) (CB=8)": q_usp4_poly,
        "ON^0 Glued (2)-[2] (CB=2)": on0_glued,
        "Mixed D4^(1) + OS (CB=4)": q_mixed_su2,
    },
    cols=4,
    label="algebra",
    node_size=260,
    font_size=7,
    figsize=(13.8, 3.8),
)
display(q_mixed_su2)

# %% [markdown]
# ## 5. Free Spinor Blocks and $\mathrm{Spin}(N)$ Magnetic Quivers
#
# Let us now construct magnetic quivers for pure-spinor $\mathrm{Spin}(N)$
# theories ($n_v = 0$, arXiv:2608.11482). At $N = 0$, we need orthosymplectic
# blocks $Q_{n_s}$ whose Coulomb branches reproduce flat spinor space
# $\mathbb{H}^{n_s}$ for $n_s \in \{2, 4, 8, 16\}$ (arXiv:2608.11482, Table 1),
# built by `spinor_free_quiver` with Hilbert series
# $$
# \mathrm{HS}_{\mathcal{M}_C}\bigl(Q_{n_s};\, t\bigr)
# = \mathrm{PE}\!\left[2 n_s \, t^{1/2}\right]
# = \frac{1}{\bigl(1 - t^{1/2}\bigr)^{2 n_s}} \, , \qquad
# \dim_{\mathbb{H}}\mathcal{M}_C(Q_{n_s}) = n_s \, . \tag{5}
# $$
# Gluing two blocks $(Q_{n_1}, Q_{n_2})$ along $\mathrm{Spin}(K)$ subtracts
# $\dim \mathrm{Spin}(K) = K(K-1)/2$. This reproduces the pure-spinor magnetic
# quivers returned by `spin_magnetic_quiver` for
# $N \in \{0, 2, 3, 4, 5, 6, 7\}$ (with $n_v = 0$), covering chiral
# $(\mathcal{N}_S, \mathcal{N}_C)$ spinors in $\mathrm{Spin}(4)$ as well as
# two-cone unions at finite coupling for $N \in \{5, 6, 7\}$ and $5\text{d}$
# `infinite_coupling=True` realizations for $N \in \{5, 7\}$.
#
# Let us check the free spinor block $Q_4$ and compare the polymerized
# $\mathrm{Spin}(4)$ and $\mathrm{Spin}(7)$ quivers below.

# %%
t = mq.symbols("t")
q_spin0_4 = mq.spinor_free_quiver(4)
q_spin0_8 = mq.spinor_free_quiver(8)

hs_free4 = q_spin0_4.coulomb_hs(order=2)
hs_pe4 = mq.pe(8 * t ** sp.Rational(1, 2), order=2)

q_spin4_poly = mq.chain_polymerize(q_spin0_4, q_spin0_8, "Spin(4)")
q_spin4_cat = mq.spin_magnetic_quiver(4, (3, 3))
u_spin7_fc = mq.spin_magnetic_quiver(7, 4, infinite_coupling=False)
u_spin7_ic = mq.spin_magnetic_quiver(7, 4, infinite_coupling=True)
inter_spin7 = u_spin7_fc.intersections()[frozenset({0, 1})]

print(
    f"Q_4 free spinor block: dim_CB={int(q_spin0_4.dim_cb)}, "
    f"matches PE[8*t^(1/2)]={hs_free4 == hs_pe4}"
)
print(
    f"Spin(4) with (3, 3) spinors: dim_CB={int(q_spin4_poly.dim_cb)}, "
    f"polymerized == catalog={q_spin4_poly.is_isomorphic(q_spin4_cat)}"
)
print(
    f"Spin(7) n_s=4 cones: FC dims={[int(c.dim_cb) for c in u_spin7_fc.cones]} "
    f"(intersection dim_CB={int(inter_spin7.dim_cb)}), "
    f"IC dims={[int(c.dim_cb) for c in u_spin7_ic.cones]}"
)
mq.plot_quivers(
    {
        "Free Spinor Q_4 (CB=4)": q_spin0_4,
        "Spin(4) (3,3) Glued (CB=6)": q_spin4_poly,
        "Spin(7) n_s=4 FC Cone 0": u_spin7_fc.cones[0],
        "Spin(7) n_s=4 IC Cone 0": u_spin7_ic.cones[0],
    },
    cols=4,
    label="algebra",
    node_size=250,
    font_size=7,
    figsize=(13.8, 3.8),
)
display(q_spin4_poly)

# %% [markdown]
# ## 6. Brane Locking and Cyclic Coulomb-Branch Orbifolds
#
# Multi-cone unions also describe the Higgs branch of linear
# $\mathrm{U}/\mathrm{SU}$ quivers (arXiv:2111.04745). By enumerating compatible
# NS5-brane lockings in the Type IIB 5-brane web, `brane_lock_cones` decomposes
# $\mathcal{M}_H(Q)$ into unitary cones $\{Q_a\}$ and pairwise intersections
# $\{Q_{a \cap b}\}$ inside a `QuiverUnion`, so inclusion--exclusion on the
# Coulomb side matches the Molien--Weyl Higgs series according to
# $$
# \mathrm{HS}_{\mathcal{M}_H}(Q;\, t)
# = \sum_{a} \mathrm{HS}_{\mathcal{M}_C}(Q_a;\, t)
# - \sum_{a < b} \mathrm{HS}_{\mathcal{M}_C}(Q_{a \cap b};\, t)
# + \dots \, . \tag{6}
# $$
# In particular, $[4]-(\mathrm{SU}(3))$ splits into two four-dimensional cones
# meeting along $a_3$.
#
# Let us also examine abelian $\mathbb{Z}_q$ quotients on $\mathcal{M}_C(Q)$
# (arXiv:2311.02773). Given an active subset `cycle_nodes` of $\mathrm{U}(1)$
# gauge vertices (whether or not they form a graph cycle),
# `coulomb_orbifold_quiver` scales multiplicities between them by $q$ and
# orients $q$-laced edges toward spectator nodes, reproducing the
# $\mathbb{Z}_q$ Molien average of the refined parent series.

# %%
q_4su3 = mq.Quiver("[4]-(SU(3))")
u_4su3 = mq.brane_lock_cones(q_4su3)
inter_4su3 = u_4su3.intersections()[frozenset({0, 1})]
hs_4su3_cb = u_4su3.coulomb_hs(order=2)
hs_4su3_hb = q_4su3.higgs_hs(order=2)

q_5cone = mq.Quiver.linear(
    ["SU(3)", "U(2)", "SU(3)"], flavors={0: 2, 1: 1, 2: 1}
)
u_5cone = q_5cone.brane_lock_cones()

q_a2 = mq.affine_dynkin_quiver("A2")
q_a2_z2 = mq.coulomb_orbifold_quiver(q_a2, 2)
hs_a2_ref = q_a2.coulomb_hs(order=2, refined=True)
z1, z2 = hs_a2_ref.fugacities
hs_a2_molien = mq.integrate_series(
    hs_a2_ref,
    fugacities=[z1, z2],
    conjugacy_classes=[(1, [1, 1]), (1, [-1, 1])],
).unrefine()

print(
    f"[4]-(SU(3)) cones={[int(c.dim_cb) for c in u_4su3.cones]}, "
    f"inter={inter_4su3.identify_slice()!r} "
    f"(CB==HB: {hs_4su3_cb == hs_4su3_hb}) | 3-node cones={len(u_5cone.cones)}"
    f" (CB==HB: {u_5cone.coulomb_hs(order=2) == q_5cone.higgs_hs(order=2)})"
)
print(
    f"A2^(1) / Z_2 orbifold (CB={int(q_a2_z2.dim_cb)}):",
    q_a2_z2.coulomb_hs(order=2),
    "| matches Molien:",
    q_a2_z2.coulomb_hs(order=2) == hs_a2_molien,
)
mq.plot_quivers(
    {
        "[4]-(SU(3)) Cone 0 (CB=4)": u_4su3.cones[0],
        "[4]-(SU(3)) Cone 1 (CB=4)": u_4su3.cones[1],
        "Intersection a_3 (CB=3)": inter_4su3,
        "A2^(1) / Z_2 Orbifold": q_a2_z2,
    },
    cols=4,
    node_size=300,
    font_size=7,
    figsize=(13.6, 3.6),
)
display(u_4su3)

# %% [markdown]
# ### 6.1 Brane Locking With Decoupled Free Sectors
#
# Whenever a linear $\mathrm{U}/\mathrm{SU}$ electric quiver carries a
# decoupled Higgs-branch factor (`free_hypers` and `free_hypers_quotient`),
# 3d mirror symmetry maps it into `free_twisted_hypers` (with matching
# `free_twisted_hypers_quotient` and `free_hypers = 0`) on every magnetic cone
# $Q_a$ and intersection $Q_{a \cap b}$ returned by `brane_lock_cones`
# (arXiv:2111.04745). Let us check `[2]-(SU(2))` with a decoupled
# $\mathbb{H}^2 / \mathbb{Z}_2$ factor below.

# %%
q_bl_free = mq.Quiver("[2]-(SU(2))", free_hypers=2, free_hypers_quotient=2)
u_bl_free = mq.brane_lock_cones(q_bl_free)
inter_bl_01 = u_bl_free.intersections()[frozenset({0, 1})]
hs_bl_cb = u_bl_free.coulomb_hs(order=2)

print(
    f"Electric quiver  : {str(q_bl_free).splitlines()[0]} "
    f"(dim_hb={q_bl_free.dim_hb})"
)
print(
    f"Magnetic cones   : {u_bl_free.n_cones} cones | "
    f"cone0={str(u_bl_free.cones[0]).splitlines()[0]}"
)
print(
    f"Intersection 0&1 : {str(inter_bl_01).splitlines()[0]} "
    f"(dim_cb={inter_bl_01.dim_cb}, union dim_cb={u_bl_free.dim_cb})"
)
print(
    f"CB == HB match   : {hs_bl_cb == q_bl_free.higgs_hs(order=2)} | "
    f"HS = {hs_bl_cb}"
)
hs_bl_cb  # noqa: B018

# %% [markdown]
# ## 7. Rebalance-Free Decay & Fission and Isolated Singularities
#
# We now turn to top-down stratification without rebalancing nodes
# (arXiv:2312.05304, arXiv:2401.08757). Rather than subtracting an affine
# template and appending a $\mathfrak{u}(1)$ vertex, `decay_and_fission`
# enumerates admissible rank vectors $0 \le N_i' \le N_i$ on the parent graph
# itself. Each elementary move either contracts a connected subquiver into one
# reduced quiver (a decay) or splits the graph into two non-empty components
# (a fission), namely
# $$
# Q \xrightarrow{\;\text{decay}\;} Q' \, , \qquad
# Q \xrightarrow{\;\text{fission}\;} Q_1 \sqcup Q_2 \, . \tag{7}
# $$
# Here, the codimension of each step equals $\dim_{\mathbb{H}}\mathcal{M}_C(Q) -
# \dim_{\mathbb{H}}\mathcal{M}_C(Q_{\text{out}})$. A connected good quiver
# without free hypermultiplets defines an isolated symplectic singularity if
# and only if its sole move is terminal decay to $\varnothing$
# (arXiv:2504.05373, Theorem 1). We test this criterion with
# `is_quiver_stable`. Even on a simply-laced parent such as the
# $\mathrm{U}(3)^3$ triangle with a $\mathrm{U}(2)-\mathrm{U}(1)$ tail
# (arXiv:2401.08757, Figure 10), rank reductions along the nine-leaf Hasse
# diagram generate emergent $g_2$ and $b_3$ slices.
#
# Let us check these stability flags and inspect the parent quiver together with
# its Hasse diagram below.

# %%
icss_checks = {
    "E8^(1)": mq.affine_dynkin_quiver("E8"),
    "gb_2": mq.elementary_slice_quiver("gb_2"),
    "(2)-3,2-(2)": mq.Quiver([2, 2], [(0, 1, (1, 3, 2))]),
    "J_{2,3}": mq.elementary_slice_quiver("J_{2,3}"),
    "T[SU(4)]": mq.t_su(4).unframe(),
}
print(
    "ICSS stability:",
    {name: mq.is_quiver_stable(q) for name, q in icss_checks.items()},
)

g2_quiver = mq.Quiver(
    [3, 3, 3, 1, 2],
    [(0, 1, 1), (0, 2, 1), (0, 4, 1), (1, 2, 1), (3, 4, 1)],
)
hd_g2 = mq.decay_and_fission(g2_quiver)
g2_slices = sorted(
    {s for _, _, data in hd_g2.edges for s in data.get("types", [])}
)
g2_kinds = sorted({data["kind"] for _, _, data in hd_g2.edges})

print(
    f"g2quiver Hasse diagram: {len(hd_g2.nodes)} leaves, "
    f"{len(hd_g2.edges)} edges, kinds={g2_kinds}, slices={g2_slices}"
)

fig_g2, axes_g2 = plt.subplots(1, 2, figsize=(12.6, 5.8))
g2_quiver.plot(
    ax=axes_g2[0],
    node_size=520,
    show=False,
    title="Parent g2quiver (U(3)^3 Triangle + Tail, CB=11)",
)
hd_g2.plot(
    ax=axes_g2[1],
    layout="dimension",
    draw_quivers=False,
    show=False,
    title="Decay & Fission Hasse Diagram (Emergent g2 and b3)",
)
fig_g2.tight_layout()
plt.show()
display(hd_g2)

# %% [markdown]
# ## 8. $(p, q)$ Bonds, Adjoint Loops, and Multi-Node Hyperedges
#
# The rebalance-free rank inequality extends beyond ordinary bifundamental
# edges to $(p, q)$-charged bonds and adjoint self-loops, together with
# multi-node hyperedges (arXiv:2608.06451). With `available_decays` and
# `available_fissions`, we inspect each single-step transition before building
# the full stratification. On $\mathrm{U}(2) \xrightarrow{(2,3)} \mathrm{U}(3)$,
# an initial $A_1$ decay leaves the isolated two-node slice $gc_1$. An unframed
# single-node quiver $\mathrm{U}(4)^{\text{adj}}$ (`U(4)@`,
# $\dim_{\mathbb{H}}\mathcal{M}_C = 3$) instead realizes the traceless
# center-of-mass quotient $\mathbb{H}^3 / S_4$ of
# $\operatorname{Sym}^4(\mathbb{C}^2)$ after overall $\mathrm{U}(1)$
# decoupling, admitting both an $A_1$ decay and a $2A_1$ fission, while two
# trifundamental hypermultiplets on $(1)-(2)$ coupled to two $\mathrm{U}(2)$
# nodes produce five quasi-good leaves.

# %%
q_pq = mq.Quiver([2, 3], [(0, 1, (1, 2, 3))])
hd_pq = mq.decay_and_fission(q_pq)

q_loop = mq.Quiver([4], [(0, 0, 1)])
loop_decays = mq.available_decays(q_loop)
loop_fissions = mq.available_fissions(q_loop)
hd_loop = q_loop.decay_and_fission()

q_tri = mq.Quiver(
    [1, 2, 2, 2],
    [(0, 1, 1)],
    hyperedges=[{"nodes": (1, 2, 3), "multiplicity": 2}],
)
hd_tri = mq.decay_and_fission(q_tri)

print(
    "(2, 3)-bond U(2)-U(3) transitions:",
    [(d["kind"], d["types"][0]) for _, _, d in hd_pq.edges],
)
print(
    f"Unframed U(4)@ (H^3 / S_4, CB={int(q_loop.dim_cb)}): "
    f"top decay={loop_decays[0].slice!r} (delta_cb={loop_decays[0].delta_cb}), "
    f"top fission={loop_fissions[0].slice!r} "
    f"(ncc={loop_fissions[0].apply().ncc}), leaves={len(hd_loop.nodes)}"
)
print(
    f"Trifundamental hyperedge quiver: {len(hd_tri.nodes)} leaves, "
    f"slices={sorted({s for _, _, d in hd_tri.edges for s in d['types']})}"
)

fig_s8, axes_s8 = plt.subplots(1, 3, figsize=(14.2, 5.2))
hd_pq.plot(
    ax=axes_s8[0],
    layout="dimension",
    show=False,
    title="(2,3)-Bond U(2)-U(3) (A1 -> gc_1)",
)
hd_loop.plot(
    ax=axes_s8[1],
    layout="dimension",
    show=False,
    title="Unframed U(4)@ (H^3 / S_4, CB=3)",
)
hd_tri.plot(
    ax=axes_s8[2],
    layout="dimension",
    show=False,
    title="Trifundamental Hyperedge Quiver",
)
fig_s8.tight_layout()
plt.show()
display(hd_loop)

# %% [markdown]
# ## 9. Collapsed Orthosymplectic Hasse Diagrams
#
# Unframed orthosymplectic quivers bring in two new phenomena during decay and
# fission (arXiv:2412.15202). Consider an $\mathrm{SO}(6)$ hub coupled to four
# $\mathrm{USp}(2)-\mathrm{SO}(2)$ tails and one $\mathrm{USp}(2)$ leaf
# (arXiv:2412.15202, Equation (2.3)). Fractional balance contributions ($5/4$
# per two-node tail and $5/8$ per leaf) keep four-tail children physical even
# when their integer excess is $-1$. In addition, recombination fission splits
# $\mathfrak{so}(6) \to \mathfrak{usp}(2)_{\text{OS}} \oplus
# \mathfrak{u}(2)_{\text{U}}$ into an orthosymplectic component and a unitary
# component. Since non-isomorphic orthosymplectic graphs can realize the same
# Coulomb branch, `DecayAndFission` with `collapse_equivalences=False` keeps
# all eleven raw nodes (arXiv:2412.15202, Figure 1a), whereas the default
# `collapse_equivalences=True` identifies equivalent strata to give the
# eight-leaf Hasse diagram (arXiv:2412.15202, Figure 1b).

# %%
os_nodes: list[str] = ["SO(6)"]
os_edges: list[tuple[int, int, int]] = []
for _ in range(4):
    u_idx = len(os_nodes)
    os_nodes.extend(["USp(2)", "SO(2)"])
    os_edges.extend([(0, u_idx, 1), (u_idx, u_idx + 1, 1)])
os_nodes.append("USp(2)")
os_edges.append((0, len(os_nodes) - 1, 1))
q_os_star = mq.Quiver(os_nodes, os_edges, graph_type="OS")

raw_os = mq.DecayAndFission(q_os_star, collapse_equivalences=False)
hd_os_raw = raw_os.build_hasse_diagram()
recomb_tr = [
    tr for tr in raw_os.available_transitions() if tr.kind == "fission"
][0]

hd_os_collapsed = mq.decay_and_fission(q_os_star, collapse_equivalences=True)
os_slices = sorted(
    {s for _, _, data in hd_os_collapsed.edges for s in data.get("types", [])}
)

print(
    "Recombination fission child algebras:",
    [
        sorted({nd.algebra for nd in child.nodes})
        for child in recomb_tr.children
    ],
)
print(
    f"SO(6) star Hasse diagram: uncollapsed={len(hd_os_raw.nodes)} leaves "
    f"(Fig. 1a) -> collapsed={len(hd_os_collapsed.nodes)} leaves, "
    f"{len(hd_os_collapsed.edges)} edges (Fig. 1b), slices={os_slices}"
)

fig_os, axes_os = plt.subplots(1, 2, figsize=(13.6, 6.4))
hd_os_raw.plot(
    ax=axes_os[0],
    layout="dimension",
    draw_quivers=False,
    show=False,
    title="Uncollapsed SO(6) Star (11 Leaves, Fig. 1a)",
)
hd_os_collapsed.plot(
    ax=axes_os[1],
    layout="dimension",
    draw_quivers=False,
    show=False,
    title="Collapsed SO(6) Star (8 Leaves, Fig. 1b)",
)
fig_os.tight_layout()
plt.show()
display(hd_os_collapsed)

# %% [markdown]
# ## 10. Bottom-Up Quiver Growth and Fusion
#
# Conversely, `growth_and_fusion` inverts elementary decays and fissions on
# unitary quivers (arXiv:2411.14531, arXiv:2510.14489): passing one leaf quiver
# enumerates all good parents up to `max_rank_sum` that decay to it along a
# chosen slice $S$, whereas passing two fragments searches for good parents
# that fission into $Q_1 \sqcup Q_2$ along $S$. Three upward steps
# ($A_1 \to A_1 \to a_3$) from the $A_3$ slice reconstruct unframed
# $T[\mathrm{SU}(4)]$, and fusing $2 A_2^{(1)}$ with $A_2^{(1)}$ along $m$
# recovers $3 A_2^{(1)}$.

# %%
target_tsu4 = mq.t_su(4).unframe()
a3_leaf = mq.elementary_slice_quiver("A3")

step1 = mq.growth_and_fusion([a3_leaf], "A1", max_rank_sum=6)
step2 = [
    p2
    for q1 in step1
    for p2 in mq.growth_and_fusion([q1], "A1", max_rank_sum=8)
]
step3 = [
    p3
    for q2 in step2
    for p3 in mq.growth_and_fusion([q2], "a3", max_rank_sum=10)
]
recovered_tsu4 = [c for c in step3 if c.is_isomorphic(target_tsu4)][0]

two_a2 = mq.affine_dynkin_quiver("A2", k=2)
one_a2 = mq.affine_dynkin_quiver("A2", k=1)
three_a2 = mq.affine_dynkin_quiver("A2", k=3)
fused_a2 = mq.growth_and_fusion([two_a2, one_a2], "m", max_rank_sum=12)

print(
    f"Upward growth A3 -> (+A1) {len(step1)} -> (+A1) {len(step2)} "
    f"-> (+a3) {len(step3)} candidates | recovers unframed T[SU(4)]:",
    any(cand.is_isomorphic(target_tsu4) for cand in step3),
)
print(
    f"Two-quiver fusion (2*A2^(1), A2^(1)) along 'm': {len(fused_a2)} "
    f"Good parents | recovers 3*A2^(1):",
    any(cand.is_isomorphic(three_a2) for cand in fused_a2),
)
mq.plot_quivers(
    {
        "Seed A3 Slice (CB=1)": a3_leaf,
        "Step 1 (+A1, CB=2)": step1[0],
        "Grown Unframed T[SU(4)] (CB=6)": recovered_tsu4,
        "Fused 3*A2^(1) Along m (CB=8)": three_a2,
    },
    cols=4,
    node_size=300,
    font_size=7,
    figsize=(13.8, 3.6),
)
display(three_a2)

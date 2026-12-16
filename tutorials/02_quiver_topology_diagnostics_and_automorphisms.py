"""Tutorial 02: Quiver topology, balance checks, and automorphisms."""

# %% [markdown]
# # Tutorial 02: Quiver Topology, Balance Checks, and Automorphisms
#
# The hypermultiplet matter coupled to each gauge vertex of a 3d
# $\mathcal{N}=4$ quiver $\mathcal{Q}$ determines its Gaiotto--Witten balance
# regime in the infrared, while the connectivity of the graph fixes the
# discrete symmetries $\mathrm{Aut}(\mathcal{Q})$. Let us inspect these
# topological invariants here. In particular, we analyze node excesses and
# quaternionic branch dimensions before turning to Weisfeiler--Lehman
# isomorphism tests and the subgroups of $\mathrm{Aut}(\mathcal{Q})$ available
# on `Quiver` objects.
#
# ## 1. Node Excess and Gaiotto--Witten Balance for Classical Gauge Algebras
#
# Let $N_i$ denote the defining dimension of gauge vertex $i$ (with
# $N_i = 2 r_i$ for $\mathfrak{usp}(2r_i)$) and $N_{f,i}$ the effective number
# of fundamental flavors coupled to that node. For orthogonal and
# symplectic vertices, half-hypermultiplets contribute
# $N_{f,i} = n_{\text{half}, i} / 2$. The Gaiotto--Witten node excess $e_i$ is
# then given by
# $$
# e_i = \begin{cases}
# N_{f,i} - 2 N_i \,, & \mathfrak{g}_i = \mathfrak{u}(N_i) \,, \\[3pt]
# N_{f,i} - 2 N_i + 1 \,, & \mathfrak{g}_i = \mathfrak{su}(N_i) \,, \\[3pt]
# N_{f,i} - N_i + 1 \,, & \mathfrak{g}_i = \mathfrak{so}(N_i) \,, \\[3pt]
# N_{f,i} - 2 r_i - 1 \,, & \mathfrak{g}_i = \mathfrak{usp}(2r_i) \,.
# \end{cases}
# \tag{1}
# $$
# Whenever every gauge vertex obeys $e_i \ge 0$ and no monopole operator hits
# the free bound $2\Delta = 1$, `classify_quiver(q)` labels the theory as
# `Good`.

# %%
import warnings

import mqtools as mq
from mqtools import Quiver, plot_quivers, star_quiver


q_tsu4 = Quiver("1 - 2 - 3 - [4]")
q_e6_u = mq.affine_dynkin_quiver("E6")
q_e6_os = Quiver.star(
    center="USp(4)",
    legs=[["SO(4)", "USp(2)", "SO(2)"]] * 2 + [["SO(2)"]],
)
q_e6_folded_mixed = Quiver.from_string("SO(2) - USp(2) - USp(4)@ ~2~ U(1)")
q_su3_sqcd = Quiver("SU(3) - [5]")

benchmark_quivers = [
    ("T[SU(4)] linear tail", q_tsu4),
    ("Unitary affine E6", q_e6_u),
    ("Pure OS E6 star", q_e6_os),
    ("Folded Mixed E6", q_e6_folded_mixed),
    ("SU(3) SQCD (Nf=5)", q_su3_sqcd),
]
for label, q in benchmark_quivers:
    api_ok = (q.excess == mq.compute_excess(q)) and (
        q.status == mq.classify_quiver(q)
    )
    print(
        f"{label:<22} | status={q.status:<4} | sync={api_ok} | "
        f"excess={q.excess}"
    )

plot_quivers(
    dict(benchmark_quivers),
    label="excess",
    node_size=330,
    title="Node Excess and Gaiotto--Witten Balance",
)
q_su3_sqcd  # noqa: B018

# %% [markdown]
# ## 2. Transitions Between Good, Ugly, and Bad Regimes
#
# Let us vary the flavor rank $N_f$ on the unitary tail
# $\mathfrak{u}(1) - \mathfrak{u}(2) - [\mathfrak{u}(N_f)]$. Decreasing $N_f$
# from $3$ to $2$ lowers the excess at node $1$ from $e_1 = 0$ (balanced) to
# $e_1 = -1$, where a lowest-lying monopole operator saturates $\Delta = 1/2$
# and decouples in the infrared as a free twisted hypermultiplet. At $N_f = 1$,
# node $1$ drops further to $e_1 = -2$. Because this negative excess violates
# the superconformal unitarity bound $\Delta \ge 1/2$ and drives `q.status`
# into the bad regime, `validate_excess(q)` returns `False` by default while
# `strict=True` raises a `ValueError` naming every underbalanced gauge vertex.
# Notice that the balance flags on the quiver update in place whenever a flavor
# rank is modified.

# %%
q_var = Quiver("1 - 2 - [3]")
q_var_snapshots: dict[str, Quiver] = {}

for nf in (3, 2, 1):
    q_var[2].N = nf
    q_var_snapshots[f"Nf = {nf} ({q_var.status})"] = q_var.copy()
    is_valid = mq.validate_excess(q_var, strict=False)
    print(
        f"Nf={nf} | excess={q_var.excess} | status={q_var.status:<4} | "
        f"(good, ugly, bad)={(q_var.is_good, q_var.is_ugly, q_var.is_bad)} | "
        f"valid={is_valid}"
    )

try:
    mq.validate_excess(q_var, strict=True)
except ValueError as err:
    print(f"strict=True guard : {err}")

plot_quivers(
    q_var_snapshots,
    label="excess",
    node_size=420,
    title="Balance Transition Across Nf = 3, 2, 1",
)
q_var  # noqa: B018

# %% [markdown]
# ## 3. Neutral $\mathfrak{u}(1)$ Self-Loops and Collective Monopoles
#
# Node-excess bounds $e_i \ge 0$ are necessary rather than sufficient for
# $2\Delta > 1$. On an abelian $\mathfrak{u}(1)$ gauge vertex, for instance, an
# adjoint self-loop carries zero charge and decouples from $N_{f,i}$, leaving
# unframed `(1)@` in the bad regime at $e_0 = -2$ while framed `[1] - (1)@`
# sits at $e_1 = -1$. Non-abelian loops and cyclic graphs also admit collective
# flux shifts. Both a single-entry flux on `[1] - (2)@` (despite positive
# excess $e_1 = +1$) and a comark flux around the $1$-instanton
# $\mathrm{SU}(3)$ necklace produce monopole operators of dimension
# $2\Delta = 1$. We find a subtler phenomenon on scaled quivers
# $k \cdot E_6^{(1)}$ of affine type. For $k = 1$, shifting along the Kac
# comarks gives $2\Delta = 0$ and coincides with the decoupled $\mathrm{U}(1)$,
# whereas for $k \ge 2$ block monopoles generate extra weight-zero operators in
# the Coulomb series. The predicate `is_scaled_affine` detects these
# multi-brane graphs ahead of series expansion.
#
# Orthosymplectic chains without alternating group types show a similar trap.
# On the Gaiotto--Witten chain
# $\mathrm{SO}(2) - \mathrm{USp}(2) \stackrel{2}{-} \mathrm{USp}(2) -
# \mathrm{SO}(2)$ (`arXiv:0807.3720`, Section 5.2), both symplectic vertices
# obey $e_i = 0$, yet exciting the diagonal flux $\mathbf{m} = (1, 1)$ gives
# $\Delta(1, 1) = 0$, so $\Delta > 1/2$ holds for all non-zero fluxes only once
# the multiplicity on the middle bond reaches `=4=`.

# %%
q_u1_loop_bad = Quiver("(1)@")
q_adhm1_ugly = Quiver("[1] - (1)@")
q_adhm2_ugly = Quiver("[1] - (2)@")
q_su3_inst1 = Quiver(
    [1, 1, 1, "[1]"],
    [(0, 1, 1), (1, 2, 1), (2, 0, 1), (0, 3, 1)],
)
q_e6_scaled = mq.affine_dynkin_quiver("E6", k=2)
q_os_nonalt_bad = Quiver("[SO(2)] - (USp(2)) =2= (USp(2)) - [SO(2)]")
q_os_nonalt_good = Quiver("(SO(2)) - (USp(2)) =4= (USp(2)) - (SO(2))")

loop_cases = {
    "Unframed (1)@": q_u1_loop_bad,
    "ADHM [1]-(1)@": q_adhm1_ugly,
    "ADHM [1]-(2)@": q_adhm2_ugly,
    "1-inst SU(3)": q_su3_inst1,
    "Scaled 2*E6^(1)": q_e6_scaled,
    "OS USp(2)=2=USp(2)": q_os_nonalt_bad,
    "OS USp(2)=4=USp(2)": q_os_nonalt_good,
}
for name, q_chk in loop_cases.items():
    print(
        f"{name:<19} | excess={str(q_chk.excess):<24} | "
        f"status={q_chk.status:<4} | scaled={q_chk.is_scaled_affine()}"
    )

plot_quivers(
    loop_cases,
    label="excess",
    node_size=310,
    title="Abelian Loops and Collective Block Monopoles",
)
q_su3_inst1  # noqa: B018

# %% [markdown]
# ## 4. Quaternionic Coulomb and Higgs Branch Dimensions
#
# The gauge group $G$ breaks to its maximal torus
# $\mathrm{U}(1)^{\mathrm{rank}(G)}$ at a generic point of $\mathcal{M}_C$, so
# subtracting $n_{\text{decouple}}$ overall $\mathfrak{u}(1)$ factors gives
# $$
# \dim_{\mathbb{H}}\mathcal{M}_C(\mathcal{Q})
# = \sum_{i \in V_G} \mathrm{rank}(\mathfrak{g}_i)
# - n_{\text{decouple}} \,. \tag{2}
# $$
# Here, each connected component of unitary nodes without framing and with
# cycle-consistent edge charges contributes one decoupled $\mathfrak{u}(1)$.
# When complete Higgsing holds on a Lagrangian quiver, the quaternionic
# dimension of the Higgs branch reads
# $$
# \dim_{\mathbb{H}}\mathcal{M}_H(\mathcal{Q})
# = n_H(\mathcal{Q}) - n_V(\mathcal{Q})
# + n_{\text{decouple}} + h_{\text{free}} \,, \tag{3}
# $$
# where $h_{\text{free}}$ (`q.free_hypers`) counts gauge-neutral free
# hypermultiplets. Adding free hypermultiplets shifts `q.dim_hb` while leaving
# `q.dim_cb` unchanged.

# %%
q_e6_u_framed = q_e6_u.frame(6, inplace=False)
q_e6_mixed_star = Quiver.star(
    center="USp(4)",
    legs=[["SO(4)", "USp(2)", "SO(2)"]] * 2 + [["U(1)"]],
)
q_charge2_ab = Quiver("1 ~2~ [3]")
q_adhm = Quiver("2@ - [4]")
q_adhm_fh = Quiver("2@ - [4]", free_hypers=2)

for label, q in (
    ("T[SU(4)] (self-mirror)", q_tsu4),
    ("Unitary E6^(1) (unframed)", q_e6_u),
    ("Unitary E6^(1) (1 leaf framed)", q_e6_u_framed),
    ("Pure OS E6 (8-node star)", q_e6_os),
    ("Mixed E6 (8-node star)", q_e6_mixed_star),
    ("Abelian charge-2 1 ~2~ [3]", q_charge2_ab),
    ("k=2 SU(4) ADHM 2@ - [4]", q_adhm),
    ("ADHM 2@ - [4] + 2 free hypers", q_adhm_fh),
):
    print(
        f"{label:<31} | dim_cb={mq.dim_cb(q):2d} (prop={q.dim_cb:2d}) | "
        f"dim_hb={mq.dim_hb(q):2d} (prop={q.dim_hb:2d})"
    )

plot_quivers(
    {
        "Framed E6^(1) (11, 1)": q_e6_u_framed,
        "Mixed E6 Star (11, 1)": q_e6_mixed_star,
        "Charge-2 1~2~[3] (1, 2)": q_charge2_ab,
        "ADHM 2@-[4] (2, 8)": q_adhm,
    },
    node_size=320,
    title="Coulomb and Higgs Dimension Benchmarks",
)
q_adhm  # noqa: B018

# %% [markdown]
# ## 5. Non-Lagrangian, Incomplete-Higgsing, and Half-Hypermultiplet Checks
#
# We encounter breakdowns of complete Higgsing in three settings.
# Non-simply-laced bonds on non-abelian nodes (such as `USp(4)@ ~2~ U(1)`) lack
# a 3d Lagrangian description, while underbalanced pairs like `SO(3) - USp(2)`
# leave a non-abelian subgroup unbroken with $n_H - n_V < 0$. Unpaired
# half-hypermultiplets between orthogonal representations of Frobenius--Schur
# indicator $+1$, as in `SO(3) - [SO(3)]`, are likewise inconsistent.
#
# In each case, `dim_hb` issues an `MqtoolsWarning` and returns `None` unless
# warnings are muted.

# %%
q_incomplete = Quiver("SO(3) - USp(2)")
q_anomalous = Quiver("SO(3) - [SO(3)]")

with warnings.catch_warnings(record=True) as hb_guards:
    warnings.simplefilter("always")
    guard_vals = (
        mq.dim_hb(q_e6_folded_mixed),
        mq.dim_hb(q_incomplete),
        mq.dim_hb(q_anomalous),
    )

for item in hb_guards:
    print(f"[{item.category.__name__}] {item.message}")

with mq.mute_warnings():
    muted_dims = [
        q.higgs_dim for q in (q_e6_folded_mixed, q_incomplete, q_anomalous)
    ]
print(f"Guard returns={guard_vals} | Muted property reads={muted_dims}")
q_incomplete  # noqa: B018

# %% [markdown]
# ## 6. Star-Shaped Quivers, Leg Lengths, and $E_{6,7,8}$ Topologies
#
# We next classify the graph topology of tree quivers. A connected,
# unit-weight tree without hyperedges satisfies `is_star_shaped(q)` whenever at
# most one vertex has degree $\deg(v) \ge 3$. On any star graph,
# `find_center_node(q)` locates the central junction while
# `get_legs_lengths(q)` sorts the lengths of the outward legs into
# non-decreasing order so that `is_e_shaped` can test whether those leg triples
# match finite $E_6$, $E_7$, or $E_8$ Dynkin trees.

# %%
q_e6_fin = Quiver.from_dynkin("E6", affine=False)
q_e7_fin = Quiver.from_dynkin("E7", affine=False)
q_e8_fin = Quiver.from_dynkin("E8", affine=False)
q_d5_u = Quiver.affine("D5")
q_a3_aff = Quiver.affine("A3")

for label, q in (
    ("Finite E6 Dynkin", q_e6_fin),
    ("Finite E7 Dynkin", q_e7_fin),
    ("Finite E8 Dynkin", q_e8_fin),
    ("Affine E6 ([2, 2, 2])", q_e6_u),
    ("Pure OS E6 ([1, 3, 3])", q_e6_os),
    ("Linear T[SU(4)]", q_tsu4),
    ("Affine D5 (2 hubs)", q_d5_u),
    ("Affine A3 (cycle)", q_a3_aff),
):
    e_hits = [et for et in ("E6", "E7", "E8") if mq.is_e_shaped(q, et)]
    print(
        f"{label:<22} | star={str(mq.is_star_shaped(q)):<5} | "
        f"center={str(mq.find_center_node(q)):<4} | "
        f"legs={str(mq.get_legs_lengths(q)):<10} | E={e_hits}"
    )

plot_quivers(
    {
        "Finite E6 ([1,2,2])": q_e6_fin,
        "Finite E7 ([1,2,3])": q_e7_fin,
        "Finite E8 ([1,2,4])": q_e8_fin,
        "Non-star D5^(1)": q_d5_u,
        "Cyclic A3^(1)": q_a3_aff,
    },
    layout=["auto", "auto", "auto", "auto", "circular"],
    node_size=300,
    title="Star, Double-Junction, and Cyclic Topologies",
)
q_e8_fin  # noqa: B018

# %% [markdown]
# ## 7. Scaled Affine Recognition and Generating Partitions
#
# Unframed unitary quivers with ranks $k \, \delta_i$ ($k \ge 2$) describe $k$
# D-branes on $\mathbb{C}^2 / \Gamma_{\text{ADE}}$ and satisfy
# `is_scaled_affine(q)`.
#
# On the other hand, star quivers built from $T_{\rho^{(a)}}[G]$ legs carry
# dual partitions. From the rank differences along each outward leg,
# `get_generating_partitions(q)` reconstructs the defining partitions
# $\rho^{(a)}$ for unitary and orthosymplectic hubs alike.

# %%
q_2e6 = Quiver.affine("E6", k=2)
q_3d5 = Quiver.affine("D5", k=3)
q_e8_os = star_quiver([[1] * 8, [1] * 8, [3, 3, 1, 1]], central_node_type="SO")

for label, q in (
    ("k=1 Affine E6", q_e6_u),
    ("k=2 Scaled 2*E6^(1)", q_2e6),
    ("k=3 Scaled 3*D5^(1)", q_3d5),
    ("Framed T[SU(4)]", q_tsu4),
):
    print(f"{label:<22} | is_scaled_affine={mq.is_scaled_affine(q)}")

for label, q in (
    ("Unitary E6^(1) (U(3))", q_e6_u),
    ("Pure OS E6 (USp(4))", q_e6_os),
    ("Pure OS E8 (SO(8))", q_e8_os),
):
    print(f"{label:<22} | rho={mq.get_generating_partitions(q)}")

plot_quivers(
    {"2 * E6^(1)": q_2e6, "3 * D5^(1)": q_3d5, "20-Node OS E8": q_e8_os},
    node_size=230,
    font_size=7,
    title="Scaled Affine and Orthosymplectic Star Quivers",
)
q_2e6  # noqa: B018

# %% [markdown]
# ## 8. Removing Junction Nodes and Connected Components
#
# Zeroing the central $\mathfrak{u}(3)$ hub of $E_6^{(1)}$ and running
# `drop_zeros` splits the graph into three disjoint legs whose component labels
# are written to `node.cluster` by `compute_connection(q)`.

# %%
q_split = q_e6_u.copy()
q_split[q_e6_u.find_center_node()].N = 0
q_split.drop_zeros(inplace=True)
n_comps = mq.compute_connection(q_split)

print(f"Before hub removal: ncc={q_e6_u.ncc} | After removal: ncc={n_comps}")
for cid in sorted({nd.cluster for nd in q_split}):
    comp_nodes = [
        f"{idx}:{q_split[idx].label}"
        for idx in range(q_split.n)
        if q_split[idx].cluster == cid
    ]
    print(f"  cluster={cid!r} -> nodes={comp_nodes}")

plot_quivers(
    {"Connected E6^(1) (ncc=1)": q_e6_u, "Split Legs (ncc=3)": q_split},
    label="cluster",
    node_size=350,
    title="Connected Components After Removing the U(3) Hub",
)
q_split  # noqa: B018

# %% [markdown]
# ## 9. Weisfeiler--Lehman Hashing, Hyperedges, and Discrete Theta Labels
#
# Distinct constructors often number the vertices of the same quiver
# differently, placing the central $\mathfrak{u}(3)$ hub of $E_6^{(1)}$ at
# index $2$ in Dynkin order versus index $0$ in star order. We test graph
# equivalence (up to vertex relabeling) with `are_isomorphic`. Whereas
# `q1.equals(q2, False)` compares vertex indices one by one, `get_wl_hash(q)`
# computes a permutation-invariant Weisfeiler--Lehman digest that tracks global
# group forms together with multi-node hyperedges and discrete theta signs on
# orthogonal nodes, such as $\mathrm{O}_+(4)$ versus $\mathrm{O}_-(4)$.
# Therefore, two quivers share a digest only when both their gauge topologies
# and discrete labels agree. The keyword flags `include_rebalancing` and
# `include_free_hypers`, however, allow one to ignore rebalancing markers or
# decoupled free hypermultiplets during graph comparisons.

# %%
q_e6_star = Quiver.star(center=3, legs=[[2, 1], [2, 1], [2, 1]])
q_e6_reb = q_e6_u.copy()
q_e6_reb[0].is_rebalancing = True
q_e6_fh = Quiver.affine("E6")
q_e6_fh.free_hypers = 2
q_op, q_om = Quiver("O+(4) - [USp(4)]"), Quiver("O-(4) - [USp(4)]")
q_tri_he = Quiver(
    ["SO(4)", "USp(2)", "SO(4)"],
    hyperedges=[{"nodes": [0, 1, 2], "multiplicity": 2, "matter": "half"}],
)

print(f"q_e6_u    N_dict : {q_e6_u.N_dict}")
print(f"q_e6_star N_dict : {q_e6_star.N_dict}")
wl_eq = mq.get_wl_hash(q_e6_u) == mq.get_wl_hash(q_e6_star)
print(f"WL hash match    : {wl_eq} ({mq.get_quiver_id(q_e6_u)})")
iso_star = mq.are_isomorphic(q_e6_u, q_e6_star)
print(
    f"Index equality   : {q_e6_u.equals(q_e6_star, False)} | "
    f"Isomorphic : {iso_star}"
)
reb_on = mq.are_isomorphic(q_e6_u, q_e6_reb, include_rebalancing=True)
reb_off = mq.are_isomorphic(q_e6_u, q_e6_reb, include_rebalancing=False)
print(f"Rebalancing flag : include=True -> {reb_on}, False -> {reb_off}")
fh_diff = mq.get_wl_hash(q_e6_u) != mq.get_wl_hash(q_e6_fh)
fh_ign = mq.get_wl_hash(
    q_e6_u, include_free_hypers=False
) == mq.get_wl_hash(q_e6_fh, include_free_hypers=False)
fh_iso = (
    mq.are_isomorphic(q_e6_u, q_e6_fh, include_free_hypers=True),
    mq.are_isomorphic(q_e6_u, q_e6_fh, include_free_hypers=False),
)
print(f"Free hypers flag : diff={fh_diff}, ignore={fh_ign}, iso={fh_iso}")
print(
    f"Discrete theta   : O+={q_op[0].discrete_theta!r} vs "
    f"O-={q_om[0].discrete_theta!r} | iso={mq.are_isomorphic(q_op, q_om)}"
)
print(
    f"3-leg hyperedge  : 2-node edges={q_tri_he.graph.number_of_edges()} | "
    f"compute_connection={mq.compute_connection(q_tri_he)}"
)
plot_quivers(
    {
        "affine_dynkin E6 (hub #2)": q_e6_u,
        "Quiver.star E6 (hub #0)": q_e6_star,
        "3-Leg Hyperedge (ncc=1)": q_tri_he,
    },
    label="index",
    node_size=340,
    title="Isomorphic Numberings and Multi-Node Hyperedge Connectivity",
)
q_e6_star  # noqa: B018

# %% [markdown]
# ## 10. Graph Automorphism Groups (`SymmetryGroup`)
#
# Let us now determine the discrete symmetries of $\mathcal{Q} = (V, E)$. An
# automorphism is a vertex permutation $\pi \in \mathrm{Sym}(V)$ that preserves
# every vertex label together with all bond multiplicities and charges, i.e.,
# $$
# \mathrm{Aut}(\mathcal{Q})
# = \bigl\{\, \pi \in \mathrm{Sym}(V) \;\big|\;
# (\mathfrak{g}_{\pi(i)}, N_{\pi(i)}, f_{\pi(i)})
# = (\mathfrak{g}_i, N_i, f_i) \,, \;
# w_{\pi(i)\pi(j)} = w_{ij} \,\bigr\} \,. \tag{4}
# $$
# Accessing `q.symmetries` (or `get_symmetries(q)`) returns a `SymmetryGroup`
# instance containing the group order and leg orbits together with cycle
# decompositions.

# %%
q_e8_u = Quiver.affine("E8")
q_d4_u = Quiver.affine("D4")

for label, q in (
    ("E8^(1) (3 distinct legs)", q_e8_u),
    ("OS E6 (2 identical legs)", q_e6_os),
    ("E6^(1) (3 identical legs)", q_e6_u),
    ("D5^(1) (2 leaf pairs)", q_d5_u),
    ("D4^(1) (4 leaves)", q_d4_u),
):
    sym = mq.get_symmetries(q)
    print(
        f"{label:<27} | group={sym.group_name:<3} | order={sym.order:2d} | "
        f"orbits={sym.legs}"
    )

sym_e6 = q_e6_u.symmetries
print(f"E6^(1) cycles : {sym_e6.cycle_strings()}")
print(f"Sample map    : {sym_e6.to_dicts()[1]}")

plot_quivers(
    {
        "E8^(1): 1": q_e8_u,
        "OS E6: Z2": q_e6_os,
        "E6^(1): S3": q_e6_u,
        "D5^(1): D4": q_d5_u,
        "D4^(1): S4": q_d4_u,
    },
    label="index",
    node_size=300,
    font_size=7,
    title="Indexed Vertices and Graph Automorphism Groups",
)
sym_e6  # noqa: B018

# %% [markdown]
# ## 11. Subgroup Lattices of $S_3$, $D_4$, and $S_4$ (`SubgroupList`)
#
# Discrete gauging (wreathing) of a moduli space uses a subgroup
# $\Gamma \le \mathrm{Aut}(\mathcal{Q})$ enumerated by `sym.subgroups()`.
#
# In $\mathrm{Aut}(D_5^{(1)}) \cong D_4$, both Klein four-subgroups
# `"klein_double"` and `"klein_fork"` have index $2$ and are normal, whereas in
# $\mathrm{Aut}(D_4^{(1)}) \cong S_4$ only `"normal_klein"` satisfies
# normality while non-normal copies in the same conjugacy class collapse to
# distinct representatives.

# %%
sgs_e6 = mq.find_all_subgroups(sym_e6, sym_e6.nodes)
sgs_d5 = q_d5_u.symmetries.subgroups()
sgs_d4 = q_d4_u.symmetries.subgroups()

print(f"S3 subgroup count={len(sgs_e6)} | names={sgs_e6.names}")
print(f"  S2 rep : {sgs_e6['S2']!r}")
print(f"  Z3     : {sgs_e6['Z3']!r}")
print(f"\nD4 subgroup count={len(sgs_d5)} | names={sgs_d5.names}")
print(f"  double_transposition : {sgs_d5['double_transposition']!r}")
kd_norm = sgs_d5["klein_double"].is_normal_in(q_d5_u.symmetries)
kf_norm = sgs_d5["klein_fork"].is_normal_in(q_d5_u.symmetries)
print(f"  klein_double (normal={kd_norm}): {sgs_d5['klein_double']!r}")
print(f"  klein_fork   (normal={kf_norm}): {sgs_d5['klein_fork']!r}")
print(f"\nS4 subgroup count={len(sgs_d4)}")
print(f"  normal_klein     : {sgs_d4['normal_klein']!r}")
print(f"  non_normal_klein : {sgs_d4['non_normal_klein']!r}")
sgs_d4  # noqa: B018

# %% [markdown]
# ## 12. Generating Custom Subgroups from Cycles or Node Maps
#
# We can also close cycle tuples or `{u: pi(u)}` vertex maps inside
# $\mathrm{Sym}(V)$ with `generate_subgroup` without enumerating the full
# subgroup lattice.

# %%
z3_cycle_gen = [sgs_e6["Z3"][1]]
z3_from_cycles = mq.generate_subgroup(z3_cycle_gen, sym_e6.nodes)

z3_dict_gen = [sgs_e6["Z3"].to_dicts()[1]]
z3_from_dict = mq.generate_subgroup(z3_dict_gen, q_e6_u)

print(f"From cycles : {z3_from_cycles!r}")
print(f"From dict   : {z3_from_dict!r}")
print(
    f"Matches sgs_e6['Z3'] : {z3_from_cycles == z3_from_dict == sgs_e6['Z3']}"
)
z3_from_cycles  # noqa: B018

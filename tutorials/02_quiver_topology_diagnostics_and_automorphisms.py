"""Tutorial 02: Balance classification, branch dimensions, and automorphisms."""

# %% [markdown]
# # Tutorial 02: Balance Classification, Dimensions, and Automorphisms
#
# In a 3d $\mathcal{N}=4$ quiver gauge theory, the hypermultiplets coupled to
# each gauge node govern the scaling dimensions of monopole operators in the
# infrared, while graph symmetries determine the diagram automorphism group
# $\mathrm{Aut}(Q)$. Here we compute node excesses and branch dimensions before
# testing quiver isomorphism and enumerating the subgroups of
# $\mathrm{Aut}(Q)$.
#
# ## 1. Node Excess and Gaiotto--Witten Balance
#
# For a classical gauge node $i$ with defining dimension $N_i$ (where
# $N_i = 2 r_i$ for $\mathfrak{usp}(2r_i)$) coupled to $N_{f,i}$ fundamental
# hypermultiplets (or $2 N_{f,i}$ half-hypermultiplets), the node excess
# returned by `compute_excess(q)` (`q.excess`) is given by
# $$
# e_i = \begin{cases}
# N_{f,i} - 2 N_i \,, & \mathfrak{g}_i = \mathfrak{u}(N_i) \,, \\[3pt]
# N_{f,i} - 2 N_i + 1 \,, & \mathfrak{g}_i = \mathfrak{su}(N_i) \,, \\[3pt]
# N_{f,i} - N_i + 1 \,, & \mathfrak{g}_i = \mathfrak{so}(N_i) \,, \\[3pt]
# N_{f,i} - 2 r_i - 1 \,, & \mathfrak{g}_i = \mathfrak{usp}(2r_i) \,.
# \end{cases}
# \tag{1}
# $$
# A node with $e_i = 0$ is called balanced. Whenever every gauge node satisfies
# $e_i \ge 0$ and all monopole operators obey $\Delta > 1/2$,
# `classify_quiver(q)` (`q.status`) classifies the quiver as `Good`.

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
# ## 2. Balance Regimes as $N_f$ Varies
#
# Let us vary the flavor rank $N_f$ on the chain
# $\mathrm{U}(1) - \mathrm{U}(2) - [\mathrm{U}(N_f)]$. Lowering $N_f$ from $3$
# to $2$ shifts the $\mathrm{U}(2)$ node from $e_1 = 0$ (good) to $e_1 = -1$
# (ugly), where a monopole operator saturates $\Delta = 1/2$ and decouples as a
# free twisted hypermultiplet. At $N_f = 1$, the excess drops to $e_1 = -2$.
# Since $\Delta \le 0$ places the theory in the bad regime,
# `validate_excess(q)` returns `False` (or raises a `ValueError` naming the
# underbalanced node when `strict=True`).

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
# ## 3. Neutral $\mathrm{U}(1)$ Self-Loops and Collective Monopoles
#
# Non-negative node excesses $e_i \ge 0$ are necessary for $\Delta > 1/2$,
# though not sufficient. On an abelian $\mathrm{U}(1)$ gauge node, an adjoint
# self-loop is neutral and does not contribute to $N_{f,i}$, leaving unframed
# `(1)@` bad ($e_0 = -2$) and `[1] - (1)@` ugly ($e_1 = -1$). Collective fluxes
# on loops or cycles lower $\Delta$ further. In particular, both a unit flux on
# `[1] - (2)@` (where $e_1 = +1$) and a comark flux around the one-instanton
# $\mathrm{SU}(3)$ necklace saturate $\Delta = 1/2$. We find an analogous
# effect on scaled affine quivers $k \, E_6^{(1)}$. While $k = 1$ has a single
# $\Delta = 0$ shift matching the overall $\mathrm{U}(1)$, for $k \ge 2$ block
# monopoles introduce extra operators of dimension zero. The check
# `is_scaled_affine` identifies these multi-brane quivers before expanding the
# series.
#
# Non-alternating orthosymplectic pairs require a collective check as well. On
# the chain `[SO(2)] - (USp(2)) =2= (USp(2)) - [SO(2)]` (`arXiv:0807.3720`,
# Section 5.2), both $\mathrm{USp}(2)$ nodes have $e_i = 0$, yet the diagonal
# flux $\mathbf{m} = (1, 1)$ gives $\Delta(1, 1) = 0$, whereas increasing the
# middle bond multiplicity to `=4=` restores $\Delta > 1/2$.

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
# `q.dim_cb` computes
# $$
# \dim_{\mathbb{H}}\mathcal{M}_C(Q)
# = \sum_{i \in V_{\text{gauge}}} \mathrm{rank}(\mathfrak{g}_i)
# - n_{\text{decouple}} \,. \tag{2}
# $$
# Here, each connected component of unitary nodes without framing and with
# cycle-consistent edge charges contributes one decoupled $\mathrm{U}(1)$. We
# compute the Higgs branch dimension on a Lagrangian quiver under complete
# Higgsing through `q.dim_hb` from
# $$
# \dim_{\mathbb{H}}\mathcal{M}_H(Q)
# = n_H(Q) - n_V(Q)
# + n_{\text{decouple}} + h_{\text{free}} \,, \tag{3}
# $$
# where $h_{\text{free}}$ (`q.free_hypers`) counts free hypermultiplets.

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
# ## 5. Obstructions to Complete Higgsing
#
# Directed bonds with $|q_v| > 1$ on non-abelian nodes (such as
# `USp(4)@ ~2~ U(1)`) have no Lagrangian Higgs branch in 3d, whereas
# underbalanced pairs like `SO(3) - USp(2)` give $n_H - n_V < 0$ and leave a
# non-abelian subgroup unbroken. Odd numbers of half-hypermultiplets between
# real representations of Frobenius--Schur indicator $+1$, such as
# `SO(3) - [SO(3)]`, are inconsistent as well.
#
# In all three cases, `dim_hb` issues an `MqtoolsWarning` and returns `None`.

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
# ## 6. Star-Shaped Quivers and $E_{6,7,8}$ Trees
#
# A simply-laced connected tree without hyperedges satisfies
# `is_star_shaped(q)` whenever at most one vertex has degree $\deg(v) \ge 3$.
# On a star quiver, `find_center_node(q)` locates the central junction while
# `get_legs_lengths(q)` sorts the leg lengths in non-decreasing order, allowing
# `is_e_shaped` to test whether they match the Dynkin trees of $E_n$
# ($n = 6, 7, 8$).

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
# ## 7. Scaled Affine Quivers and Generating Partitions
#
# Quivers of unitary nodes without framing and with ranks
# $N_i = k \, a_i^\vee$ ($k \ge 2$) describe $k$ D-branes on
# $\mathbb{C}^2 / \Gamma_{\text{ADE}}$ and satisfy `is_scaled_affine(q)`.
#
# On the other hand, for a star quiver built by gauging $T_{\rho^{(a)}}[G]$
# tails, `get_generating_partitions(q)` reconstructs the partitions
# $\rho^{(a)}$ from the rank steps along each leg for both unitary and
# orthosymplectic hubs.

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
# ## 8. Disconnecting Legs at a Junction Node
#
# We can set the central $\mathrm{U}(3)$ node of $E_6^{(1)}$ to zero rank and
# run `drop_zeros` to split the quiver into three disconnected legs, which
# `compute_connection(q)` labels in `node.cluster`.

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
# ## 9. Weisfeiler--Lehman Hashes and Isomorphism Checks
#
# Different routines may number the vertices of the same quiver in different
# orders, placing the central $\mathrm{U}(3)$ node of $E_6^{(1)}$ at index $2$
# in Dynkin numbering versus index $0$ in star order. We test equivalence up to
# vertex relabeling with `are_isomorphic`. While `q1.equals(q2, False)`
# compares fixed vertex indices, `get_wl_hash(q)` computes a
# permutation-invariant Weisfeiler--Lehman hash sensitive to global forms and
# hyperedges together with theta signs such as $\mathrm{O}_+(4)$ versus
# $\mathrm{O}_-(4)$. Two quivers therefore share a hash only when both their
# connectivity and discrete labels agree. Setting `include_rebalancing=False`
# or `include_free_hypers=False`, however, ignores rebalancing markers or
# decoupled free hypermultiplets during comparison.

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
# ## 10. Diagram Automorphism Groups (`SymmetryGroup`)
#
# Let us now determine the diagram automorphisms of $Q = (V, E)$. An
# automorphism is a permutation $\pi \in \mathrm{Sym}(V)$ preserving every
# vertex label together with all bond multiplicities and charges, i.e.,
# $$
# \mathrm{Aut}(Q)
# = \bigl\{\, \pi \in \mathrm{Sym}(V) \;\big|\;
# (\mathfrak{g}_{\pi(i)}, N_{\pi(i)}, f_{\pi(i)})
# = (\mathfrak{g}_i, N_i, f_i) \,, \;
# w_{\pi(i)\pi(j)} = w_{ij} \,\bigr\} \,. \tag{4}
# $$
# The property `q.symmetries` (or `get_symmetries(q)`) returns a
# `SymmetryGroup` recording the group order and leg orbits together with cycle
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
# ## 11. Subgroups of $\mathrm{Aut}(Q)$ for Wreathing (`SubgroupList`)
#
# Wreathing a quiver gauges a finite subgroup $\Gamma \le \mathrm{Aut}(Q)$
# enumerated by `sym.subgroups()`.
#
# In $\mathrm{Aut}(D_5^{(1)}) \cong D_4$, both Klein four-subgroups
# `"klein_double"` and `"klein_fork"` have index $2$ and are normal, whereas in
# $\mathrm{Aut}(D_4^{(1)}) \cong S_4$ only `"normal_klein"` is normal while the
# three non-normal copies of $V_4$ are conjugate and represented by
# `"non_normal_klein"`.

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
# ## 12. Generating Subgroups from Cycles or Vertex Maps
#
# We can also generate a subgroup of $\mathrm{Sym}(V)$ from chosen cycles or
# `{u: pi(u)}` maps using `generate_subgroup`.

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

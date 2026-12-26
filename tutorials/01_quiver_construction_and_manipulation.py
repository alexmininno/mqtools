"""Tutorial 01: Defining, unframing, and plotting quivers."""

# %% [markdown]
# # Tutorial 01: Defining, Unframing, and Plotting Quivers
#
# In `mqtools`, a 3d $\mathcal{N}=4$ quiver
# $Q = (V_{\text{gauge}} \sqcup V_{\text{flavor}}, E)$ is represented as a
# `Quiver` graph whose vertices carry gauge or flavor groups, with circles
# marking gauge nodes and squares marking flavor nodes. Edges and self-loops
# encode hypermultiplets in bifundamental representations or rank-two tensors.
#
# ## 1. Classical `QuiverNode` Ranks and Defining Dimensions
#
# Each classical vertex carries a Lie algebra $\mathfrak{g}_v$ and a global
# group such as $\mathrm{U}(N)$ or $\mathrm{USp}(2r) \equiv \mathrm{Sp}(r)$,
# recording both its rank $r$ (`node.rank`) and the dimension $N$ of its
# defining representation (`node.N`) according to
# $$
# N = \begin{cases}
# r \,, & \mathfrak{g} = \mathfrak{u}(r) \,, \\
# r + 1 \,, & \mathfrak{g} = \mathfrak{su}(r + 1) \quad (r \ge 1) \,, \\
# 2r + \varepsilon \,, & \mathfrak{g} = \mathfrak{so}(2r + \varepsilon) \,,
#   \quad \varepsilon \in \{0, 1\} \,, \\
# 2r \,, & \mathfrak{g} = \mathfrak{usp}(2r) \,.
# \end{cases}
# \tag{1}
# $$
# Here, $\varepsilon = 1$ selects the odd orthogonal algebras
# $\mathfrak{so}(2r+1)$.
#
# We can define a vertex with `QuiverNode` either by keyword arguments or from
# a group label via `QuiverNode.from_str`, whereas square brackets such as
# `"[SO(8)]"` mark a flavor node. Reassigning `node.N` updates the rank $r$ in
# place.

# %%
import mqtools as mq
from mqtools import (
    Quiver,
    QuiverNode,
    affine_dynkin_quiver,
    are_isomorphic,
    dynkin_quiver,
    plot_quiver,
    plot_quivers,
    star_quiver,
    t_rho_sigma,
    tikz_preamble,
    to_tikz,
)


node_u3 = QuiverNode(rank=3, algebra="U")
node_su3 = QuiverNode(N=3, algebra="SU")
node_so5 = QuiverNode(rank=2, algebra="SO", epsilon=1)
node_usp4 = QuiverNode(N=4, algebra="USp")
node_flav_u = QuiverNode.from_str("[3]")
node_flav_so8 = QuiverNode("[SO(8)]", cluster="flavor_wing")
node_rebal = QuiverNode("U(1)", is_rebalancing=True, excess_number=0)

for nd in (
    node_u3,
    node_su3,
    node_so5,
    node_usp4,
    node_flav_u,
    node_flav_so8,
    node_rebal,
):
    print(
        f"{str(nd):<9} | alg={nd.algebra:<3} rank={nd.rank} N={nd.N:<2} | "
        f"gauge={str(nd.is_gauge):<5} | latex={nd.latex}"
    )

node_su3.N = 5
q_so5_node = Quiver("SO(5)")[0]
print(f"Updated SU node: {node_su3} -> (rank={node_su3.rank}, N={node_su3.N})")
print(f"Quiver('SO(5)')[0] == node_so5 : {q_so5_node == node_so5}")

# %% [markdown]
# ## 2. Star Quivers from Node and Edge Lists
#
# Let us first build star quivers from lists of vertices and edges. In
# `Quiver(nodes, edges)`, bare integers denote $\mathrm{U}(N)$ gauge nodes and
# can be combined with group strings or `QuiverNode` objects. Consider the
# rank-$1$ $E_6$ Minahan--Nemeschansky theory in four dimensions, whose 3d
# mirror can be realized either as the unitary affine quiver $E_6^{(1)}$ on
# seven nodes or as an orthosymplectic star quiver on eight nodes with
# alternating orthogonal and symplectic groups. In the orthosymplectic mirror,
# two $\mathrm{SO}(4) - \mathrm{USp}(2) - \mathrm{SO}(2)$ tails and one
# $\mathrm{SO}(2)$ tail are gauged together at a central $\mathrm{USp}(4)$
# node. Both quivers describe the same symplectic singularity in the infrared.
# Passing `graph_type="OS"` checks that every node on the second graph is
# orthogonal or symplectic. We find $\dim_{\mathbb{H}} \mathcal{M}_C = 11$ from
# `q.dim_cb` on each graph, matching the minimal nilpotent orbit closure
# $\overline{\mathcal{O}}_{\min}(\mathfrak{e}_6)$.

# %%
e6_u_nodes = [
    QuiverNode(N=3, algebra="U"),
    2,
    "U(1)",
    {"N": 2, "algebra": "U"},
    1,
    "2",
    QuiverNode(rank=1),
]
e6_u_edges = [(0, 1), (1, 2), (0, 3), (3, 4), (0, 5), (5, 6)]
q_e6_u = Quiver(e6_u_nodes, e6_u_edges, strict=True)

e6_os_nodes = [
    "USp(4)",
    "SO(4)",
    "USp(2)",
    "SO(2)",
    "SO(4)",
    "USp(2)",
    "SO(2)",
    "SO(2)",
]
e6_os_edges = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7)]
q_e6_os = Quiver(e6_os_nodes, e6_os_edges, graph_type="OS")

print(f"Unitary E6^(1) : {q_e6_u!r} | dim_cb={int(q_e6_u.dim_cb)}")
print(
    f"Pure OS E6     : {q_e6_os!r} | type={q_e6_os.graph_type} | "
    f"dim_cb={int(q_e6_os.dim_cb)}"
)
plot_quivers(
    {"Unitary E6^(1)": q_e6_u, "Pure Orthosymplectic E6": q_e6_os},
    title="Unitary vs. Orthosymplectic Star Realizations of E6",
    node_size=320,
)
q_e6_u  # noqa: B018

# %% [markdown]
# ## 3. Mixed Quivers and Tensor Self-Loops
#
# Edge tuples also accept self-loops `(u, u, w)` for rank-two tensor
# hypermultiplets together with directed charge pairs `(u, v, (q_u, q_v))` for
# abelian or non-simply-laced bonds. Folding the two
# $\mathrm{SO}(4) - \mathrm{USp}(2) - \mathrm{SO}(2)$ legs of the mixed $E_6$
# star quiver gives the four-node quiver
# $$
# \mathrm{SO}(2) - \mathrm{USp}(2) - \mathrm{USp}(4)\text{@}
# \stackrel{(2, 1)}{\sim} \mathrm{U}(1) \,, \tag{2}
# $$
# which we plot below together with $D_5^{(1)}$ and the ADHM instanton quiver
# $\mathrm{U}(2)_{\text{adj}} - [\mathrm{U}(4)]$.
#
# As in NetworkX, `q.edges` iterates over triples or accepts `data=True` (see
# Tutorial 16 for hyperedges).

# %%
e6_mixed_star = Quiver(e6_os_nodes[:-1] + ["U(1)"], e6_os_edges)
q_e6_folded_mixed = Quiver(
    ["SO(2)", "USp(2)", "USp(4)", "U(1)"],
    [(0, 1, 1), (1, 2, 1), (2, 2, 1), (2, 3, (2, 1))],
)
q_d5_u = Quiver(
    [2, 2, 1, 1, 1, 1],
    [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)],
    strict=True,
)
q_adhm = Quiver(["U(2)", "[U(4)]"], [(0, 0, 1), (0, 1, 1)])

print("Folded mixed E6 triples     :", list(q_e6_folded_mixed.edges))
print("Folded mixed E6 data=False  :", q_e6_folded_mixed.edges(data=False))
print("Folded mixed E6 data=True   :", q_e6_folded_mixed.edges(data=True))

plot_quivers(
    {
        "Mixed E6 (8-node star)": e6_mixed_star,
        "Mixed E6 (4-node looped)": q_e6_folded_mixed,
        "Unitary D5^(1) (non-star)": q_d5_u,
        "ADHM U(2)@ - [4]": q_adhm,
    },
    title="Mixed, Non-Star, and Self-Looped Quivers",
    node_size=310,
)
q_e6_folded_mixed  # noqa: B018

# %% [markdown]
# ## 4. Adjacency Matrices and Rank Rescaling
#
# Let us next build quivers from adjacency matrices. The classmethod
# `Quiver.from_adjacency(adj_matrix, nodes)` constructs a quiver from an
# $n \times n$ array whose diagonal entries $A_{uu} > 0$ count self-loops while
# off-diagonal entries record bond multiplicities or charge pairs. Conversely,
# `q.adjacency_matrix()` pads absent bonds with zeros, whereas
# `q.get_adj_matrix()` marks missing edges by `np.inf` and allows us to rescale
# all ranks $N_i \mapsto k N_i$ at fixed connectivity.

# %%
adj_d5 = [
    [0, 1, 1, 1, 0, 0],
    [1, 0, 0, 0, 1, 1],
    [1, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0],
]
q_d5_from_adj = Quiver.from_adjacency(adj_d5, [2, 2, 1, 1, 1, 1], strict=True)

adj_mixed_loop = [
    [0, 1, 0, 0],
    [1, 0, 1, 0],
    [0, 1, 1, (2, 1)],
    [0, 0, (1, 2), 0],
]
q_mixed_from_adj = Quiver.from_adjacency(
    adj_mixed_loop, ["SO(2)", "USp(2)", "USp(4)", "U(1)"]
)

e6_mat = q_e6_u.adjacency_matrix()
e6_inf_mat = q_e6_u.get_adj_matrix()
scaled_ranks = [2 * r for r in q_e6_u.ranks.values()]
q_e6_scaled = Quiver.from_adjacency(e6_mat, scaled_ranks)
q_e6_from_inf = Quiver.from_adjacency(e6_inf_mat, list(q_e6_u.ranks.values()))

print(
    "D5^(1) matrix isomorphic to edge list : "
    f"{are_isomorphic(q_d5_u, q_d5_from_adj)}"
)
print(f"E6^(1) get_adj_matrix() round-trip    : {q_e6_from_inf.equals(q_e6_u)}")
print(f"Scaled 2 * E6^(1)                     : {q_e6_scaled!r}")

plot_quivers(
    {
        "D5^(1) from Adjacency": q_d5_from_adj,
        "Looped Mixed E6": q_mixed_from_adj,
        "Scaled 2 * E6^(1)": q_e6_scaled,
    },
    title="Adjacency Matrix Constructions and Rank Scaling",
    node_size=320,
)
q_d5_from_adj  # noqa: B018

# %% [markdown]
# ## 5. String Notation for Multi-Edges and Self-Loops
#
# Linear quivers can be written in string notation. In strings passed to
# `Quiver.from_string`, hyphens and equals signs denote single or multiple
# bifundamental hypermultiplets (`=m=` for multiplicity $m$), while `~q~` sets
# a charge ratio $(q, 1)$. An at-sign suffix attaches a tensor self-loop: on
# $\mathrm{USp}(2r)$ nodes, `@adj` selects the adjoint representation
# $\mathrm{Sym}^2(\mathbf{2r})$ whereas `@asym` selects antisymmetric matter in
# $\Lambda^2(\mathbf{2r})$.

# %%
q_str_t_su4 = Quiver("1 - 2 - 3 - [4]")
q_str_su2_flav = Quiver.from_string("SU(2) - [4]")
q_str_os_chain = Quiver.from_string("SO(2) - USp(2) - SO(4) - [USp(4)]")
q_str_mult = Quiver.from_string("1 = 2 === 3 =4= [4]")
q_str_folded_e6 = Quiver.from_string("SO(2) - USp(2) - USp(4)@asym ~2~ U(1)")

q_str_usp_adj = Quiver.from_string("[SO(2)] - USp(4)@adj")
q_dict_usp_adj = Quiver(
    ["[SO(2)]", "USp(4)"],
    [(0, 1, 1), (1, 1, {"mult": 1, "rep": "adjoint"})],
)

print(
    f"USp(4)@adj DSL matches edge dict : "
    f"{q_str_usp_adj.edges == q_dict_usp_adj.edges} "
    f"-> {list(q_str_usp_adj.edges)}"
)
print(f"Folded mixed E6 DSL edges        : {list(q_str_folded_e6.edges)}")

plot_quivers(
    {
        "T[SU(4)]: 1-2-3-[4]": q_str_t_su4,
        "SU(2) - [4]": q_str_su2_flav,
        "OS Chain": q_str_os_chain,
        "Multi-edge: 1=2===3=4=[4]": q_str_mult,
        "USp(4)@adj": q_str_usp_adj,
    },
    title="String DSL Chains, Multi-Edges, and Loop Qualifiers",
    node_size=300,
)
q_str_usp_adj  # noqa: B018

# %% [markdown]
# ## 6. Branched Quivers in String Notation
#
# Attaching `([flavor])` to any node in a quiver string adds a flavor branch
# there.

# %%
q_str_d5_u_framed = Quiver("1 - 2([1]) - 2([1]) - 1")
q_str_e6_os_framed = Quiver.from_string(
    "SO(2) - USp(2) - SO(4) - USp(4)([SO(2)]) - SO(4) - USp(2) - SO(2)"
)
q_str_e6_mixed_framed = Quiver.from_string(
    "SO(2) - USp(2) - SO(4) - USp(4)([U(1)]) - SO(4) - USp(2) - SO(2)"
)
q_str_e5_mixed_framed = Quiver.from_string(
    "SO(2) - USp(2) - SO(4)([U(1)]) - USp(2) - SO(2)"
)

for name, q_item in (
    ("Framed Unitary D5", q_str_d5_u_framed),
    ("Framed OS E6", q_str_e6_os_framed),
    ("Framed Mixed E6", q_str_e6_mixed_framed),
    ("Framed Mixed E5", q_str_e5_mixed_framed),
):
    print(f"{name:<18} -> {q_item!r}")

plot_quivers(
    {
        "Framed D5: 1-2([1])-2([1])-1": q_str_d5_u_framed,
        "Framed OS E6": q_str_e6_os_framed,
        "Framed Mixed E6": q_str_e6_mixed_framed,
        "Framed Mixed E5": q_str_e5_mixed_framed,
    },
    title="Inline Flavor Attachments Along String Spines",
    node_size=290,
)
q_str_e6_os_framed  # noqa: B018

# %% [markdown]
# ## 7. Linear and Star Quivers from Partitions
#
# We can also assemble linear and star-shaped quivers from rank lists or
# partitions. While `Quiver.linear` attaches flavors along a chain and
# `Quiver.star` joins explicit legs to a central node, `star_quiver` gauges
# $T_{\rho^{(a)}}[G]$ tails specified by integer partitions $\rho^{(a)}$,
# reproducing both the unitary and orthosymplectic $E_6$ mirrors above.

# %%
q_d5_linear_framed = Quiver.linear(
    nodes=[1, 2, 2, 1],
    flavors={1: 1, 2: 1},
)
q_e6_u_star = Quiver.star(center=3, legs=[[2, 1], [2, 1], [2, 1]])
q_e6_u_part = mq.star_quiver([[1, 1, 1]] * 3, central_node_type="U")

q_e6_os_star = Quiver.star(
    center="USp(4)",
    legs=[["SO(4)", "USp(2)", "SO(2)"]] * 2 + [["SO(2)"]],
)
q_e6_os_part = star_quiver(
    [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [3, 1, 1]], central_node_type="USp"
)
q_e5_mixed_star = Quiver.star(
    center="SO(4)",
    legs=[["USp(2)", "SO(2)"], ["USp(2)", "SO(2)"], ["U(1)"]],
)

print(
    f"Linear D5 == string D5           : "
    f"{are_isomorphic(q_d5_linear_framed, q_str_d5_u_framed)}"
)
print(f"Unitary E6 (star == star_quiver) : {q_e6_u_star.equals(q_e6_u_part)}")
print(f"Pure OS E6 (star == star_quiver) : {q_e6_os_star.equals(q_e6_os_part)}")
print(
    f"Pure OS E6 generating partitions : {q_e6_os_part.generating_partitions}"
)

plot_quivers(
    {
        "Quiver.linear Framed D5": q_d5_linear_framed,
        "star_quiver Unitary E6": q_e6_u_part,
        "star_quiver OS E6": q_e6_os_part,
        "Quiver.star Mixed E5": q_e5_mixed_star,
    },
    title="Linear and Star Parametric Quiver Factories",
    node_size=300,
)
q_e6_os_part  # noqa: B018

# %% [markdown]
# ## 8. Dynkin Quivers and $T_\rho^\sigma[G]$ Tails
#
# Finite and untwisted affine Dynkin quivers with unitary ranks
# $N_i = k \, a_i^\vee$ ($k \ge 1$, set by the dual comarks so that every
# affine node is balanced) are built by `Quiver.from_dynkin` and
# `affine_dynkin_quiver`. For Gaiotto--Witten boundary theories
# $T_\rho^\sigma[G]$ labeled by partitions $(\rho, \sigma)$ of $G^\vee$ and
# $G$, `t_rho_sigma` and the `Quiver.t_*` classmethods build the linear tails.
# Below we plot six classical $T_\rho[G]$ tails.

# %%
q_e6_aff = Quiver.affine("E6")
q_d5_aff = affine_dynkin_quiver("D5")
q_d5_scaled = Quiver.from_dynkin("SO(10)", affine=True, k=2)
q_e6_finite = dynkin_quiver("E6", affine=False)
q_f4_aff = Quiver.affine("F4")

leg_su3 = Quiver.t_rho_sigma([1, 1, 1], algebra="SU")
leg_so4_long = Quiver.t_so_even([1, 1, 1, 1])
leg_so4_short = Quiver.t_so_even([2, 2])
leg_usp4 = Quiver.t_usp([1, 1, 1, 1, 1])
leg_so5 = Quiver.t_so_odd([1, 1, 1, 1])
leg_usp4_prime = t_rho_sigma([1, 1, 1, 1], algebra="USp_prime")

print(
    f"Dynkin parity: E6^(1)={q_e6_aff.equals(q_e6_u)}, "
    f"D5^(1)={q_d5_aff.equals(q_d5_u)} | F4^(1) edges={list(q_f4_aff.edges)}"
)
print(f"2*D5^(1)={q_d5_scaled!r} | finite E6={q_e6_finite!r}")

plot_quivers(
    {
        "T_[1^3][SU(3)]": leg_su3,
        "T_[1^4][SO(4)]": leg_so4_long,
        "T_[2,2][SO(4)]": leg_so4_short,
        "T_[1^5][USp(4)]": leg_usp4,
        "T_[1^4][SO(5)]": leg_so5,
        "T_[1^4][USp'(4)]": leg_usp4_prime,
    },
    cols=2,
    title="T_rho^sigma[G] Classical Tail Building Blocks",
    label="algebra",
    node_size=1100,
    font_size=7.5,
    figsize=(11.5, 7.2),
)
q_f4_aff  # noqa: B018

# %% [markdown]
# ## 9. Vertex Indexing and Rank Dictionaries
#
# Each `Quiver` supports indexing and iteration, with `q.ranks` and `q.N_dict`
# recording $r_v$ and $N_v$.

# %%
print(
    f"Node count (q.n, len) : {(q_str_e6_os_framed.n, len(q_str_e6_os_framed))}"
)
print(
    f"Graph type & q[3]     : {q_str_e6_os_framed.graph_type} | "
    f"{q_str_e6_os_framed[3]!r}"
)
print(
    f"Membership checks     : 3 in q={3 in q_str_e6_os_framed}, "
    f"99 in q={99 in q_str_e6_os_framed}, "
    f"q[3] in q={q_str_e6_os_framed[3] in q_str_e6_os_framed}"
)
print(
    f"Gauge / flavor IDs    : {list(q_str_e6_os_framed.gauge_nodes)} / "
    f"{list(q_str_e6_os_framed.flavor_nodes)}"
)
print(f"Cartan ranks (.ranks) : {q_str_e6_os_framed.ranks}")
print(f"Dimensions (.N_dict)  : {q_str_e6_os_framed.N_dict}")
print(f"Labels via iteration  : {[nd.label for nd in q_str_e6_os_framed]}")
q_str_e6_os_framed  # noqa: B018

# %% [markdown]
# ## 10. Framing and Unframing Quivers
#
# Let us now pass between framed and unframed quivers. While `q.frame(ids)`
# turns selected gauge vertices into flavor nodes,
# `q.unframe(decouple_node=idx)` gauges a chosen flavor vertex. When a framed
# quiver of unitary nodes is simply-laced and carries no self-loops charged
# under the overall $\mathrm{U}(1)$, `q.unframe()` merges all flavor nodes
# $f \in V_F$ into a single $\mathrm{U}(1)$ gauge vertex with edge weights
# $$
# w_{\mathrm{U}(1), g} = \sum_{f \in V_F} w_{f, g} \, N_f \,, \tag{3}
# $$
# preserving $\mathcal{M}_H$ by Crawley--Boevey's theorem as well as
# $\mathcal{M}_C$. Whenever quiver subtraction reduces a gauge node to $N = 0$,
# `q.drop_zeros()` removes empty vertices and renumbers the remaining nodes
# from $0$ to $n - 1$.

# %%
q_e6_os_unframed = q_str_e6_os_framed.unframe(decouple_node=7)
q_d5_com_unframed = q_d5_linear_framed.unframe()
q_e6_framed_leaf = q_e6_u.frame(2, inplace=False)
q_d5_framed_leaves = q_d5_u.frame([2, 3, 4, 5], inplace=False)

q_mut = q_e6_u.copy()
q_mut[5].N = 0
q_mut[6].N = 0
q_pruned = q_mut.drop_zeros(inplace=False)

print(f"Unframe [SO(2)] == OS E6 : {q_e6_os_unframed.equals(q_e6_os)}")
print(f"Crawley-Boevey unframe() : {q_d5_com_unframed!r}")
print(f"Framed D5 leaves 2..5    : {q_d5_framed_leaves!r}")
print(f"Pruned E6 -> A5 (len={len(q_pruned)}) : {q_pruned!r}")

plot_quivers(
    {
        "Framed OS E6": q_str_e6_os_framed,
        "After unframe(7): OS E6": q_e6_os_unframed,
        "Crawley-Boevey D5": q_d5_com_unframed,  # style-check: ignore
        "Pruned A5 Chain": q_pruned,
    },
    cols=2,
    title="Framing, Unframing, and Zero-Rank Pruning",
    node_size=300,
)
q_pruned  # noqa: B018

# %% [markdown]
# ## 11. Plotting Labels and Node Colors
#
# On an orthosymplectic chain such as
# $\mathrm{SO}(8) - \mathrm{USp}(6) - [\mathrm{SO}(6)]$, the defining
# dimensions $(8, 6, 6)$ equal twice the ranks $(4, 3, 3)$. We switch to rank
# labels with `label="rank"` in `plot_quiver`. Vertex fills are controlled by a
# `node_color` dictionary keyed by indices (or tuples of indices) as well as by
# algebra names and roles. Because color values accept TeX xcolor shadings such
# as `"red!65"` together with dvipsnames entries or RGB triples, notebooks and
# LaTeX figures can share the same color dictionary.
#
# Fill opacity is set by `node_alpha`, while `plot_quivers` accepts per-panel
# lists of labels and color maps.

# %%
q_os_chain = Quiver("SO(8) - USp(6) - [SO(6)]")
q_rebal_demo = Quiver(
    [QuiverNode("U(1)", is_rebalancing=True), "U(2)", "U(1)", "[U(2)]"],
    [(0, 1), (1, 2), (1, 3)],
)
print(
    f"OS chain N={list(q_os_chain.N_dict.values())} vs. "
    f"rank={list(q_os_chain.ranks.values())}"
)

plot_quiver(
    q_os_chain,
    label="rank",
    node_color={(0, 2): "red!65", "USp": "RoyalBlue"},
    node_alpha=0.65,
    node_size=420,
    figsize=(6.4, 3.0),
    title="Single Quiver: label='rank' with Tuple & dvipsnames Fills",
)
plot_quivers(
    {
        "OS label='N' (Hex & 8-bit RGB)": q_os_chain,
        "OS label='rank' (dvipsnames & Float RGB)": q_os_chain,
        "Rebalancing Role Key": q_rebal_demo,
    },
    label=["N", "rank", "algebra"],
    node_color=[
        {"SO": "#fca5a5", "USp": (59, 130, 246)},
        {(0, 2): "Goldenrod", 1: (0.25, 0.55, 0.85)},
        {"rebalancing": "orange!65", "flavor": "teal!35"},
    ],
    node_size=460,
    figsize=(11.2, 3.6),
    title="Per-Panel Labels and Node Color Selectors in plot_quivers",
)
q_os_chain  # noqa: B018

# %% [markdown]
# ## 12. Exporting Quivers to TikZ and Mathematica
#
# The routines `q.to_tikz()` and `tikz_preamble()` generate TikZ code with
# circles for gauge nodes and squares for flavor nodes. Whenever `node_color`
# uses dvipsnames entries or RGB values beyond xcolor percentage mixes,
# `to_tikz` writes local color definitions inside the figure scope so no extra
# preamble macros are needed. Finally, `q.to_mathematica()` exports the quiver
# to Mathematica as an association.

# %%
print("Inline LaTeX (folded mixed E6):", q_e6_folded_mixed.to_latex(tikz=False))
print("Wolfram Association (D5^(1))  :", q_d5_u.to_mathematica())
print("\nTikZ preamble header:")
print("\n".join(tikz_preamble().splitlines()[:6]))
print("\nTikZ export of Unitary E6^(1) with excess labels:")
print(q_e6_u.to_tikz(show_excess=True))
print("\nCustom node_color TikZ (tuple key, dvipsnames, HTML hex):")
print(
    to_tikz(
        q_os_chain,
        node_color={(0, 2): "red!65", 1: "RoyalBlue"},
    )
)
print("\nRebalancing & Goldenrod TikZ export:")
print(
    q_rebal_demo.to_tikz(
        node_color={"rebalancing": "orange!65", 3: "Goldenrod"}
    )
)
q_e6_os  # noqa: B018

# %% [markdown]
# ## 13. Cyclic Center-Quotient Global Forms
#
# Let us now refine vertex groups beyond their Lie algebras by quotienting out
# cyclic central subgroups. For $\mathrm{SU}(N)$ and $\mathrm{U}(N)$ vertices,
# `QuiverNode` parses strings such as `"PSU(3)"` or `"SU(4)/Z2"` (whenever the
# divisor $d$ divides $N$) as well as $\mathrm{U}(N)/\mathbb{Z}_k$ quotients
# ($k \ge 1$), storing the group label in `node.global_form` and the central
# order in `node.cyclic_quotient_order`. Trivial quotients with $k = 1$ reduce
# back to $\mathrm{SU}(N)$ or $\mathrm{U}(N)$, whereas
# $\mathrm{SU}(N)/\mathbb{Z}_N$ is written as $\mathrm{PSU}(N)$.
#
# As for simply connected groups, square brackets such as `"[PSU(3)]"` denote
# flavor vertices, while `to_tikz` writes each quotient in math mode.

# %%
nd_psu3 = QuiverNode("PSU(3)")
nd_su4_z2 = QuiverNode("SU(4)/Z2")
nd_u3_z3 = QuiverNode("U(3)/Z3")
nd_su4_z4 = QuiverNode("SU(4)/Z4")

for nd in (nd_psu3, nd_su4_z2, nd_u3_z3, nd_su4_z4):
    print(
        f"{nd.label:<9} | alg={nd.algebra:<2} form={str(nd.global_form):<5} "
        f"order={nd.cyclic_quotient_order} | latex={nd.latex}"
    )

q_cyclic_chain = Quiver("(U(3)/Z3)=2=(SU(4)/Z2)-(PSU(3))-[PSU(3)]")
q_cyclic_rt = Quiver(str(q_cyclic_chain))
print("Cyclic chain :", str(q_cyclic_chain).splitlines()[0])
print(
    "Round-trip   :",
    q_cyclic_rt.equals(q_cyclic_chain, up_to_isomorphism=False),
)
q_cyclic_chain.plot(
    label="algebra",
    figsize=(6.8, 2.5),
    node_size=520,
    title="Cyclic Center-Quotient Global Forms: U(3)/Z3, SU(4)/Z2, PSU(3)",
)
q_cyclic_chain  # noqa: B018

# %% [markdown]
# ## 14. Dual Decoupled Free Hypermultiplet Sectors
#
# Since 3d reductions and quiver subtractions often leave behind decoupled
# hypermultiplets on one branch together with twisted hypermultiplets on the
# mirror branch, a `Quiver` records both free sectors separately. Here,
# `free_hypers` counts $k_{\text{free}}$ Higgs-branch hypermultiplets and
# `free_twisted_hypers` counts $k_{\text{tw}}$ Coulomb-branch twisted
# hypermultiplets. Discrete orbifolds are specified through
# `free_hypers_quotient` and `free_twisted_hypers_quotient`. Adding both
# sectors shifts the quaternionic dimensions to
# $$
# \dim_{\mathbb{H}} \mathcal{M}_C(Q)
# = \dim_{\mathbb{H}} \mathcal{M}_C(Q_{\text{int}}) + k_{\text{tw}} \,,
# \qquad
# \dim_{\mathbb{H}} \mathcal{M}_H(Q)
# = \dim_{\mathbb{H}} \mathcal{M}_H(Q_{\text{int}}) + k_{\text{free}} \,,
# \tag{4}
# $$
# where $Q_{\text{int}}$ is the interacting subgraph stripped of free fields.
# Finite orbifolds leave both dimensions unchanged. Let us check string
# round-tripping next: appending `+ k free / Z_m` or `+ k twisted_free` to a
# quiver string parses back into an identical quiver.

# %%
q_dual = Quiver(
    "(1)-(2)-[3]",
    free_hypers=4,
    free_hypers_quotient=2,
    free_twisted_hypers=7,
    free_twisted_hypers_quotient=3,
)
q_int_only = q_dual.interacting_quiver()

q_dsl_dual = Quiver("(1)-(2)-(PSU(3))-[4] + 4 free / Z2 + 3 twisted_free")
q_dsl_prod = Quiver(
    "(1)-(U(2)/Z2)-[3] + 3 free / (Z2 x Z2) + 2 twisted_free / Z3"
)

print(
    f"Dual vs interacting (CB, HB) : {(q_dual.dim_cb, q_dual.dim_hb)} vs "
    f"{(q_int_only.dim_cb, q_int_only.dim_hb)}"
)
print("Parsed dual DSL :", str(q_dsl_dual).splitlines()[0])
print(
    "Dual round-trip :",
    Quiver(str(q_dsl_dual)).equals(q_dsl_dual, up_to_isomorphism=False),
)
print("Product orbifold:", str(q_dsl_prod).splitlines()[0])
print(
    "Prod round-trip :",
    Quiver(str(q_dsl_prod)).equals(q_dsl_prod, up_to_isomorphism=False),
)
q_dsl_dual  # noqa: B018

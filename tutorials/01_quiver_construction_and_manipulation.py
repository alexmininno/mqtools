"""Tutorial 01: Quiver construction, topologies, and graph operations."""

# %% [markdown]
# # Tutorial 01: Quiver Construction, Topologies, and Graph Operations
#
# In 3d $\mathcal{N}=4$ quiver gauge theories, vertices specify gauge or flavor
# Lie groups while edges and self-loops determine hypermultiplet
# representations under those groups. In this tutorial, we introduce the quiver
# constructors, graph operations, and TikZ, LaTeX, and Wolfram Language export
# routines available in the `mqtools` namespace (see `00_configure_mqtools.py`
# for environment setup).
#
# ## 1. Classical `QuiverNode` Algebras, Cartan Ranks, and Defining Dimensions
#
# Each vertex in a quiver carries a Lie algebra $\mathfrak{g}_v$ together with
# a global group form (`node.global_form`, such as $\mathrm{U}(N)$,
# $\mathrm{SU}(N)$, $\mathrm{SO}(N)$, or $\mathrm{USp}(2r)$). Inside
# `QuiverNode`, the Cartan rank $r$ (`node.rank`) and the fundamental defining
# dimension $N$ (`node.N`) are related by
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
# One can build a node from `(rank, algebra, epsilon)`, from `(N, algebra)`, or
# from string labels using `QuiverNode(...)` and `QuiverNode.from_str`. Square
# brackets (`"[3]"`, `"[SO(8)]"`) denote flavor vertices with `is_flavor=True`.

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
# ## 2. Unitary and Orthosymplectic Star Quivers from Node and Edge Lists
#
# Let us first construct star quivers from explicit node and edge lists.
# `Quiver(node_list, edges_list)` accepts bare integers (interpreted as
# $\mathfrak{u}(N)$ gauge nodes), string labels (`"SO(4)"`, `"USp(2)"`,
# `"[3]"`), dictionaries, and `QuiverNode` instances in the same list. Both the
# $7$-node unitary affine $E_6^{(1)}$ quiver and the $8$-node orthosymplectic
# star quiver with a central $\mathfrak{usp}(4)$ node realize the 3d mirror of
# the rank-$1$ $E_6$ Minahan--Nemeschansky theory. Their common Coulomb branch
# is the minimal nilpotent orbit closure $\overline{\mathcal{O}}_{\min}(
# \mathfrak{e}_6)$ of quaternionic dimension $\dim_{\mathbb{H}} \mathcal{M}_C =
# 11$.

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
# ## 3. Mixed Unitary--Orthosymplectic, Non-Star, and Self-Looped Quivers
#
# Beyond unit-weight trees, `edges_list` accepts self-loops `(u, u, w)` for
# rank-$2$ tensor hypermultiplets and directed charge pairs
# `(u, v, (q_u, q_v))` for non-unit abelian or non-simply-laced couplings. For
# instance, folding the two $\mathfrak{so}(4) - \mathfrak{usp}(2) -
# \mathfrak{so}(2)$ legs of the mixed $E_6$ star quiver gives the $4$-node
# looped quiver
# $$
# \mathfrak{so}(2) - \mathfrak{usp}(2) - \mathfrak{usp}(4)\text{@}
# \stackrel{(2, 1)}{\sim} \mathfrak{u}(1) \,, \tag{2}
# $$
# which we plot below together with the affine $D_5^{(1)}$ quiver and the
# $\mathrm{U}(2)$ ADHM instanton quiver carrying an adjoint loop `(0, 0, 1)`.
# Note that `q.edges` can be iterated as `(u, v, weight)` triples or called as
# `q.edges(data=True/False)` as in NetworkX (for $\mathrm{Spin}$, $\mathrm{O}$,
# and $\mathrm{Pin}$ global forms and multi-node `hyperedges`, see Tutorial
# 16).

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
# ## 4. Adjacency Matrix Construction and Rank Rescaling
#
# We now turn to matrix representations of quiver graphs.
# `Quiver.from_adjacency(adj_matrix, nodes)` builds a quiver from an $n \times
# n$ array in which diagonal entries $A_{uu} > 0$ specify self-loops and
# off-diagonal entries record edge multiplicities or charge pairs `(q_u, q_v)`.
# Conversely, `q.adjacency_matrix()` returns a zero-padded `ndarray` while
# `q.get_adj_matrix()` uses `np.inf` for absent bonds, allowing us to rescale
# all node ranks $N_i \mapsto k N_i$ on a fixed graph topology.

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
# ## 5. String Notation for Multi-Edges, Loop Qualifiers, and Charge Ratios
#
# Linear quivers can also be specified in compact ASCII notation with
# `Quiver("...")` or `Quiver.from_string("...")`:
# - **Edge connectors**: `-` (unit bifundamental), `=` (double), `===`
#   (triple), `=m=` (multiplicity $m$), and `~q~` (charge-$(q, 1)$ hyper).
# - **Self-loop qualifiers**: `@` or `@m` together with representation tags
#   `@adj`, `@asym`, `@sym`, and `@det`, which distinguish $\mathrm{Sym}^2(
#   \mathbf{2r})$ adjoint matter from $\Lambda^2(\mathbf{2r})$ antisymmetric
#   matter on $\mathfrak{usp}(2r)$ gauge nodes.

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
# ## 6. Branched Quivers from Inline Flavor Attachments
#
# Attaching parenthesized flavor labels `node([flavor])` to vertices along a
# linear string builds branched framed quivers without writing explicit edge
# lists. Let us illustrate this notation on framed unitary $D_5$, framed
# orthosymplectic $E_6$, and mixed unitary--orthosymplectic realizations of
# $E_6$ and $E_5 \cong D_5$.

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
# ## 7. Linear, Star, and Partition-Based Star Quiver Constructors
#
# Parametric multi-leg families are provided both as `Quiver` classmethods and
# as top-level functions. Specifically, `Quiver.linear(nodes, flavors=...)`
# constructs flavored chains, whereas `Quiver.star(center, legs)` attaches
# explicit outward leg lists to a central hub. In addition, `star_quiver`
# gauges linear $T_{\rho^{(a)}}[G]$ tails at a common $\mathrm{U}(N)$,
# $\mathrm{SO}(N)$, or $\mathrm{USp}(2n)$ node.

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
# ## 8. Dynkin, Affine Dynkin, and $T_\rho^\sigma[G]$ Tail Constructors
#
# Finite and untwisted affine Dynkin quivers with dual Kac-comark ranks
# $a_i^\vee$ (optionally scaled by an integer $k \ge 1$) are constructed with
# `Quiver.affine` and `Quiver.from_dynkin` (or their functional counterparts
# `affine_dynkin_quiver` and `dynkin_quiver`). Similarly, linear
# Gaiotto--Witten boundary theories $T_\rho^\sigma[G]$ labeled by partitions
# $(\rho, \sigma)$ of $G^\vee$ and $G$ are built with `t_rho_sigma` and the
# algebra-specific `Quiver.t_*` classmethods shown below.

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
# ## 9. Indexing, Iteration, and Node Dictionaries
#
# Every `Quiver` object supports standard Python indexing, membership tests,
# and iteration over its `QuiverNode` entries. It also provides node-indexed
# dictionaries that separate Cartan ranks (`q.ranks`) from fundamental defining
# dimensions (`q.N_dict`) for all gauge and flavor vertices.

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
# ## 10. Framing, Unframing, and Zero-Rank Node Pruning
#
# Let us now consider how to switch between framed and unframed descriptions of
# a quiver. While `q.copy()` duplicates the graph and `q.frame(ids)` turns
# gauge nodes into flavor nodes, `q.unframe(decouple_node=idx)` promotes a
# single flavor node to a gauge node. When `decouple_node=None`, `q.unframe()`
# instead applies the Crawley--Boevey construction, collapsing all unitary
# flavors $f \in V_F$ into one decoupled $\mathrm{U}(1)$ gauge node with edge
# multiplicities
# $$
# w_{\mathrm{U}(1), g} = \sum_{f \in V_F} w_{f, g} \, N_f \,. \tag{3}
# $$
# After setting depleted node dimensions to $N = 0$, `q.drop_zeros()` removes
# empty vertices and renumbers the remaining nodes as $0, \dots, n-1$.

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
# ## 11. Customizing Quiver Plots: Rank Labels and Node Color Selectors
#
# On orthosymplectic quivers, `label="N"` displays fundamental vector
# dimensions ($8, 6, 6$ on $\mathfrak{so}(8) - \mathfrak{usp}(6) -
# [\mathfrak{so}(6)]$), whereas `label="rank"` displays Cartan ranks
# ($4, 3, 3$). Both `plot_quiver` and `plot_quivers` accept custom `node_color`
# specifications from `xcolor` mixes (`"red!65"`), `dvipsnames`
# (`"RoyalBlue"`), HTML hex strings, and 8-bit or float RGB tuples. Colors can
# be assigned by node index, index tuples `(0, 2)`, `"rebalancing"`, algebra,
# or role, as well as per subplot in `plot_quivers`.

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
# ## 12. Exporting Quivers to TikZ, LaTeX, and Wolfram Language
#
# In order to include quiver diagrams and symbolic expressions in papers or
# external scripts, `q.to_tikz()`, `tikz_preamble()`, and
# `q.to_latex(tikz=True/False)` generate TikZ and inline LaTeX code following
# Hanany--Witten conventions. Passing `node_color` to `to_tikz` writes
# `fill=<name>` for standard `xcolor` mixes and local `\definecolor`
# definitions inside the `tikzpicture` environment for `dvipsnames`, HTML hex,
# and RGB colors. Finally, `q.to_mathematica()` exports the quiver as a Wolfram
# Language `Association`.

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

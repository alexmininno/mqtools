"""Tutorial 01: Quiver construction, topologies, and structural manipulation."""

# %% [markdown]
# # Tutorial 01: Quiver Construction, Topologies, and Structural Manipulation
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python tutorials/01_quiver_construction_and_manipulation.py
# > ```
#
# Every public class and function in `mqtools` is hoisted to the root namespace
# `mqtools/__init__.py`. You never need to memorize internal submodule paths.
# A single top-level preamble—`import mqtools as mq` together with
# `from mqtools import Quiver, QuiverNode, ...`—suffices across scripts and
# notebooks, much like standard workflows in NumPy or SymPy.

# %%
# Copy-paste friendly top-level mqtools preamble (no submodule imports needed)
import mqtools as mq
from mqtools import (
    Quiver,
    QuiverNode,
    affine_dynkin_quiver,
    dynkin_quiver,
    plot_quivers,
    star_quiver,
    t_rho_sigma,
    tikz_preamble,
    to_tikz,
)


# %% [markdown]
# ## Block 1: Generic Node and Edge List Construction
#
# ### 1.1 `QuiverNode` Algebras, Cartan Ranks $r$, and Defining Dimensions $N$
#
# In $3\text{d}$ $\mathcal{N}=4$ quiver gauge theories, each vertex carries a
# gauge or flavor group belonging to one of four classical families:
# $\text{U}(N)$, $\text{SU}(N)$, $\text{SO}(N)$, or $\text{USp}(2r)$. Within
# `QuiverNode`, the Cartan rank $r$ (`node.rank`) and the defining
# representation dimension $N$ (`node.N`) obey
# $$
# N = \begin{cases}
# r, & \mathfrak{g} = \text{U}(r), \\
# r + 1, & \mathfrak{g} = \text{SU}(r+1), \\
# 2r + \epsilon, & \mathfrak{g} = \text{SO}(2r+\epsilon),
#   \quad \epsilon \in \{0, 1\}, \\
# 2r, & \mathfrak{g} = \text{USp}(2r).
# \end{cases}
# \tag{1}
# $$
# Nodes can be instantiated from `rank` (with optional orthogonal parity
# `epsilon`), from the defining dimension `N=...`, or from a string token via
# `QuiverNode(...)` and `QuiverNode.from_str(...)`. Square brackets such as
# `"[SO(8)]"` or `"[3]"` mark flavor nodes (`is_flavor=True`).

# %%
# 1. Instantiating QuiverNode across all four classical gauge/flavor families
node_u3 = QuiverNode(rank=3, algebra="U")
node_su3 = QuiverNode(N=3, algebra="SU")  # rank = 2, N = 3
node_so5 = QuiverNode(rank=2, algebra="SO", epsilon=1)  # SO(2*2 + 1) = SO(5)
node_usp4 = QuiverNode(N=4, algebra="USp")  # rank = 2, N = 4

# 2. String parsing via QuiverNode(...) and QuiverNode.from_str(...)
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
        f"{str(nd):<10} | repr={nd!r:<58} | "
        f"is_gauge={nd.is_gauge!s:<5} | latex={nd.latex}"
    )

# Dynamic dimension setter: updating N automatically updates Cartan rank
node_su3.N = 5
print(f"\nUpdated SU node: {node_su3} -> rank={node_su3.rank}, N={node_su3.N}")

# 3. Direct node access via Quiver("SO(5)")[0] (without importing QuiverNode):
q_so5_node = Quiver("SO(5)")[0]
assert q_so5_node == node_so5
print(
    f"Quiver('SO(5)')[0] == node_so5: {q_so5_node == node_so5} "
    f"(repr: {q_so5_node!r})"
)

# %% [markdown]
# ### 1.2 Star, Non-Star, and Looped Quivers via `Quiver(node_list, edges_list)`
#
# The constructor `Quiver(node_list, edges_list)` accepts heterogeneous node
# lists mixing integers (cast to gauge $\text{U}(N)$ nodes), string tokens
# (`"SO(4)"`, `"USp(2)"`, `"[3]"`), dictionaries, and `QuiverNode` objects.
# Edges are specified as unweighted pairs `(u, v)`, multiplicity-weighted
# triples `(u, v, w)`, self-loops `(u, u, w)` for adjoint or antisymmetric
# hypermultiplets, or directed charge pairs `(u, v, (q_u, q_v))`.
#
# We construct four benchmark families here:
# 1. **Unitary Affine $E_6$ ($\hat{E}_6$)**: The $3\text{d}$ mirror of the
#    rank-$1$ $E_6$ Minahan--Nemeschansky SCFT, with
#    $\dim_{\mathbb{H}}\mathcal{M}_C = \dim_{\mathbb{H}}\mathcal{M}_H = 11$ and
#    $\mathcal{M}_C = \overline{\mathcal{O}}_{\min}^{\mathfrak{e}_6}$.
# 2. **Pure Orthosymplectic $E_6$**: The $8$-node star-shaped orthosymplectic
#    quiver with a central $\text{USp}(4)$ node, two
#    $\text{SO}(4)-\text{USp}(2)-\text{SO}(2)$ legs, and one $\text{SO}(2)$ leg.
# 3. **Mixed Unitary--Orthosymplectic $E_6$**: Both the $8$-node star
#    realization (replacing the $\text{SO}(2)$ leg on $\text{USp}(4)$ by
#    $\text{U}(1)$) and the $4$-node folded realization
#    $$\text{SO}(2) - \text{USp}(2) - \text{USp}(4)\text{@}
#    \stackrel{(2,1)}{\sim} \text{U}(1)$$
#    featuring an antisymmetric loop on $\text{USp}(4)$ and a charge-$(2,1)$
#    hypermultiplet to $\text{U}(1)$.
# 4. **Unitary Affine $D_5$ ($\hat{D}_5$) and the ADHM Quiver**: The $6$-node
#    non-star-shaped $\hat{D}_5$ quiver with two trivalent $\text{U}(2)$
#    junctions ($\dim_{\mathbb{H}}\mathcal{M}_C = 7$,
#    $\mathcal{M}_C = \overline{\mathcal{O}}_{\min}^{\mathfrak{so}(10)}$),
#    paired with the $\text{U}(k)$ ADHM instanton quiver carrying an adjoint
#    loop `(0, 0, 1)`.

# %%
# 1. Unitary Affine E6 built with mixed node specs in Quiver(nodes, edges)
e6_u_nodes = [
    QuiverNode(N=3, algebra="U"),  # 0: central U(3)
    2,  # 1: leg 1 U(2) (int shorthand)
    "U(1)",  # 2: leg 1 U(1) (string shorthand)
    {"N": 2, "algebra": "U"},  # 3: leg 2 U(2) (dict shorthand)
    1,  # 4: leg 2 U(1)
    "2",  # 5: leg 3 U(2)
    QuiverNode(rank=1),  # 6: leg 3 U(1)
]
e6_u_edges = [(0, 1), (1, 2), (0, 3), (3, 4), (0, 5), (5, 6)]

q_e6_u = Quiver(e6_u_nodes, e6_u_edges, strict=True)
print("=== Unitary Affine E6 ===")
print(q_e6_u)

# 2. Pure Orthosymplectic Affine E6 (8 nodes: central USp(4))
e6_os_nodes = [
    "USp(4)",  # 0: central USp(4)
    "SO(4)",  # 1: leg 1
    "USp(2)",  # 2: leg 1
    "SO(2)",  # 3: leg 1 leaf
    "SO(4)",  # 4: leg 2
    "USp(2)",  # 5: leg 2
    "SO(2)",  # 6: leg 2 leaf
    "SO(2)",  # 7: leg 3 short leaf
]
e6_os_edges = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7)]
q_e6_os = Quiver(e6_os_nodes, e6_os_edges, graph_type="OS")
print("\n=== Pure Orthosymplectic E6 ===")
print(q_e6_os)

# 3a. Mixed Unitary-Orthosymplectic E6 (8-node star: leg 3 is U(1))
e6_mixed_star = Quiver(e6_os_nodes[:-1] + ["U(1)"], e6_os_edges)
print("\n=== Mixed Unitary-Orthosymplectic E6 (8-node Star) ===")
print(e6_mixed_star)

# 3b. Mixed Unitary-Orthosymplectic E6 (4-node folded w/ loop & charge-(2,1))
q_e6_folded_mixed = Quiver(
    ["SO(2)", "USp(2)", "USp(4)", "U(1)"],
    [
        (0, 1, 1),
        (1, 2, 1),
        (2, 2, 1),  # antisymmetric self-loop @ on USp(4)
        (2, 3, (2, 1)),  # directed hypermultiplet of charge (2, 1)
    ],
)
print("\n=== Mixed Unitary-Orthosymplectic E6 (4-node Looped/Charge-2) ===")
print(q_e6_folded_mixed)

# 4. Non-star Unitary Affine D5 and ADHM Instanton Quiver with Adjoint Loop
q_d5_u = Quiver(
    [2, 2, 1, 1, 1, 1],
    [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)],
    strict=True,
)
q_adhm = Quiver(
    ["U(2)", "[U(4)]"],
    [(0, 0, 1), (0, 1, 1)],  # (0, 0, 1) is the adjoint hypermultiplet on U(2)
)
print("\n=== Unitary Affine D5 (Non-Star) ===")
print(q_d5_u)
print("\n=== ADHM Quiver (Adjoint Loop + Flavor) ===")
print(q_adhm)

# Inspecting q.edges (iterable as triples AND callable like NetworkX)
print("\nEdge inspection on folded mixed E6:")
print("  list(q.edges):       ", list(q_e6_folded_mixed.edges))
print("  q.edges(data=False): ", q_e6_folded_mixed.edges(data=False))
print("  q.edges(data=True):  ", q_e6_folded_mixed.edges(data=True))

plot_quivers(
    {
        "Unitary E6^(1)": q_e6_u,
        "Orthosymplectic E6": q_e6_os,
        "Mixed E6 (8-node star)": e6_mixed_star,
        "Mixed E6 (4-node looped/charge-2)": q_e6_folded_mixed,
        "Unitary D5^(1) (non-star)": q_d5_u,
        "ADHM U(2)@ - [4]": q_adhm,
    },
    title="Block 1.2: Node/Edge List Benchmark Quivers",
    node_size=300,
)

# %% [markdown]
# ### 1.3 `Spin(N)` Gauge Nodes, Parallel Signed Edges, and Tensor Self-Loops
#
# `QuiverNode` and `Quiver` also support:
# - **`Spin(N)` global form**: Specifying `algebra="Spin"` or parsing
#   `"Spin(N)"` creates an orthogonal node with `algebra="SO"` and
#   `global_form="Spin"`, restricting the Coulomb-branch coweight lattice to the
#   even-sum spinor sublattice $\sum_a m_a \in 2\mathbb{Z}$.
# - **Parallel signed unitary edges**: Multiple $(u, v)$ edges with distinct
#   charge pairs `(mult, q_u, q_v)` (such as `(1, 1, 1)` and `(1, 1, -1)`
#   encoding both $Q \tilde{Q}$ and fundamental $\times$ fundamental channels)
#   are merged into a canonical multi-channel tuple on $(u, v)$.
# - **Rank-2 tensor, determinant, and multi-channel self-loops**: Self-loops on
#   $(u, u)$ accept `(mult, q_u, q_v, rep)` with `rep` in `{"adjoint",
#   "antisymmetric", "symmetric", "determinant"}` (plus optional `traceless`
#   boolean), and multiple distinct self-loop representations on the same node
#   are preserved as a multi-channel tuple.

# %%
# 1. Spin(7) gauge node coupled to [USp(12)] flavor
q_spin7 = Quiver("Spin(7)-[USp(12)]")
print("=== Spin(7)-[USp(12)] Quiver ===")
print(
    f"node 0: label={q_spin7.nodes[0].label}, "
    f"algebra={q_spin7.nodes[0].algebra}, "
    f"global_form={q_spin7.nodes[0].global_form}"
)
print(q_spin7)

# 2. Parallel opposite-charge unitary edges: (1, 1, 1) and (1, 1, -1)
q_par_signed = Quiver(
    ["U(1)", "U(1)", "[U(2)]"],
    [(0, 1, (1, 1, 1)), (0, 1, (1, 1, -1)), (0, 2, 1), (1, 2, 1)],
)
print("\n=== Parallel Signed Unitary Edges ((1,1,1) + (1,1,-1)) ===")
print("Merged edge (0, 1):", q_par_signed.edges(data=True))

# 3. Rank-2 antisymmetric, symmetric, and determinant self-loops
q_u2_asym = Quiver(
    ["U(2)", "[U(4)]"],
    [(0, 0, (1, 1, 1, "antisymmetric")), (0, 1, 1)],
)
q_so3_sym = Quiver(
    ["SO(3)", "[USp(4)]"],
    [(0, 0, (1, 1, 1, "symmetric")), (0, 1, 1)],
)
q_u3_det = Quiver(
    ["U(3)", "[U(6)]"],
    [(0, 0, (1, 1, 1, "determinant")), (0, 1, 1)],
)
print("\n=== Rank-2 & Determinant Self-Loop Quivers ===")
print("U(2) + antisymmetric: excess =", q_u2_asym.nodes[0].excess_number)
print("SO(3) + symmetric:    excess =", q_so3_sym.nodes[0].excess_number)
print("U(3) + determinant:   dim_hb =", q_u3_det.dim_hb)

plot_quivers(
    {
        "Spin(7)-[USp(12)]": q_spin7,
        "Parallel (1,1)+(1,-1)": q_par_signed,
        "U(2) Antisymmetric Loop": q_u2_asym,
        "SO(3) Symmetric Loop": q_so3_sym,
    },
    cols=2,
    label="algebra",
    title="Block 1.3: Spin(N), Parallel Signed Edges, and Tensor Self-Loops",
    node_size=340,
)

# %% [markdown]
# ### 1.4 Disconnected Orthogonal/Pin Global Forms and Exceptional Gauge Groups
#
# Beyond connected classical gauge algebras, `QuiverNode` and `Quiver` support:
# - **Disconnected orthogonal and Pin global forms (`O(N)`, `O+(N)`, `O-(N)`,
#   `Pin+(N)`, `Pin-(N)`, and rank-$0$ `O(1)`)**:
#   Parsed directly from string tokens (such as `"O-(3)-[USp(6)]"`,
#   `"Pin+(4)-USp(2)-[SO(4)]"`, or `"O+(1)-USp(2)-[SO(6)]"`) or via
#   `global_form` and `discrete_theta` (`"+"` or `"-"`). Rank-$0$ nodes
#   `O(1)`, `O+(1)`, `O-(1)`, `Pin+(1)`, and `Pin-(1)` represent pure
#   $\mathbb{Z}_2$ charge-conjugation gauge nodes ($r = 0$, $N = 1$).
# - **All five exceptional simple Lie algebras (`G2`, `F4`, `E6`, `E7`, `E8`)**:
#   With Cartan ranks $r \in \{2, 4, 6, 7, 8\}$, fundamental representation
#   dimensions $N \in \{7, 26, 27, 56, 248\}$, zero-weight multiplicities
#   $\epsilon \in \{1, 2, 0, 0, 8\}$, and good-theory thresholds
#   $N_f^{\text{good}} = \{4, 3, 4, 3, 2\}$. In `plot_quiver` / `plot_quivers`
#   and `to_tikz`, exceptional nodes are styled in green.

# %%
# 1. Disconnected orthogonal, Pin, and rank-0 O(1) gauge nodes
q_o3_minus = Quiver("O-(3)-[USp(6)]")
q_pin4_plus = Quiver("Pin+(4)-USp(2)-[SO(4)]")
q_o1_usp2 = Quiver("O+(1)-USp(2)-O-(1)-[SO(6)]")

print("=== Disconnected Orthogonal & Pin Quivers ===")
for q_ortho in (q_o3_minus, q_pin4_plus, q_o1_usp2):
    nd0 = q_ortho.nodes[0]
    print(
        f"{str(q_ortho):<32} | node 0: label={nd0.label:<8} "
        f"global_form={nd0.global_form:<5} theta={nd0.discrete_theta!s:<4} "
        f"latex={nd0.latex}"
    )

# 2. All five exceptional gauge algebras (G2, F4, E6, E7, E8)
exc_quivers = {
    "G2-[USp(8)]": Quiver("G2-[USp(8)]"),
    "F4-[U(3)]": Quiver("F4-[U(3)]"),
    "E6-[U(4)]": Quiver("E6-[U(4)]"),
    "E7-[USp(6)]": Quiver("E7-[USp(6)]"),
    "E8-[U(2)]": Quiver("E8-[U(2)]"),
    "G2-[USp(10)]-G2": Quiver("G2-[USp(10)]-G2"),
}
print("\n=== Exceptional Gauge Quivers (G2, F4, E6, E7, E8) ===")
for name, q_exc in exc_quivers.items():
    nd0 = q_exc.nodes[0]
    print(
        f"{name:<18} | r={nd0.rank}, N={nd0.N:<3}, eps={nd0.epsilon} | "
        f"excess={nd0.excess_number:+d} ({q_exc.classification:<9}) | "
        f"dim_cb={q_exc.dim_cb:<2}, dim_hb={q_exc.dim_hb:<3}"
    )

plot_quivers(
    {
        "O-(3)-[USp(6)]": q_o3_minus,
        "Pin+(4)-USp(2)-[SO(4)]": q_pin4_plus,
        "G2-[USp(8)]": exc_quivers["G2-[USp(8)]"],
        "F4-[U(3)]": exc_quivers["F4-[U(3)]"],
        "E6-[U(4)]": exc_quivers["E6-[U(4)]"],
        "G2-[USp(10)]-G2": exc_quivers["G2-[USp(10)]-G2"],
    },
    cols=3,
    label="algebra",
    title="Block 1.4: Disconnected Orthogonal/Pin & Exceptional Gauge Quivers",
    node_size=360,
)

# %% [markdown]
# ### 1.5 Multi-Node Hyperedges and Generalized Excess Numbers
#
# Beyond two-node edges and single-node self-loops, `Quiver(...,
# hyperedges=[...])` and `q.add_hyperedge(nodes, ...)` represent $k$-leg
# hypermultiplet tensor products $\bigotimes_{a=1}^k \mathcal{R}_a^{(q_a)}$
# coupling any collection of gauge and flavor nodes (`arXiv:2610.37766`
# Sec. 3.3). Each leg $a$ supports the six canonical `Quiver` representations
# `"fundamental"`, `"antifundamental"`, `"adjoint"`, `"antisymmetric"`,
# `"symmetric"`, and `"determinant"`, with general-algebra excess contribution
# $$
# \Delta e_u = m_{\text{eff}}\, T(\mathcal{R}_u)\,
# \prod_{b \neq u} \dim(\mathcal{R}_b),
# \tag{2}
# $$
# where $T(\mathcal{R}_u)$ is the normalized Dynkin index on node $u$ and
# $m_{\text{eff}} = m / 2$ for half-hypermultiplets (`matter="half"`). For a
# 3-node fundamental trifundamental on $(u_1, u_2, u_3)$, this reduces to
# $\Delta e_{u_1} = m_{\text{eff}}\, N_{u_2} N_{u_3}$.

# %%
# 1. Unframed 3-node U(1)^3 trifundamental hyperedge (2007.15600-U1cube)
q_u1_trifund = Quiver(
    ["U(1)", "U(1)", "U(1)"],
    [],
    hyperedges=[{"nodes": [0, 1, 2], "multiplicity": 4, "charges": [1, 1, 1]}],
)
print("=== U(1)^3 Trifundamental Hyperedge Quiver ===")
print("hyperedges:", q_u1_trifund.hyperedges)
print(
    "excess numbers:",
    [nd.excess_number for nd in q_u1_trifund],
    "| classification:",
    q_u1_trifund.classification,
)

# 2. Adding a half-trifundamental on SU(2) x SU(2) x [USp(4)] via add_hyperedge
q_half_trifund = Quiver(["SU(2)", "SU(2)", "[USp(4)]"], [])
q_half_trifund.add_hyperedge(
    [0, 1, 2],
    multiplicity=1,
    matter="half",
    reps=["fundamental", "fundamental", "fundamental"],
)
print("\n=== Half-Trifundamental SU(2) x SU(2) x [USp(4)] ===")
print("hyperedges:", q_half_trifund.hyperedges)
print(
    "gauge excess numbers:",
    [q_half_trifund[i].excess_number for i in (0, 1)],
    "| dim_cb:",
    q_half_trifund.dim_cb,
    "| dim_hb:",
    q_half_trifund.dim_hb,
)


# %% [markdown]
# ## Block 2: Adjacency Matrix Construction and Round-Trip Mutation
#
# ### 2.1 Building Quivers via `Quiver.from_adjacency` and Matrix Round-Trips
#
# `Quiver.from_adjacency(adj_matrix, nodes)` builds a quiver from a square
# $n \times n$ matrix and a node list. Off-diagonal entries specify
# hypermultiplet multiplicities $w_{uv}$ or charge tuples `(q_u, q_v)` (with
# `0` or `np.inf` denoting absent edges); diagonal entries $A_{uu} > 0$ encode
# self-loops. Conversely, `q.adjacency_matrix()` returns a $0$-padded
# `numpy.ndarray`, whereas `q.get_adj_matrix()` returns a nested Python list
# with `np.inf` on absent edges. Mutating the extracted matrix and node list
# provides a fast algebraic route for graph surgery.

# %%
# 1. Construct Affine D5 from its 6x6 adjacency matrix
adj_d5 = [
    [0, 1, 1, 1, 0, 0],
    [1, 0, 0, 0, 1, 1],
    [1, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0],
]
q_d5_from_adj = Quiver.from_adjacency(adj_d5, [2, 2, 1, 1, 1, 1], strict=True)
print("Affine D5 from adjacency matrix:")
print(repr(q_d5_from_adj))

# 2. Construct the 4-node looped/charge-(2,1) mixed E6 quiver from a matrix
#    Diagonal entry [2][2] = 1 encodes the loop on USp(4);
#    Entry [2][3] = (2, 1) encodes the charge-(2,1) edge to U(1).
adj_mixed_loop = [
    [0, 1, 0, 0],
    [1, 0, 1, 0],
    [0, 1, 1, (2, 1)],
    [0, 0, (1, 2), 0],
]
q_mixed_from_adj = Quiver.from_adjacency(
    adj_mixed_loop, ["SO(2)", "USp(2)", "USp(4)", "U(1)"]
)
print(
    "\nLooped mixed E6 from adjacency matrix (edges):",
    list(q_mixed_from_adj.edges),
)

# 3. Round-trip extraction and mutation:
#    Extract the adjacency matrix and node dimensions of Affine E6 (unitary),
#    scale all ranks by k = 2, and reconstruct the scaled 2 * E6^(1) quiver.
e6_mat = q_e6_u.adjacency_matrix()
e6_legacy_mat = q_e6_u.get_adj_matrix()  # uses np.inf for absent edges
scaled_ranks = [2 * r for r in q_e6_u.ranks.values()]

q_e6_scaled = Quiver.from_adjacency(e6_mat, scaled_ranks)
q_e6_from_legacy = Quiver.from_adjacency(
    e6_legacy_mat, list(q_e6_u.ranks.values())
)
print("\nExtracted E6 adjacency matrix shape:", e6_mat.shape)
print("Scaled k=2 Affine E6 reconstructed from matrix:")
print(repr(q_e6_scaled))
print(
    "Round-trip from get_adj_matrix() matches original:",
    q_e6_from_legacy.equals(q_e6_u),
)

plot_quivers(
    {
        "D5^(1) from Adjacency": q_d5_from_adj,
        "Looped Mixed E6 from Adjacency": q_mixed_from_adj,
        "Scaled 2 * E6^(1) Mutation": q_e6_scaled,
    },
    title="Block 2.1: Adjacency Matrix Constructions & Rank Scaling",
    node_size=330,
)

# %% [markdown]
# ## Block 3: String DSL and Parametric Family Constructors
#
# ### 3.1 Direct String Initialization `Quiver("...")` and `Quiver.from_string`
#
# Linear chains and single-branch quivers can be parsed from ASCII notation via
# `Quiver("...")` or `Quiver.from_string("...")`:
# - Edge connectors: `-` (single bifundamental), `=` (double), `===` (triple),
#   `=m=` (multiplicity $m$), and `~q~` (charge-$(q,1)$ hypermultiplet).
# - Self-loops: `@` (single loop), `@m` ($m$ loops), or explicit representation
#   qualifiers `@adj`, `@asym`, `@sym`, `@det` (with optional multiplicity
#   `@2adj` or `@adj2`, distinguishing $\mathrm{Sym}^2(\mathbf{2r})$ adjoint vs
#   $\Lambda^2(\mathbf{2r})$ antisymmetric matter on $\mathrm{USp}(2r)$).
# - Inline flavor attachments: `node([flavor])` attaches a square flavor node
#   to `node` along the spine.

# %%
# 1. Direct string initialization for unitary, SU(N), and orthosymplectic chains
q_str_t_su4 = Quiver("1 - 2 - 3 - [4]")
q_str_su2_flav = Quiver.from_string("SU(2) - [4]")
q_str_os_chain = Quiver.from_string("SO(2) - USp(2) - SO(4) - [USp(4)]")

# 2. Multi-edges (=, ===, =4=), self-loops (@, @adj, @asym), and ~2~ edges
q_str_mult = Quiver.from_string("1 = 2 === 3 =4= [4]")
q_str_folded_e6 = Quiver.from_string("SO(2) - USp(2) - USp(4)@asym ~2~ U(1)")
q_str_usp_adj = Quiver.from_string("[SO(2)] - USp(4)@adj")
q_dict_usp_adj = Quiver(
    ["[SO(2)]", "USp(4)"],
    [(0, 1, 1), (1, 1, {"mult": 1, "rep": "adjoint"})],
)
assert q_str_usp_adj.edges == q_dict_usp_adj.edges

# 3. Inline flavor attachments node([flavor]) for branched quivers:
#    - Framed Unitary D5: 1 - 2([1]) - 2([1]) - 1
#    - Framed Orthosymplectic E6: central USp(4) with an inline [SO(2)] flavor
#    - Framed Mixed E6: central USp(4) with an inline [U(1)] flavor
#    - Framed Mixed E5 (cong D5): central SO(4) with an inline [U(1)] flavor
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

for label, q_obj in (
    ("T(SU(4)) chain", q_str_t_su4),
    ("SU(2) w/ 4 flavors", q_str_su2_flav),
    ("OS chain", q_str_os_chain),
    ("Multi-edge chain", q_str_mult),
    ("Folded Mixed E6", q_str_folded_e6),
    ("Framed Unitary D5", q_str_d5_u_framed),
    ("Framed OS E6", q_str_e6_os_framed),
    ("Framed Mixed E6", q_str_e6_mixed_framed),
    ("Framed Mixed E5", q_str_e5_mixed_framed),
):
    print(f"{label:<20} -> {q_obj!r}")

plot_quivers(
    {
        "T[SU(4)]: 1-2-3-[4]": q_str_t_su4,
        "SU(2) - [4]": q_str_su2_flav,
        "OS chain": q_str_os_chain,
        "Multi-edge: 1=2===3=4=[4]": q_str_mult,
        "Folded Mixed E6 (~2~)": q_str_folded_e6,
        "Framed D5: 1-2([1])-2([1])-1": q_str_d5_u_framed,
        "Framed OS E6": q_str_e6_os_framed,
        "Framed Mixed E6": q_str_e6_mixed_framed,
        "Framed Mixed E5": q_str_e5_mixed_framed,
    },
    title="Block 3.1: String DSL Quivers",
    node_size=290,
)

# %% [markdown]
# ### 3.2 Parametric Quiver Factories
#
# Parametric quiver families are exposed both as `Quiver` classmethods and as
# top-level functions in `mqtools`:
# - `Quiver.linear(nodes, flavors=..., edges=...)`: Spine chains with attached
#   flavor nodes and custom link weights.
# - `Quiver.star(center, legs)`: Star-shaped quivers built from an explicit
#   central node and outward leg lists.
# - `Quiver.star_quiver(partitions, central_node_type=...)` and
#   `mq.star_quiver(...)`: Star-shaped quivers formed by gauging
#   $T_{\rho^{(i)}}[G]$ tails at a central $\text{U}$, $\text{SO}$, or
#   $\text{USp}$ node.
# - `Quiver.affine(...)` / `mq.affine_dynkin_quiver(...)` and
#   `Quiver.from_dynkin(...)` / `mq.dynkin_quiver(...)`: Finite and affine
#   Dynkin quivers with optional rank scaling $k$.
# - `Quiver.t_rho_sigma(...)` / `mq.t_rho_sigma(...)` and classical family
#   shortcuts (`Quiver.t_su`, `Quiver.t_so_even`, `Quiver.t_usp`,
#   `Quiver.t_so_odd`, `Quiver.t_usp_prime`): Linear $T^\sigma_\rho[G]$
#   magnetic quivers specified by partitions $(\rho, \sigma)$ of $G^\vee$
#   and $G$.

# %%
# 1. Quiver.linear: Framed D5 spine (two U(2) gauge nodes, each w/ two [U(1)])
q_d5_linear_framed = Quiver.linear(
    nodes=[2, 2],
    flavors={0: [1, 1], 1: [1, 1]},
    edges=[1],
)
print("1. Framed D5 spine via Quiver.linear:")
print(repr(q_d5_linear_framed))

# 2. Quiver.star (explicit nodes) vs Quiver.star_quiver / mq.star_quiver
#    a) Unitary Affine E6: central U(3) with three [1, 1, 1] SU(3) tails
q_e6_u_star = Quiver.star(center=3, legs=[[2, 1], [2, 1], [2, 1]])
q_e6_u_part = mq.star_quiver(
    [[1, 1, 1], [1, 1, 1], [1, 1, 1]], central_node_type="U"
)

#    b) Pure Orthosymplectic E6: central USp(4) with B-partitions of 2N+1 = 5
q_e6_os_star = Quiver.star(
    center="USp(4)",
    legs=[
        ["SO(4)", "USp(2)", "SO(2)"],
        ["SO(4)", "USp(2)", "SO(2)"],
        ["SO(2)"],
    ],
)
q_e6_os_part = star_quiver(
    [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [3, 1, 1]], central_node_type="USp"
)

#    c) Mixed Unitary-Orthosymplectic E6 and Mixed E5 (cong D5) via Quiver.star
q_e6_mixed_star2 = Quiver.star(
    center="USp(4)",
    legs=[
        ["SO(4)", "USp(2)", "SO(2)"],
        ["SO(4)", "USp(2)", "SO(2)"],
        ["U(1)"],
    ],
)
q_e5_mixed_star = Quiver.star(
    center="SO(4)",
    legs=[["USp(2)", "SO(2)"], ["USp(2)", "SO(2)"], ["U(1)"]],
)
print("\n2. Star constructors verification:")
print(
    "  Unitary E6 (star == star_quiver):    ",
    q_e6_u_star.equals(q_e6_u_part),
)
print(
    "  Pure OS E6 (star == star_quiver):    ",
    q_e6_os_star.equals(q_e6_os_part),
)
print(
    "  Pure OS E6 generating partitions:    ",
    q_e6_os_part.generating_partitions,
)
print("  Mixed E5 (SO(10)) star quiver:       ", repr(q_e5_mixed_star))

# 3. Quiver.affine / affine_dynkin_quiver and Quiver.from_dynkin / dynkin_quiver
q_e6_aff = Quiver.affine("E6")
q_d5_aff = affine_dynkin_quiver("D5")
q_d5_scaled = Quiver.from_dynkin("SO(10)", affine=True, k=2)
q_e6_finite = dynkin_quiver("E6", affine=False)
q_f4_aff = Quiver.affine("F4")  # non-simply-laced affine F4^(1)
print("\n3. Dynkin & Affine Dynkin constructors:")
print("  Quiver.affine('E6') == q_e6_u:       ", q_e6_aff.equals(q_e6_u))
print("  affine_dynkin_quiver('D5') == q_d5_u:", q_d5_aff.equals(q_d5_u))
print("  Scaled k=2 D5^(1) via 'SO(10)':      ", repr(q_d5_scaled))
print("  Finite E6 Dynkin quiver (6 nodes):   ", repr(q_e6_finite))
print("  Non-simply-laced F4^(1) edges:       ", list(q_f4_aff.edges))

# 4. T^sigma_rho[G] constructors (Quiver.t_rho_sigma, mq.t_rho_sigma, shortcuts)
leg_su3 = Quiver.t_rho_sigma([1, 1, 1], algebra="SU")
leg_so4_long = Quiver.t_so_even([1, 1, 1, 1])
leg_so4_short = Quiver.t_so_even([2, 2])
leg_usp4 = Quiver.t_usp([1, 1, 1, 1, 1])
leg_so5 = Quiver.t_so_odd([1, 1, 1, 1])
leg_usp4_prime = t_rho_sigma([1, 1, 1, 1], algebra="USp_prime")
print("\n4. T^sigma_rho[G] building blocks:")
print("  T_[1,1,1](SU(3)) leg:                ", repr(leg_su3))
print("  T_[1,1,1,1](SO(4)) long OS leg:      ", repr(leg_so4_long))
print("  T_[2,2](SO(4)) short OS leg:         ", repr(leg_so4_short))
print("  T_[1^5](USp(4)) leg:                 ", repr(leg_usp4))
print("  T_[1^4](SO(5)) leg:                  ", repr(leg_so5))
print("  T_[1^4](USp'(4)) leg:                ", repr(leg_usp4_prime))

plot_quivers(
    {
        "Quiver.linear Framed D5": q_d5_linear_framed,
        "star_quiver Unitary E6": q_e6_u_part,
        "star_quiver OS E6": q_e6_os_part,
        "Quiver.star Mixed E5": q_e5_mixed_star,
        "Scaled 2 * D5^(1)": q_d5_scaled,
        "Finite E6 Dynkin": q_e6_finite,
        "Non-simply-laced F4^(1)": q_f4_aff,
    },
    title="Block 3.2a: Linear, Star, and Dynkin Parametric Factories",
    node_size=300,
)
plot_quivers(
    {
        "T_[1^3][SU(3)]": leg_su3,
        "T_[1^4][SO(4)] (long)": leg_so4_long,
        "T_[2,2][SO(4)] (short)": leg_so4_short,
        "T_[1^5][USp(4)]": leg_usp4,
        "T_[1^4][SO(5)]": leg_so5,
        "T_[1^4][USp'(4)]": leg_usp4_prime,
    },
    title="Block 3.2b: T_rho^sigma[G] Tail Building Blocks",
    label="algebra",
    node_size=360,
)

# %% [markdown]
# ## Block 4: Progressive Structural Manipulation and Export
#
# ### 4.1 Container Protocols and Graph Accessors
#
# Every `Quiver` instance supports Python's container protocols
# (`len(q)`, `q[i]`, `i in q`, `node in q`, and `for node in q:`), alongside
# structured accessors (`.n`, `.nodes`, `.nodes_data`, `.edges`, `.gauge_nodes`,
# `.flavor_nodes`, `.ranks`, `.N_dict`, and `.graph_type`).

# %%
# Inspecting container protocols and rank vs N dictionaries on Framed OS E6
print("=== Inspecting Framed Orthosymplectic E6 ===")
print("q.n / len(q):       ", q_str_e6_os_framed.n, len(q_str_e6_os_framed))
print("q.graph_type:       ", q_str_e6_os_framed.graph_type)
print("Node 3 (q[3]):      ", repr(q_str_e6_os_framed[3]))
print(
    "3 in q / 99 in q:   ",
    (3 in q_str_e6_os_framed),
    (99 in q_str_e6_os_framed),
)
print("q[3] in q:          ", q_str_e6_os_framed[3] in q_str_e6_os_framed)
print("Gauge node IDs:     ", list(q_str_e6_os_framed.gauge_nodes.keys()))
print("Flavor node IDs:    ", list(q_str_e6_os_framed.flavor_nodes.keys()))
print("Cartan ranks (.ranks):", q_str_e6_os_framed.ranks)
print("Dimensions (.N_dict):", q_str_e6_os_framed.N_dict)
print("Node labels via iter:", [nd.label for nd in q_str_e6_os_framed])

# %% [markdown]
# ### 4.2 Cloning, Framing, Unframing, and Pruning Zero-Rank Nodes
#
# Switching between framed and unframed descriptions is handled by four
# structural methods:
# - `q.copy()` creates an independent deep copy.
# - `q.frame(node_ids, inplace=False)` converts selected gauge nodes into flavor
#   nodes (`is_flavor=True`).
# - `q.unframe(decouple_node=None)` supports two physical operations:
#   1. Passing an explicit flavor index `decouple_node=idx` promotes that
#      individual flavor node into a gauge node.
#   2. Calling `q.unframe()` with `decouple_node=None` collapses all flavor
#      nodes $f \in V_F$ into a single decoupled center-of-mass $\text{U}(1)$
#      gauge node with rescaled edge weights
#      $$
#      w_{\text{U}(1), g} = \sum_{f \in V_F} w_{f, g}\, N_f.
#      \tag{2}
#      $$
# - `q.drop_zeros(inplace=True/False)` removes nodes with $N = 0$ (or
#   $\text{rank} = 0$) and relabels the remaining vertices contiguously as
#   $0, 1, \dots, n-1$.

# %%
# 1. Promoting an inline flavor node to a gauge node via unframe(decouple_node):
#    In q_str_e6_os_framed, node 7 is the inline [SO(2)] flavor on USp(4).
q_e6_os_unframed = q_str_e6_os_framed.unframe(decouple_node=7)
print("1. Unframing [SO(2)] on Framed OS E6 recovers the 8-node OS E6 star:")
print("   Isomorphic to q_e6_os:", q_e6_os_unframed.equals(q_e6_os))
print("  ", repr(q_e6_os_unframed))

#    Similarly, unframing the four [U(1)] flavors (nodes 2..5) of
#    q_d5_linear_framed one by one recovers the unframed 6-node Affine D5:
q_d5_recovered = q_d5_linear_framed.copy()
for flav_id in (2, 3, 4, 5):
    q_d5_recovered = q_d5_recovered.unframe(decouple_node=flav_id)
print("\n2. Unframing all 4 [U(1)] leaves on linear D5 spine:")
print("   Isomorphic to Affine D5:", q_d5_recovered.equals(q_d5_u))

# 2. Center-of-mass U(1) unframing via q.unframe() (decouple_node=None):
#    Collapses all flavors into one U(1) gauge node with weights w * N_f.
q_d5_com_unframed = q_d5_linear_framed.unframe()
print("\n3. Center-of-mass q.unframe() on Framed D5 spine:")
print("  ", repr(q_d5_com_unframed))

# 3. Framing gauge nodes via q.frame(node_ids, inplace=False):
#    Frame one U(1) leaf (node 2) of Unitary E6, or all 4 U(1) leaves of D5.
q_e6_framed_leaf = q_e6_u.frame(2, inplace=False)
q_d5_framed_leaves = q_d5_u.frame([2, 3, 4, 5], inplace=False)
print("\n4. Framing leaf gauge nodes via q.frame():")
print("   Framed E6 leaf 2:        ", repr(q_e6_framed_leaf))
print("   Framed D5 leaves 2..5:   ", repr(q_d5_framed_leaves))

# 4. Cloning with q.copy() and pruning depleted nodes with q.drop_zeros():
#    Depleting the third leg (nodes 5 and 6) of Unitary E6 down to N = 0
#    and calling drop_zeros() leaves the A5 chain 1 - 2 - 3 - 2 - 1.
q_mut = q_e6_u.copy()
q_mut[5].N = 0
q_mut[6].N = 0
q_pruned = q_mut.drop_zeros(inplace=False)
print("\n5. Pruning zero-rank nodes via q.drop_zeros(inplace=False):")
print("   Before drop_zeros (len):", len(q_mut))
print("   After drop_zeros:       ", repr(q_pruned))
print(q_pruned)

plot_quivers(
    {
        "Before: Framed OS E6": q_str_e6_os_framed,
        "After unframe(7): OS E6 Star": q_e6_os_unframed,
        "Before: Linear Framed D5": q_d5_linear_framed,
        "After CoM unframe(): U(1) Weight-2": q_d5_com_unframed,
        "Framed E6 Leaf (frame(2))": q_e6_framed_leaf,
        "Framed D5 Leaves (frame(2..5))": q_d5_framed_leaves,
        "Depleted E6 (before drop_zeros)": q_mut,
        "Pruned A5 (after drop_zeros)": q_pruned,
    },
    cols=2,
    title="Block 4.2: Framing, Unframing, and Zero-Rank Pruning",
    node_size=300,
)

# %% [markdown]
# ### 4.3 Rich Summaries and Exporting to TikZ, LaTeX, and Mathematica
#
# Quivers provide text and HTML diagnostics via `repr(q)`, `str(q)`,
# `q.summary()`, and `q._repr_html_()`. For manuscript preparation and
# cross-platform checks, `q.to_tikz()`, `mq.to_tikz()`, `mq.tikz_preamble()`,
# and `q.to_latex(tikz=True/False)` emit LaTeX/TikZ source following
# Hanany--Witten conventions (white $\mathfrak{u}/\mathfrak{su}$ nodes, red
# $\mathfrak{so}$ nodes, blue $\mathfrak{usp}$ nodes, and `snake it` wiggle
# lines for charge-$2$ hypermultiplets), while `q.to_mathematica()` exports a
# Mathematica association.

# %%
# 1. Summary, inline LaTeX, and Mathematica export on Mixed E5 and Folded E6
print("=== Diagnostic Summary: Mixed E5 (SO(10)) ===")
print(q_e5_mixed_star.summary())

print("\n=== Inline LaTeX (tikz=False): Folded Mixed E6 ===")
print(q_e6_folded_mixed.to_latex(tikz=False))

print("\n=== Mathematica Export: Affine D5 ===")
print(q_d5_u.to_mathematica())

# 2. TikZ export across Unitary E6, Orthosymplectic E6, and Looped Mixed E6
print("\n=== TikZ Preamble Snippet (first 12 lines of tikz_preamble()) ===")
print("\n".join(tikz_preamble().splitlines()[:12]))

print("\n=== TikZ Export: Unitary Affine E6 (with excess annotations) ===")
print(q_e6_u.to_tikz(show_excess=True))

print("\n=== TikZ Export: Pure Orthosymplectic E6 (red SO / blue USp) ===")
print(to_tikz(q_e6_os))

print("\n=== TikZ Export: Looped & Charge-2 Mixed E6 (loop + wiggle edge) ===")
print(q_e6_folded_mixed.to_latex(tikz=True, include_preamble=False))

# Display q_e6_os as the final expression to render its _repr_html_() table
q_e6_os  # noqa: B018

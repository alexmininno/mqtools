"""Tutorial 02: Quiver topology, balance diagnostics, and automorphisms."""

# %% [markdown]
# # Tutorial 02: Quiver Topology, Balance Diagnostics, and Automorphisms
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python tutorials/02_quiver_topology_diagnostics_and_automorphisms.py
# > ```
#
# For a 3d $\mathcal{N}=4$ quiver gauge theory $\mathcal{Q}$, the local
# effective flavor counts at each gauge node determine the Gaiotto--Witten
# balance classification (`Good`, `Ugly`, or `Bad`), while the global graph
# structure governs the quaternionic Coulomb and Higgs branch dimensions, the
# star-shaped or affine Dynkin topology, the connected components, the
# Weisfeiler--Lehman isomorphism class, and the discrete graph automorphism
# group $\mathrm{Aut}(\mathcal{Q})$.
#
# In `mqtools`, these topological and physical diagnostics are accessible
# through three equivalent interfaces:
#
# 1. **Read-only properties** on `Quiver` (`q.excess`, `q.balances`, `q.status`,
#    `q.classification`, `q.is_good`, `q.is_ugly`, `q.is_bad`, `q.dim_cb`,
#    `q.coulomb_dim`, `q.dim_hb`, `q.higgs_dim`, `q.generating_partitions`,
#    `q.ncc`, `q.symmetries`),
# 2. **Object-oriented methods** on `Quiver` (`q.compute_excess()`,
#    `q.get_node_excess(i)`, `q.classify_quiver()`, `q.validate_excess()`,
#    `q.dim_cb()`, `q.dim_hb()`, `q.is_star_shaped()`, `q.find_center_node()`,
#    `q.get_legs_lengths()`, `q.is_e_shaped()`, `q.is_scaled_affine()`,
#    `q.get_generating_partitions()`, `q.compute_connection()`,
#    `q.get_wl_hash()`, `q.is_isomorphic()`, `q.equals()`,
#    `q.get_symmetries()`, `q.get_subgroups()`, `q.find_all_subgroups()`), and
# 3. **Top-level functions** hoisted in `mqtools` (`compute_excess(q)`,
#    `classify_quiver(q)`, `validate_excess(q)`, `dim_cb(q)`, `dim_hb(q)`,
#    `is_star_shaped(q)`, `find_center_node(q)`, `get_legs_lengths(q)`,
#    `is_e_shaped(q, algebra)`, `is_scaled_affine(q)`,
#    `get_generating_partitions(q)`, `compute_connection(q)`, `get_wl_hash(q)`,
#    `get_quiver_id(q)`, `are_isomorphic(q1, q2)`, `get_symmetries(q)`,
#    `find_all_subgroups(group, nodes)`,
#    `generate_subgroup(generators, nodes)`).

# %%
# Copy-paste friendly top-level mqtools preamble (no submodule imports needed)
import warnings

import mqtools as mq
from mqtools import (
    Quiver,
    are_isomorphic,
    classify_quiver,
    compute_connection,
    compute_excess,
    dim_cb,
    dim_hb,
    find_all_subgroups,
    find_center_node,
    generate_subgroup,
    get_generating_partitions,
    get_legs_lengths,
    get_quiver_id,
    get_symmetries,
    get_wl_hash,
    is_e_shaped,
    is_scaled_affine,
    is_star_shaped,
    plot_quivers,
    star_quiver,
    validate_excess,
)


# %% [markdown]
# ## Block 1: Excess, Balance, and Gaiotto--Witten Classification
#
# ### 1.1 Node Excess $e_i$ Across Classical Gauge Algebras
#
# Consider a 3d $\mathcal{N}=4$ quiver $\mathcal{Q}$ whose vertices
# $i \in V(\mathcal{Q})$ carry fundamental dimensions $N_i$ (with $N_i = 2r_i$
# for $\mathfrak{usp}(2r_i)$). Let $N_{f,i}$ denote the effective number of full
# fundamental hypermultiplets coupled to gauge node $i$ from adjacent
# bifundamentals, charge-weighted edges $(q_{ij}, q_{ji})$, and self-loops
# (so $N_{f,i} = n_{\text{half},i} / 2$ for $\mathfrak{so}/\mathfrak{usp}$
# nodes). Following Gaiotto and Witten, the **excess** (or **balance**) $e_i$ of
# gauge node $i$ is given by
# $$
# e_i = \begin{cases}
# N_{f,i} - 2 N_i\,, & \mathfrak{g}_i = \mathfrak{u}(N_i)\,, \\[3pt]
# N_{f,i} - 2 N_i + 1\,, & \mathfrak{g}_i = \mathfrak{su}(N_i)\,, \\[3pt]
# N_{f,i} - N_i + 1\,, & \mathfrak{g}_i = \mathfrak{so}(N_i)\,,
# \\[3pt]
# N_{f,i} - 2 r_i - 1\,,
#   & \mathfrak{g}_i = \mathfrak{usp}(2r_i)\,.
# \end{cases}
# \tag{1}
# $$
# In (1), an orthosymplectic edge of multiplicity $m_{ij}$ between an
# $\mathfrak{so}(N_i)$ node and a $\mathfrak{usp}(2r_j)$ node contributes
# $m_{ij} N_j$ half-hypermultiplets ($\frac{1}{2} m_{ij} N_j$ full
# hypermultiplets) to $N_{f,i}$, whereas a mixed edge from a unitary node
# $\mathfrak{u}(N_j)$ to an $\mathfrak{so}/\mathfrak{usp}$ node contributes
# $2 m_{ij} N_j$ half-hypermultiplets ($m_{ij} N_j$ full hypermultiplets).
#
# From the gauge-node excesses $\{e_i\}_{i \in V_G}$, `classify_quiver(q)` and
# `q.status` assign the Gaiotto--Witten balance class:
# - **Good** (`q.is_good == True`): $e_i \ge 0$ for every gauge node $i$ (with
#   $e_i = 0$ called **balanced** and $e_i > 0$ **overbalanced**),
# - **Ugly** (`q.is_ugly == True`): no gauge node is bad, and at least one
#   $\mathfrak{u}(N_i)$ node has $e_i = -1$, at least one $\mathfrak{su}(N_i)$,
#   $\mathfrak{so}(N_i)$, or $\mathfrak{usp}(2r_i)$ node has $e_i = -1/2$, or a
#   collective block monopole hits $2\Delta = 1$, decoupling free twisted
#   hypermultiplets in the IR, and
# - **Bad** (`q.is_bad == True`): at least one $\mathfrak{u}(N_i)$ node has
#   $e_i \le -2$, at least one $\mathfrak{su}(N_i)$, $\mathfrak{so}(N_i)$, or
#   $\mathfrak{usp}(2r_i)$ node has $e_i \le -1$, or at least one exceptional
#   node ($\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7,
#   \mathfrak{e}_8$) has $e_i < 0$, violating $\Delta \ge \frac{1}{2}$.

# %%
# Construct five benchmark quivers across U(N), SU(N), SO/USp, and mixed types:
q_tsu4 = Quiver("1 - 2 - 3 - [4]")
q_e6_u = mq.affine_dynkin_quiver("E6")
q_e6_os = Quiver.star(
    center="USp(4)",
    legs=[
        ["SO(4)", "USp(2)", "SO(2)"],
        ["SO(4)", "USp(2)", "SO(2)"],
        ["SO(2)"],
    ],
)
q_e6_folded_mixed = Quiver.from_string("SO(2) - USp(2) - USp(4)@ ~2~ U(1)")
q_su3_sqcd = Quiver("SU(3) - [5]")

benchmark_quivers = [
    ("T(SU(4)) linear tail", q_tsu4),
    ("Unitary affine E6", q_e6_u),
    ("Pure OS E6 (USp(4) center)", q_e6_os),
    ("Folded Mixed E6 (loop + ~2~)", q_e6_folded_mixed),
    ("Balanced SU(3) SQCD (Nf=5)", q_su3_sqcd),
]

for label, q in benchmark_quivers:
    # Verify property, method, and top-level function equivalence:
    assert q.excess == q.balances == q.compute_excess() == compute_excess(q)
    assert (
        q.status
        == q.classification
        == q.classify_quiver()
        == classify_quiver(q)
    )
    for node_id, exc_val in q.excess.items():
        assert q.get_node_excess(node_id) == exc_val
        assert q[node_id].excess_number == exc_val
    # Flavor nodes have get_node_excess(fid) == None:
    for fid in q.flavor_nodes:
        assert q.get_node_excess(fid) is None

    print(
        f"{label:28s} | status={q.status:4s} | is_good={str(q.is_good):5s} | "
        f"excess={q.excess}"
    )

plot_quivers(
    dict(benchmark_quivers),
    label="excess",
    node_size=340,
    title="Block 1.1: Node Excess & Gaiotto-Witten Balance",
)

# %% [markdown]
# ### 1.2 Mutating Ranks Across the `Good` $\to$ `Ugly` $\to$ `Bad` Transitions
#
# Consider the two-node unitary quiver $\mathfrak{u}(1) - \mathfrak{u}(2) -
# [\mathfrak{u}(N_f)]$ as we mutate the flavor dimension `q_var[2].N` in place
# from $N_f = 3$ (`Good`, $e_1 = 0$) to $N_f = 2$ (`Ugly`, $e_1 = -1$) and
# $N_f = 1$ (`Bad`, $e_1 = -2$). Calling `q.validate_excess(strict=False)`
# returns `True` if and only if every gauge node has $e_i \ge 0$, whereas
# `strict=True` raises a `ValueError` listing the underbalanced gauge nodes.

# %%
q_var = Quiver("1 - 2 - [3]")
q_var_snapshots: dict[str, Quiver] = {}
for nf in (3, 2, 1):
    q_var[2].N = nf
    q_var_snapshots[f"Nf = {nf} ({q_var.status})"] = q_var.copy()
    is_valid = q_var.validate_excess(strict=False)
    assert is_valid == validate_excess(q_var, strict=False) == q_var.is_good
    print(
        f"Nf = {nf} | excess={q_var.excess} | status={q_var.status:4s} | "
        f"Good={str(q_var.is_good):5s} Ugly={str(q_var.is_ugly):5s} "
        f"Bad={str(q_var.is_bad):5s} | valid={is_valid}"
    )

try:
    validate_excess(q_var, strict=True)
except ValueError as err:
    print(f"Strict excess check caught underbalanced quiver: {err}")

plot_quivers(
    q_var_snapshots,
    label="excess",
    node_size=440,
    title="Block 1.2: Good -> Ugly -> Bad Excess Transition",
)

# %% [markdown]
# ### 1.3 Neutral $\mathfrak{u}(1)$ Self-Loops & Collective `Ugly` Monopoles
#
# Two physical mechanisms refine node-by-node excess counting on unitary
# quivers:
#
# 1. **Gauge-neutral $\mathfrak{u}(1)$ adjoint self-loops**: For an abelian
#    $\mathfrak{u}(1)$ gauge node, a standard adjoint hypermultiplet transforms
#    in the trivial representation ($q = 0$) and contributes $0$ to the charged
#    matter count $N_{f,i}$. Thus unframed `(1)@` has $e_0 = -2$ (`Bad`),
#    whereas `[1] - (1)@` has $e_1 = 1 - 2 = -1$ (`Ugly`).
# 2. **Center-of-mass `Ugly` monopole operators ($2\Delta = 1$)**: Even when
#    every gauge node satisfies $e_i \ge 0$, a single-node adjoint monopole
#    (such as $m = (1, 0)$ on the rank-$2$ ADHM quiver `[1] - (2)@`, where
#    $e_1 = +1$) or a collective Kac-comark monopole across a balanced
#    subquiver coupled to a single fundamental flavor or $\mathfrak{u}(1)$ leaf
#    (such as $m = (1, 1, 1)$ on the $1$-instanton $\mathrm{SU}(3)$ quiver) can
#    saturate the free-hypermultiplet bound $\Delta = \frac{1}{2}$
#    ($2\Delta = 1$). `classify_quiver` detects these weight-$1$ center-of-mass
#    sectors and classifies the theory as `Ugly`, while unframed scaled affine
#    quivers $k \cdot \mathfrak{g}^{(1)}$ ($2\Delta = 0$) remain `Good`.

# %%
q_u1_loop_bad = Quiver("(1)@")
q_adhm1_ugly = Quiver("[1] - (1)@")
q_adhm2_ugly = Quiver("[1] - (2)@")
q_su3_inst1 = Quiver(
    [1, 1, 1, "[1]"],
    [(0, 1, 1), (1, 2, 1), (2, 0, 1), (0, 3, 1)],
)
q_e6_scaled = mq.affine_dynkin_quiver("E6", k=2)

assert q_u1_loop_bad.excess == {0: -2} and q_u1_loop_bad.is_bad
assert q_adhm1_ugly.excess == {1: -1} and q_adhm1_ugly.is_ugly
assert q_adhm2_ugly.excess == {1: 1} and q_adhm2_ugly.is_ugly
assert all(e >= 0 for e in q_su3_inst1.excess.values()) and q_su3_inst1.is_ugly
assert q_e6_scaled.is_good and q_e6_scaled.is_scaled_affine()

for name, q_chk in [
    ("Unframed (1)@", q_u1_loop_bad),
    ("Rank-1 ADHM [1]-(1)@", q_adhm1_ugly),
    ("Rank-2 ADHM [1]-(2)@", q_adhm2_ugly),
    ("1-instanton SU(3) ADHM", q_su3_inst1),
    ("Unframed 2 * E6^(1)", q_e6_scaled),
]:
    print(
        f"{name:24s} | excess={str(q_chk.excess):24s} | status={q_chk.status}"
    )

# %% [markdown]
# ## Block 2: Quaternionic Moduli Space Dimensions (`dim_cb` and `dim_hb`)
#
# ### 2.1 Coulomb Branch Dimension $\dim_{\mathbb{H}}\mathcal{M}_C$
#
# At a generic point on the Coulomb branch $\mathcal{M}_C$, the gauge group $G$
# breaks to its maximal torus $\mathrm{U}(1)^{\mathrm{rank}(G)}$. Subtracting
# $\delta_{\text{decouple}} = 1$ for the overall decoupled $\mathfrak{u}(1)$
# whenever all gauge nodes are unitary, no flavor nodes are present, and a
# cycle-consistent subgroup $(\mathrm{e}^{\mathrm{i} L_i \theta}) \subset G$
# leaves all hypermultiplets invariant, the quaternionic dimension evaluates to
# $$
# \dim_{\mathbb{H}}\mathcal{M}_C(\mathcal{Q})
# = \sum_{i \in V_G} \mathrm{rank}(\mathfrak{g}_i) - \delta_{\text{decouple}}\,,
# \qquad
# \mathrm{rank}(\mathfrak{g}_i) = \begin{cases}
# N_i\,, & \mathfrak{g}_i = \mathfrak{u}(N_i)\,, \\
# N_i - 1\,, & \mathfrak{g}_i = \mathfrak{su}(N_i)\,, \\
# \lfloor N_i / 2 \rfloor\,,
#   & \mathfrak{g}_i \in \{\mathfrak{so}(N_i),\;\mathfrak{usp}(N_i)\}\,.
# \end{cases}
# \tag{2}
# $$
#
# ### 2.2 Higgs Branch Dimension $\dim_{\mathbb{H}}\mathcal{M}_H$
#
# When the gauge group is Higgsed in full at a generic point of
# $\mathcal{M}_H$, the quaternionic Higgs branch dimension equals the total
# number of full hypermultiplets $n_H$ minus the broken gauge dimension $n_V$
# (plus $\delta_{\text{decouple}}$ when an overall $\mathfrak{u}(1)$ decouples
# and any gauge-neutral free hypermultiplets $h_{\text{free}}$), so that
# $$
# \dim_{\mathbb{H}}\mathcal{M}_H(\mathcal{Q})
# = n_H(\mathcal{Q}) - n_V(\mathcal{Q}) + \delta_{\text{decouple}}
#   + h_{\text{free}}\,.
# \tag{3}
# $$
# Orthosymplectic links between $\mathfrak{so}(N_i)$ and $\mathfrak{usp}(N_j)$
# nodes contribute $\frac{1}{2} m_{ij} N_i N_j$ full hypermultiplets to $n_H$,
# while each gauge node contributes $\dim(\mathfrak{g}_i)$ to $n_V$. On
# `Quiver`, `q.dim_cb` (and `q.dim_hb` on Lagrangian quivers Higgsed in full)
# returns a `_CallableInt` that behaves as an `int` (`q.dim_cb == 11`) while
# remaining callable as a zero-argument method (`q.dim_cb() == 11`). When a
# quiver contains a non-Lagrangian non-simply-laced bond (such as
# `USp(4)@ ~2~ U(1)`) or is not Higgsed in full ($n_H - n_V < 0$), `dim_hb`
# emits an `MqtoolsWarning` (`UserWarning`) and returns `None`. To suppress
# diagnostic warnings during batch scans or database serialization (so that
# `None` serializes as JSON `null` without `stderr` output), pass
# `dim_hb(q, warn=False)`, wrap `@property` reads (`q.dim_hb`, `q.higgs_dim`) in
# `with mq.mute_warnings():`, or call `mq.set_warnings(False)` across the
# session.

# %%
# Compare Coulomb and Higgs branch dimensions across seven benchmark theories:
q_e6_u_framed = q_e6_u.frame(6, inplace=False)  # Frame one U(1) leaf node
q_e6_mixed_star = Quiver.star(
    center="USp(4)",
    legs=[
        ["SO(4)", "USp(2)", "SO(2)"],
        ["SO(4)", "USp(2)", "SO(2)"],
        ["U(1)"],
    ],
)
q_charge2_ab = Quiver("1 ~2~ [3]")  # Abelian charge-2 SQED with 3 flavors
q_adhm = Quiver("2@ - [4]")  # k=2 SU(4) instanton ADHM quiver

moduli_benchmarks = [
    ("T(SU(4)) (self-mirror)", q_tsu4, 6, 6),
    ("Unitary affine E6 (unframed)", q_e6_u, 11, 1),
    ("Unitary affine E6 (1 leaf framed)", q_e6_u_framed, 11, 1),
    ("Pure OS E6 (8-node star)", q_e6_os, 11, 1),
    ("Mixed E6 (8-node star)", q_e6_mixed_star, 11, 1),
    ("Abelian charge-2 1 ~2~ [3]", q_charge2_ab, 1, 2),
    ("k=2 SU(4) ADHM quiver 2@ - [4]", q_adhm, 2, 8),
]

for label, q, expected_cb, expected_hb in moduli_benchmarks:
    # Verify property, callable property, alias, and functional API equivalence:
    assert q.dim_cb == q.dim_cb() == q.coulomb_dim == dim_cb(q) == expected_cb
    assert q.dim_hb == q.dim_hb() == q.higgs_dim == dim_hb(q) == expected_hb
    print(
        f"{label:34s} | dim_cb = {int(q.dim_cb):2d} | "
        f"dim_hb = {int(q.dim_hb):2d}"
    )

# Non-Lagrangian NSL bonds (USp(4)@ ~2~ U(1)) and incompletely Higgsed quivers
# (such as unframed SO(3) - USp(2), where n_H - n_V = -3 < 0) emit a
# descriptive UserWarning and return None for dim_hb:
q_incomplete = Quiver("SO(3) - USp(2)")
with warnings.catch_warnings(record=True) as caught_hb:
    warnings.simplefilter("always")
    assert dim_hb(q_e6_folded_mixed) is None
    assert q_e6_folded_mixed.dim_hb() is None
    assert q_e6_folded_mixed.dim_hb == None  # noqa: E711
    assert dim_hb(q_incomplete) is None
print(f"Non-Lagrangian NSL guard triggered: {caught_hb[0].message}")
print(f"Incomplete Higgsing guard triggered: {caught_hb[-1].message}")

# Mute dim_hb warnings per call (warn=False) or across a block (mute_warnings)
# so batch database sweeps emit zero stderr lines and record clean None values:
assert dim_hb(q_e6_folded_mixed, warn=False) is None
with mq.mute_warnings():
    muted_dims = [q.higgs_dim for q in (q_e6_folded_mixed, q_incomplete)]
assert muted_dims == [None, None]

# If an orthosymplectic edge has Frobenius--Schur indicator +1 and an odd
# half-hypermultiplet multiplicity, dim_hb emits an MqtoolsWarning and returns
# None because no 3d N=4 hypermultiplet pairing exists:
q_anomalous = Quiver("SO(3) - [SO(3)]")
with warnings.catch_warnings(record=True) as caught_fs:
    warnings.simplefilter("always")
    assert dim_hb(q_anomalous) is None
print(f"Frobenius--Schur half-hyper guard triggered: {caught_fs[0].message}")

plot_quivers(
    {
        "Framed E6^(1) (dim_C=11, dim_H=1)": q_e6_u_framed,
        "Mixed E6 Star (dim_C=11, dim_H=1)": q_e6_mixed_star,
        "ADHM 2@-[4] (dim_C=2, dim_H=8)": q_adhm,
        "Incomplete SO(3)-USp(2) (dim_H=N/A)": q_incomplete,
    },
    node_size=320,
    title="Block 2.2: Moduli Space Dimension Benchmarks",
)

# %% [markdown]
# ## Block 3: Topological Recognition, Connectivity, and Isomorphism Hashing
#
# ### 3.1 Star-Shaped Quivers, Leg Lengths, and $E_{6,7,8}$ Topology Checks
#
# A connected, simply-laced unit-weight tree quiver $\mathcal{Q}$ without
# multi-node hyperedges is **star-shaped** (`q.is_star_shaped()` or
# `is_star_shaped(q)`) if and only if at most one node
# has graph degree $\deg(v) \ge 3$. When $\mathcal{Q}$ is star-shaped,
# `q.find_center_node()` / `find_center_node(q)` returns the central node index
# (selecting the node of highest dimension $N$ when $\mathcal{Q}$ is a linear
# chain), and `q.get_legs_lengths()` / `get_legs_lengths(q)` returns the sorted
# leg lengths radiating from the center. Calling `q.is_e_shaped(algebra)` /
# `is_e_shaped(q, algebra)` tests whether those leg lengths match the finite
# $E_6$ (`[1, 2, 2]`), $E_7$ (`[1, 2, 3]`), or $E_8$ (`[1, 2, 4]`) Dynkin star
# topologies:

# %%
q_e6_fin = Quiver.from_dynkin("E6", affine=False)
q_e7_fin = Quiver.from_dynkin("E7", affine=False)
q_e8_fin = Quiver.from_dynkin("E8", affine=False)
q_d5_u = Quiver.affine("D5")
q_a3_aff = Quiver.affine("A3")

topology_benchmarks = [
    ("Finite E6 Dynkin star", q_e6_fin),
    ("Finite E7 Dynkin star", q_e7_fin),
    ("Finite E8 Dynkin star", q_e8_fin),
    ("Affine E6 star (legs [2, 2, 2])", q_e6_u),
    ("Pure OS E6 star (legs [1, 3, 3])", q_e6_os),
    ("Linear T(SU(4)) chain", q_tsu4),
    ("Affine D5 (two degree-3 nodes)", q_d5_u),
    ("Affine A3 (4-node cycle)", q_a3_aff),
]

for label, q in topology_benchmarks:
    star_flag = q.is_star_shaped()
    center_id = q.find_center_node()
    legs = q.get_legs_lengths()
    assert star_flag == is_star_shaped(q)
    assert center_id == find_center_node(q)
    assert legs == get_legs_lengths(q)
    e_matches = [
        et
        for et in ("E6", "E7", "E8")
        if q.is_e_shaped(et) and is_e_shaped(q, et)
    ]
    print(
        f"{label:32s} | star={str(star_flag):5s} | "
        f"center={str(center_id):4s} | legs={str(legs):10s} | "
        f"E-type={e_matches}"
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
    node_size=310,
    title="Block 3.1: Star, Double-Junction, and Cyclic Topologies",
)

# %% [markdown]
# ### 3.2 Scaled Affine Dynkin Recognition and Generating Partitions $\rho$
#
# An unframed unitary quiver whose gauge ranks equal $k\,\delta_i$ with
# $k \ge 2$ (where $\delta_i$ are the Kac marks of an affine Dynkin diagram
# $\hat{\Gamma}$) describes $k$ D-branes probing the Kleinian singularity
# $\mathbb{C}^2/\Gamma$ and is recognized by `q.is_scaled_affine()` and
# `is_scaled_affine(q)`.
#
# For any star-shaped quiver formed by gluing $T_{\rho^{(a)}}[G]$ legs at a
# central $G_{\text{hub}} \in \{\mathrm{U}(N), \mathrm{SO}(2n),
# \mathrm{USp}(2n), \mathrm{SO}(2n+1)\}$ hub, `q.generating_partitions`,
# `q.get_generating_partitions()`, and `get_generating_partitions(q)` invert
# the outward rank sequences along each leg to recover the integer partitions
# $\rho^{(a)}$.

# %%
q_2e6 = Quiver.affine("E6", k=2)
q_3d5 = Quiver.affine("D5", k=3)

for label, q, expected_scaled in [
    ("k=1 Affine E6 (unscaled)", q_e6_u, False),
    ("k=2 Scaled Affine 2*E6^(1)", q_2e6, True),
    ("k=3 Scaled Affine 3*D5^(1)", q_3d5, True),
    ("Framed T(SU(4)) chain", q_tsu4, False),
]:
    assert q.is_scaled_affine() == is_scaled_affine(q) == expected_scaled
    print(f"{label:28s} | is_scaled_affine = {q.is_scaled_affine()}")

# Recover generating partitions rho across Unitary E6, Pure OS E6, and OS E8:
q_e8_os = star_quiver([[1] * 8, [1] * 8, [3, 3, 1, 1]], central_node_type="SO")
print("\nRecovered generating partitions rho:")
for label, q in [
    ("Unitary Affine E6 (center U(3))", q_e6_u),
    ("Pure OS E6 (center USp(4))", q_e6_os),
    ("Pure OS E8 (center SO(8))", q_e8_os),
]:
    parts = q.generating_partitions
    assert (
        parts == q.get_generating_partitions() == get_generating_partitions(q)
    )
    center_label = q[q.find_center_node()].label
    print(f"  {label:32s} | center={center_label:6s} | rho={parts}")

plot_quivers(
    {
        "Scaled 2 * E6^(1)": q_2e6,
        "Scaled 3 * D5^(1)": q_3d5,
        "20-Node Pure OS E8 Star": q_e8_os,
    },
    node_size=230,
    font_size=7,
    title="Block 3.2: Scaled Affine & Orthosymplectic Star Quivers",
)

# %% [markdown]
# ### 3.3 Connected Components (`compute_connection` and `q.ncc`)
#
# When graph surgery or quiver subtraction removes a junction node, a connected
# quiver (`q.ncc == 1`) splits into multiple disconnected subgraphs
# (`q.ncc > 1`). Calling `q.compute_connection()` or `compute_connection(q)`
# returns the number of connected components `q.ncc` and assigns a zero-indexed
# component label string (`'0'`, `'1'`, `'2'`, ...) to each node's `.cluster`
# attribute.
#
# For example, in `q_e6_u` (`Quiver.affine("E6")`), node `2` is the central
# $\mathfrak{u}(3)$ hub connecting three $\mathfrak{u}(2)-\mathfrak{u}(1)$ legs:
# - Leg A: `0: U(1) -- 1: U(2)`
# - Leg B: `3: U(2) -- 4: U(1)`
# - Leg C: `5: U(2) -- 6: U(1)`
#
# Setting the central $\mathfrak{u}(3)$ node's dimension to `N = 0` and calling
# `drop_zeros()` removes the hub and leaves the three
# $\mathfrak{u}(2)-\mathfrak{u}(1)$ legs as three separate connected components
# (`ncc = 3`).

# %%
print(
    f"Before removing central U(3): ncc = {q_e6_u.ncc}, "
    f"edges = {q_e6_u.edges(data=False)}"
)

q_split = q_e6_u.copy()
q_split[q_e6_u.find_center_node()].N = 0
q_split.drop_zeros(inplace=True)
assert (
    q_split.ncc == q_split.compute_connection() == compute_connection(q_split)
)
assert q_split.ncc == 3

print(
    f"After removing central U(3):  ncc = {q_split.ncc}, "
    f"edges = {q_split.edges(data=False)}"
)
for cid in sorted({nd.cluster for nd in q_split}):
    comp_nodes = [
        f"{idx}: {q_split[idx].label}"
        for idx in range(q_split.n)
        if q_split[idx].cluster == cid
    ]
    comp_edges = [
        (u, v)
        for u, v in q_split.edges(data=False)
        if q_split[u].cluster == cid
    ]
    print(
        f"  Component cluster={cid!r}: nodes={comp_nodes}, edges={comp_edges}"
    )

plot_quivers(
    {
        "Before Hub Removal (ncc=1)": q_e6_u,
        "After Removing U(3) Hub (ncc=3)": q_split,
    },
    label="cluster",
    node_size=360,
    title="Block 3.3: Connected Component Cluster Labels",
)

# %% [markdown]
# ### 3.4 Graph Isomorphism vs. Node Indexing (`get_wl_hash`, `are_isomorphic`)
#
# Different constructors in `mqtools` often produce the **same physical quiver
# with different vertex numbering**. For instance:
# - `q_e6_u = mq.affine_dynkin_quiver("E6")` places the central
#   $\mathfrak{u}(3)$ hub at **node index `2`**
#   (`N_dict = {0: 1, 1: 2, 2: 3, 3: 2, ...}`),
# - `q_e6_star = Quiver.star(center=3, legs=[[2, 1], [2, 1], [2, 1]])` places
#   the central $\mathfrak{u}(3)$ hub at **node index `0`**
#   (`N_dict = {0: 3, 1: 2, 2: 1, 3: 2, ...}`).
#
# Because node `0` is $\mathfrak{u}(1)$ in `q_e6_u` but $\mathfrak{u}(3)$ in
# `q_e6_star`, we distinguish **index-by-index equality** from **graph
# isomorphism**:
# 1. `q1.equals(q2, up_to_isomorphism=False)`: compares node `i` of `q1` only
#    with node `i` of `q2` (`False` when vertices carry distinct numbering).
# 2. `q1.equals(q2, up_to_isomorphism=True)`, `q1.is_isomorphic(q2)`, and
#    `are_isomorphic(q1, q2)`: check whether a vertex permutation maps `q1` to
#    `q2` while preserving gauge algebras, ranks, flavor flags, and edge
#    weights (`True` for `q_e6_u` and `q_e6_star`).
# 3. `q.get_wl_hash()` / `get_wl_hash(q)` / `get_quiver_id(q)`: computes a
#    32-character hexadecimal Weisfeiler--Lehman (WL) graph hash that depends
#    only on the isomorphism class, independent of vertex numbering.
# 4. `include_rebalancing=True/False`: during quiver subtraction (**Tutorial
#    12**), `mqtools` attaches a $\mathfrak{u}(1)$ node with
#    `is_rebalancing=True`. By default (`include_rebalancing=True`),
#    `are_isomorphic` and `get_wl_hash` treat a rebalancing $\mathfrak{u}(1)$
#    node as distinct from an ordinary gauge $\mathfrak{u}(1)$ node; passing
#    `include_rebalancing=False` ignores the `is_rebalancing` flag.

# %%
# Compare affine_dynkin_quiver("E6") (center at node 2) vs Quiver.star
# (center at node 0):
q_e6_star = Quiver.star(center=3, legs=[[2, 1], [2, 1], [2, 1]])

print("Node dimensions N_dict by vertex index:")
print("  q_e6_u    (center U(3) at idx 2):", q_e6_u.N_dict)
print("  q_e6_star (center U(3) at idx 0):", q_e6_star.N_dict)

assert q_e6_u.get_wl_hash() == get_wl_hash(q_e6_u) == get_quiver_id(q_e6_u)
assert q_e6_u.get_wl_hash() == q_e6_star.get_wl_hash()
assert q_e6_u.is_isomorphic(q_e6_star) and are_isomorphic(q_e6_u, q_e6_star)
assert q_e6_u.equals(q_e6_star, up_to_isomorphism=True)
assert not q_e6_u.equals(q_e6_star, up_to_isomorphism=False)

print("\nWeisfeiler--Lehman hash (invariant under vertex relabelling):")
print(f"  get_wl_hash(q_e6_u):    {q_e6_u.get_wl_hash()}")
print(f"  get_wl_hash(q_e6_star): {q_e6_star.get_wl_hash()}")
print("\nEquality checks between q_e6_u and q_e6_star:")
print(
    "  q_e6_u.equals(q_e6_star, up_to_isomorphism=False) "
    f"[strict index match]: {q_e6_u.equals(q_e6_star, False)}"
)
print(
    "  q_e6_u.equals(q_e6_star, up_to_isomorphism=True)  "
    f"[graph isomorphism]:  {q_e6_u.equals(q_e6_star, True)}"
)

# Mark leaf node 0 as a rebalancing U(1) node and compare against q_e6_u:
q_e6_reb = q_e6_u.copy()
q_e6_reb[0].is_rebalancing = True
assert not are_isomorphic(q_e6_u, q_e6_reb, include_rebalancing=True)
assert are_isomorphic(q_e6_u, q_e6_reb, include_rebalancing=False)

print("\nEffect of the rebalancing flag on node 0:")
print(f"  q_e6_u[0]:   {q_e6_u[0]!r}")
print(f"  q_e6_reb[0]: {q_e6_reb[0]!r}")
print(
    "  are_isomorphic(..., include_rebalancing=True)  "
    f"[distinguishes flag]: {are_isomorphic(q_e6_u, q_e6_reb, True)}"
)
print(
    "  are_isomorphic(..., include_rebalancing=False) "
    f"[ignores flag]:       {are_isomorphic(q_e6_u, q_e6_reb, False)}"
)

plot_quivers(
    {
        "affine_dynkin_quiver('E6') (center=#2)": q_e6_u,
        "Quiver.star (center=#0)": q_e6_star,
    },
    label="index",
    node_size=380,
    title="Block 3.4: Isomorphic Quivers Under Distinct Vertex Numbering",
)

# %% [markdown]
# ## Block 4: Automorphism Groups (`SymmetryGroup`) and Subgroup Lattices
#
# ### 4.1 Extracting $\mathrm{Aut}(\mathcal{Q})$ Across Quiver Families
#
# An **automorphism** of a quiver $\mathcal{Q} = (V, E)$ is a vertex bijection
# $\pi: V \to V$ preserving algebra family, rank, defining dimension $N$,
# flavor flag, and all edge multiplicities and charges, i.e.,
# $$
# \text{Aut}(\mathcal{Q})
# = \bigl\{\,\pi \in \text{Sym}(V) \;\big|\;
# (\mathfrak{g}_{\pi(i)}, N_{\pi(i)}, f_{\pi(i)}) = (\mathfrak{g}_i, N_i, f_i),
# \; w_{\pi(i)\pi(j)} = w_{ij}\,\bigr\}\,.
# \tag{4}
# $$
# Calling `q.symmetries`, `q.get_symmetries()`, or `get_symmetries(q)` returns a
# `SymmetryGroup` object (subclassing `list`) with attributes:
# - `.name` and `.group_name`: isomorphism class (`"1"`, `"Z2"`, `"Z3"`,
#   `"Z2 x Z2"`, `"S3"`, `"D4"`, `"S4"`, etc.),
# - `.order` (or `len(sym)`): group order $|\mathrm{Aut}(\mathcal{Q})|$,
# - `.is_trivial`: `True` if and only if $|\mathrm{Aut}(\mathcal{Q})| = 1$,
# - `.legs`: sorted list of non-trivial node orbits permuted by the group,
# - `.nodes`: full list of graph node indices, and
# - `.cycle_strings()` / `.to_dicts()`: disjoint cycle notation strings and
#   full `{u: pi(u)}` node permutation dictionaries.

# %%
q_e8_u = Quiver.affine("E8")
q_d4_u = Quiver.affine("D4")

automorphism_benchmarks = [
    ("Unitary affine E8 (3 distinct legs)", q_e8_u, "1", 1),
    ("Pure OS E6 (2 identical SO-USp-SO legs)", q_e6_os, "Z2", 2),
    ("Unitary affine E6 (3 identical legs)", q_e6_u, "S3", 6),
    ("Unitary affine D5 (2 pairs of leaves)", q_d5_u, "D4", 8),
    ("Unitary affine D4 (4 identical leaves)", q_d4_u, "S4", 24),
]

for label, q, expected_name, expected_order in automorphism_benchmarks:
    sym = q.symmetries
    assert sym == q.get_symmetries() == get_symmetries(q)
    assert sym.name == sym.group_name == expected_name
    assert sym.order == len(sym) == expected_order
    assert sym.is_trivial == (expected_order == 1)
    print(
        f"{label:40s} | group={sym.group_name:3s} | order={sym.order:2d} | "
        f"trivial={str(sym.is_trivial):5s} | orbits={sym.legs}"
    )

sym_e6 = q_e6_u.symmetries
print("\nAut(Unitary affine E6) cycle decompositions:")
print(" ", sym_e6.cycle_strings())
print("First non-trivial permutation dict:", sym_e6.to_dicts()[1])

plot_quivers(
    {
        "E8^(1): Aut = 1": q_e8_u,
        "OS E6: Aut = Z2": q_e6_os,
        "E6^(1): Aut = S3": q_e6_u,
        "D5^(1): Aut = D4": q_d5_u,
        "D4^(1): Aut = S4": q_d4_u,
    },
    label="index",
    node_size=320,
    font_size=7,
    title="Block 4.1: Automorphism Benchmarks (Indexed Vertices)",
)

# %% [markdown]
# ### 4.2 Enumerating `SubgroupList` and Indexing by Subgroup Name
#
# Discrete gauging (wreathing) of a quiver moduli space can be performed with
# respect to any subgroup $\Gamma \le \mathrm{Aut}(\mathcal{Q})$. All closed
# subgroups are enumerated via `sym.subgroups()`, `q.get_subgroups()`,
# `q.find_all_subgroups()`, or `find_all_subgroups(sym, sym.nodes)`, returning
# a `SubgroupList` sorted by order:
# - `sgs.names` lists the distinct subgroup isomorphism labels,
# - `sgs.by_name` maps each label to a `SymmetryGroup` (if unique) or a
#   sub-`SubgroupList` (if multiple subgroups share that label), and
# - `sgs["S2"]`, `sgs["Z3"]`, `sgs["D4"]`, `sgs["V4"]`,
#   `sgs["double_transposition"]`, `sgs["normal_klein"]`, and
#   `sgs["non_normal_klein"]` select specific subgroup classes by name.

# %%
# 1. Enumerate the 6 subgroups of Aut(Unitary affine E6) = S3:
sgs_e6 = sym_e6.subgroups()
assert sgs_e6 == q_e6_u.get_subgroups() == q_e6_u.find_all_subgroups()
assert sgs_e6 == find_all_subgroups(sym_e6, sym_e6.nodes)
assert len(sgs_e6) == 6

print("Subgroup lattice of Aut(Unitary affine E6) = S3:")
print(sgs_e6)
print("Subgroup names in order:", sgs_e6.names)
print("by_name keys:           ", list(sgs_e6.by_name.keys()))
print("All 3 Z2 subgroups via by_name['Z2']:\n", sgs_e6.by_name["Z2"])
print("Representative S2 subgroup via sgs_e6['S2']:", repr(sgs_e6["S2"]))
print("Unique Z3 subgroup via sgs_e6['Z3']:        ", repr(sgs_e6["Z3"]))

# %%
# 2. Enumerate the 10 subgroups of Aut(Unitary affine D5) = D4:
sym_d5 = q_d5_u.symmetries
sgs_d5 = sym_d5.subgroups()
assert len(sgs_d5) == 10

print("Subgroup lattice of Aut(Unitary affine D5) = D4:")
print(sgs_d5)
print("Subgroup names in D4:", sgs_d5.names)
print(
    "Double-transposition Z2 subgroup in D4:\n ",
    repr(sgs_d5["double_transposition"]),
)
print("Normal Klein 4-group in D4:    ", repr(sgs_d5["normal_klein"]))
print("Non-normal Klein 4-group in D4:", repr(sgs_d5["non_normal_klein"]))

# %% [markdown]
# ### 4.3 Generating Custom Permutation Subgroups via `generate_subgroup`
#
# To construct a subgroup $\Gamma \le \text{Aut}(\mathcal{Q})$ from explicit
# generators (given either as disjoint cycle tuples or as permutation
# dictionaries), pass the generators to `generate_subgroup(generators, nodes)`:

# %%
# In Unitary affine E6, sym_e6.legs == [(0, 4, 6), (1, 3, 5)] are the outer
# and inner leg orbits; we can take the 3-cycle generator from sgs_e6["Z3"]
# either as disjoint cycle tuples or as a node-permutation dictionary:
z3_cycle_gen = [sgs_e6["Z3"][1]]
z3_from_cycles = generate_subgroup(z3_cycle_gen, sym_e6.nodes)

z3_dict_gen = [sgs_e6["Z3"].to_dicts()[1]]
z3_from_dict = generate_subgroup(z3_dict_gen, q_e6_u)

assert z3_from_cycles == z3_from_dict == sgs_e6["Z3"]
print("Generated Z3 from cycles:", repr(z3_from_cycles))
print("Generated Z3 from dict:  ", repr(z3_from_dict))

# Display sym_e6 and sgs_d5 in Jupyter via their _repr_html_() tables:
sym_e6  # noqa: B018

# %%
sgs_d5  # noqa: B018

"""Tutorial 12: Quiver subtraction, deformations, FI flows, and quotients."""

# %% [markdown]
# # Tutorial 12: Quiver Subtraction, Deformations, FI Flows, and Quotients
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python tutorials/12_quiver_subtraction_and_deformations.py
# > ```
#
# Graph-theoretic rank subtractions on a magnetic quiver $Q$ encode two
# physically and geometrically distinct families of operations:
#
# - **Class I — Moduli-Space Stratification & Quotients of a Fixed Theory**
#   (Sections 2, 5, 6, and 7): Kraft--Procesi affine quiver subtraction
#   (`QuiverSubtraction`, `subtract_quiver`, `available_subtractions`) and
#   hyper-Kähler quotient quiver subtraction (`UnitaryQuotientSubtraction`,
#   `ClassicalQuotientSubtraction`, `OrthosymplecticQuotientSubtraction`,
#   `quotient_subtract`, `available_quotients`) operate on the Coulomb branch
#   $\mathcal{M}_C(Q)$ of a *fixed* theory at fixed Lagrangian couplings,
#   stratifying its symplectic leaves $\mathcal{L} \subset \mathcal{M}_C(Q)$ or
#   taking quotients $\mathcal{M}_C(Q) \mathbin{///} G_F$ without conserving
#   $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$.
# - **Class II — Relevant Operator (Mass / FI) Deformations Between Distinct
#   SCFTs** (Sections 3 and 4): Fayet--Iliopoulos and mass deformations
#   (`QuiverDeformer`, `deform_quiver`, `available_deformations`) turn on
#   relevant magnetic FI parameters $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$
#   (dual under $3\text{d}$ mirror symmetry to electric mass or Coulomb-branch
#   deformations) to partially Higgs $\mathcal{M}_H(Q)$ and trigger an RG flow
#   $Q \to Q_{\text{IR}}$ between *distinct* SCFTs while conserving
#   $\Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0$.
#
# ## 1. Induced Subquivers as First-Class `Quiver` Objects
#
# Every magnetic quiver $Q = (V, E)$ admits a lattice of induced subgraphs
# $Q_{\text{sub}} \subseteq Q$ formed by selecting a non-empty vertex subset
# $V_{\text{sub}} \subseteq V$ together with all incident edges inside
# $V_{\text{sub}}$. Identifying embedded affine Dynkin diagrams, finite Dynkin
# chains, or singular hyper-Kähler quotient tails begins by enumerating these
# induced subgraphs.
#
# Both `q.subquivers(...)` and `mqtools.subquivers(q, ...)` return `SubQuiver`
# instances. Every `SubQuiver` inherits from `Quiver`:
#
# $$\begin{equation}
# \dim_{\mathbb{H}}\mathcal{M}_C(Q_{\text{sub}})
# = \sum_{v \in V_{\text{sub}}^{\text{gauge}}} r_v - \delta_{\text{dec}}\,,
# \qquad
# e_v(Q_{\text{sub}}) = N_{f,v}(Q_{\text{sub}}) - 2 N_v\,.
# \tag{1}
# \end{equation}$$
#
# Consequently, `.dim_cb`, `.dim_hb`, `.status`, `.excess`, and
# `.hilbert_series()` evaluate directly on any induced subgraph, while
# `.node_indices` records its parent vertex embedding and
# `.get_quiver(ranks=...)` detaches an independent `Quiver`. Because unframed
# induced subquivers often satisfy $n_H - n_V < 0$ (or carry `'Bad'`/`'Ugly'`
# nodes), calling `.dim_hb`, `mqtools.dim_hb(sq)`, or `.hilbert_series()` emits
# an `mqtools.MqtoolsWarning` (`UserWarning`); pass `warn=False` or wrap
# subgraph scans in `with mqtools.mute_warnings():` to suppress `stderr`
# warnings during automated searches and database exports.

# %%
import mqtools


e6_aff = mqtools.affine_dynkin_quiver("E6")

# Connected induced subquivers across all sizes 1 <= k <= |V| = 7
conn_all = mqtools.subquivers(e6_aff)
conn_k3 = e6_aff.subquivers(k=3, connected=True)
bounded_2_4 = e6_aff.subquivers(min_nodes=2, max_nodes=4)
disc_all = e6_aff.subquivers(connected=False)

print(
    f"E6^(1) (|V|={e6_aff.n}): connected={len(conn_all)}, "
    f"k=3 connected={len(conn_k3)}, 2<=k<=4={len(bounded_2_4)}, "
    f"all non-empty subsets (2^7 - 1)={len(disc_all)}"
)
assert len(conn_all) == 36
assert len(conn_k3) == 6
assert len(disc_all) == (2**e6_aff.n) - 1

# Every SubQuiver is a full Quiver carrying its parent node_indices
sample_sq = conn_k3[0]
detached_unit = sample_sq.get_quiver(ranks=1)

# Mute incomplete-Higgsing warnings when scanning dim_hb across all subquivers:
with mqtools.mute_warnings():
    defined_hb_subquivers = [sq for sq in conn_k3 if sq.higgs_dim is not None]
assert mqtools.dim_hb(sample_sq, warn=False) is None
assert len(defined_hb_subquivers) <= len(conn_k3)
print(
    "Sample k=3 SubQuiver:",
    f"indices={sample_sq.node_indices},",
    f"dim_cb={int(sample_sq.dim_cb)},",
    f"status={sample_sq.status!r},",
    f"unit-rank detached CB={int(detached_unit.dim_cb)}",
)
assert isinstance(sample_sq, mqtools.Quiver)
assert detached_unit.n == 3 and int(detached_unit.dim_cb) == 2

mqtools.plot_quivers(
    {
        "Parent E6^(1)": e6_aff,
        f"k=3 SubQuiver {sample_sq.node_indices}": sample_sq,
        "Unit-Rank Detached Quiver": detached_unit,
    },
    label=["index", "N", "N"],
    node_size=360,
    font_size=7,
    title="Section 1: Induced SubQuiver & Detached Quiver",
)

# %% [markdown]
# ## 2. Kraft--Procesi Affine Quiver Subtractions & $\mathrm{U}(1)$ Rebalancing
#
# Elementary transverse slices between symplectic leaves of the Coulomb branch
# $\mathcal{M}_C(Q)$ of a $3\text{d}\ \mathcal{N}=4$ unitary magnetic quiver are
# realized combinatorially by Kraft--Procesi (KP) quiver subtraction
# (Cabrera--Hanany, `arXiv:1803.11205`). Given an embedded extended affine
# Dynkin diagram $\widehat{\mathfrak{g}} = \mathfrak{g}^{(1)} \subseteq Q$ whose
# dual Coxeter marks $a_i^\vee$ satisfy $N_i \ge a_i^\vee$ on the matched
# vertices, rank subtraction reduces $N_i \mapsto N_i - a_i^\vee$ and attaches a
# single rebalancing node $\mathrm{U}(1)_{\text{reb}}$ to all surviving gauge
# vertices so that their pre-subtraction excesses $e_i = N_{f,i} - 2 N_i$ are
# preserved:
#
# $$\begin{equation}
# N_i' = N_i - a_i^\vee\,, \qquad
# w_{i,\text{reb}} = e_i(Q) - e_i(Q \setminus \mathfrak{g}^{(1)}) \ge 0\,,
# \qquad
# \Delta\dim_{\mathbb{H}}\mathcal{M}_C = \sum_i a_i^\vee - 1
# = h^\vee(\mathfrak{g}) - 1\,.
# \tag{2}
# \end{equation}$$
#
# `q.available_subtractions()` / `mqtools.available_subtractions(q)` enumerate
# all admissible affine slices as a `SubtractionMatchList`, while `q.subtract()`
# / `mqtools.subtract_quiver(q, target)` accept slice names (`"E7^(1)"`),
# integer indices, `SubtractionMatch` objects, or an explicit template `Quiver`.
# Framed unitary quivers are automatically unframed via Crawley-Boevey's
# $\mathrm{U}(1)$ flavor-absorption rule prior to matching. Note that
# `QuiverSubtraction` implements single-node $\mathrm{U}(1)$ (or
# $\mathrm{USp}(2)$) rebalancing without node decorations (`arXiv:1803.11205`,
# `arXiv:1908.04245`), rejecting `"Bad"` parents/leaves by default
# (`allow_bad_quivers=False`) and returning `Quiver([])` when no positive
# rebalancing deficit remains; decorated quiver subtraction (`arXiv:2202.01218`,
# `arXiv:2209.15016`) and the decay and fission algorithm (`arXiv:2312.05304`,
# `arXiv:2401.08757`) are not yet included. Two-node multi-edge Kleinian slices
# $A_{k-1}$ default to `include_kleinian=False` in `available_subtractions` /
# `subtract_quiver`, while `HasseDiagram.build` (`include_kleinian=None`)
# auto-enables them on framed or multi-edge unitary quivers.

# %%
e8_aff = mqtools.affine_dynkin_quiver("E8")
e7_aff = mqtools.affine_dynkin_quiver("E7")
a1_aff = mqtools.affine_dynkin_quiver("A1")

# Minimal nilpotent orbit of E8 sits directly above the trivial leaf
e8_kp = mqtools.available_subtractions(e8_aff)
print("E8^(1) minimal KP slice:", e8_kp.transitions)
assert e8_kp.transitions == ["E8^(1)"]

# Two-step KP stratification on the E6-shaped SU(8) x SU(2) star quiver (CB=18)
q_su8_su2 = mqtools.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 1, 1]])
kp_matches = q_su8_su2.available_subtractions()
print("SU(8)xSU(2) star KP slices:", kp_matches.transitions)
assert kp_matches.transitions == ["E6^(1)", "E7^(1)"]

# Subtract an explicit Quiver template (E7^(1), Delta dim_CB = 17) -> A1^(1)
leaf_a1 = q_su8_su2.subtract(e7_aff)
leaf_top = mqtools.subtract_quiver(leaf_a1, "A1^(1)")
print(
    f"KP chain dim_CB: {int(q_su8_su2.dim_cb)} --(E7^(1))--> "
    f"{int(leaf_a1.dim_cb)} --(A1^(1))--> {int(leaf_top.dim_cb)}"
)
assert leaf_a1.is_isomorphic(a1_aff, include_rebalancing=False)
assert leaf_a1.reset_rebalancing().is_isomorphic(a1_aff)
assert leaf_top.n == 0 and int(leaf_top.dim_cb) == 0 and leaf_top.status == "Good"

# Framed unitary chains unframe automatically; non-simply-laced KP slices work
framed_a2 = mqtools.Quiver("[1]-(2)-(2)-[1]")
f4_aff = mqtools.affine_dynkin_quiver("F4")
g2_aff = mqtools.affine_dynkin_quiver("G2")
print(
    "Framed [1]-(2)-(2)-[1] KP:",
    framed_a2.available_subtractions().transitions,
    "| F4^(1) KP:",
    f4_aff.available_subtractions().transitions,
    "| G2^(1) KP:",
    g2_aff.available_subtractions().transitions,
)
assert framed_a2.available_subtractions().transitions == ["A2^(1)"]
assert f4_aff.available_subtractions().transitions == ["F4^(1)"]
assert g2_aff.available_subtractions().transitions == ["G2^(1)"]

mqtools.plot_quivers(
    {
        "Parent SU(8)xSU(2) (CB=18)": q_su8_su2,
        "After -E7^(1): A1^(1) (CB=1)": leaf_a1,
        "After -A1^(1): Top Leaf (CB=0)": leaf_top,
    },
    node_size=310,
    title="Section 2a: Two-Step Kraft-Procesi Subtraction Cascade",
)
mqtools.plot_quivers(
    {
        "Framed [1]-2-2-[1]": framed_a2,
        "Non-Simply-Laced F4^(1)": f4_aff,
        "Non-Simply-Laced G2^(1)": g2_aff,
    },
    node_size=360,
    title="Section 2b: Framed & Non-Simply-Laced KP Targets",
)

# %% [markdown]
# ## 3. Scaled Dynkin Deformations & Match Container Ergonomics
#
# Kraft--Procesi affine subtractions stratify symplectic leaves of
# $\mathcal{M}_C(Q)$ and generally alter $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$.
# Mass and Fayet--Iliopoulos deformations of the electric theory instead trigger
# renormalization-group flows that mutate the magnetic quiver while conserving
# its quaternionic Higgs branch dimension (equivalently, the electric Coulomb
# branch dimension under $3\text{d}$ mirror symmetry, or the $6\text{d}$
# tensor/vector multiplet rank after $T^2$ compactification).
#
# Subtracting a template $T$ scaled by an integer multiplicity $m \ge 1$ and
# rebalancing with a $\mathrm{U}(m)$ gauge node restores surviving node excesses
# whenever $m$ divides each deficit $\Delta e_i$:
#
# $$\begin{equation}
# N_i' = N_i - m\, t_i\,, \quad
# w_{i,\mathrm{U}(m)} = \frac{e_i(Q) - e_i(Q \setminus m T)}{m}
# \in \mathbb{Z}_{\ge 0}\,, \quad
# \Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0\,.
# \tag{3}
# \end{equation}$$
#
# `q.available_deformations()` / `mqtools.available_deformations(q)` return a
# `SubtractionMatchList` supporting dictionary-style slice lookup
# (`matches["D5"]`), membership tests (`"D5" in matches`), `.transitions`,
# `.delta_cb`, `.delta_hb`, `.summary()`, `.filter()`, and batch evaluation via
# `.quivers`.
#
# > **Heuristics & Diagnostic Warnings (`QuiverDeformer`)**:
# >
# > - **Single-step template search**: `available_deformations` and
# >   `DeformerDiagram` search only *single-step* scaled finite and affine
# >   template subtractions $m \cdot T$; they do not automatically execute the
# >   multi-step frozen-rebalancing cascades of `deform_fi` (Section 4), whose
# >   intermediate quivers temporarily alter $\dim_{\mathbb{H}}\mathcal{M}_H$.
# > - **Non-divisible rebalancing excess warning**: If a single-step
# >   subtraction (`QuiverDeformer.apply_subtraction`, `deform_quiver`,
# >   `q.deform`) encounters an excess deficit
# >   $\Delta e_i = e_i(Q) - e_i(Q \setminus m T)$ not divisible by $m$, it
# >   emits an `mqtools.MqtoolsWarning` (`"Rebalancing edge weight discrepancy:
# >   diff ... is not divisible by multiplier ..."`) and uses floor division
# >   `diff // eff_mult`, relying on `check_hb=True`
# >   ($\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$) to discard unphysical
# >   remainders (`strict_divisibility=True` rejects indivisible steps upfront).
# >   Keep warnings enabled (`warn=True`) when calling
# >   `deform_quiver(..., check_hb=False)`, or pass `warn=False` /
# >   `with mqtools.mute_warnings():` to silence rebalancing diagnostics in
# >   automated batch pipelines.
# > - **Naive Higgs branch dimension filter (`check_hb=True`)**: Conservation of
# >   $\dim_{\mathbb{H}}\mathcal{M}_H$ uses the naive complete-Higgsing formula
# >   `dim_hb`, which is a fast combinatorial filter rather than an algebraic
# >   proof that the F- and D-term equations admit a completely Higgsed vacuum.

# %%
e6_k2 = mqtools.affine_dynkin_quiver("E6", k=2)
defs_2e6 = mqtools.available_deformations(e6_k2)

print(f"2 * E6^(1) (CB={int(e6_k2.dim_cb)}, HB={int(e6_k2.dim_hb)}):")
print("  Admissible deformations:", defs_2e6.transitions)
print("  D5 summary:", defs_2e6["D5"].summary())
print("  E6 summary:", defs_2e6["E6"].summary())

# Affine E6^(1) alters dim_hb on 2*E6^(1), so check_hb=True filters it out;
# finite slices D4, D5, E6, A1, A3, A5 preserve dim_hb = 1
assert "D5" in defs_2e6 and "E6" in defs_2e6
assert "E6^(1)" not in defs_2e6
assert defs_2e6["D5"].multiplicity == 2
assert defs_2e6["D5"].delta_cb == 12 and defs_2e6["D5"].delta_hb == 0
assert len(defs_2e6.filter("E6").quivers) == 3

# Next-to-minimal E7-shaped unitary star quiver (CB=17, HB=1)
q_min_e7_star = mqtools.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
d6_flow = mqtools.deform_quiver(q_min_e7_star, "D6")
assert int(d6_flow.dim_cb) == 9 and int(d6_flow.dim_hb) == 1

mqtools.plot_quivers(
    {
        "Scaled 2 * E6^(1) (CB=23)": e6_k2,
        "2*E6^(1) - 2*D5 (CB=11)": defs_2e6["D5"].apply(),
        "E7-Star Parent (CB=17)": q_min_e7_star,
        "After -D6 Flow (CB=9)": d6_flow,
    },
    node_size=300,
    title="Section 3: HB-Preserving Scaled Dynkin Deformations",
)

# %% [markdown]
# ## 4. Fayet--Iliopoulos Flows & Orbi-Instantons to Class $\mathcal{S}$
#
# Turning on complex and real Fayet--Iliopoulos (FI) parameters $\xi_i$ on a
# subset of unitary gauge nodes $\mathcal{A} \subset V^{\text{gauge}}$ subject
# to
#
# $$\begin{equation}
# \sum_{i \in \mathcal{A}} N_i\, \xi_i = 0
# \tag{4}
# \end{equation}$$
#
# resolves a singular sublocus of the magnetic Higgs branch and drives the
# parent magnetic quiver $Q$ to the infrared magnetic quiver $Q_{\text{FI}}$
# around the induced Higgs VEV (Giacomelli--Gledhill--Sabag,
# `arXiv:2411.03425`). Unlike Kraft--Procesi slices, the subtracted subquiver
# $Q_{\text{sub}}$ encoding the hypermultiplet VEVs need not be a good quiver.
# Its endpoint nodes carry negative excess ($e_i = -1$), as in finite $A_\ell$
# chains $(1 - 1 - \dots - 1)$ and finite $D_\ell$ trees
# $(1 - 2 - \dots - 2(-1) - 1)$.
#
# When $|\mathcal{A}| = 2$, `deform_fi` solves the general extremal FI-meson
# problem $\min_{\mathbf{s}} \mathcal{S}(\mathbf{s})$ with
# $m = \gcd(N_u, N_v)$ and accounts for $h_{\text{loops}} = 1 - \mathcal{S}$
# neutral mesons (`h_loops` adjoint loops on $\mathrm{U}(m)$ for $m \ge 2$, or
# `free_hypers` decoupled singlets for abelian $m = 1$, returning
# `Quiver([], free_hypers=h)` on complete Higgsing):
# - Equal-rank nodes $(m, m)$: subtracts $m \cdot A_\ell$ across all chordless
#   connecting paths of rank $\ge m$ (including cyclic graphs and multi-edges).
# - Rank-$(m, 2m)$ nodes: subtracts $m \cdot D_\ell$ along a rank-$\ge 2m$
#   spine terminating at a fork (adjacent or non-adjacent, or via
#   `unit_ranks=True` for unit-rank finite $D_\ell/E_\ell$ templates).
# - Arbitrary 2-node ranks $(N_u, N_v)$: solves $E$-type and multi-edge moves
#   directly (such as $(2, 3)$ on $E_8^{(1)} \to A_7^{(1)}$).
#
# When $|\mathcal{A}| \ge 3$, the FI deformation decomposes into sequential
# non-good subtractions in which intermediate rebalancing nodes are frozen
# (`freeze_rebalancing=True`) so subsequent rebalancing steps do not couple to
# earlier $\mathrm{U}(m_k)$ nodes:
#
# $$\begin{equation}
# \begin{aligned}
# (k,\, n,\, n+k)\ &: \quad -n\, A_{\ell_1}
# \;\xrightarrow{\text{freeze }\mathrm{U}(n)}\; -k\, A_{\ell_2}\,, \\
# (N_u,\, N_b,\, N_w),\; 2 N_b = N_u + N_w\ &: \quad -N_u\, A_3
# \;\xrightarrow{\text{freeze }\mathrm{U}(N_u)}\; -(N_b - N_u)\, D_\ell\,, \\
# (A,\, B,\, C,\, D),\; 2 B = A + C + D\ &: \quad -(A{+}C{-}B)\, A_3
# \;\to\; -(B{-}A)\, A_3 \;\to\; -(B{-}C)\, A_3\,.
# \end{aligned}
# \tag{5}
# \end{equation}$$
#
# `q.deform(...)` / `mqtools.deform_quiver(q, ...)` support all three FI
# interfaces:
# 1. `fi_nodes=[...]` or explicit `{node_idx: zeta_i}` dictionaries (with
#    `return_all=True` for multi-branch lists, or disjoint-union packing
#    inspected via `q.connected_components()`) for 2-, 3-, 4-, and
#    $|\mathcal{A}| \ge 5$ unitary gauge node flows;
# 2. `fi_only=True`, finite slice names (`"D6"`, `"D5"`, `"A7"`), unit-rank
#    finite Dynkin templates (`mqtools.dynkin_quiver(..., unit_ranks=True)`),
#    or arbitrary custom non-good `Quiver` templates;
# 3. Manual step-by-step intermediate inspection with `check_hb=False`,
#    `freeze_rebalancing=True`, and `q.reset_rebalancing()`.

# %%
# --- Benchmark A (arXiv:2411.03425 Sec. 3.2, Eq. 3.6-3.8) ---
# 3-node additive FI (k, n, n+k) = (1, 2, 3) on E8^(1) -> E7^(1)
# In E8^(1): node 0 has rank 1 (long tail leaf), node 7 has rank 2 (short leg
# leaf), and node 2 has rank 3 (long tail).
e7_from_3node = e8_aff.deform(fi_nodes=[0, 7, 2])
assert e7_from_3node.is_isomorphic(e7_aff)

# Verify the same move manually via 2 * A6 + frozen 1 * A3 + reset_rebalancing
a6_custom_nongood = mqtools.Quiver("(1)-(1)-(1)-(1)-(1)-(1)")
a3_custom_nongood = mqtools.Quiver("(1)-(1)-(1)")
assert a6_custom_nongood.status == "Ugly"  # Non-good FI template (e = -1 ends)
mid_32 = e8_aff.deform(
    a6_custom_nongood,
    multiplicity=2,
    mapping={2: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5},
    check_hb=False,
)
e7_manual = mid_32.deform(
    a3_custom_nongood,
    multiplicity=1,
    mapping={0: 0, 1: 1, 2: 2},
    check_hb=False,
    freeze_rebalancing=True,
).reset_rebalancing()
print(
    f"Sec. 3.2 (1,2,3) FI on E8^(1): CB {int(e8_aff.dim_cb)} -> "
    f"mid CB {int(mid_32.dim_cb)} (mid HB={int(mid_32.dim_hb)}) -> "
    f"E7^(1) CB {int(e7_manual.dim_cb)} (HB={int(e7_manual.dim_hb)})"
)
assert e7_manual.is_isomorphic(e7_aff)

# --- Benchmark B (Sec. 3.3, Fig. 1 & Fig. 2): 2-node (m, 2m) D_l FI flows ---
# Fig. 1: E7^(1) --(-D6)--> D6^(1) (mirror of 5d SU(2) + 6F)
d6_aff = mqtools.affine_dynkin_quiver("D6")
fig1_res = e7_aff.deform("D6")
assert fig1_res.is_isomorphic(d6_aff, include_rebalancing=False)

# Fig. 2: SO(16) x SU(2) trinion --(-2 * D5)--> SU(8) x SU(2) trinion
q_so16_su2 = mqtools.star_quiver([[1] * 6, [3, 3], [2, 2, 1, 1]])
fig2_res = mqtools.deform_quiver(q_so16_su2, "D5")
print(
    f"Sec. 3.3 Fig. 1 E7^(1) - D6 -> D6^(1) (CB={int(fig1_res.dim_cb)}); "
    f"Fig. 2 SO(16)xSU(2) - 2*D5 -> SU(8)xSU(2) "
    f"(CB {int(q_so16_su2.dim_cb)} -> {int(fig2_res.dim_cb)}, "
    f"HB={int(fig2_res.dim_hb)})"
)
assert fig2_res.is_isomorphic(q_su8_su2, include_rebalancing=False)

# --- Benchmark C (Sec. 3.4.1, Fig. 3): 3-node balanced tail (3, 4, 5) ---
# Nodes 2, 3, 4 on E8^(1) have ranks (3, 4, 5) with 2 * 4 = 3 + 5
fig3_res = e8_aff.deform(fi_nodes=[2, 3, 4])
assert fig3_res.is_isomorphic(e7_aff)

# --- Benchmark D (Sec. 3.4.2, Fig. 4): 4-node balanced central junction ---
# Central U(8) (node 0) surrounded by U(7), U(4), U(5) at nodes [7, 8, 10]
q_fig4_parent = mqtools.star_quiver([[1] * 8, [4, 4], [3, 3, 2]])
fig4_res = q_fig4_parent.deform(fi_nodes=[0, 7, 8, 10])
assert e8_aff.deform(fi_nodes=[7, 8]).is_isomorphic(
    mqtools.affine_dynkin_quiver("A7")
)
assert e7_aff.deform(fi_nodes={7: 2, 3: -1}).is_isomorphic(d6_aff)
assert [
    n.N for n in mqtools.dynkin_quiver("E6", unit_ranks=True).nodes
] == [1] * 6
print(
    f"Sec. 3.4 Fig. 3 (3,4,5) -> E7^(1) (CB={int(fig3_res.dim_cb)}); "
    f"Fig. 4 (7,8,5,4) 4-node FI: CB {int(q_fig4_parent.dim_cb)} -> "
    f"{int(fig4_res.dim_cb)}, HB={int(fig4_res.dim_hb)}"
)
assert fig4_res.is_isomorphic(q_so16_su2)

# Multi-edge FI free hypermultiplets & unit_ranks=True finite templates:
tsu4_fi = mqtools.t_su(4).deform("A2")
assert tsu4_fi.free_hypers == 3 and int(tsu4_fi.dim_hb) == 6
assert tsu4_fi.interacting_quiver().free_hypers == 0
klein_fi = mqtools.Quiver("(1)===(1)").deform(fi_nodes=[0, 1])
assert klein_fi.n == 0 and klein_fi.free_hypers == 2 and int(klein_fi.dim_hb) == 2
d4_unit_fi = mqtools.affine_dynkin_quiver("D4").deform("D4", unit_ranks=True)
assert d4_unit_fi.is_isomorphic(
    mqtools.affine_dynkin_quiver("A2"), include_rebalancing=False
)

mqtools.plot_quivers(
    {
        "E8^(1) Parent (CB=29)": e8_aff,
        "Mid (-2*A6, CB=17)": mid_32,
        "E7^(1) (-A3, CB=17)": e7_manual,
        "Fig. 1: E7^(1) - D6 -> D6^(1)": fig1_res,
        "Fig. 4 Parent (CB=43)": q_fig4_parent,
        "Fig. 4 Result: SO(16)xSU(2)": fig4_res,
    },
    node_size=260,
    font_size=7,
    title="Section 4a: Multi-Node Fayet-Iliopoulos Deformations",
)

# %%
# --- Full Orbi-Instanton Cascade: E8 -> E7 -> E6 (T_4) -> Class-S Star ---
# Following arXiv:2411.03425 Sec. 4 & Sec. 5.2.1 at N = 3 (fixed dim_HB = 3):
#   Q_E8 (CB=57) --FI(1,6,7)--> Q_E7 (CB=33) --FI(1,3,4)--> Q_E6 = MQ(T_4)
#   (CB=21) --(-A7)--(-A5)--(-A3)--> 5-punctured star [SU(4)]-SU(3)-SU(2) (CB=9)
q_e8_orbi = mqtools.star_quiver([[1] * 9, [3, 3, 3], [5, 4]])
q_e7_target = mqtools.star_quiver([[1] * 6, [2, 1, 1, 1, 1], [3, 3]])
q_e6_t4_target = mqtools.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]])
q_star_5p = mqtools.star_quiver([[1, 1, 1], [2, 1], [2, 1], [2, 1], [2, 1]])

# Step 1: E8 -> E7 via 3-node (1, 6, 7) FI deformation (6*A4 + frozen 1*A7)
q_e7_flow = mqtools.deform_quiver(q_e8_orbi, fi_nodes=[1, 10, 7])
assert q_e7_flow.is_isomorphic(q_e7_target)

# Step 2: E7 -> E6 = MQ(T_4) via 3-node (1, 3, 4) FI (3*A4 + frozen 1*A4)
q_t4_flow = q_e7_flow.deform(fi_nodes=[1, 7, 4])
assert q_t4_flow.is_isomorphic(q_e6_t4_target)

# Step 3 (Sec. 4.3.1, Eq. 4.32-4.35): T_4 -> 5-punctured star-shaped quiver
# Sequential leaf U(1) FI deformations (-A7, -A5, -A3) through two non-star
# pair-of-pants intermediates before re-emerging as a 5-leg star quiver!
q_pants_1 = q_t4_flow.deform(fi_nodes=[1, 7])
q_pants_2 = q_pants_1.deform(fi_nodes=[1, 3])
q_class_s_5p = q_pants_2.deform(fi_nodes=[0, 4])

print(
    "Orbi-instanton -> Class-S cascade (N=3, dim_HB=3 throughout):\n"
    f"  Q_E8 (CB={int(q_e8_orbi.dim_cb)}, legs={q_e8_orbi.get_legs_lengths()})"
    f" -> Q_E7 (CB={int(q_e7_flow.dim_cb)}, "
    f"legs={q_e7_flow.get_legs_lengths()})\n"
    f"  -> MQ(T_4) (CB={int(q_t4_flow.dim_cb)}, "
    f"legs={q_t4_flow.get_legs_lengths()}) -> non-star pants "
    f"(CB={int(q_pants_1.dim_cb)}, {int(q_pants_2.dim_cb)})\n"
    f"  -> 5-punctured star (CB={int(q_class_s_5p.dim_cb)}, "
    f"legs={q_class_s_5p.get_legs_lengths()}, "
    f"partitions={q_class_s_5p.get_generating_partitions()})"
)
assert not q_pants_1.is_star_shaped() and not q_pants_2.is_star_shaped()
assert q_class_s_5p.is_star_shaped()
assert q_class_s_5p.is_isomorphic(q_star_5p)
assert all(
    int(q.dim_hb) == 3
    for q in (
        q_e8_orbi,
        q_e7_flow,
        q_t4_flow,
        q_pants_1,
        q_pants_2,
        q_class_s_5p,
    )
)

# Sec. 4.3.2 (Eq. 4.37-4.39): 3-tail SU(8)xSU(2) -> 4-punctured star quiver
q_star_4p = mqtools.star_quiver([[1, 1, 1], [1, 1, 1], [2, 1], [2, 1]])
q_4p_mid = q_su8_su2.deform("A6", multiplicity=1)
q_4p_end = q_4p_mid.deform("A2", multiplicity=3)
print(
    f"Sec. 4.3.2 SU(8)xSU(2) -> 4-punctured star: "
    f"CB {int(q_su8_su2.dim_cb)} -> {int(q_4p_mid.dim_cb)} -> "
    f"{int(q_4p_end.dim_cb)} (HB={int(q_4p_end.dim_hb)})"
)
assert q_4p_end.is_isomorphic(q_star_4p, include_rebalancing=False)

mqtools.plot_quivers(
    {
        "1. Q_E8 Orbi (CB=57)": q_e8_orbi,
        "2. Q_E7 Flow (CB=33)": q_e7_flow,
        "3. MQ(T_4) Star (CB=21)": q_t4_flow,
        "4. Non-Star Pants 1 (CB=14)": q_pants_1,
        "5. Non-Star Pants 2 (CB=10)": q_pants_2,
        "6. 5-Punctured Star (CB=9)": q_class_s_5p,
    },
    node_size=230,
    font_size=7,
    title="Section 4b: Orbi-Instanton -> Non-Star Pants -> Class-S Star",
)
mqtools.plot_quivers(
    {
        "SU(8)xSU(2) (CB=18)": q_su8_su2,
        "Mid (-A6, CB=12)": q_4p_mid,
        "4-Punctured Star (CB=10)": q_4p_end,
    },
    node_size=290,
    title="Section 4c: 3-Tail -> 4-Punctured Class-S Star Flow",
)

# %% [markdown]
# ## 5. Unitary Hyper-Kähler Quotient Subtractions & the Junction Union Rule
#
# Gauging a flavor subgroup $G \subseteq G_F$ on the Coulomb branch
# $\mathcal{M}_C(Q)$ implements a hyper-Kähler quotient
# $\mathcal{M}_C(Q) \mathbin{///} G$ of quaternionic dimension
# $\dim_{\mathbb{H}}\mathcal{M}_C(Q) - \dim G$ (Hanany--Kalveks--Kumaran,
# `arXiv:2308.05853`). For $G = \mathrm{SU}(n)$, the quotient quiver template
# is the $(2n - 1)$-node linear chain $(1 - 2 - \dots - n - \dots - 2 - 1)$,
# subtracted from an external gauge leg under three topological rules:
#
# $$\begin{equation}
# \begin{aligned}
# &\text{1. External Leg:} &&\text{template leaf maps to a parent gauge leaf }
# (\deg_{\text{gauge}} = 1)\,, \\
# &\text{2. Junction:} &&\deg_{\text{gauge}}(v) > 2 \implies t(v) \le 2\,, \\
# &\text{3. Union:} &&\mathcal{M}_C(Q) \mathbin{///} \mathrm{SU}(n)
# = \bigcup_{\alpha} \mathcal{M}_C(Q_\alpha)\,.
# \end{aligned}
# \tag{6}
# \end{equation}$$
#
# When the trailing tail of the $\mathrm{SU}(n)$ chain crosses a trivalent (or
# multivalent) junction, multiple distinct branch alignments exist; the Union
# Rule bundles them into a single `SubtractionMatch` whose `.apply()` returns
# the disjoint union $\bigsqcup_\alpha Q_\alpha$ (`ncc > 1`), while
# `keep_connected=True` filters out multi-branch or disconnecting alignments.
# Note that the External Leg and Junction Rules are diagrammatic selection rules
# designed to prevent incomplete Higgsing (where the F-flat locus fails to be a
# complete intersection, `arXiv:2308.05853`), and are experimental outside
# standard linear-leg quivers.

# %%
d4_aff = mqtools.affine_dynkin_quiver("D4")
d4_quots = mqtools.available_quotients(d4_aff, rank_limit=3)
d4_su2_union = mqtools.quotient_subtract(d4_aff, "SU(2)")
d4_su2_cones = d4_aff.quotient("SU(2)", return_all=True)

# In D4^(1), subtracting SU(2) = (1-2-1) from a leaf crosses the 4-valent U(2)
# hub into 3 distinct branches -> 3 connected components in the disjoint union
print(
    f"D4^(1) /// SU(2): branches={len(d4_quots[0].subquivers)}, "
    f"connected components (ncc)={d4_su2_union.ncc}, "
    f"return_all={len(d4_su2_cones)}"
)
assert (
    len(d4_quots[0].subquivers) == 3
    and d4_su2_union.ncc == 3
    and len(d4_su2_cones) == 3
)

# On E8^(1), SU(4) = (1-2-3-4-3-2-1) crosses the U(6) junction into 2 branches
e8_quots = e8_aff.available_quotients(rank_limit=5)
e8_su4_match = e8_quots["SU(4)"]
e8_su4_union = e8_su4_match.apply()
e8_conn_only = e8_aff.available_quotients(rank_limit=5, keep_connected=True)
print(
    "E8^(1) unitary quotients:",
    [(m.transition, len(m.subquivers)) for m in e8_quots],
    f"| SU(4) union ncc={e8_su4_union.ncc}",
)
assert len(e8_su4_match.subquivers) == 2 and e8_su4_union.ncc == 2
assert all(m.apply().ncc == 1 for m in e8_conn_only)

mqtools.plot_quivers(
    {
        "D4^(1) Parent": d4_aff,
        "D4^(1) /// SU(2) (ncc=3)": d4_su2_union,
        "E8^(1) /// SU(4) (ncc=2)": e8_su4_union,
    },
    node_size=280,
    title="Section 5: Unitary Quotient Subtractions & Junction Union Rule",
)

# %% [markdown]
# ## 6. Classical $\mathrm{USp}(2n)$ & $\mathrm{SO}(m)$ Quotient Subtractions
#
# Hyper-Kähler quotients of a unitary magnetic quiver by symplectic or
# orthogonal subgroups replace $\mathrm{U}(1)$ rebalancing with graph
# splitting or non-simply-laced folding at the surviving junction node $v_J$:
# - Symplectic quotient $Q \mathbin{///} \mathrm{USp}(2n)$: subtracts the
#   $2n$-node monotonic chain $(1 - 2 - \dots - 2n)$ from an external leg and
#   splits the adjacent surviving junction $\mathrm{U}(j)$ into
#   $\mathrm{U}(\lceil j/2 \rceil) \times \mathrm{U}(\lfloor j/2 \rfloor)$
#   inheriting all incident edges (`graph_type == "D"`).
# - Orthogonal quotient $Q \mathbin{///} \mathrm{SO}(m)$: subtracts
#   $(1 - 2 - \dots - (m - 1))$ and doubles the non-simply-laced root-length
#   charge on edges from the surviving long junction node to its live neighbors
#   (`graph_type == "C"`).
#
# Passing `"USp(...)"`, `"SO(...)"`, or `algebra=["SU", "USp", "SO"]` to
# `q.available_quotients()` / `q.quotient()` dispatches each template family to
# its corresponding rebalancing engine automatically. Note that in
# `ClassicalQuotientSubtraction`, node splitting ($\mathrm{USp}$) and incident
# non-simply-laced lace doubling ($\mathrm{SO}$) act on the first surviving
# gauge node whose excess drops after rank subtraction, which assumes that the
# subtracted leg attaches to the surviving subgraph at a single junction vertex.

# %%
e8_usp4 = e8_aff.quotient("USp(4)")
e6_so3 = mqtools.quotient_subtract(e6_aff, "SO(3)")
mixed_catalog = mqtools.available_quotients(
    e8_aff, algebra=["SU", "USp", "SO"], rank_limit=2
)

print(
    f"E8^(1) /// USp(4): graph_type={e8_usp4.graph_type!r}, "
    f"CB {int(e8_aff.dim_cb)} -> {int(e8_usp4.dim_cb)} "
    f"(Delta={int(e8_aff.dim_cb - e8_usp4.dim_cb)} = dim USp(4)), "
    f"ranks={[n.rank for n in e8_usp4.nodes]}"
)
print(
    f"E6^(1) /// SO(3):  graph_type={e6_so3.graph_type!r}, "
    f"edges={e6_so3.edges(data=True)}"
)
print(
    f"Combined [SU, USp, SO] matches on E8^(1) (rank<=2): {len(mixed_catalog)}"
)

# dim USp(4) = 10 -> dim_CB drops from 29 to 19, splitting U(5) into U(3) x U(2)
assert e8_usp4.graph_type == "D" and int(e8_usp4.dim_cb) == 19
assert e6_so3.graph_type == "C" and e6_so3.status == "Good"
assert any(
    isinstance(w, tuple) and sorted(w[1:]) == [1, 2] for _, _, w in e6_so3.edges
)
assert {"SU(2)", "USp(4)", "SO(5)"}.issubset(set(mixed_catalog.transitions))

mqtools.plot_quivers(
    {
        "E8^(1) /// USp(4) (Split U(3)xU(2))": e8_usp4,
        "E6^(1) /// SO(3) (NSL Folded)": e6_so3,
    },
    node_size=330,
    title="Section 6: Classical USp(4) Splitting & SO(3) Folding Quotients",
)

# %% [markdown]
# ## 7. Orthosymplectic Quotient & Kraft--Procesi Subtractions
#
# For orthosymplectic magnetic quivers ($Q$ built from alternating
# $\mathrm{SO}(N)$ and $\mathrm{USp}(2r)$ nodes with half-hypermultiplet
# bifundamentals), both Kraft--Procesi affine subtractions and hyper-Kähler
# quotient subtractions preserve the alternating orthosymplectic structure.
# Rebalancing uses a $C_1 \simeq \mathrm{USp}(2)$ gauge node rather than
# $\mathrm{U}(1)$, and `[SO(...)]` or `[USp(...)]` flavor nodes remain framed
# rather than absorbed into unitary gauge nodes:
#
# $$\begin{equation}
# e_{\mathrm{SO}(N)} = N_f - N + 1\,, \qquad
# e_{\mathrm{USp}(2r)} = N_f - 2r - 1\,, \qquad
# G_{\text{reb}}^{\text{OS}} = \mathrm{USp}(2)\,.
# \tag{7}
# \end{equation}$$
#
# Orthosymplectic quotient templates (`"SU(2)"`, `"SU(3)"`, `"G2"`, `"SO(7)"`)
# enforce node-by-node algebra matching ($\mathrm{SO} \leftrightarrow
# \mathrm{SO}$, $\mathrm{USp} \leftrightarrow \mathrm{USp}$) and even vector
# rank parity $(N_q - N_t) \equiv 0 \pmod{2}$, reproducing exact group-dimension
# drops $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = \dim G$ on each connected
# component.

# %%
# 1. Orthosymplectic minimal-E8 star quiver: SU(2), SU(3), and G2 quotients
e8_os = mqtools.star_quiver([[1] * 8, [1] * 8, [5, 3]], "SO_even")
os_quots = e8_os.available_quotients()
e8_os_su2 = e8_os.quotient("SU(2)")
e8_os_su3 = e8_os.quotient("SU(3)")
e8_os_g2 = e8_os.quotient("G2")

print(
    f"Orthosymplectic E8 star (graph_type={e8_os.graph_type!r}, "
    f"CB={int(e8_os.dim_cb)}, status={e8_os.status!r}):\n"
    f"  Available OS quotients: {os_quots.transitions}\n"
    f"  /// SU(2): CB={int(e8_os_su2.dim_cb)} (Delta=3), "
    f"status={e8_os_su2.status!r}\n"
    f"  /// SU(3): CB={int(e8_os_su3.dim_cb)} (Delta=8), "
    f"status={e8_os_su3.status!r}\n"
    f"  /// G2:    ncc={e8_os_g2.ncc} (2 branches of CB=15, Delta=14 each)"
)
assert e8_os.graph_type == "OS"
assert int(e8_os.dim_cb - e8_os_su2.dim_cb) == 3
assert int(e8_os.dim_cb - e8_os_su3.dim_cb) == 8
assert e8_os_g2.ncc == 2 and e8_os_g2.status == "Good"

# 2. Framed T[SO(8)] preserves its [SO(8)] flavor node under OS quotients
t_so8 = mqtools.t_so_even(8)
t_so8_su2 = mqtools.quotient_subtract(t_so8, "SU(2)")
print(
    f"Framed T[SO(8)] /// SU(2): CB {int(t_so8.dim_cb)} -> "
    f"{int(t_so8_su2.dim_cb)}, nodes={[str(n) for n in t_so8_su2.nodes]}"
)
assert any(n.is_flavor and n.algebra == "SO" for n in t_so8_su2.nodes)
assert int(t_so8.dim_cb - t_so8_su2.dim_cb) == 3

# 3. Orthosymplectic Kraft--Procesi subtraction rebalanced by C_1 ~= USp(2)
os_d3 = mqtools.Quiver(
    [mqtools.QuiverNode(rank=1, algebra="USp")]
    + [mqtools.QuiverNode(rank=1, algebra="SO") for _ in range(3)],
    [(0, 1, 1), (0, 2, 1), (0, 3, 1)],
    graph_type="OS",
)
q_usp4_star = mqtools.Quiver(
    [mqtools.QuiverNode(rank=2, algebra="USp")]
    + [mqtools.QuiverNode(rank=1, algebra="SO") for _ in range(6)],
    [(0, i, 1) for i in range(1, 7)],
    graph_type="OS",
)
os_after_kp = mqtools.subtract_quiver(q_usp4_star, os_d3)
reb_os_node = os_after_kp.nodes[-1]
print(
    f"OS USp(4)-SO(2)^6 star (CB={int(q_usp4_star.dim_cb)}, "
    f"status={q_usp4_star.status!r}) - d3_OS -> "
    f"CB={int(os_after_kp.dim_cb)}, status={os_after_kp.status!r}, "
    f"rebalancing={reb_os_node}"
)
assert os_after_kp.status == "Good"
assert reb_os_node.algebra == "USp" and reb_os_node.is_rebalancing

mqtools.plot_quivers(
    {
        "OS E8 Star (CB=29)": e8_os,
        "OS E8 /// SU(2) (CB=26)": e8_os_su2,
        "OS E8 /// G2 (ncc=2)": e8_os_g2,
        "Framed T[SO(8)] /// SU(2)": t_so8_su2,
        "OS USp(4)-SO(2)^6 Star": q_usp4_star,
        "After -d3_OS (+USp(2)_reb)": os_after_kp,
    },
    node_size=230,
    font_size=7,
    title="Section 7: Orthosymplectic Quotients & USp(2)-Rebalanced KP",
)

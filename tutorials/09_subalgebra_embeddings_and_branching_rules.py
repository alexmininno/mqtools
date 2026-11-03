"""Tutorial 09: Subalgebra embeddings and branching rules."""

# %% [markdown]
# # Tutorial 09: Subalgebra Embeddings and Branching Rules
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python tutorials/09_subalgebra_embeddings_and_branching_rules.py
# > ```
#
# When a gauge group higgses or a flavor symmetry fractures along a
# renormalization group flow, representations of the parent Lie algebra
# $\mathfrak{g}$ (introduced in **Tutorial 08**) decompose into direct sums of
# irreducible representations of a subalgebra
# $\mathfrak{h} \subset \mathfrak{g}$.
#
# ## 1. Maximal Regular, Special ($S$-), and Non-Semisimple Embeddings
#
# Maximal subalgebras $\mathfrak{h} \subset \mathfrak{g}$ fall into two classes
# in Dynkin's classification:
#
# 1. **Regular subalgebras (`type="R"`)**: root subsystems of $\mathfrak{g}$,
#    constructed via Borel--de Siebenthal theory by deleting a node with prime
#    Kac mark from the extended Dynkin diagram $\mathfrak{g}^{(1)}$ (semisimple
#    regular subalgebras of equal rank) or deleting a node from the ordinary
#    Dynkin diagram of $\mathfrak{g}$ while adjoining the orthogonal
#    $\mathfrak{u}(1)$ generator (non-semisimple regular subalgebras).
# 2. **Special $S$-subalgebras (`type="S"`)**: embeddings whose simple roots are
#    linear combinations of simple roots of $\mathfrak{g}$ that do not form a
#    closed sub-root system, classified into sporadic exceptional embeddings and
#    infinite classical tensor, symmetric, and alternating families.
#
# In both cases, an $r_{\mathfrak{h}} \times r_{\mathfrak{g}}$ integer
# projection matrix $P$ maps every weight vector $\mu_{\mathfrak{g}}$ of
# $\mathfrak{g}$ to a weight vector of $\mathfrak{h}$:
#
# $$\begin{equation}
# \mu_{\mathfrak{h}} = P\,\mu_{\mathfrak{g}}, \qquad
# \left. R_\Lambda \right|_{\mathfrak{h}} = \bigoplus_{\lambda}
# c_{\Lambda}^{\lambda}\, R_{\lambda}^{(\mathfrak{h})}.
# \tag{1}
# \end{equation}$$

# %%
import mqtools


rep_27 = mqtools.irrep("E6", "27")

# 1. Inspecting maximal regular and special subalgebras of E6
print("All maximal subalgebras of E6:", mqtools.get_subalgebras("E6"))
print(
    "Regular maximal subalgebras of E6:",
    mqtools.get_subalgebras("E6", include_types="R"),
)
print(
    "Special maximal subalgebras of E6:",
    mqtools.get_subalgebras("E6", include_types="S"),
)
print(
    "Non-semisimple regular subalgebras of E6:",
    mqtools.get_subalgebras("E6", include_types="non-semisimple"),
)

# Compare regular trinification (E6 -> A2+A2+A2) vs. special (E6 -> A2+G2, F4)
p_e6_trin_reg = mqtools.projection_matrix(
    "E6", "A2 + A2 + A2", embedding_type="R"
)
p_e6_a2g2_spec = mqtools.projection_matrix("E6", "A2 + G2", embedding_type="S")
print("E6 -> A2 + A2 + A2 (Regular trinification):\n", p_e6_trin_reg)
print("E6 -> A2 + G2 (Special):\n", p_e6_a2g2_spec)
print(
    "27 under E6 -> A2 + A2 + A2 (R):",
    rep_27.branch_to("A2 + A2 + A2", embedding_type="R").names,
)
print(
    "27 under E6 -> A2 + G2 (S):",
    rep_27.branch_to("A2 + G2", embedding_type="S").names,
)
print(
    "27 under E6 -> F4 (S):",
    rep_27.branch_to("F4", embedding_type="S").names,
)

# Visualize Borel--de Siebenthal deletion of node 4 (a_4 = 3) on E6^(1)
mqtools.plot_dynkin(
    "E6",
    affine=True,
    show_indices=True,
    marks=True,
    removed_nodes=4,
    title="Borel-de Siebenthal Deletion: E6^(1) \\ {alpha_4} -> A2 + A2 + A2",
)

# %%
# 2. Multiple inequivalent embeddings: SO(8) -> SO(7) triality and E7 -> SU(2)
d4_all_b3 = mqtools.projection_matrix("D4", "B3", return_all=True)
print(
    f"Discovered {len(d4_all_b3)} triality-inequivalent "
    f"D4 -> B3 projection matrices."
)
assert len(d4_all_b3) == 3

d4_triplet = [
    mqtools.irrep("D4", (1, 0, 0, 0)),
    mqtools.irrep("D4", (0, 0, 1, 0)),
    mqtools.irrep("D4", (0, 0, 0, 1)),
]
for idx in range(3):
    row_branch = [
        f"{r.name} -> "
        f"{' + '.join(r.branch_to('B3', embedding_index=idx).names)}"
        for r in d4_triplet
    ]
    print(f"D4 -> B3 (embedding_index={idx}): " + " | ".join(row_branch))

# Two inequivalent special embeddings of SU(2) inside E7
e7_56 = mqtools.irrep("E7", "56")
for idx in range(2):
    b_su2 = e7_56.branch_to("A1", embedding_type="S", embedding_index=idx)
    print(f"E7 56 under special A1 (index={idx}): {b_su2.names}")
    assert b_su2.dimension == 56

# %%
# 3. Infinite classical special families: SU(15) -> SU(5) + SU(3)
su15_fund = mqtools.irrep("A14", (1,) + (0,) * 13)
su15_adj = mqtools.irrep("A14", mqtools.adjoint_highest_weight("A14"))
b_15_fund = su15_fund.branch_to("A4 + A2", embedding_type="S")
b_15_adj = su15_adj.branch_to("A4 + A2", embedding_type="S")
print("SU(15) 15 -> SU(5) + SU(3):", b_15_fund, "->", b_15_fund.names)
print("SU(15) 224 -> SU(5) + SU(3):", b_15_adj, "->", b_15_adj.names)
assert b_15_fund.dimension == 15 and b_15_adj.dimension == 224

# %% [markdown]
# ## 2. Non-Maximal Chains, Diagonal Contractions, and Branching Trees
#
# Physical symmetry-breaking patterns frequently traverse several intermediate
# subalgebras, drop abelian $\mathfrak{u}(1)$ factors, or lock identical
# gauge/flavor factors into a diagonal subgroup
# $\mathfrak{h}_{\text{diag}} \subset \mathfrak{h} \oplus \mathfrak{h}$. When
# `target_algebra` is not a single-step maximal subalgebra of `source_algebra`,
# `projection_matrix` and `decompose_irrep` perform a breadth-first search over
# the subalgebra lattice, composing step-wise projection matrices:
#
# $$\begin{equation}
# P_{\mathfrak{g} \to \mathfrak{h}_k} =
# P_{\mathfrak{h}_{k-1} \to \mathfrak{h}_k} \cdots
# P_{\mathfrak{h}_1 \to \mathfrak{h}_2}\, P_{\mathfrak{g} \to \mathfrak{h}_1}.
# \tag{2}
# \end{equation}$$
#
# Multi-step decompositions can also be rendered directly as layered genealogy
# trees via `plot_branching` (or `rep.plot_branching([...])`), tracking how each
# intermediate irreducible representation splits at subsequent symmetry-breaking
# stages.

# %%
# 1. Grand unified chain E6 -> SO(10)+U(1) -> SU(5)+U(1)^2 -> SU(3)+SU(2)+U(1)^3
# Chained directly on RepSum objects or jumped in a single non-maximal call:
chain_step1 = rep_27.branch_to("D5 + U1")
chain_step2 = chain_step1.branch_to("A4 + U1 + U1")
chain_step3 = chain_step2.branch_to("A2 + A1 + U1 + U1 + U1")
print("E6 27 -> SO(10) + U(1):", chain_step1.names)
print("SO(10) + U(1) -> SU(5) + U(1)^2:", chain_step2.names)
assert chain_step3.dimension == 27

# Direct non-maximal semisimple reductions (dropping U(1) or multi-step chains)
e6_to_so10 = rep_27.branch_to("SO(10)")
e6_to_su5 = rep_27.branch_to("SU(5)")
e6_to_su3_su2_spec = rep_27.branch_to("SU(3) + SU(2)")
e6_to_su3_su2_gg = e6_to_su5.branch_to("SU(3) + SU(2)")
print("Direct non-maximal E6 27 -> SO(10):", e6_to_so10.names)
print("Direct non-maximal E6 27 -> SU(5):", e6_to_su5.names)
print(
    "Shortest 2-step E6 27 -> SU(6)+SU(2) -> SU(3)+SU(2):",
    e6_to_su3_su2_spec.names,
)
print(
    "Georgi--Glashow E6 27 -> SU(5) -> SU(3) + SU(2):",
    e6_to_su3_su2_gg.names,
)
assert (
    e6_to_so10.dimension
    == e6_to_su5.dimension
    == e6_to_su3_su2_spec.dimension
    == e6_to_su3_su2_gg.dimension
    == 27
)

# Visualize the full E6 -> SO(10) -> SU(5) -> SU(3) + SU(2) branching tree
rep_27.plot_branching(
    ["SO(10)", "SU(5)", "SU(3) + SU(2)"],
    show_dims=True,
    title=(
        "Grand Unified Branching Tree: "
        "E6 (27) -> SO(10) -> SU(5) -> SU(3)+SU(2)"
    ),
)

# %%
# 2. Distinguishing regular vs. special SU(3) -> SU(2) embeddings
su3_fund = mqtools.irrep("A2", (1, 0))
su3_adj = mqtools.irrep("A2", (1, 1))
print(
    "SU(3) 3 -> SU(2) (Special, 3 -> 3):",
    su3_fund.branch_to("A1", embedding_type="S").names,
)
print(
    "SU(3) 3 -> SU(2) (Regular, 3 -> 2 + 1):",
    su3_fund.branch_to("A1", embedding_type="R").names,
)
print(
    "SU(3) 8 -> SU(2) (Special, 8 -> 3 + 5):",
    su3_adj.branch_to("A1", embedding_type="S").names,
)
print(
    "SU(3) 8 -> SU(2) (Regular, 8 -> 1 + 2 + 2 + 3):",
    su3_adj.branch_to("A1", embedding_type="R").names,
)

# %%
# 3. Diagonal contractions h_diag subset h + h + h across composite algebras
su2_triple = "A1 + A1 + A1"
trifund = mqtools.irrep(su2_triple, ((1,), (1,), (1,)))
diag_pairs = mqtools.projection_matrix(
    su2_triple, "A1 + A1", embedding_type="D", return_all=True
)
print(
    f"Pairwise diagonal contractions A1 + A1 + A1 -> A1 + A1 "
    f"({len(diag_pairs)} ways):"
)
for idx, mat in enumerate(diag_pairs):
    print(f"  Way {idx}: P =\n{mat}")
assert len(diag_pairs) == 3

full_diag = trifund.branch_to("A1")
print(
    "Trifundamental (2, 2, 2) branched to full diagonal SU(2)_diag:",
    full_diag,
    "->",
    full_diag.names,
)
assert full_diag.dimension == 8

# %%
# 4. Uncached high-rank classical special embedding (rank 34 > cache limit 30)
p_a34 = mqtools.projection_matrix("A34", "A6 + A4", embedding_type="S")
a34_fund = mqtools.irrep("A34", (1,) + (0,) * 33)
b_a34 = a34_fund.branch_to("A6 + A4", embedding_type="S")
print("Uncached rank-34 special projection A34 -> A6 + A4 shape:", p_a34.shape)
print("SU(35) 35 -> SU(7) + SU(5):", b_a34, "->", b_a34.names)
assert b_a34.dimension == 35

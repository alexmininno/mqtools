"""Tutorial 09: Subalgebra embeddings and branching rules."""

# %% [markdown]
# # Tutorial 09: Subalgebra Embeddings and Branching Rules
#
# In this tutorial, we examine subalgebra embeddings and branching rules in
# `mqtools`. Whenever a gauge group is partially Higgsed or a flavor symmetry
# is broken along a renormalization group flow, representations of the parent
# Lie algebra $\mathfrak{g}$ (introduced in Tutorial 08) decompose into direct
# sums of irreducible representations of a subalgebra $\mathfrak{h} \subset
# \mathfrak{g}$.
#
# ## 1. Dynkin's Classification of Maximal Subalgebras
#
# In Dynkin's classification, maximal subalgebras $\mathfrak{h} \subset
# \mathfrak{g}$ fall into two classes:
#
# 1. **Regular subalgebras (`type="R"`)**: root subsystems of $\mathfrak{g}$,
#    obtained either by Borel--de Siebenthal deletion of a node with prime Kac
#    mark from the extended diagram $\mathfrak{g}^{(1)}$ (semisimple regular
#    subalgebras of equal rank) or by deleting a node from the finite Dynkin
#    diagram of $\mathfrak{g}$ while keeping the orthogonal $\mathfrak{u}(1)$
#    Cartan generator (non-semisimple Levi subalgebras).
# 2. **Special $S$-subalgebras (`type="S"`)**: embeddings whose simple roots
#    are linear combinations of simple roots of $\mathfrak{g}$ that do not form
#    a closed root subsystem, including sporadic exceptional embeddings and
#    classical tensor, symmetric, and alternating families.
#
# In both cases, an $r_{\mathfrak{h}} \times r_{\mathfrak{g}}$ integer
# projection matrix $P$ maps every weight vector $\mu_{\mathfrak{g}}$ of
# $\mathfrak{g}$ to a weight vector of $\mathfrak{h}$ according to
# $$
# \mu_{\mathfrak{h}} = P\,\mu_{\mathfrak{g}} \, , \qquad
# \left. R_\Lambda \right|_{\mathfrak{h}} = \bigoplus_{\lambda}
# c_{\Lambda}^{\lambda}\, R_{\lambda}^{(\mathfrak{h})} \, .
# \tag{1}
# $$

# %%
import mqtools


rep_27 = mqtools.irrep("E6", "27")
print("All maximal subalgebras of E6 :", mqtools.get_subalgebras("E6"))
print(
    "Regular maximal (type='R')    :",
    mqtools.get_subalgebras("E6", include_types="R"),
)
print(
    "Special maximal (type='S')    :",
    mqtools.get_subalgebras("E6", include_types="S"),
)
print(
    "Non-semisimple Levi           :",
    mqtools.get_subalgebras("E6", include_types="non-semisimple"),
)
rep_27  # noqa: B018

# %% [markdown]
# ## 2. Borel--de Siebenthal Regular vs. Special Embeddings in $\mathfrak{e}_6$
#
# Let us first consider $\mathfrak{e}_6$. Removing the trivalent central node
# $\alpha_4$ (with prime Kac mark $a_4 = 3$) from $\mathfrak{e}_6^{(1)}$ leaves
# the equal-rank regular trinification subalgebra $\mathfrak{a}_2 \oplus
# \mathfrak{a}_2 \oplus \mathfrak{a}_2$, whereas diagram folding and
# non-regular root combinations give the special embeddings $\mathfrak{a}_2
# \oplus \mathfrak{g}_2 \subset \mathfrak{e}_6$ and $\mathfrak{f}_4 \subset
# \mathfrak{e}_6$, under which the fundamental $\mathbf{27}$ decomposes as
# $$
# \begin{aligned}
# \mathbf{27}\big|_{\mathfrak{a}_2^{\oplus 3}} &=
# (\mathbf{1}, \overline{\mathbf{3}}, \overline{\mathbf{3}}) \oplus
# (\overline{\mathbf{3}}, \mathbf{3}, \mathbf{1}) \oplus
# (\mathbf{3}, \mathbf{1}, \mathbf{3}) \, , \\
# \mathbf{27}\big|_{\mathfrak{a}_2 \oplus \mathfrak{g}_2} &=
# (\mathbf{3}, \mathbf{7}) \oplus (\overline{\mathbf{6}}, \mathbf{1}) \, ,
# \quad \mathbf{27}\big|_{\mathfrak{f}_4} = \mathbf{26} \oplus \mathbf{1} \, .
# \end{aligned}
# \tag{2}
# $$

# %%
p_e6_trin_reg = mqtools.projection_matrix(
    "E6", "A2 + A2 + A2", embedding_type="R"
)
p_e6_a2g2_spec = mqtools.projection_matrix("E6", "A2 + G2", embedding_type="S")
b_trin = rep_27.branch_to("A2 + A2 + A2", embedding_type="R")
b_a2g2 = rep_27.branch_to("A2 + G2", embedding_type="S")
b_f4 = rep_27.branch_to("F4", embedding_type="S")

print("P(E6 -> A2^3, R) shape:", p_e6_trin_reg.shape, "| 27 ->", b_trin.names)
print("P(E6 -> A2+G2, S):\n", p_e6_a2g2_spec)
print("27 under E6 -> A2 + G2 (S):", b_a2g2.names)
print("27 under E6 -> F4 (S)     :", b_f4.names)

mqtools.plot_dynkin(
    "E6",
    affine=True,
    show_indices=True,
    marks=True,
    removed_nodes=4,
    title="Borel-de Siebenthal Deletion: E6^(1) \\ {alpha_4} -> A2 + A2 + A2",
)
b_trin  # noqa: B018

# %% [markdown]
# ## 3. Triality Embeddings of $\mathfrak{b}_3 \subset \mathfrak{d}_4$
#
# Whenever $\operatorname{Out}(\mathfrak{g})$ is non-trivial, a given
# subalgebra $\mathfrak{h}$ can admit several embeddings inside $\mathfrak{g}$
# that are not conjugate under inner automorphisms. For $\mathfrak{d}_4 =
# \mathfrak{so}(8)$, $S_3$ triality permutes the vector $\mathbf{8}_v =
# (1, 0, 0, 0)$ and the chiral spinors $\mathbf{8}_s = (0, 0, 1, 0)$ and
# $\mathbf{8}_c = (0, 0, 0, 1)$, producing three inequivalent embeddings of
# $\mathfrak{b}_3 = \mathfrak{so}(7)$ (`return_all=True`). Each embedding keeps
# one member of the triality triplet irreducible as the spinor $\mathbf{8}$
# while splitting the other two into $\mathbf{7} \oplus \mathbf{1}$.

# %%
d4_all_b3 = mqtools.projection_matrix("D4", "B3", return_all=True)
print(f"Found {len(d4_all_b3)} inequivalent D4 -> B3 projection matrices.")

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
    print(f"embedding_index={idx}: " + " | ".join(row_branch))

b_d4_spinor = d4_triplet[0].branch_to("B3", embedding_index=0)
b_d4_spinor  # noqa: B018

# %% [markdown]
# ## 4. Sporadic $\mathfrak{a}_1$ Embeddings and Dynkin Embedding Indices
#
# Inequivalent embeddings $\mathfrak{h} \hookrightarrow \mathfrak{g}$ are
# characterized by their Dynkin embedding index
# $$
# I_{\mathfrak{h} \hookrightarrow \mathfrak{g}}
# = \frac{\sum_\lambda c_\Lambda^\lambda\, l_{\mathfrak{h}}(\lambda)}
# {l_{\mathfrak{g}}(\Lambda)} \, ,
# \tag{3}
# $$
# which is independent of the representation $R_\Lambda$ used to compute it.
# For instance, $\mathfrak{e}_7$ admits two inequivalent maximal special
# $\mathfrak{a}_1$ subalgebras (`embedding_index=0, 1`), whereas
# $\mathfrak{su}(3)$ embeds $\mathfrak{su}(2)$ either as a regular root
# subalgebra ($I = 1$, $\mathbf{3} \to \mathbf{2} \oplus \mathbf{1}$) or
# through the principal symmetric-square embedding ($I = 4$, $\mathbf{3} \to
# \mathbf{3}$ and $\mathbf{8} \to \mathbf{3} \oplus \mathbf{5}$).

# %%
e7_56 = mqtools.irrep("E7", "56")
for idx in range(2):
    b_su2 = e7_56.branch_to("A1", embedding_type="S", embedding_index=idx)
    idx_ratio = int(
        sum(mult * mqtools.index_of("A1", hw) for hw, mult in b_su2.items())
        // e7_56.index
    )
    print(
        f"E7 56 -> A1 (S, index={idx}, I={idx_ratio:3d}): "
        f"{b_su2.names} (dim={b_su2.dimension})"
    )

su3_fund = mqtools.irrep("A2", (1, 0))
su3_adj = mqtools.irrep("A2", (1, 1))
for mode in ("R", "S"):
    bf = su3_fund.branch_to("A1", embedding_type=mode)
    ba = su3_adj.branch_to("A1", embedding_type=mode)
    i_emb = int(sum(m * mqtools.index_of("A1", w) for w, m in bf.items()))
    print(
        f"SU(3) -> SU(2) ({mode}, I={i_emb}): 3 -> {bf.names}, 8 -> {ba.names}"
    )
ba  # noqa: B018

# %% [markdown]
# ## 5. Classical Tensor-Product Special Families
#
# Beyond sporadic exceptional cases, classical Lie algebras admit infinite
# families of maximal $S$-subalgebras induced by tensor-product factorizations
# $\mathbb{C}^{mn} \cong \mathbb{C}^m \otimes \mathbb{C}^n$. Under
# $\mathfrak{su}(mn) \supset \mathfrak{su}(m) \oplus \mathfrak{su}(n)$, the
# fundamental and adjoint representations decompose as
# $$
# (\mathbf{mn})\big|_{\mathfrak{su}(m) \oplus \mathfrak{su}(n)}
# = (\mathbf{m}, \mathbf{n}) \, , \qquad
# \operatorname{adj}(\mathfrak{su}_{mn}) =
# (\operatorname{adj}_{\mathfrak{su}_m}, \mathbf{1}) \oplus
# (\mathbf{1}, \operatorname{adj}_{\mathfrak{su}_n}) \oplus
# (\operatorname{adj}_{\mathfrak{su}_m},
#  \operatorname{adj}_{\mathfrak{su}_n}) \, .
# \tag{4}
# $$

# %%
su15_fund = mqtools.irrep("A14", (1,) + (0,) * 13)
su15_adj = mqtools.irrep("A14", mqtools.adjoint_highest_weight("A14"))
b_15_fund = su15_fund.branch_to("A4 + A2", embedding_type="S")
b_15_adj = su15_adj.branch_to("A4 + A2", embedding_type="S")

print(
    f"SU(15) 15  -> SU(5) + SU(3) (dim {b_15_fund.dimension:3d}): "
    f"{b_15_fund.names}"
)
print(
    f"SU(15) 224 -> SU(5) + SU(3) (dim {b_15_adj.dimension:3d}): "
    f"{b_15_adj.names}"
)
b_15_adj  # noqa: B018

# %% [markdown]
# ## 6. Dynamic High-Rank Classical Special Projections
#
# Pre-tabulated branching tables truncate classical series at moderate rank,
# which becomes a limitation when testing large-$N$ dualities. In `mqtools`,
# `BranchingEngine` constructs classical tensor, symmetric, and alternating
# projection matrices at arbitrary rank: for $\mathfrak{a}_{34} =
# \mathfrak{su}(35) \supset \mathfrak{su}(7) \oplus \mathfrak{su}(5)$ (rank
# $34$, above the rank-$30$ cache), it computes both the $10 \times 34$
# projection matrix and the branching of the antisymmetric tensor
# $\Lambda^2(\mathbf{35}) = \mathbf{595}$ using integer arithmetic.

# %%
p_a34 = mqtools.projection_matrix("A34", "A6 + A4", embedding_type="S")
a34_fund = mqtools.irrep("A34", (1,) + (0,) * 33)
a34_antisym = mqtools.irrep("A34", (0, 1) + (0,) * 32)
b_a34 = a34_fund.branch_to("A6 + A4", embedding_type="S")
b_a34_asym = a34_antisym.branch_to("A6 + A4", embedding_type="S")

print("Projection A34 -> A6 + A4 shape:", p_a34.shape)
print(f"SU(35) 35  -> SU(7)+SU(5) (dim {b_a34.dimension}): {b_a34.names}")
print(
    f"SU(35) 595 -> SU(7)+SU(5) (dim {b_a34_asym.dimension}): "
    f"{b_a34_asym.names}"
)
b_a34_asym  # noqa: B018

# %% [markdown]
# ## 7. Abelian-Preserving Levi Chains in Grand Unified Breaking
#
# We now turn to multi-stage symmetry breaking $\mathfrak{g} \to \mathfrak{h}_1
# \to \dots \to \mathfrak{h}_k$, which composes the step-by-step projection
# matrices as
# $$
# P_{\mathfrak{g} \to \mathfrak{h}_k} =
# P_{\mathfrak{h}_{k-1} \to \mathfrak{h}_k} \cdots
# P_{\mathfrak{h}_1 \to \mathfrak{h}_2}\,
# P_{\mathfrak{g} \to \mathfrak{h}_1} \, ,
# \tag{5}
# $$
# and can be chained in `mqtools` with `.branch_to(...)` on intermediate
# `RepSum` objects. Along the rank-$6$ Levi sequence $\mathfrak{e}_6 \to
# \mathfrak{so}(10) \oplus \mathfrak{u}(1) \to \mathfrak{su}(5) \oplus
# \mathfrak{u}(1)^2 \to \mathfrak{su}(3) \oplus \mathfrak{su}(2) \oplus
# \mathfrak{u}(1)^3$, all three abelian charges are preserved for every
# Standard Model multiplet and singlet inside the $\mathbf{27}$.

# %%
chain_step1 = rep_27.branch_to("D5 + U1")
chain_step2 = chain_step1.branch_to("A4 + U1 + U1")
chain_step3 = chain_step2.branch_to("A2 + A1 + U1 + U1 + U1")

print("Step 1 E6 -> SO(10) + U(1)       :", chain_step1.names)
print("Step 2    -> SU(5) + U(1)^2      :", chain_step2.names)
print(
    f"Step 3    -> SU(3)+SU(2)+U(1)^3  : {len(chain_step3)} multiplets, "
    f"total dim = {chain_step3.dimension}"
)
chain_step3  # noqa: B018

# %% [markdown]
# ## 8. Non-Maximal Semisimple Searches and Path Dependence
#
# When `target_algebra` is not maximal inside `source_algebra`, `branch_to`
# performs a breadth-first search on the subalgebra graph and drops omitted
# $\mathfrak{u}(1)$ factors (for example in $\mathfrak{e}_6 \to
# \mathfrak{so}(10)$ and $\mathfrak{e}_6 \to \mathfrak{su}(5)$). Note that
# inequivalent multi-step chains can connect the same endpoints:
# `rep_27.branch_to("SU(3) + SU(2)")` chooses the shortest two-step path
# $\mathfrak{e}_6 \to \mathfrak{su}(6) \oplus \mathfrak{su}(2) \to
# \mathfrak{su}(3) \oplus \mathfrak{su}(2)$, producing $(\mathbf{6},
# \mathbf{2})$ doublets that differ from the three-step Georgi--Glashow chain
# through $\mathfrak{so}(10) \to \mathfrak{su}(5)$.

# %%
e6_to_so10 = rep_27.branch_to("SO(10)")
e6_to_su5 = rep_27.branch_to("SU(5)")
e6_to_su3_su2_short = rep_27.branch_to("SU(3) + SU(2)")
e6_to_su3_su2_gg = e6_to_su5.branch_to("SU(3) + SU(2)")

print("Direct E6 27 -> SO(10)                  :", e6_to_so10.names)
print("Direct E6 27 -> SU(5)                   :", e6_to_su5.names)
print("Shortest BFS E6 -> SU(6)+SU(2) -> SM    :", e6_to_su3_su2_short.names)
print("Georgi-Glashow E6 -> SU(5) -> SU(3)+SU(2):", e6_to_su3_su2_gg.names)
e6_to_su5  # noqa: B018

# %% [markdown]
# ## 9. Visualizing Multi-Stage Symmetry-Breaking Genealogy Trees
#
# To fix a specific multi-step breaking chain, we can pass an ordered list of
# intermediate subalgebras to `Representation.plot_branching` (or
# `mqtools.plot_branching`). This draws a layered directed graph that tracks
# how each multiplet splits from one breaking stage to the next, while checking
# total dimension conservation at every level.

# %%
gut_chain = ["SO(10)", "SU(5)", "SU(3) + SU(2)"]
print(
    "Genealogy dims along chain:",
    [rep_27.branch_to(stage).dimension for stage in gut_chain],
)
rep_27.plot_branching(
    gut_chain,
    show_dims=True,
    title="Grand Unified Tree: E6 (27) -> SO(10) -> SU(5) -> SU(3) + SU(2)",
)
e6_to_so10  # noqa: B018

# %% [markdown]
# ## 10. Diagonal Contractions of Composite Algebras
#
# Finally, gauging a common subgroup shared by $k$ identical flavor factors
# embeds the diagonal subalgebra $\mathfrak{h}_{\text{diag}} \hookrightarrow
# \mathfrak{h}^{\oplus k}$ (`embedding_type="D"`). Since this embedding sums
# the weight vectors of the contracted factors, restricted representations
# reduce to tensor products on $\mathfrak{h}_{\text{diag}}$, i.e.,
# $$
# \mu_{\mathfrak{h}_{\text{diag}}} = \mu^{(a)} + \mu^{(b)} \, , \qquad
# (\mathbf{2}, \mathbf{2}, \mathbf{2})\big|_{\mathfrak{su}(2)_{\text{diag}}}
# \cong \mathbf{2} \otimes \mathbf{2} \otimes \mathbf{2}
# = \mathbf{4} \oplus \mathbf{2} \oplus \mathbf{2} \, .
# \tag{6}
# $$

# %%
su2_triple = "A1 + A1 + A1"
trifund = mqtools.irrep(su2_triple, ((1,), (1,), (1,)))
diag_pairs = mqtools.projection_matrix(
    su2_triple, "A1 + A1", embedding_type="D", return_all=True
)

print(f"Pairwise contractions A1^3 -> A1^2 ({len(diag_pairs)} ways):")
for idx, mat in enumerate(diag_pairs):
    print(f"  Way {idx}: rows = {mat.tolist()}")

full_diag = trifund.branch_to("A1")
print(
    f"Trifundamental (2,2,2) -> SU(2)_diag (dim {full_diag.dimension}): "
    f"{full_diag.names}"
)
full_diag  # noqa: B018

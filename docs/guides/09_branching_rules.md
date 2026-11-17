# 09. Subalgebra Embeddings & Branching Rules

This guide covers subalgebra classification, weight-space projection matrices, and representation branching rules in `mqtools`, corresponding to [`tutorials/09_subalgebra_embeddings_and_branching_rules.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/09_subalgebra_embeddings_and_branching_rules.py).

---

## 1. Maximal Regular (`"R"`) vs. Special (`"S"`) Subalgebras

Following Dynkin's classification of subalgebras of simple Lie algebras, maximal subalgebras $\mathfrak{h} \subset \mathfrak{g}$ fall into two distinct classes:

1. **Regular Subalgebras (`type="R"`)**: The root system $\Phi(\mathfrak{h})$ is a closed subset of $\Phi(\mathfrak{g})$. Every maximal regular subalgebra is obtained via the **Borel--de Siebenthal algorithm**:
   - **Semisimple maximal regular subalgebras** arise by extending the Dynkin diagram of $\mathfrak{g}$ to its untwisted affine diagram $\mathfrak{g}^{(1)}$ and deleting a single node $i$ whose Kac mark $a_i$ is prime.
   - **Levi subalgebras** with a $\mathfrak{u}(1)$ factor arise by deleting a single node $i$ from the finite Dynkin diagram of $\mathfrak{g}$ with $a_i = 1$.
2. **Special (`"S"`) Subalgebras (`type="S"`)**: Non-regular embeddings where $\Phi(\mathfrak{h})$ is not a subset of $\Phi(\mathfrak{g})$, such as symmetric/antisymmetric tensor embeddings or exceptional special embeddings ($\mathfrak{g}_2 \subset \mathfrak{b}_3$, $\mathfrak{f}_4 \subset \mathfrak{e}_6$, $\mathfrak{a}_1 \oplus \mathfrak{g}_2 \subset \mathfrak{f}_4$).

Use [`get_subalgebras`](../reference/lie_algebras.md#mqtools.get_subalgebras) with `include_details=True` to inspect all cataloged maximal embeddings of a parent algebra:

```python
import mqtools as mq

seen = set()
for entry in mq.get_subalgebras("E6", include_details=True):
    key = (entry["target"], entry["type"])
    if key not in seen:
        seen.add(key)
        print(f"E6 -> {entry['target']:17s} | type = {entry['type']}")
```

```text
E6 -> A1 + A2 + A2 + U1 | type = R
E6 -> A1 + A4 + U1      | type = R
E6 -> A1 + A5           | type = R
E6 -> A2                | type = S
E6 -> A2 + A2 + A2      | type = R
E6 -> A2 + G2           | type = S
E6 -> A5 + U1           | type = R
E6 -> C4                | type = S
E6 -> D5 + U1           | type = R
E6 -> F4                | type = S
E6 -> G2                | type = S
```

![E6 Branching and Borel--de Siebenthal Node Deletion](../assets/images/e6_branching_and_bds_deletion.png)

---

## 2. Weight Projection Matrices & $\mathfrak{d}_4$ Triality

A Lie algebra embedding $\iota : \mathfrak{h} \hookrightarrow \mathfrak{g}$ induces a linear restriction map $P : \mathfrak{t}_{\mathfrak{g}}^* \to \mathfrak{t}_{\mathfrak{h}}^*$ on weight spaces. In terms of Dynkin labels, if $w \in \mathbb{Z}^r$ is a weight of $\mathfrak{g}$, its restriction to $\mathfrak{h}$ (including any $\mathfrak{u}(1)$ charge columns) is $w_{\mathfrak{h}} = P w$.

[`projection_matrix`](../reference/lie_algebras.md#mqtools.projection_matrix) retrieves the exact integer or rational projection matrix $P$. When multiple inequivalent embeddings exist for the same $(\mathfrak{g}, \mathfrak{h})$ pair---such as the three $\mathfrak{b}_3 \subset \mathfrak{d}_4$ embeddings permuted by $\mathfrak{so}(8)$ outer triality---passing `return_all=True` returns every distinct projection matrix:

```python
p_matrices = mq.projection_matrix("D4", "B3", return_all=True)
print(f"Number of inequivalent D4 -> B3 embeddings: {len(p_matrices)}")

for w_8 in [(1, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]:
    rep_8 = mq.irrep("D4", w_8)
    branches = [rep_8.branch_to("B3", rule_index=k).by_name for k in range(len(p_matrices))]
    print(f"D4({rep_8.name:5s}) hw={w_8} -> {branches}")
```

```text
Number of inequivalent D4 -> B3 embeddings: 3
D4(8_{v}) hw=(1, 0, 0, 0) -> [{'7_{v}': 1, '1': 1}, {'8_{s}': 1}, {'8_{s}': 1}]
D4(8_{s}) hw=(0, 0, 1, 0) -> [{'8_{s}': 1}, {'7_{v}': 1, '1': 1}, {'8_{s}': 1}]
D4(8_{c}) hw=(0, 0, 0, 1) -> [{'8_{s}': 1}, {'8_{s}': 1}, {'7_{v}': 1, '1': 1}]
```

Under each of the three $\mathfrak{so}(7) \subset \mathfrak{so}(8)$ embeddings, one of the three $8$-dimensional representations ($\mathbf{8}_v, \mathbf{8}_s, \mathbf{8}_c$) branches as $\mathbf{7} \oplus \mathbf{1}$ while the other two restrict to the $8$-dimensional spinor $\mathbf{8}$.

---

## 3. Single-Step & Multi-Step Branching Chains

Calling [`.branch_to()`](../reference/lie_algebras.md#mqtools.Representation.branch_to) on a [`Representation`](../reference/lie_algebras.md#mqtools.Representation) or [`RepSum`](../reference/lie_algebras.md#mqtools.RepSum) (or calling [`decompose_irrep`](../reference/lie_algebras.md#mqtools.decompose_irrep)) projects the full weight system of $V(\Lambda)$ via $P$ and strips dominant weights of $\mathfrak{h}$ from top to bottom.

Because [`.branch_to()`](../reference/lie_algebras.md#mqtools.RepSum.branch_to) returns a [`RepSum`](../reference/lie_algebras.md#mqtools.RepSum) that also implements `.branch_to()`, you can chain symmetry-breaking cascades in sequence---such as the classic Grand Unified Theory (GUT) chain $\mathfrak{e}_6 \to \mathfrak{so}(10) \oplus \mathfrak{u}(1) \to \mathfrak{su}(5) \oplus \mathfrak{u}(1)^{\oplus 2} \to \mathfrak{su}(3)_C \oplus \mathfrak{su}(2)_L \oplus \mathfrak{u}(1)^{\oplus 3}$:

```python
rep_27 = mq.irrep("E6", "27")

step_so10 = rep_27.branch_to("D5+U1")
step_su5 = step_so10.branch_to("A4+U1+U1")
step_sm = step_su5.branch_to("A2+A1+U1+U1+U1")

print("E6(27) -> D5+U1:")
print(" ", step_so10)
print("D5+U1  -> A4+U1+U1:")
print(" ", step_su5)
print("A4+... -> A2+A1+U1^3 (total dim =", step_sm.dim, "):")
print(" ", step_sm)
```

```text
E6(27) -> D5+U1:
  1*((0, 0, 0, 0, 1), (1,)) + 1*((1, 0, 0, 0, 0), (-2,)) + 1*((0, 0, 0, 0, 0), (4,))
D5+U1  -> A4+U1+U1:
  1*((0, 1, 0, 0), (-1,), (1,)) + 1*((0, 0, 0, 1), (3,), (1,)) + 1*((1, 0, 0, 0), (2,), (-2,)) + 1*((0, 0, 0, 1), (-2,), (-2,)) + 1*((0, 0, 0, 0), (0,), (4,)) + 1*((0, 0, 0, 0), (-5,), (1,))
A4+... -> A2+A1+U1^3 (total dim = 27 ):
  1*((1, 0), (1,), (1,), (-1,), (1,)) + 1*((0, 1), (0,), (2,), (3,), (1,)) + 1*((0, 1), (0,), (2,), (-2,), (-2,)) + 1*((1, 0), (0,), (-2,), (2,), (-2,)) + 1*((0, 1), (0,), (-4,), (-1,), (1,)) + 1*((0, 0), (1,), (3,), (2,), (-2,)) + 1*((0, 0), (1,), (-3,), (3,), (1,)) + 1*((0, 0), (1,), (-3,), (-2,), (-2,)) + 1*((0, 0), (0,), (6,), (-1,), (1,)) + 1*((0, 0), (0,), (0,), (0,), (4,)) + 1*((0, 0), (0,), (0,), (-5,), (1,))
```

To visualize the branching tree of a single-step or multi-step chain, use [`plot_branching`](../reference/lie_algebras.md#mqtools.plot_branching) or `rep.plot_branching(["D5+U1", "A4+U1+U1"])`.

---

## 4. Diagonal Contractions & Parametrized High-Rank Embeddings

When a semisimple algebra contains multiple identical simple factors $\mathfrak{h} \oplus \mathfrak{h}$, passing `embedding_type="D"` selects the diagonal subalgebra $\mathfrak{h}_{\text{diag}} \hookrightarrow \mathfrak{h} \oplus \mathfrak{h}$, whose projection matrix sums the corresponding Dynkin coordinates:

```python
rep_prod = mq.irrep("A2+A2", [1, 0, 1, 0])  # (3, 3) of SU(3) x SU(3)
diag_branch = rep_prod.branch_to("A2", embedding_type="D")
print("(3, 3) -> SU(3)_diag (Dynkin):", diag_branch)
print("(3, 3) -> SU(3)_diag (names): ", diag_branch.by_name)
```

```text
(3, 3) -> SU(3)_diag (Dynkin): 1*(2, 0) + 1*(0, 1)
(3, 3) -> SU(3)_diag (names):  {'6': 1, '\\overline{3}': 1}
```

Beyond fixed low-rank tables, [`BranchingEngine`](../reference/lie_algebras.md#mqtools.BranchingEngine) supports arbitrary-rank regular Borel--de Siebenthal reductions and parametrized special (`"S"`) embeddings (symmetric/antisymmetric powers, tensor products $\mathfrak{su}(m) \oplus \mathfrak{su}(n) \subset \mathfrak{su}(mn)$, and orthogonal/symplectic bilinear embeddings).

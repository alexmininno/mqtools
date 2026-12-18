# 09. Subalgebra Embeddings & Branching Rules

We cover subalgebra embeddings and branching rules in `mqtools`, following [`tutorials/09_subalgebra_embeddings_and_branching_rules.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/09_subalgebra_embeddings_and_branching_rules.py). Each embedding $\mathfrak{h} \subset \mathfrak{g}$ defines an integer or rational projection matrix on weight space (including any $\mathfrak{u}(1)$ charges), which enters both symmetry-breaking chains and Depth-3 flavor symmetry identification whenever an unframed or wreathed quiver leaves fewer than $\mathrm{rank}(\mathfrak{g})$ fugacities manifest.

---

## 1. Regular (`"R"`) and Special (`"S"`) Subalgebras

Subalgebras $\mathfrak{h} \subset \mathfrak{g}$ of a simple Lie algebra over $\mathbb{C}$ split into two classes in Dynkin's classification:

1. **Regular Subalgebras (`type="R"`)**: The root system $\Phi(\mathfrak{h})$ forms a closed subset of $\Phi(\mathfrak{g})$ under root addition. Regular embeddings arise from two diagram operations:
    - **Semisimple Borel--de Siebenthal subalgebras**, obtained by extending the Dynkin diagram of $\mathfrak{g}$ to $\mathfrak{g}^{(1)}$ and deleting one node $i$ of prime Kac mark $a_i$.
    - **Corank-$1$ Levi subalgebras** with a $\mathfrak{u}(1)$ factor, obtained by deleting a node $i \in \{1, \dots, r\}$ from the finite Dynkin diagram of $\mathfrak{g}$. Such a Levi subalgebra is maximal in $\mathfrak{g}$ when $a_i = 1$; `mqtools` records all corank-$1$ Levi deletions $i \in \{1, \dots, r\}$ under `type="R"`, even when $a_i \ge 2$ embeds the Levi subalgebra inside a Borel--de Siebenthal factor.
2. **Special Subalgebras (`type="S"`)**: No choice of Cartan subalgebras realizes $\Phi(\mathfrak{h})$ as a subset of $\Phi(\mathfrak{g})$. Classical examples include symmetric-power, alternating-power, and tensor-product embeddings, while exceptional examples include $\mathfrak{g}_2 \subset \mathfrak{b}_3$ together with $\mathfrak{f}_4 \subset \mathfrak{e}_6$ and $\mathfrak{a}_2 \oplus \mathfrak{g}_2 \subset \mathfrak{e}_6$.

### 1.1 Listing Subalgebras (`get_subalgebras`)

We list the tabulated subalgebras of $\mathfrak{e}_6$ with [`get_subalgebras`](../reference/lie_algebras.md#mqtools.get_subalgebras), where passing `include_details=True` records each target subalgebra together with its `"R"` or `"S"` class.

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

### 1.2 Regular and Special Branching Rules

The keyword `embedding_type` selects which embedding `.branch_to()` uses whenever a pair $(\mathfrak{g}, \mathfrak{h})$ admits both regular and special realizations, defaulting to `"R"`. Let us compare the two $\mathfrak{a}_1$ subalgebras of $\mathfrak{a}_2 = \mathfrak{su}(3)$. The regular root subalgebra $\mathfrak{su}(2) \subset \mathfrak{su}(3)$ decomposes the adjoint representation as $\mathbf{8} \to \mathbf{3} \oplus \mathbf{2} \oplus \mathbf{2} \oplus \mathbf{1}$, whereas the special principal embedding $\mathfrak{so}(3) \subset \mathfrak{su}(3)$ gives $\mathbf{8} \to \mathbf{5} \oplus \mathbf{3}$ without any singlet. Under the regular subalgebra $\mathfrak{a}_2^{\oplus 3} \subset \mathfrak{e}_6$, by contrast, the fundamental representation $\mathbf{27}$ splits into three nine-dimensional bifundamentals, while restricting to the special subalgebra $\mathfrak{f}_4 \subset \mathfrak{e}_6$ gives $\mathbf{26} \oplus \mathbf{1}$.

```python
import mqtools as mq

su3_8 = mq.irrep("A2", [1, 1])
e6_27 = mq.irrep("E6", "27")
print(
    "A2(8) -> A1 (Regular):", su3_8.branch_to("A1", embedding_type="R").by_name
)
print(
    "A2(8) -> A1 (Special):", su3_8.branch_to("A1", embedding_type="S").by_name
)
print(
    "E6(27) -> A2^3 (R):   ",
    e6_27.branch_to("A2 + A2 + A2", embedding_type="R").names,
)
print(
    "E6(27) -> F4   (S):   ", e6_27.branch_to("F4", embedding_type="S").by_name
)
```

```text
A2(8) -> A1 (Regular): {'3': 1, '2': 2, '1': 1}
A2(8) -> A1 (Special): {'5': 1, '3': 1}
E6(27) -> A2^3 (R):    ['(1, \\overline{3}, \\overline{3})', '(\\overline{3}, 3, 1)', '(3, 1, 3)']
E6(27) -> F4   (S):    {'26': 1, '1': 1}
```

![E6 Branching and Borel--de Siebenthal Node Deletion](../assets/images/e6_branching_and_bds_deletion.png)

---

## 2. Weight Projection Matrices & $\mathfrak{d}_4$ Triality

An embedding $\iota : \mathfrak{h} \hookrightarrow \mathfrak{g}$ induces a linear restriction map $P : \mathfrak{t}_{\mathfrak{g}}^* \to \mathfrak{t}_{\mathfrak{h}}^*$ on the dual Cartan subalgebras, sending each weight $w \in \mathbb{Z}^r$ of $\mathfrak{g}$ to

$$
w_{\mathfrak{h}} = P\, w \, , \qquad \left. V(\Lambda) \right|_{\mathfrak{h}} = \bigoplus_{\mu} c_{\Lambda}^{\mu}\, V_{\mathfrak{h}}(\mu) \, . \tag{1}
$$

Here, $w_{\mathfrak{h}}$ retains any $\mathfrak{u}(1)$ charges of $\mathfrak{h}$, and $c_{\Lambda}^{\mu} \in \mathbb{Z}_{\ge 0}$ denotes the multiplicity of $V_{\mathfrak{h}}(\mu)$.

### 2.1 Weight Projection Matrices (`projection_matrix`)

[`projection_matrix`](../reference/lie_algebras.md#mqtools.projection_matrix) returns $P$ in (1), giving $P = (0, 1)$ versus $P = (2, 2)$ on the two $\mathfrak{a}_1 \subset \mathfrak{a}_2$ embeddings and appending the $\mathfrak{u}(1)$ charge row on Levi reductions such as $\mathfrak{d}_5 \to \mathfrak{a}_4 \oplus \mathfrak{u}(1)$.

```python
import mqtools as mq

p_reg = mq.projection_matrix("A2", "A1", embedding_type="R")
p_spec = mq.projection_matrix("A2", "A1", embedding_type="S")
p_levi = mq.projection_matrix("D5", "A4 + U1")
print("A2 -> A1 (R vs S)  :", p_reg.tolist(), "vs", p_spec.tolist())
print("D5 -> A4 + U1 shape:", p_levi.shape, "| U(1) row:", p_levi[-1].tolist())
```

```text
A2 -> A1 (R vs S)  : [[0, 1]] vs [[2, 2]]
D5 -> A4 + U1 shape: (5, 5) | U(1) row: [2, 4, 6, 5, 3]
```

### 2.2 Inequivalent Embeddings & $\mathfrak{so}(8)$ Triality

A pair $(\mathfrak{g}, \mathfrak{h})$ can admit several embeddings that are not conjugate under inner automorphisms. $D_4$ triality provides a familiar example. Because the outer automorphism group $S_3$ of $\mathfrak{so}(8)$ permutes the three outer nodes of the $D_4$ diagram, $\mathfrak{b}_3 \subset \mathfrak{d}_4$ admits three inequivalent $\mathfrak{so}(7)$ embeddings, all returned when `return_all=True`. We select among them with `rule_index` $k \in \{0, 1, 2\}$. Each index $k$ picks one of the eight-dimensional representations $\mathbf{8}_v$ or $\mathbf{8}_{s,c}$ to branch as $\mathbf{7}_v \oplus \mathbf{1}$, while the remaining two restrict to the $\mathfrak{so}(7)$ spinor $\mathbf{8}_s$.

```python
import mqtools as mq

p_matrices = mq.projection_matrix("D4", "B3", return_all=True)
print("Inequivalent D4 -> B3 embeddings:", len(p_matrices))
for w_8 in [(1, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]:
    rep_8 = mq.irrep("D4", w_8)
    branches = [
        rep_8.branch_to("B3", rule_index=k).by_name
        for k in range(len(p_matrices))
    ]
    print(f"D4({rep_8.name:5s}) hw={w_8} -> {branches}")
```

```text
Inequivalent D4 -> B3 embeddings: 3
D4(8_{v}) hw=(1, 0, 0, 0) -> [{'7_{v}': 1, '1': 1}, {'8_{s}': 1}, {'8_{s}': 1}]
D4(8_{s}) hw=(0, 0, 1, 0) -> [{'8_{s}': 1}, {'7_{v}': 1, '1': 1}, {'8_{s}': 1}]
D4(8_{c}) hw=(0, 0, 0, 1) -> [{'8_{s}': 1}, {'8_{s}': 1}, {'7_{v}': 1, '1': 1}]
```

---

## 3. Multi-Step Branching Chains

Along a chain of embeddings $\mathfrak{g} \to \mathfrak{h}_1 \to \dots \to \mathfrak{h}_k$, the weight-restriction matrices compose as

$$
P_{\mathfrak{g} \to \mathfrak{h}_k} = P_{\mathfrak{h}_{k-1} \to \mathfrak{h}_k} \cdots P_{\mathfrak{h}_1 \to \mathfrak{h}_2}\, P_{\mathfrak{g} \to \mathfrak{h}_1} \, . \tag{2}
$$

### 3.1 Sequential Restrictions Along a Subalgebra Chain

Since `.branch_to()` on [`Representation`](../reference/lie_algebras.md#mqtools.Representation) (or [`decompose_irrep`](../reference/lie_algebras.md#mqtools.decompose_irrep)) returns a [`RepSum`](../reference/lie_algebras.md#mqtools.RepSum) that also defines `.branch_to()`, restrictions can be chained step by step without rebuilding intermediate weights by hand. Let us check the chain $\mathfrak{e}_6 \to \mathfrak{d}_5 \oplus \mathfrak{u}(1) \to \mathfrak{a}_4 \oplus \mathfrak{u}(1)^2 \to \mathfrak{a}_2 \oplus \mathfrak{a}_1 \oplus \mathfrak{u}(1)^3$ on $\mathbf{27}$.

```python
import mqtools as mq

rep_27 = mq.irrep("E6", "27")
step_so10 = rep_27.branch_to("D5+U1")
step_su5 = step_so10.branch_to("A4+U1+U1")
step_sm = step_su5.branch_to("A2+A1+U1+U1+U1")
print("E6(27) -> D5+U1:  ", step_so10.names)
print("D5+U1  -> A4+U1^2:", step_su5.names)
print("SM summands & dim:", len(step_sm), "irreps, total dim =", step_sm.dim)
```

```text
E6(27) -> D5+U1:   ['(\\overline{16}_{c}, 1)', '(10_{v}, -2)', '(1, 4)']
D5+U1  -> A4+U1^2: ['(10, -1, 1)', '(\\overline{5}, 3, 1)', '(5, 2, -2)', '(\\overline{5}, -2, -2)', '(1, 0, 4)', '(1, -5, 1)']
SM summands & dim: 11 irreps, total dim = 27
```

### 3.2 Non-Maximal Subalgebras & Branching Trees

When the target subalgebra is non-maximal in $\mathfrak{g}$ or drops $\mathfrak{u}(1)$ charges, `.branch_to()` searches the subalgebra graph and multiplies the intermediate matrices in (2) automatically. The routine [`plot_branching`](../reference/lie_algebras.md#mqtools.plot_branching) (or `rep.plot_branching([...])`) draws the branching tree over all requested stages.

```python
import mqtools as mq

rep_27 = mq.irrep("E6", "27")
to_so10 = rep_27.branch_to("SO(10)")
to_su5 = rep_27.branch_to("SU(5)")
fig = rep_27.plot_branching(["SO(10)", "SU(5)"], show=False, return_fig=True)
print("Direct E6(27) -> SO(10):", to_so10.names)
print("Direct E6(27) -> SU(5): ", to_su5.names, "| plot axes =", len(fig.axes))
```

```text
Direct E6(27) -> SO(10): ['\\overline{16}_{c}', '10_{v}', '1']
Direct E6(27) -> SU(5):  ['10', '\\overline{5}', '5', '1'] | plot axes = 1
```

---

## 4. Diagonal Embeddings & High-Rank Classical Families

### 4.1 Diagonal Subalgebras (`embedding_type="D"`)

Semisimple sums with repeated factors $\mathfrak{h} \oplus \mathfrak{h}$ admit a diagonal embedding $\mathfrak{h}_{\text{diag}} \hookrightarrow \mathfrak{h} \oplus \mathfrak{h}$ selected by `embedding_type="D"`, whose projection matrix sums the weights of the two factors and decomposes $(\mathbf{3}, \mathbf{3}) \to \mathbf{6} \oplus \overline{\mathbf{3}}$ in $\mathfrak{su}(3)_{\text{diag}}$.

```python
import mqtools as mq

rep_prod = mq.irrep("A2+A2", [1, 0, 1, 0])
diag_branch = rep_prod.branch_to("A2", embedding_type="D")
print("(3, 3) -> SU(3)_diag (Dynkin):", diag_branch)
print("(3, 3) -> SU(3)_diag (names): ", diag_branch.by_name)
```

```text
(3, 3) -> SU(3)_diag (Dynkin): 1*(2, 0) + 1*(0, 1)
(3, 3) -> SU(3)_diag (names):  {'6': 1, '\\overline{3}': 1}
```

### 4.2 Classical Tensor Embeddings at Arbitrary Rank

Both `.branch_to()` and [`projection_matrix`](../reference/lie_algebras.md#mqtools.projection_matrix) extend beyond low-rank tables by building Borel--de Siebenthal projections from the affine Cartan matrix together with projection matrices for classical special (`"S"`) families at any rank. Let us consider $\mathfrak{su}(m) \oplus \mathfrak{su}(n) \subset \mathfrak{su}(mn)$. For $(m, n) = (5, 3)$ inside $\mathfrak{a}_{14} = \mathfrak{su}(15)$, the fundamental representation $\mathbf{15}$ restricts to $(\mathbf{5}, \mathbf{3})$, so the product $\mathbf{15} \otimes \overline{\mathbf{15}} = \mathbf{224} \oplus \mathbf{1}$ fixes the branching of the adjoint representation built from [`adjoint_highest_weight`](../reference/lie_algebras.md#mqtools.adjoint_highest_weight). Subtracting the trace singlet, therefore, leaves $(\mathbf{24}, \mathbf{8}) \oplus (\mathbf{24}, \mathbf{1}) \oplus (\mathbf{1}, \mathbf{8})$ and accounts for all $192 + 24 + 8 = 224$ generators of $\mathfrak{su}(15)$.

```python
import mqtools as mq

su15_fund = mq.irrep("A14", (1,) + (0,) * 13)
su15_adj = mq.irrep("A14", mq.adjoint_highest_weight("A14"))
b_fund = su15_fund.branch_to("A4 + A2", embedding_type="S")
b_adj = su15_adj.branch_to("A4 + A2", embedding_type="S")
print("SU(15) 15  -> SU(5) + SU(3):", b_fund.names, "| dim =", b_fund.dim)
print("SU(15) 224 -> SU(5) + SU(3):", b_adj.names, "| dim =", b_adj.dim)
```

```text
SU(15) 15  -> SU(5) + SU(3): ['(5, 3)'] | dim = 15
SU(15) 224 -> SU(5) + SU(3): ['(24, 8)', '(24, 1)', '(1, 8)'] | dim = 224
```

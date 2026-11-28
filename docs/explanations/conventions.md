# Lie Algebra, Dynkin Ordering & Grading Conventions

Computational reproducibility across representation theory, nilpotent orbit geometry, and Hilbert series evaluation requires fixing unambiguous conventions for Cartan matrices, simple-root numbering, Kac marks, and conformal-dimension gradings. This page records the conventions enforced throughout `mqtools`.

---

## 1. Cartan Matrix Normalization

For a simple Lie algebra $\mathfrak{g}$ of rank $r$ with simple roots $\Delta = \{\alpha_1, \dots, \alpha_r\}$ and invariant bilinear form $(\cdot, \cdot)$, the Cartan matrix $A = (A_{ij})_{1 \le i,j \le r}$ is scale-invariant under rescaling $(\cdot, \cdot)$ and is defined in `mqtools` by

$$
A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle = \frac{2(\alpha_i, \alpha_j)}{(\alpha_j, \alpha_j)}, \qquad \alpha_j^\vee = \frac{2\alpha_j}{(\alpha_j, \alpha_j)}. \tag{1}
$$

Two standard bilinear-form normalizations appear across representation and root-system routines:

- **Short-root normalization** $(\alpha_{\text{short}}, \alpha_{\text{short}}) = 2$: used by `RootSpace.D_int` and `casimir_invariant` when constructing the integer-symmetrized weight metric $G = A^{-1} D_{\text{int}}$.
- **Long-root normalization** $(\alpha_{\text{long}}, \alpha_{\text{long}}) = 2$: used by `index_of` (so the integer Dynkin index satisfies $l(\text{adj}) = 2h^\vee$ across all simple series) and by 2D Euclidean root/weight plots (`plot_roots`, `plot_weights`).

Under $(1)$, row $i$ of $A$ encodes the expansion of simple root $\alpha_i$ in the basis of fundamental weights $\varpi_1, \dots, \varpi_r$ as

$$
\alpha_i = \sum_{j=1}^r A_{ij}\,\varpi_j, \qquad \langle \lambda, \alpha_j^\vee \rangle = \lambda_j \quad \text{for } \lambda = \sum_{j=1}^r \lambda_j\,\varpi_j. \tag{2}
$$

For non-simply-laced algebras ($B_n, C_n, F_4, G_2$), the off-diagonal entry $A_{ij} = -m$ ($m \in \{2, 3\}$) appears in the row of the **long** root $\alpha_i$ and the column of the **short** root $\alpha_j$, because $\|\alpha_i\|^2 / \|\alpha_j\|^2 = m$:

- In $B_n = \mathfrak{so}_{2n+1}$ ($n \ge 3$), $\alpha_{n-1}$ is long and $\alpha_n$ is short, so $A_{n-1,n} = -2$ and $A_{n,n-1} = -1$.
- In $C_n = \mathfrak{usp}_{2n}$ ($n \ge 2$), $\alpha_{n-1}$ is short and $\alpha_n$ is long, so $A_{n-1,n} = -1$ and $A_{n,n-1} = -2$.
- In $G_2$ (Bourbaki convention), $\alpha_1$ is short and $\alpha_2$ is long, so $A = \begin{pmatrix} 2 & -1 \\ -3 & 2 \end{pmatrix}$.

---

## 2. Bourbaki vs. Slansky Dynkin Node Ordering

In high-energy physics literature (following Slansky, *Phys. Rept.* **79**, 1981), the simple-root numbering for the exceptional series $E_6, E_7, E_8$ and the orientation of $G_2$ differ by a permutation of Dynkin nodes from the mathematical convention of Bourbaki (*Groupes et algèbres de Lie*, Ch. IV--VI).

`mqtools` supports both conventions via `slansky=False` (the Bourbaki default across `RootSpace`, `Representation`, `BranchingEngine`, and `NilpotentOrbit`) and `slansky=True`:

| Series | Bourbaki Convention (`slansky=False`) | Slansky Convention (`slansky=True`) | Index Pullback $P$ ($w_i^{\text{S}} = w_{P[i]}^{\text{B}}$) |
| :--- | :--- | :--- | :--- |
| $A_n, B_n, C_n, D_n, F_4$ | Standard linear / bifurcated chain | Identical to Bourbaki | Identity |
| $G_2$ | $\alpha_1$ short, $\alpha_2$ long ($A_{12} = -1, A_{21} = -3$) | $\alpha_1$ long, $\alpha_2$ short ($A_{12} = -3, A_{21} = -1$) | $[1, 0]$ (0-indexed) |
| $E_6$ | Backbone $(1, 3, 4, 5, 6)$ with trivalent node $4$ and branch node $2$ | Backbone $(1, 2, 3, 4, 5)$ with trivalent node $3$ and branch node $6$ | $[0, 2, 3, 4, 5, 1]$ (0-indexed) |
| $E_7$ | Backbone $(1, 3, 4, 5, 6, 7)$ with trivalent node $4$ and branch node $2$ | Backbone $(1, 2, 3, 4, 5, 6)$ with trivalent node $3$ and branch node $7$ | $[0, 2, 3, 4, 5, 6, 1]$ (0-indexed) |
| $E_8$ | Backbone $(1, 3, 4, 5, 6, 7, 8)$ with trivalent node $4$ and branch node $2$ | Backbone $(1, 2, 3, 4, 5, 6, 7)$ with trivalent node $3$ and branch node $8$ | $[0, 2, 3, 4, 5, 6, 7, 1]$ (0-indexed) |

You can convert Dynkin weight vectors $\lambda = (\lambda_1, \dots, \lambda_r)$ between the two conventions at any time via `dynkin_bourbaki_to_slansky(algebra, highest_weight)` and `dynkin_slansky_to_bourbaki(algebra, highest_weight)`, or pass `slansky=True` to `RootSpace(algebra, slansky=True)` and `irrep(algebra, spec, slansky=True)`.

---

## 3. Defining Dimension $N$ vs. Cartan Rank $r$ on `QuiverNode`

A quiver node $v \in V(Q)$ carries both a **Cartan rank** (`node.rank`, denoted $r_v$) and a **defining representation dimension** (`node.N`, denoted $N_v$). Their relationship depends on the Lie algebra family:

| Algebra Token | Lie Algebra $\mathfrak{g}$ | Defining Dimension $N$ | Cartan Rank $r$ | Adjoint Dimension $\dim(\mathfrak{g})$ |
| :--- | :--- | :--- | :--- | :--- |
| `"U"` | $\mathfrak{u}(N)$ | $N$ | $N$ | $N^2$ |
| `"SU"` | $\mathfrak{su}(N)$ | $N$ | $N - 1$ | $N^2 - 1$ |
| `"SO"` ($\epsilon = 0$) | $\mathfrak{so}(2r) = D_r$ | $2r$ | $r$ | $r(2r - 1)$ |
| `"SO"` ($\epsilon = 1$) | $\mathfrak{so}(2r+1) = B_r$ | $2r + 1$ | $r$ | $r(2r + 1)$ |
| `"USp"` | $\mathfrak{usp}(2r) = C_r$ | $2r$ | $r$ | $r(2r + 1)$ |
| `"G2"` | $\mathfrak{g}_2$ | $7$ | $2$ | $14$ |
| `"F4"` | $\mathfrak{f}_4$ | $26$ | $4$ | $52$ |
| `"E6"` | $\mathfrak{e}_6$ | $27$ | $6$ | $78$ |
| `"E7"` | $\mathfrak{e}_7$ | $56$ | $7$ | $133$ |
| `"E8"` | $\mathfrak{e}_8$ | $248$ | $8$ | $248$ |

When constructing nodes via string labels such as `"SO(8)"`, `"SO(7)"`, or `"USp(4)"`, the integer inside parentheses specifies the defining dimension $N$ (`node.N = 8, 7, 4`), from which `QuiverNode.from_str` derives `node.rank = 4, 3, 2` and `node.epsilon = 0, 1, 0`. On the other hand, when using Cartan tokens `"D4"`, `"B3"`, or `"C2"`, the trailing integer specifies the Cartan rank $r$.

---

## 4. Kac Marks $a_i$ vs. Dual Kac Comarks $a_i^\vee$ in Affine Quivers

For an untwisted affine Lie algebra $\mathfrak{g}^{(1)}$ with extended Cartan matrix $\tilde{A}_{ij}$ ($i, j \in \{0, 1, \dots, r\}$), the **Kac marks** $a_i$ and **dual Kac comarks** (dual Coxeter labels) $a_i^\vee$ are the coprime positive integer null vectors satisfying

$$
\sum_{j=0}^r \tilde{A}_{ij}\,a_j^\vee = 0, \qquad \sum_{i=0}^r a_i\,\tilde{A}_{ij} = 0, \qquad a_0 = a_0^\vee = 1, \tag{3}
$$

with Coxeter number $h = \sum_{i=0}^r a_i$ and dual Coxeter number $h^\vee = \sum_{i=0}^r a_i^\vee$.

In $3\text{d}\ \mathcal{N}=4$ magnetic quivers, the balance condition on a unitary gauge node $\mathfrak{u}(k_i)$ connected by directed non-simply-laced charges $(q_{ij}, q_{ji}) = (|\tilde{A}_{ij}|, |\tilde{A}_{ji}|)$ reads

$$
e_i = \sum_{j \neq i} |\tilde{A}_{ij}|\,k_j - 2k_i = -\sum_{j=0}^r \tilde{A}_{ij}\,k_j = 0. \tag{4}
$$

Comparing $(3)$ and $(4)$ shows that the gauge ranks $k_i$ of a balanced untwisted affine Dynkin quiver $\mathfrak{g}^{(1)}$ whose Coulomb branch is the minimal nilpotent orbit closure $\overline{\mathcal{O}}_{\min}(\mathfrak{g})$ are given by the **dual Kac comarks** $k_i = a_i^\vee$, so that $\dim_{\mathbb{H}}\mathcal{M}_C(\mathfrak{g}^{(1)}) = \sum_{i=0}^r a_i^\vee - 1 = h^\vee - 1$. Therefore, `AffineDynkinQuivers` and `affine_dynkin_quiver` assign `node.rank = a_i^\vee`:

- For simply-laced $\mathfrak{g} \in \{A_n, D_n, E_6, E_7, E_8\}$, $a_i = a_i^\vee$.
- For $B_n^{(1)}$, the dual comarks are $[1, 1, 2, \dots, 2, 1]$ with $\sum a_i^\vee = 2n - 1 = h^\vee(\mathfrak{so}_{2n+1})$.
- For $C_n^{(1)}$, the dual comarks are $[1, 1, \dots, 1]$ with $\sum a_i^\vee = n + 1 = h^\vee(\mathfrak{usp}_{2n})$.
- For $F_4^{(1)}$, the dual comarks are $[1, 2, 3, 2, 1]$ with $\sum a_i^\vee = 9 = h^\vee(\mathfrak{f}_4)$.
- For $G_2^{(1)}$, `kac_marks("G2", dual=True)` returns $(1, 1, 2)$ in Bourbaki node order $(0, 1, 2)$ ($\alpha_1$ short, $\alpha_2$ long), which appears as $[1, 2, 1]$ along the linear quiver chain $0 - 2 \Rightarrow 1$ in `AffineDynkinQuivers`, with $\sum a_i^\vee = 4 = h^\vee(\mathfrak{g}_2)$.

---

## 5. Hilbert Series Grading Conventions (`double_charge` & `half_integer`)

In a $3\text{d}\ \mathcal{N}=4$ superconformal field theory, the $\mathrm{SU}(2)_C \times \mathrm{SU}(2)_H$ R-symmetry assigns spin $J_C \in \frac{1}{2}\mathbb{Z}_{\ge 0}$ to Coulomb branch chiral primaries (with conformal dimension $\Delta = J_C$) and spin $J_H \in \frac{1}{2}\mathbb{Z}_{\ge 0}$ to Higgs branch chiral primaries (with $\Delta = J_H$). On the Coulomb branch, the conformal dimension of a monopole operator of magnetic flux $\mathbf{m}$ is

$$
\Delta(\mathbf{m}) = -\sum_{\alpha \in \Phi^+(G)} |\alpha(\mathbf{m})| + \frac{1}{2}\sum_{i}\sum_{w \in \mathcal{R}_i} |w(\mathbf{m})|. \tag{5}
$$

Because the root sum is always an integer while the hypermultiplet weight sum carries a prefactor of $\frac{1}{2}$, $\Delta(\mathbf{m})$ is an integer ($\Delta(\mathbf{m}) \in \mathbb{Z}_{\ge 0}$) whenever $\sum_{i,w} |w(\mathbf{m})|$ is even---for instance, in balanced ADE quiver theories, pure orthosymplectic chains with even flavor ranks, and $T_\rho^\sigma[G]$ theories---whereas half-integer dimensions $\Delta(\mathbf{m}) \in \mathbb{Z} + \frac{1}{2}$ arise when odd-charged hypermultiplets are present (such as $\mathrm{SQED}(N_f)$ for odd $N_f$, ugly quivers with $\Delta(\mathbf{m}) = 1/2$ free hypermultiplets, or half-integer shifted magnetic flux cosets).

Two grading conventions and a magnetic-lattice coset switch are supported across `mqtools`:

1. **Conformal dimension grading (`double_charge=False`, default)**:
   The fugacity $t$ grades the conformal dimension $\Delta = J_{C/H}$ as follows:

   $$
   \mathrm{HS}(t) = \sum_{\Delta \ge 0} \dim(\mathcal{H}_\Delta)\,t^\Delta. \tag{6}
   $$

   In this default grading, $\mathfrak{g}_F$ moment-map generators (spin-1 currents on $\mathcal{M}_C$ or meson bilinears $Q\tilde{Q}$ on $\mathcal{M}_H$) appear at linear order $t^1$, while free half-hypermultiplets and odd-flux monopoles with half-integer $\Delta$ appear with fractional powers $t^{1/2}, t^{3/2}, \dots$.
2. **Doubled R-charge grading (`double_charge=True`)**:
   Replacing $t \mapsto t^2$ grades operators by the integer $\mathrm{SU}(2)_{C/H}$ weight $2\Delta = 2J_{C/H} \in \mathbb{Z}_{\ge 0}$, yielding

   $$
   \mathrm{HS}_{\text{doubled}}(t) = \sum_{\Delta \ge 0} \dim(\mathcal{H}_\Delta)\,t^{2\Delta}, \tag{7}
   $$

   so that half-hypermultiplets sit at $t^1$, moment maps sit at $t^2$, and all exponents are integers even when $\Delta \in \mathbb{Z} + \frac{1}{2}$. Notice that `order=k` always truncates at conformal dimension $\Delta \le k$, so setting `double_charge=True` expands up to $t^{2k}$.
3. **Shifted half-integer magnetic flux cosets (`half_integer` in `coulomb_hs`)**:
   The boolean parameter `half_integer` in `coulomb_hs` is distinct from `double_charge`: rather than rescaling the exponent of $t$, `half_integer=True` (default) sums over both the integer magnetic coweight lattice $\mathbf{m} \in \Lambda_w^\vee$ and the shifted half-integer magnetic cosets $\mathbf{m} \in (\mathbb{Z} + \frac{1}{2})^r$ (and $\mathrm{SO}/\mathrm{USp}$ mixed-parity sectors) when all adjacent gauge nodes along the shifted sublattice have congruent parities (`arXiv:2007.04667`). Passing `half_integer=False` restricts the monopole summation to the integer magnetic lattice $\mathbf{m} \in \mathbb{Z}^r$.

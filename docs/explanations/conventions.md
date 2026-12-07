# Lie Algebra, Dynkin Ordering & Grading Conventions

We first fix our notation and conventions in `mqtools`. A consistent choice of root normalizations and Dynkin node labelings is required whenever one compares representation characters or nilpotent-orbit Hilbert series from the monopole formula against external tables in the literature. In the following subsections, we record these conventions from simple root systems up to $3\text{d}\ \mathcal{N}=4$ R-charge fugacities.

---

## 1. Cartan Matrix Normalization

Let us consider a simple Lie algebra $\mathfrak{g}$ of rank $r$ with simple roots $\Delta = \{\alpha_1, \dots, \alpha_r\}$ and Cartan matrix

$$
A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle = \frac{2(\alpha_i, \alpha_j)}{(\alpha_j, \alpha_j)}, \qquad \alpha_j^\vee = \frac{2\alpha_j}{(\alpha_j, \alpha_j)}. \tag{1}
$$

Two standard normalizations of $(\cdot, \cdot)$ enter our root-system routines. Under the short-root convention $(\alpha_{\text{short}}, \alpha_{\text{short}}) = 2$, `RootSpace.D_int` and `casimir_invariant` construct the integer-symmetrized weight metric $G = A^{-1} D_{\text{int}}$ so that inner products on the weight lattice stay rational with minimal denominators. We adopt the long-root normalization $(\alpha_{\text{long}}, \alpha_{\text{long}}) = 2$ elsewhere. Since setting $(\alpha_{\text{long}}, \alpha_{\text{long}}) = 2$ fixes the integer Dynkin index of the adjoint representation to $l(\text{adj}) = 2h^\vee$ for every simple Lie algebra, `index_of` uses this convention to compute embedding indices. The two-dimensional Euclidean root and weight plots (`plot_roots` and `plot_weights`) likewise normalize long roots to squared length $2$ on the Coxeter plane. Both normalizations agree whenever $\mathfrak{g}$ is simply laced.

From $(1)$, row $i$ expands $\alpha_i$ in the fundamental weights $\varpi_1, \dots, \varpi_r$ as

$$
\alpha_i = \sum_{j=1}^r A_{ij}\,\varpi_j, \qquad \langle \lambda, \alpha_j^\vee \rangle = \lambda_j \quad \text{for } \lambda = \sum_{j=1}^r \lambda_j\,\varpi_j. \tag{2}
$$

Let us check the non-simply-laced root systems next. The off-diagonal entry $A_{ij} = -m$ with lace multiplicity $m \in \{2, 3\}$ sits in the row of the long root $\alpha_i$ and the column of the short root $\alpha_j$, since $(1)$ gives $\|\alpha_i\|^2 / \|\alpha_j\|^2 = m$ whenever $\langle \alpha_j, \alpha_i^\vee \rangle = -1$. The orthogonal algebra $B_n = \mathfrak{so}_{2n+1}$ ($n \ge 3$) has a long root $\alpha_{n-1}$ adjacent to a short terminal root $\alpha_n$, which fixes $A_{n-1,n} = -2$ and $A_{n,n-1} = -1$ in the bottom-right block. Those two root lengths swap in the symplectic algebra $C_n = \mathfrak{usp}_{2n}$. For all $n \ge 2$, $\alpha_{n-1}$ is short while the terminal root $\alpha_n$ is long in $C_n$, so that $A_{n-1,n} = -1$ and $A_{n,n-1} = -2$. We use the Bourbaki orientation for the exceptional algebras $G_2$ and $F_4$. In particular, $G_2$ takes $\alpha_1$ short and $\alpha_2$ long with Cartan matrix $A = \begin{pmatrix} 2 & -1 \\ -3 & 2 \end{pmatrix}$, whereas $F_4$ places its two long roots at nodes $1, 2$ and its two short roots at nodes $3, 4$.

---

## 2. Bourbaki vs. Slansky Dynkin Node Ordering

In the high-energy physics literature (*Phys. Rept.* **79**, 1981), the numbering of the simple roots in the exceptional series $E_{6,7,8}$ and the orientation of $G_2$ differ by a node permutation from the Bourbaki convention (*Groupes et algèbres de Lie*, Chapters IV--VI). We support both node orderings in `mqtools` through `slansky`. Keeping the default boolean setting selects Bourbaki root numbering in `RootSpace` and `Representation` (together with the branching and nilpotent-orbit classes), whereas enabling the flag permutes all highest-weight vectors and simple-root indices into the Slansky basis. The table below lists every pullback $P$.

| Series | Bourbaki Convention (`slansky=False`) | Slansky Convention (`slansky=True`) | Index Pullback $P$ ($w_i^{\text{S}} = w_{P[i]}^{\text{B}}$) |
| :--- | :--- | :--- | :--- |
| $A_n, B_n, C_n, D_n, F_4$ | Standard linear / bifurcated chain | Same as Bourbaki | Identity |
| $G_2$ | $\alpha_1$ short, $\alpha_2$ long ($A_{12} = -1, A_{21} = -3$) | $\alpha_1$ long, $\alpha_2$ short ($A_{12} = -3, A_{21} = -1$) | $[1, 0]$ (0-indexed) |
| $E_6$ | Backbone $(1, 3, 4, 5, 6)$ with trivalent node $4$ and branch node $2$ | Backbone $(1, 2, 3, 4, 5)$ with trivalent node $3$ and branch node $6$ | $[0, 2, 3, 4, 5, 1]$ (0-indexed) |
| $E_7$ | Backbone $(1, 3, 4, 5, 6, 7)$ with trivalent node $4$ and branch node $2$ | Backbone $(1, 2, 3, 4, 5, 6)$ with trivalent node $3$ and branch node $7$ | $[0, 2, 3, 4, 5, 6, 1]$ (0-indexed) |
| $E_8$ | Backbone $(1, 3, 4, 5, 6, 7, 8)$ with trivalent node $4$ and branch node $2$ | Backbone $(1, 2, 3, 4, 5, 6, 7)$ with trivalent node $3$ and branch node $8$ | $[0, 2, 3, 4, 5, 6, 7, 1]$ (0-indexed) |

Whenever a highest-weight vector $\lambda = (\lambda_1, \dots, \lambda_r)$ is given in one convention, `dynkin_bourbaki_to_slansky` and `dynkin_slansky_to_bourbaki` map its Dynkin labels to the other basis by applying the pullback $P$. One can also pass `slansky=True` to `irrep` when building representations.

---

## 3. Defining Dimension $N$ vs. Cartan Rank $r$ on `QuiverNode`

Each `QuiverNode` records its Cartan rank $r$ (`node.rank`) and defining dimension $N$ (`node.N`) as listed below.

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

We accept two string notations in `QuiverNode.from_str`. Physics gauge labels with parentheses (such as `"SO(8)"` or `"SO(7)"`) specify the defining dimension $N_v$, from which the parser determines both the Cartan rank $r_v$ and the parity indicator $\epsilon \in \{0, 1\}$. On the other hand, Cartan--Killing tokens such as `"D4"` or `"C2"` record the Cartan rank $r_v$ in their trailing integer.

---

## 4. Kac Marks $a_i$ vs. Dual Kac Comarks $a_i^\vee$ in Affine Quivers

For an untwisted affine Lie algebra $\mathfrak{g}^{(1)}$ with extended Cartan matrix $\tilde{A}_{ij}$ ($i, j \in \{0, 1, \dots, r\}$), the Kac marks $a_i$ and dual Kac comarks (dual Coxeter labels) $a_i^\vee$ are the coprime positive integer null vectors satisfying

$$
\sum_{j=0}^r \tilde{A}_{ij}\,a_j^\vee = 0, \qquad \sum_{i=0}^r a_i\,\tilde{A}_{ij} = 0, \qquad a_0 = a_0^\vee = 1, \tag{3}
$$

where $h = \sum_{i=0}^r a_i$ is the Coxeter number and $h^\vee = \sum_{i=0}^r a_i^\vee$ is the dual Coxeter number. The balance condition on a unitary gauge node $\mathfrak{u}(k_i)$ in a $3\text{d}\ \mathcal{N}=4$ magnetic quiver coupled with directed non-simply-laced charges $(q_{ij}, q_{ji}) = (|\tilde{A}_{ij}|, |\tilde{A}_{ji}|)$ reads

$$
e_i = \sum_{j \neq i} |\tilde{A}_{ij}|\,k_j - 2k_i = -\sum_{j=0}^r \tilde{A}_{ij}\,k_j = 0. \tag{4}
$$

Comparing $(3)$ and $(4)$, we see that a balanced untwisted affine Dynkin quiver $\mathfrak{g}^{(1)}$ whose Coulomb branch reproduces the minimal nilpotent orbit closure $\overline{\mathcal{O}}_{\min}(\mathfrak{g})$ must carry unitary gauge ranks equal to the dual Kac comarks $k_i = a_i^\vee$. Its Coulomb branch after decoupling the overall $\mathrm{U}(1)$ has quaternionic dimension $\dim_{\mathbb{H}}\mathcal{M}_C(\mathfrak{g}^{(1)}) = \sum_{i=0}^r a_i^\vee - 1 = h^\vee - 1$. Both `AffineDynkinQuivers` and `affine_dynkin_quiver` therefore set `node.rank = a_i^\vee` on every affine node. Note that the marks and dual comarks coincide ($a_i = a_i^\vee$) whenever $\mathfrak{g}$ is simply laced. For the classical non-simply-laced affine algebras, $B_n^{(1)}$ has dual comarks $[1, 1, 2, \dots, 2, 1]$ summing to $2n - 1 = h^\vee(\mathfrak{so}_{2n+1})$, whereas $C_n^{(1)}$ has unit comarks $[1, 1, \dots, 1]$ summing to $n + 1 = h^\vee(\mathfrak{usp}_{2n})$. The exceptional affine quiver $F_4^{(1)}$ carries dual comarks $[1, 2, 3, 2, 1]$ with total rank $\sum_{i=0}^4 a_i^\vee = 9 = h^\vee(\mathfrak{f}_4)$. Finally, `kac_marks("G2", dual=True)` returns $(1, 1, 2)$ in Bourbaki node order $(0, 1, 2)$ ($\alpha_1$ short and $\alpha_2$ long), which appears as $[1, 2, 1]$ along the linear quiver chain $0 - 2 \Rightarrow 1$ with $\sum_{i=0}^2 a_i^\vee = 4 = h^\vee(\mathfrak{g}_2)$.

---

## 5. Hilbert Series Grading Conventions (`double_charge` & `half_integer`)

Let us turn to the R-charge conventions for Hilbert series. Chiral primary operators on the Coulomb and Higgs branches of a $3\text{d}\ \mathcal{N}=4$ SCFT carry spins $J_C$ and $J_H$ in $\frac{1}{2}\mathbb{Z}_{\ge 0}$ under $\mathrm{SU}(2)_C \times \mathrm{SU}(2)_H$, and superconformal invariance sets their scaling dimension to $\Delta = J_{C/H}$. The conformal dimension of a bare monopole operator carrying magnetic flux $\mathbf{m}$ on the Coulomb branch reads

$$
\Delta(\mathbf{m}) = -\sum_{\alpha \in \Phi^+(G)} |\alpha(\mathbf{m})| + \frac{1}{2}\sum_{i}\sum_{w \in \mathcal{R}_i} |w(\mathbf{m})|. \tag{5}
$$

Since the vector-multiplet root sum in $(5)$ is always an integer while the hypermultiplet weight sum enters with a factor of $\frac{1}{2}$, $\Delta(\mathbf{m})$ belongs to $\mathbb{Z}_{\ge 0}$ whenever $\sum_{i,w} |w(\mathbf{m})|$ is even. This parity condition holds in balanced ADE quivers and $T_\rho^\sigma[G]$ theories. Half-integer dimensions $\Delta(\mathbf{m}) \in \mathbb{Z} + \frac{1}{2}$ arise instead when odd-charged matter is present, for instance in $\mathrm{SQED}(N_f)$ at odd $N_f$ or in ugly quivers containing decoupled $\Delta = 1/2$ free hypermultiplets. We control the series fugacity and the magnetic summation lattice through two independent flags.

When `double_charge=False`, the standard fugacity $t$ grades conformal dimensions $\Delta = J_{C/H}$ as follows:

$$
\mathrm{HS}(t) = \sum_{\Delta \ge 0} \dim(\mathcal{H}_\Delta)\,t^\Delta. \tag{6}
$$

Here, $\mathfrak{g}_F$ moment-map generators (spin-$1$ currents on $\mathcal{M}_C$ or meson bilinears $Q\tilde{Q}$ on $\mathcal{M}_H$) sit at linear order $t^1$, whereas free half-hypermultiplets and odd-flux monopoles with half-integer $\Delta$ enter with fractional powers $t^{1/2}, t^{3/2}, \dots$. Setting `double_charge=True` replaces $t \mapsto t^2$ and grades the chiral ring by the integer $\mathrm{SU}(2)_{C/H}$ weight $2\Delta = 2J_{C/H} \in \mathbb{Z}_{\ge 0}$, giving

$$
\mathrm{HS}_{\text{doubled}}(t) = \sum_{\Delta \ge 0} \dim(\mathcal{H}_\Delta)\,t^{2\Delta}, \tag{7}
$$

so that half-hypermultiplets appear at $t^1$ and moment-map operators sit at $t^2$, keeping every series exponent integral even when $\Delta \in \mathbb{Z} + \frac{1}{2}$. Note that the truncation bound `order=k` always refers to the physical conformal dimension $\Delta \le k$ and therefore expands $(7)$ up to degree $t^{2k}$. The boolean option `half_integer` in `coulomb_hs` plays an independent role. It leaves the fugacity $t$ unchanged. Instead, keeping `half_integer=True` sums over both the integer magnetic coweight lattice $\mathbf{m} \in \Lambda_w^\vee$ and the shifted half-integer magnetic cosets $\mathbf{m} \in (\mathbb{Z} + \frac{1}{2})^r$ (together with $\mathrm{SO}/\mathrm{USp}$ mixed-parity sectors) whenever adjacent gauge nodes along the shifted sublattice carry congruent parities (arXiv:2007.04667). We set `half_integer=False` whenever we want to restrict the monopole sum to $\mathbf{m} \in \mathbb{Z}^r$.

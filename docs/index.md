# MQTools: Magnetic Quiver Tools

<div style="display: flex; justify-content: center; gap: 2rem; margin: 1.5rem 0;">
  <a href="https://arxiv.org/abs/2612.27352" class="fancy-link">arXiv: 2612.27352 [hep-th]</a>
  <a href="https://github.com/alexmininno/mqtools" class="fancy-link">GitHub: MQTools</a>
  <a href="https://pypi.org/project/mqtools/" class="fancy-link">PyPI: mqtools</a>
</div>

`mqtools` analyzes $3\text{d}\ \mathcal{N}=4$ quiver gauge theories and magnetic quivers in Python, focusing on their vacuum moduli spaces. Since the Higgs branch of a strongly coupled theory $\mathcal{T}$ in $d \geq 3$ often coincides with the Coulomb branch $\mathcal{M}_C(Q)$ of a magnetic quiver $Q$, Lagrangian monopole sums determine non-Lagrangian chiral rings. We treat the Higgs branch $\mathcal{M}_H(Q)$ of $Q$ on the same footing. For any quiver $Q$, the package computes refined and unrefined Hilbert series through the monopole formula on $\mathcal{M}_C(Q)$ or Molien--Weyl residues on $\mathcal{M}_H(Q)$, including discrete wreathing under subgroups $\Gamma \subseteq \mathrm{Aut}(Q)$ of the automorphism group. Here, plethystic logarithms isolate the chiral-ring generators and syzygies. Character decompositions, in particular, identify the global symmetry algebra $\mathfrak{g}_F$ and form Highest Weight Generating Functions (HWGs), while Padé rational reconstruction recovers closed-form palindromic fractions from finite truncations. Symplectic singularities further stratify each cone into partially ordered leaves. Using Kraft--Procesi quiver subtraction and Fayet--Iliopoulos deformations, one constructs the Hasse diagram of phase transitions and matches each slice against classical partitions or Bala--Carter nilpotent orbits.

Every public symbol lives at the package root (`import mqtools as mq`), where v0.8.0 exports 240 top-level entries (50 domain classes plus `MqtoolsWarning`, together with 185 functions and 4 constants). The machine-readable index `docs/llms.txt` lists all 240 top-level signatures and class methods.

---

## 1. Quick-Start Examples

### 1.1 $T[\mathrm{SU}(3)]$ Mirror Symmetry & Plethystic Generators

Let us start with the linear quiver $T[\mathrm{SU}(3)] = [3]-(2)-(1)$. Since this theory (with gauge group $\mathrm{U}(1) \times \mathrm{U}(2)$ and flavor symmetry $\mathrm{SU}(3)$) is self-mirror, both $\mathcal{M}_C$ and $\mathcal{M}_H$ coincide with $\overline{\mathcal{O}}_{[3]} \subset \mathfrak{sl}_3^*$.

![T[SU(3)] Quiver](assets/images/tsu3_quiver.png)

```python
import mqtools as mq


q = mq.t_su(3)
hs_cb = mq.hilbert_series_coulomb_branch(q, order=4)
hs_hb = mq.hilbert_series_higgs_branch(q, order=4)
print(q)
print("Coulomb HS:", hs_cb.expr)
print("PL(CB):    ", mq.pl(hs_cb, order=4).expr)
print("Mirror match:", hs_cb == hs_hb)
```

```text
(1) - (2) - [U(3)]
dim_CB = 3 | dim_HB = 3 | balance = Good (excess: {0:0, 1:0})
Coulomb HS: 286*t**4 + 111*t**3 + 35*t**2 + 8*t + 1
PL(CB):     -t**3 - t**2 + 8*t
Mirror match: True
```

Here, the unrefined Hilbert series matches on both branches up to $\mathcal{O}(t^4)$. The plethystic logarithm $\mathrm{PL}[\mathrm{HS}(t)] = 8t - t^2 - t^3 + \mathcal{O}(t^5)$, in particular, isolates $8$ chiral-ring generators at conformal dimension $\Delta = 1$ transforming in the adjoint representation $\mathbf{8}$ of $\mathfrak{su}_3$. Two negative syzygy terms enter the expansion at orders $t^2$ and $t^3$ with unit multiplicity. The Casimir relations $\mathrm{Tr}(M^2) = 0$ and $\mathrm{Tr}(M^3) = 0$ vanish on the $\mathfrak{sl}_3^*$ moment map $M$, cutting out the nilpotent cone $\mathcal{N}(\mathfrak{sl}_3)$ of quaternionic dimension three and confirming the self-mirror isomorphism on the nose.

### 1.2 Global Symmetry Identification & Highest Weight Generating Functions

We next refine $\mathcal{M}_C$ by its topological $\mathrm{U}(1)_J^2$ fugacities $(z_0, z_1)$ to test infrared symmetry enhancement. From the refined expansion, `identify_algebra` recovers the enhanced $\mathfrak{su}_3 = A_2$ global symmetry algebra and `to_hwg` forms the Highest Weight Generating Function, where symmetric powers $\mathrm{Sym}^k(\mathbf{8})$ restricted to $\overline{\mathcal{O}}_{[3]}$ project onto $[k, k]$ at leading Dynkin label. The closed-form HWG therefore reduces to the geometric series $\mathrm{PE}[m_1 m_2 t] = (1 - m_1 m_2 t)^{-1}$.

```python
import mqtools as mq


q = mq.t_su(3)
hs_ref = q.coulomb_hs(order=2, refined=True)
match = hs_ref.identify_algebra(nodes=q)
print("Global algebra:", match.algebra, "| HWG:", match.to_hwg())
```

```text
Global algebra: A2 | HWG: 1 + m1_1*m1_2*t + (m1_1**2*m1_2**2 + m1_1*m1_2)*t**2
```

### 1.3 Exceptional Nilpotent Orbit Stratification & Hasse Diagrams

Let us finally consider the untwisted affine $E_6^{(1)}$ quiver. Kraft--Procesi subtraction with `hasse_diagram` gives the two-leaf Hasse diagram of $\overline{\mathcal{O}}_{\min}(\mathfrak{e}_6)$ (Bala--Carter label $A_1$, $\dim_{\mathbb{H}} = 11$).

```python
import mqtools as mq


q_e6 = mq.affine_dynkin_quiver("E6")
hd = q_e6.hasse_diagram()
orb = hd.identify_nilpotent_orbit("E6")[0]
print(
    "Hasse leaves:",
    len(hd),
    "| Orbit:",
    orb.label,
    "| dim_H:",
    orb.quaternionic_dim,
)
```

```text
Hasse leaves: 2 | Orbit: A1 | dim_H: 11
```

---

## 2. Package Architecture

The modules of `mqtools` are grouped into seven main areas, summarized in the table below.

| Domain | Core Abstractions | Mathematical & Physical Scope |
| :--- | :--- | :--- |
| **Core Quivers & Topology** | `Quiver`, `QuiverNode`, `EdgeList`, `SymmetryGroup`, `SubgroupList` | Multigraph representation of unitary, special unitary, orthosymplectic, and exceptional gauge and flavor nodes; Gaiotto--Witten node excess $e_i$; Weisfeiler--Lehman isomorphism hashing; VF2 graph automorphisms and subgroup lattices; Matplotlib and TikZ output. |
| **Hilbert Series & Plethystics** | `SeriesResult`, `hilbert_series`, `pe`, `pl`, `resum_hilbert_series` | Numba-compiled computation of the monopole formula on $\mathcal{M}_C(Q)$ with cut-vertex tree factorization and flat-slab dynamic programming; Molien--Weyl residue integration on $\mathcal{M}_H(Q)$; plethystic exponential $\mathrm{PE}$, plethystic logarithm $\mathrm{PL}$, and Padé rational resummation. |
| **Gauging & Discrete Wreathing** | `integrate_series`, `haar_measure`, `hilbert_series_coulomb_branch_wreathed`, `hilbert_series_higgs_branch_wreathed` | Weyl character integration with Haar measure factors over classical and exceptional groups; wreathing of $Q$ by permutation subgroups $\Gamma \subseteq \mathrm{Aut}(Q)$ on both Coulomb and Higgs branches. |
| **Lie Algebras & Branching** | `RootSpace`, `Representation`, `RepSum`, `BranchingEngine`, `AlgebraMatch`, `KacAutomorphism`, `AffineDiagramHomomorphism` | Cartan matrices, root and weight lattices in Bourbaki and Slansky bases, Freudenthal weight multiplicities, Brauer--Klimyk tensor decompositions, regular and special maximal subalgebra branching rules, twisted affine Kac coordinates, and Carter's Chevalley lift. |
| **Global Forms & Anomalies** | `LieGroupCenter`, `GlobalLieGroup`, `LiftingObstruction`, `center_of`, `lie_group`, `global_forms`, `lifting_obstruction` | Center groups $Z(\widetilde{G})$ from the Smith normal form, weight lattice conditions on $G = \widetilde{G}/Z_{\text{quot}}$, and Stiefel--Whitney discrete 't Hooft anomaly lifting obstructions. |
| **Nilpotent Orbits & $T_\rho^\sigma[G]$** | `NilpotentOrbit`, `nilpotent_orbits`, `t_rho_sigma`, `spaltenstein_dual` | Bala--Carter and partition classifications of nilpotent orbits $\mathcal{O}_\lambda \subset \mathfrak{g}$, Lusztig--Spaltenstein duality, and Hanany--Witten linear and star-shaped $T_\rho^\sigma[G]$ magnetic quivers for Variant (I) (`O+`) and Variant (II) (`SO`) global forms. |
| **Quiver Subtractions & Diagrams** | `QuiverSubtraction`, `QuiverDeformer`, `ClassicalQuotientSubtraction`, `OrthosymplecticQuotientSubtraction`, `HasseDiagram`, `DeformerDiagram`, `DatabaseGraph`, `QuiverDatabase` | Kraft--Procesi affine slice subtractions, Fayet--Iliopoulos (FI) deformations, unitary and orthosymplectic quotient subtractions, Hasse diagram construction, spine extraction, parallel breadth-first database generation, and `.mqdb` serialization. |

---

## 3. Documentation Roadmap

The documentation comprises four parts covering environment setup, the symbol-by-symbol references, algebraic and physical conventions, and nineteen worked guides.

### 3.1 Getting Started

- [Installation](getting_started/installation.md): Installing `mqtools` into a working directory or virtual environment from PyPI or GitHub (`pip` or `uv`). Editable repository clones support IPython kernel registration together with running the `tests/` suite and local documentation builds.
- [Configuration & Display](getting_started/configuration.md): Root-level imports and positive fugacities (`symbols`). Here, we also cover MathJax display methods and `MqtoolsWarning` filters.

### 3.2 References

- [Quiver Class](reference/quiver.md): Constructors and factory classmethods on `Quiver`. Each entry gives a verified signature and runnable example for balance checks, Hilbert series, subtractions, Hasse diagrams, and figure output.
- [SeriesResult Class](reference/series_result.md): Indexing and unrefinement on `SeriesResult`, followed by plethystic operators, Padé rational fractions, symmetry identification, HWG conversion, and Weyl integration.
- [Core Quivers, Topology & Plotting](reference/core.md): `QuiverNode`, `EdgeList`, and `CoreQuiver`. From node-balance and automorphism helpers to Matplotlib or TikZ plots and `.mqdb` archives, every top-level core symbol is documented with stdout.
- [Hilbert Series, Plethystics & Integration](reference/hilbert_series.md): `PolySeries` and `ResPoly` series classes. Here, we list signatures for Coulomb, Higgs, and wreathed Hilbert series together with monopole building blocks and Weyl or Molien integrals.
- [Lie Algebras, Representations & Global Groups](reference/lie_algebras.md): `RootSpace`, `Representation`, and `BranchingEngine`, together with Kac automorphisms (`KacAutomorphism`), global compact forms (`GlobalLieGroup`), and Stiefel--Whitney `LiftingObstruction` classes.
- [Nilpotent Orbits & $T_\rho^\sigma[G]$](reference/nilpotent_orbits.md): `NilpotentOrbit` and `EXCEPTIONAL_ORBITS`. Partition combinatorics and Lusztig--Spaltenstein duality accompany the $T_\rho^\sigma[G]$ builders.
- [Quiver Subtractions, Deformations & Quotients](reference/deformations.md): `QuiverSubtraction` and `QuiverDeformer` classes. Unitary, classical, and orthosymplectic quotient subtraction engines appear with their match containers (`SubtractionMatchList`).
- [Hasse & Deformation Diagrams](reference/diagrams.md): `BaseDiagram`, `HasseDiagram`, and `DeformerDiagram` classes, paired with `hasse_diagram`, `deformer_diagram`, and `interactive_spine_plot`.
- [Catalogs, Star Mergers & Database Generation](reference/generation.md): Dynkin and quotient quiver templates (`AffineDynkinQuivers`, `TRhoSigmaMerger`). For large graph scans, `StarQuiverDatabase`, `DiskQueue`, and `run_bfs_pipeline` coordinate parallel database generation.
- [LLM API Cheatsheet](llms.txt): Machine-readable index of all 240 public top-level `mqtools` symbols (51 classes, 185 functions, and 4 constants) together with every public method on the 50 domain classes.

### 3.3 Explanations

- [Lie Algebra & Grading Conventions](explanations/conventions.md): Bourbaki versus Slansky Dynkin node numbering and Cartan matrices, together with Kac comarks and `double_charge` R-charge grading.
- [3d $\mathcal{N}=4$ Moduli Spaces & Magnetic Quivers](explanations/physics_background.md): Hyperkähler cones and Gaiotto--Witten balance classes. Starting from the monopole formula and Molien--Weyl integrals, we review discrete wreathing, quiver subtraction, and FI deformations.

### 3.4 Guides

- [1. Quiver Construction & Manipulation](guides/01_quiver_construction.md): Building `Quiver` graphs from string chains or $T_\rho^\sigma[G]$ templates, attaching higher-rank matter or hyperedges, and generating TikZ code.
- [2. Topology, Balance & Automorphisms](guides/02_topology_and_symmetries.md): Node excesses $e_i$ and quaternionic dimensions $\dim_{\mathbb{H}}\mathcal{M}_C$ and $\dim_{\mathbb{H}}\mathcal{M}_H$. Using Weisfeiler--Lehman hashes and VF2 matching, one extracts the full automorphism subgroup lattice $\mathrm{Aut}(Q)$.
- [3. Hilbert Series & `SeriesResult` Calculations](guides/03_hilbert_series.md): Coulomb and Higgs branch Hilbert series with topological or flavor fugacity refinement and half-integer charges. Here, `decoupling_node` quotients out the overall $\mathrm{U}(1)$ factor on unframed quivers.
- [4. Plethystic Calculus & Rational Resummation](guides/04_plethystics.md): Bosonic and fermionic plethystic operators (`pe`, `pl`). When a chiral ring is palindromic or a complete intersection, `resum_hilbert_series` reconstructs its closed-form rational Padé fraction from a truncated series.
- [5. Monopole Building Blocks & Cut-Vertex Decomposition](guides/05_monopole_building_blocks.md): Weyl-ordered GNO flux chambers and residual Casimir prefactors. On tree-like quivers, cut-vertex factorization splits the monopole sum over articulated subbranches.
- [6. Gauging, Haar Measures & Weyl Integration](guides/06_gauging_and_integration.md): Reduced Weyl Haar measures. By integrating flavor characters over classical or exceptional groups, we gauge continuous flavor nodes and form McKay ADE Kleinian singularities $\mathbb{C}^2/\Gamma$ with symmetric or alternating projections.
- [7. Wreathing & Discrete Quotients](guides/07_wreathing.md): Discrete-wreathed Hilbert series on $\mathcal{M}_C$ and $\mathcal{M}_H$ over subgroup lattices $\Gamma \subseteq \mathrm{Aut}(Q)$, tracking outer-automorphism symmetry folding $D_4 \to B_3 \to G_2$.
- [8. Lie Algebras, Root Systems & Representations](guides/08_lie_algebras_and_reps.md): `RootSpace` and `Representation` objects in Bourbaki or Slansky bases. Freudenthal weight multiplicities combine with Brauer--Klimyk decompositions (`RepSum`) for tensor products.
- [9. Subalgebras, Branching Rules & Characters](guides/09_branching_rules.md): Borel--de Siebenthal regular and Dynkin special subalgebras. Using weight projection matrices, we follow $\mathfrak{d}_4$ triality maps and multi-step branching chains.
- [10. Global Symmetries, Characters & HWGs](guides/10_global_symmetries_and_hwg.md): Four-depth infrared symmetry detection (`identify_algebra`) and character decompositions. From an `AlgebraMatch`, fugacity rewritings produce Highest Weight Generating Functions.
- [11. Nilpotent Orbits & $T_\rho^\sigma[G]$ Theories](guides/11_nilpotent_orbits.md): Classical partition and exceptional Bala--Carter nilpotent orbit catalogs. Here, very-even $D_n$ spinor splitting pairs with Lusztig--Spaltenstein duality and $T_\rho^\sigma[G]$ linear quivers.
- [12. Quiver Subtractions, FI Deformations & Quotients](guides/12_quiver_subtractions.md): Kraft--Procesi affine slice subtractions and Fayet--Iliopoulos deformations. Unitary and orthosymplectic hyperkähler quotient rules extend these transitions beyond minimal nilpotent slices.
- [13. Hasse Diagrams, Spines & Visualization](guides/13_hasse_diagrams.md): Symplectic-leaf Hasse diagrams (`HasseDiagram`) and deformation DAGs (`DeformerDiagram`). In particular, spine extraction isolates maximal subdiagram chains on quotient-enriched graphs.
- [14. Twisted Affine Algebras & Kac Automorphisms](guides/14_twisted_affine_algebras.md): Twisted affine Kac--Moody algebras $\mathfrak{g}^{(\ell)}$, finite-order Kac coordinate classifications, and Carter's Chevalley lift.
- [15. Global Lie Groups, Centers & Discrete Anomalies](guides/15_global_lie_groups.md): Universal-cover centers $Z(\widetilde{G})$ from the Smith normal form. Weight-lattice selection rules on $G = \widetilde{G}/Z_{\text{quot}}$ determine Stiefel--Whitney lifting obstructions.
- [16. Exotic Gauge Groups & Generalized Matter](guides/16_exotic_gauge_groups.md): Orthogonal and Pin global gauge forms ($\mathrm{Spin}, \mathrm{O}^\pm, \mathrm{Pin}^\pm$). Beyond classical nodes, this guide treats exceptional gauge groups ($G_2, F_4, E_{6,7,8}$) together with `@adj/@asym/@sym/@det` matter and multi-node hyperedges.
- [17. Catalogs, Star Mergers & Parallel Generation](guides/17_catalogs_and_star_mergers.md): Star-shaped $T_\rho[\mathrm{SU}(N)]$ mergers and Class $\mathcal{S}$ catalogs. Out-of-core disk queues support parallel breadth-first deformation searches over connected multigraphs.
- [18. Parallel Hilbert Series Computations & Checks](guides/18_parallel_hilbert_series.md): Multi-threaded (`num_cpus > 1`) monopole evaluation. When `num_cpus` exceeds unity, dynamic-programming transfer matrices and depth-first branch sums parallelize both topological refinement and discrete wreathing.
- [19. Universal `.mqdb` Serialization & `QuiverDatabase`](guides/19_database_io_and_serialization.md): Compressed binary `.mqdb` archives preserving `hs_kwargs` on Coulomb, Higgs, and wreathed series, with `QuiverDatabase` conversions to `.json`, `.csv`, `.pkl`, or `pandas.DataFrame`.

---

## 4. Citing MQTools

If you use `mqtools` in your work, please cite the companion paper (`arXiv:2612.27352`) together with the software repository using the BibTeX records below.

```bibtex
@article{Mininno:2026lnc,
    author = "Mininno, Alessandro",
    title = "{MQTools: A Python module for 3d $\mathcal{N}=4$ Superconformal Field Theories}",
    eprint = "2612.27352",
    archivePrefix = "arXiv",
    primaryClass = "hep-th",
    month = "12",
    year = "2026"
}

@misc{Mininno:2026mqtools,
    author       = "Mininno, Alessandro",
    title        = "{MQTools: Magnetic Quiver Tools}",
    year         = "2026",
    howpublished = "\url{https://github.com/alexmininno/mqtools}",
    note         = "Version 0.8.0, documentation at \url{https://www.amininno.com/mqtools/}"
}
```

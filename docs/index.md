# MQTools: Magnetic Quiver Tools

<div style="display: flex; justify-content: center; gap: 2rem; margin: 1.5rem 0;">
  <a href="https://arxiv.org/abs/2612.27352" class="fancy-link">arXiv: 2612.27352 [hep-th]</a>
  <a href="https://github.com/alexmininno/mqtools" class="fancy-link">GitHub: MQTools</a>
  <a href="https://pypi.org/project/mqtools/" class="fancy-link">PyPI: mqtools</a>
</div>

`mqtools` is a Python package for the study of three-dimensional $\mathcal{N}=4$ quiver gauge theories and their vacuum moduli spaces. When the Higgs branch of an eight-supercharge theory $\mathcal{T}$ in $d \ge 3$ dimensions admits a magnetic quiver $Q$ satisfying $\mathcal{M}_H(\mathcal{T}) \cong \mathcal{M}_C(Q)$, one can analyze its chiral ring from the Coulomb branch of $Q$. Framed and unframed quivers admit classical and exceptional nodes. For any quiver $Q$ (or multi-cone `QuiverUnion` evaluated by inclusion-exclusion over cone intersections), we compute refined and unrefined Hilbert series from the monopole formula on $\mathcal{M}_C(Q)$ or the Molien--Weyl contour integral on $\mathcal{M}_H(Q)$, including discrete wreathing by subgroups $\Gamma \subseteq \mathrm{Aut}(Q)$. Here, plethystic logarithms isolate the chiral-ring generators and relations, while character decompositions identify the flavor algebra $\mathfrak{g}_F$ and build Highest Weight Generating (HWG) functions.

Symplectic-leaf Hasse diagrams are constructed through Kraft--Procesi subtraction (as well as decorated or Higgs-branch subtraction), or without rebalancing vertices through unitary and orthosymplectic decay and fission. Fayet--Iliopoulos (FI) deformations instead trace Higgs-branch-preserving RG flows. One can also form hyperkähler quotients at multiple junctions or by product groups. In addition, `mqtools` glues external balanced legs by chain or cyclic quiver polymerization and compares moduli-space posets against FJLS and Kraft--Procesi transverse slices on nilpotent-orbit closures.

All 286 public symbols in `v1.0.0b1` (62 classes—comprising 61 domain classes together with `MqtoolsWarning`—plus 220 functions and 4 constants) are available at the top level through `import mqtools as mq`. Their call signatures and class methods are listed in `docs/llms.txt`.

---

## 1. Quick-Start Examples

### 1.1 $T[\mathrm{SU}(3)]$ Mirror Symmetry & Plethystic Generators

Let us start with the self-mirror quiver $T[\mathrm{SU}(3)] = (1)-(2)-[\mathrm{U}(3)]$. Since this $\mathrm{U}(1) \times \mathrm{U}(2)$ gauge theory with $\mathrm{SU}(3)$ flavor symmetry is invariant under 3d mirror symmetry, both $\mathcal{M}_C$ and $\mathcal{M}_H$ coincide with the principal nilpotent orbit closure $\overline{\mathcal{O}}_{[3]} \subset \mathfrak{sl}_3^*$.

![T(SU(3)) Quiver](assets/images/tsu3_quiver.png)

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

Both branches give the same unrefined Hilbert series up to $\mathcal{O}(t^4)$. In the plethystic logarithm $\mathrm{PL}[\mathrm{HS}(t)] = 8t - t^2 - t^3 + \mathcal{O}(t^5)$, the linear term $8t$ counts the $8$ moment-map generators at $\Delta = 1$ in the adjoint representation of $\mathfrak{su}(3)$. Meanwhile, the negative terms $-t^2 - t^3$ record the quadratic and cubic Casimir relations $\mathrm{Tr}(M^2) = \mathrm{Tr}(M^3) = 0$ that cut out the nilpotent cone $\mathcal{N}(\mathfrak{sl}_3)$.

### 1.2 Global Symmetry Identification & Highest Weight Generating Functions

We next refine the monopole sum on $\mathcal{M}_C$ by the topological fugacities $(z_0, z_1)$ of $\mathrm{U}(1)_J^2$. From the refined expansion up to $t^2$, `identify_algebra` detects the enhanced $A_2 = \mathfrak{su}(3)$ symmetry and `match.to_hwg()` rewrites the characters in highest-weight fugacities, matching the first two orders of $\mathrm{PE}[m_1 m_2 t + m_1 m_2 t^2]$ on $\overline{\mathcal{O}}_{[3]}$.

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

Let us also consider the untwisted affine quiver $E_6^{(1)}$. Applying Kraft--Procesi quiver subtraction with `hasse_diagram` gives the two-leaf Hasse diagram of the minimal nilpotent orbit closure $\overline{\mathcal{O}}_{\min}(\mathfrak{e}_6)$, which carries Bala--Carter label $A_1$ and $\dim_{\mathbb{H}} = 11$.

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

## 2. Overview of Modules

The modules of `mqtools` are grouped into seven areas, summarized in the table below.

| Domain | Main Classes & Functions | Mathematical & Physical Scope |
| :--- | :--- | :--- |
| **Core Quivers & Topology** | `Quiver`, `QuiverUnion`, `QuiverNode`, `fold_quiver`, `SymmetryGroup`, `SubgroupList` | Framed and unframed quivers with classical, exceptional, or decorated nodes, multi-cone unions (`QuiverUnion`), diagrammatic folding, Gaiotto--Witten node excesses $e_i$, Weisfeiler--Lehman hashes, graph automorphisms, and Matplotlib or TikZ output. |
| **Hilbert Series & Plethystics** | `SeriesResult`, `hilbert_series`, `pe`, `pl`, `resum_hilbert_series` | Numba-compiled computation of the monopole formula on $\mathcal{M}_C(Q)$ with cut-vertex tree factorization and dynamic programming, Molien--Weyl contour integration on $\mathcal{M}_H(Q)$, inclusion-exclusion over cone intersections, plethystic operators ($\mathrm{PE}$ and $\mathrm{PL}$), and Padé rational resummation. |
| **Gauging & Discrete Wreathing** | `integrate_series`, `haar_measure`, `hilbert_series_coulomb_branch_wreathed`, `hilbert_series_higgs_branch_wreathed` | Weyl character integration with Haar measures over classical and exceptional groups, together with discrete wreathing of $Q$ by permutation subgroups $\Gamma \subseteq \mathrm{Aut}(Q)$ on both Coulomb and Higgs branches. |
| **Lie Algebras & Branching** | `RootSpace`, `Representation`, `RepSum`, `BranchingEngine`, `AlgebraMatch`, `KacAutomorphism`, `AffineDiagramHomomorphism` | Cartan matrices and root or weight lattices in Bourbaki and Slansky bases, Freudenthal weight multiplicities, Klimyk tensor decompositions, regular and special subalgebra branching rules, twisted affine Kac coordinates, and Carter's Chevalley lift. |
| **Global Forms & Anomalies** | `LieGroupCenter`, `GlobalLieGroup`, `LiftingObstruction`, `center_of`, `lie_group`, `global_forms`, `lifting_obstruction` | Universal-cover centers $Z(\widetilde{G})$ from the Smith normal form, weight-lattice conditions on $G = \widetilde{G}/Z_{\text{quot}}$, and Stiefel--Whitney obstructions for discrete 't Hooft anomalies. |
| **Nilpotent Orbits & $T_\rho^\sigma[G]$** | `NilpotentOrbit`, `OrbitHasseDiagram`, `nilpotent_orbits`, `slodowy_quiver`, `t_rho_sigma`, `spaltenstein_dual` | Partition and Bala--Carter classifications of nilpotent orbits $\mathcal{O}_\lambda \subset \mathfrak{g}$, special pieces and FJLS/Kraft--Procesi closure Hasse diagrams, Lusztig--Spaltenstein duality, and Slodowy or $T_\rho^\sigma[G]$ magnetic quivers. |
| **Subtractions, Hasse Diagrams & Catalogs** | `QuiverSubtraction`, `DecoratedQuiverSubtraction`, `HiggsBranchSubtraction`, `DecayAndFission`, `ProductGroupQuotientSubtraction`, `HasseDiagram`, `ElementarySliceQuivers`, `QuiverDatabase` | Kraft--Procesi, decorated, and Higgs-branch subtractions, decay and fission, multi-junction and product-group hyperkähler quotients, quiver polymerization, elementary slice catalogs, FI deformations, and `.mqdb` archives. |

---

## 3. Documentation Roadmap

The documentation is divided into setup notes, the class and function reference, conventions and background reviews, and twenty worked guides.

### 3.1 Getting Started

- [Installation](getting_started/installation.md): Installing `mqtools` in a separate working directory from PyPI or GitHub with `pip` or `uv`, or cloning the repository in editable mode for Jupyter notebooks and the `tests/` suite.
- [Configuration & Display](getting_started/configuration.md): Top-level imports, positive fugacity variables (`symbols`), terminal and MathJax formatting, and `MqtoolsWarning` controls.

### 3.2 References

- [Quiver Class](reference/quiver.md): Constructors, quiver builders, and methods on `Quiver` for node decorations, balance checks, Hilbert series, subtractions, decay and fission, polymerization, Hasse diagrams, and TikZ or Matplotlib figures.
- [SeriesResult Class](reference/series_result.md): Term extraction and unrefinement on `SeriesResult`, together with plethystic operators, Padé resummation, flavor-algebra identification, HWGs, and Weyl integration.
- [Core Quivers, Topology & Export](reference/core.md): `QuiverNode`, `CoreQuiver`, and `QuiverUnion`, covering diagrammatic folding (`fold_quiver`), node excesses, automorphisms, plotting routines, and `.mqdb` reading and writing.
- [Hilbert Series, Plethystics & Integration](reference/hilbert_series.md): `PolySeries` and `ResPoly` together with the functions for Coulomb, Higgs, and wreathed Hilbert series, monopole building blocks, and Weyl integrals.
- [Lie Algebras, Representations & Global Groups](reference/lie_algebras.md): `RootSpace`, `Representation`, and `BranchingEngine`, as well as Kac automorphisms (`KacAutomorphism`), compact global forms (`GlobalLieGroup`), and `LiftingObstruction`.
- [Nilpotent Orbits & $T_\rho^\sigma[G]$](reference/nilpotent_orbits.md): `NilpotentOrbit`, `OrbitHasseDiagram`, and `EXCEPTIONAL_ORBITS`, special pieces, FJLS/Kraft--Procesi closure posets, and Slodowy or $T_\rho^\sigma[G]$ quiver builders.
- [Quiver Subtractions, Deformations & Quotients](reference/deformations.md): Kraft--Procesi, decorated, and Higgs-branch subtractions, inverse slice addition, decay and fission, multi-junction and product-group quotients, and quiver polymerization.
- [Hasse & Deformation Diagrams](reference/diagrams.md): `BaseDiagram`, `HasseDiagram`, and `DeformerDiagram`, including transitive reduction, 3d mirror inversion, poset isomorphism, and `interactive_spine_plot`.
- [Catalogs, Star Mergers & RG-Flow Scans](reference/generation.md): Untwisted and twisted affine Dynkin quivers, unitary and orthosymplectic elementary slices, spinor and implosion quivers, star catalogs, and breadth-first FI scans.
- [LLM API Cheatsheet](llms.txt): Complete list of all 286 public top-level symbols (62 classes—61 domain classes together with `MqtoolsWarning`—plus 220 functions and 4 constants) and all public class methods.

### 3.3 Explanations

- [Lie Algebra & Grading Conventions](explanations/conventions.md): Bourbaki and Slansky Dynkin labelings, Cartan matrices, Kac comarks, and `double_charge` R-charge conventions.
- [3d $\mathcal{N}=4$ Moduli Spaces & Magnetic Quivers](explanations/physics_background.md): Hyperkähler cones, Gaiotto--Witten balance classes, the monopole formula and Molien--Weyl integrals, discrete wreathing, quiver subtraction, and FI deformations.

### 3.4 Guides

- [1. Quiver Construction & Manipulation](guides/01_quiver_construction.md): Defining `Quiver` graphs from quiver strings, lists, matrices, or $T_\rho^\sigma[G]$ routines, attaching tensor or hyperedge matter, unframing, and writing TikZ code.
- [2. Topology, Balance & Automorphisms](guides/02_topology_and_symmetries.md): Node excesses $e_i$, moduli-space dimensions $\dim_{\mathbb{H}}\mathcal{M}_C$ and $\dim_{\mathbb{H}}\mathcal{M}_H$, Weisfeiler--Lehman hashes, and the subgroup lattice of $\mathrm{Aut}(Q)$.
- [3. Hilbert Series & `SeriesResult`](guides/03_hilbert_series.md): Coulomb and Higgs branch Hilbert series with topological or flavor refinement, half-integer charges, and $\mathrm{U}(1)$ ungauging via `decoupling_node`.
- [4. Plethystic Calculus & Rational Resummation](guides/04_plethystics.md): Bosonic and fermionic plethystic operators (`pe`, `pl`) and rational Padé reconstruction (`resum_hilbert_series`) from truncated series.
- [5. Monopole Building Blocks & Cut-Vertices](guides/05_monopole_building_blocks.md): Weyl-ordered GNO flux chambers, Casimir dressing factors, and cut-vertex factorization along tree-like branches.
- [6. Gauging, Haar Measures & Weyl Integration](guides/06_gauging_and_integration.md): Weyl Haar measures, continuous flavor gauging over classical or exceptional groups, and McKay Kleinian singularities $\mathbb{C}^2/\Gamma$.
- [7. Wreathing & Discrete Quotients](guides/07_wreathing.md): Wreathed Hilbert series on $\mathcal{M}_C$ and $\mathcal{M}_H$ for subgroups $\Gamma \subseteq \mathrm{Aut}(Q)$, including outer-automorphism folding $D_4 \to B_3 \to G_2$.
- [8. Lie Algebras, Root Systems & Representations](guides/08_lie_algebras_and_reps.md): `RootSpace` and `Representation` in Bourbaki or Slansky bases, Freudenthal weight multiplicities, and Klimyk tensor decompositions (`RepSum`).
- [9. Subalgebras, Branching Rules & Characters](guides/09_branching_rules.md): Borel--de Siebenthal regular and Dynkin special subalgebras, weight projection matrices, and $\mathfrak{d}_4$ triality maps.
- [10. Global Symmetries, Characters & HWGs](guides/10_global_symmetries_and_hwg.md): Flavor-algebra identification (`identify_algebra`), Weyl character decompositions, and Highest Weight Generating functions from `AlgebraMatch`.
- [11. Nilpotent Orbits & $T_\rho^\sigma[G]$ Theories](guides/11_nilpotent_orbits.md): Classical partition and Bala--Carter nilpotent orbits, very-even $D_n$ spinor splitting, Lusztig--Spaltenstein duality, and $T_\rho^\sigma[G]$ quivers.
- [12. Quiver Subtractions, FI Deformations & Quotients](guides/12_quiver_subtractions.md): Kraft--Procesi quiver subtractions, unitary and orthosymplectic hyperkähler quotients, and Fayet--Iliopoulos deformations.
- [13. Hasse Diagrams, Spines & Visualization](guides/13_hasse_diagrams.md): Symplectic-leaf Hasse diagrams (`HasseDiagram`), deformation graphs (`DeformerDiagram`), and spine extraction on quotient-enriched diagrams.
- [14. Twisted Affine Algebras & Kac Automorphisms](guides/14_twisted_affine_algebras.md): Twisted affine Kac--Moody algebras $\mathfrak{g}^{(\ell)}$, Kac coordinates of finite-order automorphisms, and Carter's Chevalley lift.
- [15. Global Lie Groups, Centers & Discrete Anomalies](guides/15_global_lie_groups.md): Universal-cover centers $Z(\widetilde{G})$ from the Smith normal form, compact global forms $G = \widetilde{G}/Z_{\text{quot}}$, and Stiefel--Whitney lifting obstructions.
- [16. Exotic Gauge Groups & Generalized Matter](guides/16_exotic_gauge_groups.md): Orthogonal and Pin global forms ($\mathrm{Spin}, \mathrm{O}^\pm, \mathrm{Pin}^\pm$), exceptional gauge nodes ($G_2, F_4, E_{6,7,8}$), `@adj/@asym/@sym/@det` matter, and multi-node hyperedges.
- [17. Catalogs, Star Mergers & RG-Flow Scans](guides/17_catalogs_and_star_mergers.md): Gluing $T_\rho[G^\vee]$ legs onto central nodes, Class $\mathcal{S}$ star catalogs, and parallel breadth-first FI-deformation scans saved on disk through `DiskQueue`.
- [18. Parallel Hilbert Series](guides/18_parallel_hilbert_series.md): Multi-threaded (`num_cpus > 1`) monopole summation with dynamic programming and parallel depth-first sums for refined and wreathed quivers.
- [19. `.mqdb` Archives & `QuiverDatabase`](guides/19_database_io_and_serialization.md): Compressed `.mqdb` archives preserving `hs_kwargs` on Coulomb, Higgs, and wreathed branches, together with `QuiverDatabase` exports to `.json`, `.csv`, `.pkl`, and `pandas.DataFrame`.
- [20. Quiver Polymerization, Decay & Fission](guides/20_polymerization_and_decay_fission.md): Chain and cyclic quiver polymerization along balanced external legs, NS5-brane locking decompositions and cyclic Coulomb-branch orbifolds, and rebalance-free unitary or orthosymplectic decay and fission.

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
    note         = "Version 0.9.0, documentation at \url{https://www.amininno.com/mqtools/}"
}
```

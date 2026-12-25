# Changelog <!-- style-check: ignore-file -->

All notable changes to `mqtools` are documented in this file following the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0b1] - Unreleased

### Added

- *(Tracked continuously on branch `release/1.0.0b` toward `v1.0.0`.)*

### Changed

- **Packaging & Changelog Metadata (`pyproject.toml`, `MANIFEST.in`, `CHANGELOG.md`)**: Initialized tracked `CHANGELOG.md` and added `Changelog = "https://github.com/alexmininno/mqtools/releases"` under `[project.urls]`.

### Fixed

- *(Tracked continuously across Waves 1--8 on `release/1.0.0b`.)*

---

## [0.9.0] - 2026-12-22

In `mqtools v0.9.0`, we extend the moduli-space stratification and nilpotent-orbit routines of `v0.8.0` for 3d *N* = 4 quiver gauge theories, where nine new modules bring the top-level `mqtools` namespace from 237 to 286 public symbols (62 classes and 220 functions, plus 4 constants). Here, the test suite grows from 600 to 695 checks. In addition, we include Guide 20 and Tutorial 20 together with the 1,750-theory `mqtools_database_v2.mqdb` archive, while updating the citation metadata for the companion paper [`arXiv:2612.27352`](https://arxiv.org/abs/2612.27352).

### Added

- **Multi-Cone Moduli Spaces (`mqtools/union.py`)**:
  - For moduli spaces with multiple cones, `QuiverUnion` stores unions of magnetic quivers that intersect on singular subvarieties and computes their Coulomb or Higgs branch Hilbert series (`coulomb_hs`, `higgs_hs`) by inclusion--exclusion, while `.mqdb` and JSON archives save and reload multi-cone unions.
- **Decorated Quiver Subtraction, Higgs-Branch Subtraction, and Quiver Addition (`mqtools/deformation/`)**:
  - `DecoratedQuiverSubtraction` (`decorated_subtract`, `available_decorated_subtractions`) handles shared `U(1)` rebalancing decorations, adjoint hypermultiplet loops, non-simply-laced bonds, and multi-cone branches ([`arXiv:2010.05889`](https://arxiv.org/abs/2010.05889), [`arXiv:2202.01218`](https://arxiv.org/abs/2202.01218), [`arXiv:2209.15016`](https://arxiv.org/abs/2209.15016), [`arXiv:2411.02491`](https://arxiv.org/abs/2411.02491)).
  - `HiggsBranchSubtraction` (`higgs_subtract`, `available_higgs_subtractions`, `namikawa_weyl_group`) stratifies Higgs branches and extracts the Namikawa Weyl group ([`arXiv:2409.16356`](https://arxiv.org/abs/2409.16356)).
  - `QuiverAddition` (`add_slice`, `available_additions`) and BFN `affine_grassmannian_quiver` build magnetic quivers bottom-up by elementary slice addition ([`arXiv:1604.03625`](https://arxiv.org/abs/1604.03625), [`arXiv:2102.06190`](https://arxiv.org/abs/2102.06190), [`arXiv:2109.07237`](https://arxiv.org/abs/2109.07237)).
- **Rebalance-Free Decay and Fission, Isolated-Singularity Stability, and Growth (`mqtools/deformation/decay_fission.py`)**:
  - `DecayAndFission` (`DecayTransition`, `decay_and_fission`, `available_decays`, `available_fissions`) stratifies unitary, non-simply-laced, `(p, q)`-bond, adjoint-loop, hyperedge, and orthosymplectic Coulomb branches without appending external rebalancing nodes ([`arXiv:2312.05304`](https://arxiv.org/abs/2312.05304), [`arXiv:2401.08757`](https://arxiv.org/abs/2401.08757), [`arXiv:2412.15202`](https://arxiv.org/abs/2412.15202)).
  - `is_quiver_stable` and `is_isolated_singularity` test isolated symplectic singularities ([`arXiv:2504.05373`](https://arxiv.org/abs/2504.05373), [`arXiv:2608.06451`](https://arxiv.org/abs/2608.06451)), paired with bottom-up `growth_and_fusion` ([`arXiv:2411.14531`](https://arxiv.org/abs/2411.14531), [`arXiv:2510.14489`](https://arxiv.org/abs/2510.14489)).
- **Generalized Hyperkähler Quotients, Quiver Polymerization, Spinor Blocks, and Orbifolds (`mqtools/deformation/`, `mqtools/generation/`)**:
  - `ProductGroupQuotientSubtraction` implements `U(n) × U(n')` and `SU(n) × SU(n')` product-group quotients by symplectization ([`arXiv:2610.38052`](https://arxiv.org/abs/2610.38052)), complemented by anomalous half-flavor `USp(2n) + ½F` quotients ([`arXiv:2603.08774`](https://arxiv.org/abs/2603.08774)), framed palindromic orthosymplectic quotients ([`arXiv:2503.19954`](https://arxiv.org/abs/2503.19954)), and multi-junction `SU(n)` or `U(n)` leg quotients ([`arXiv:2308.05853`](https://arxiv.org/abs/2308.05853)).
  - `PolymerizationLeg` (`polymerize_quivers`, `chain_polymerize`, `cyclic_polymerize`, `available_polymerizations`, `find_maximal_legs`, `hk_quotient`, `quiver_extend`, `fuse_quivers`) glues magnetic quivers by diagonal hyperkähler gauging along shared legs ([`arXiv:2406.11561`](https://arxiv.org/abs/2406.11561), [`arXiv:2608.11482`](https://arxiv.org/abs/2608.11482)).
  - `spin_magnetic_quiver`, `spinor_free_quiver`, and `implosion_quiver` construct pure-spinor `Spin(N)` (`N ∈ {0, 2, 3, 4, 5, 6, 7}`) magnetic quivers including 5d infinite-coupling enhancements for `Spin(5)` and `Spin(7)` ([`arXiv:2004.09620`](https://arxiv.org/abs/2004.09620), [`arXiv:2103.05458`](https://arxiv.org/abs/2103.05458), [`arXiv:2112.10825`](https://arxiv.org/abs/2112.10825), [`arXiv:2608.11482`](https://arxiv.org/abs/2608.11482)), joined by `fold_quiver`, `brane_lock_cones` ([`arXiv:2111.04745`](https://arxiv.org/abs/2111.04745)), and `coulomb_orbifold_quiver` ([`arXiv:2311.02773`](https://arxiv.org/abs/2311.02773)).
- **Nilpotent-Orbit Closure Diagrams, Exceptional FJLS Slices, and Special Pieces (`mqtools/liealgebras/nilpotent_orbits.py`, `mqtools/generation/slices.py`)**:
  - `OrbitHasseDiagram` and `nilpotent_orbit_hasse_diagram` build transitive-reduced nilpotent-orbit closure diagrams annotated with classical Kraft--Procesi and exceptional FJLS ([`arXiv:1502.05770`](https://arxiv.org/abs/1502.05770)) covering slices for `G₂`, `F₄`, `E₆`, `E₇`, and `E₈`.
  - `ElementarySliceQuivers` (`elementary_slice_quiver`, `elementary_slice_quivers`, `identify_elementary_slice`), `OrthosymplecticSliceQuivers` (`os_slice_quiver`, `os_slice_quivers`), and `slodowy_quiver` generate unitary and orthosymplectic transverse-slice magnetic quivers.
  - Added Lusztig quotients, Sommers--Lusztig Special Pieces, and order-reversing Special Duality (`NilpotentOrbit.special_dual`, [`arXiv:2603.22433`](https://arxiv.org/abs/2603.22433)).
- **Documentation Guide, Worked Tutorial, and `.mqdb` Benchmark Archive**:
  - Added Guide 20 ([Quiver Polymerization and Decay & Fission](https://www.amininno.com/mqtools/guides/20_polymerization_and_decay_fission/)) and Tutorial 20 ([`20_quiver_polymerization_and_decay_fission.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/20_quiver_polymerization_and_decay_fission.py) and `.ipynb`).
  - Added [`tutorials/mqtools_database_v2.mqdb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/mqtools_database_v2.mqdb) containing 1,750 verified magnetic quivers (appending 111 theories from [`arXiv:2411.02491`](https://arxiv.org/abs/2411.02491) and [`arXiv:2608.11482`](https://arxiv.org/abs/2608.11482) to the 1,639 theories in `v1`).

### Changed

- **Unified `HasseDiagram` Stratification Modes and Duality**: `HasseDiagram` (`hasse_diagram`) now accepts `mode="decorated"` and `mode="decay_fission"`, `branch="higgs"` and `branch="full"` for mixed Coulomb--Higgs leaf diagrams, discrete `wreathing`, `mitosis=True`, and `.dual_diagram()` inversion.
- **Twisted Affine and Quotient Quiver Catalogs**: `AffineDynkinQuivers(..., include_twisted=True)` now includes twisted affine Dynkin quivers, and `QuotientQuivers` adds `U(1)`, `U(n)`, `USp(2n)+1/2F`, `U(n) × U(n')`, `SU(n) × SU(n')`, and `framed=True` orthosymplectic quotient quivers.
- **Documentation, Tutorials, and Citation Metadata**: Rewrote all 20 documentation guides, 9 API reference pages, `README.md`, and all 21 tutorials in uniform `hep-th` terminology matching [`arXiv:2612.27352`](https://arxiv.org/abs/2612.27352), and added `@article{Mininno:2026lnc}` citation metadata to `README.md`, `CITATION.cff`, and `docs/index.md`.

### Fixed

- **Quotient Subtraction Graph and Non-Simply-Laced Lacing Rules (`mqtools/deformation/quotient.py`)**: Fixed multi-junction rebalancing selection, undirected `(mult, q_min, q_max)` lacing orientation when folding or splitting junction nodes (`j > neighbor`), framed classical quotient handling without premature unframing, ascending-leg rank checks, `SO(m)` junction rank bounds, odd `USp` deficit parity handling, and all-branch Union Rule checks.
- **Non-Simply-Laced Squircle-Ungauging Metadata (`tutorials/mqtools_database_v1.mqdb`)**: Removed stale `"ungauge_mode": "fixed-charge"` flags on seven squircle-ungauged records from [`arXiv:1807.03221`](https://arxiv.org/abs/1807.03221) and [`arXiv:2107.09077`](https://arxiv.org/abs/2107.09077) so all 1,639 `v1` entries match live `r.compute_hs()` evaluation at full stored order.
- **MathJax v3 Rendering and Inline Literature Links**: Preloaded `[tex]/boldsymbol`, `[tex]/mathtools`, `[tex]/textmacros`, and `[tex]/extpfeil` while chaining `document$.subscribe(...)` onto `MathJax.startup.promise` in `docs/javascripts/mathjax.js`, fixing `\boldsymbol` autoload race conditions, and corrected 12 inline arXiv identifiers in the documentation and tutorials.

---

## [0.8.0] - 2026-12-16

- Initial public release of `mqtools` on PyPI and GitHub (`237` public symbols, `600` tests, `19` guides, `20` tutorials, and `mqtools_database_v1.mqdb`).

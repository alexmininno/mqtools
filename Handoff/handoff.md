# Handoff Document
**Date:** 2026-09-15

## Completed Work
- Modified `scripts/generate_tables.py` to auto-generate TikZ representations of quivers via polar coordinates inside the LaTeX table output (`generated_tables.tex`).
- Adapted distance scales per user feedback: horizontal (0.6), vertical (0.4), and diagonals (0.5) to accurately match standard quiver presentations.
- Adjusted table label generation to split databases by the number of tails $T$ (e.g. `tbl:a_type-T3`, `tbl:c_type-T4`).
- Inserted an additional `Quiver` column into the generated tables.
- **Date: 2026-09-15** (Update 2): Restructured `scripts/generate_tables.py` to organize the LaTeX generation into sections named `\section{Tables for {T}-Punctured Spheres}` based on the number of tails (`T`). Inside each section, subsections are now ordered explicitly as A-type, D-type, C-type, and B-type.
- **Date: 2026-09-15** (Update 3): Fixed a LaTeX `TeX capacity exceeded` error caused by massive `longtable` environments. Segmented table generation to chunks of 50 rows separated by `\clearpage` to prevent PDF LaTeX from exhausting main memory when reading heavy TikZ caches.
- **Reminder**: Always follow the rules in this file for future tasks.

## Current Project State
- `scripts/generate_tables.py` successfully executes on databases and produces accurately scaled TikZ commands nested within LaTeX longtables without breaking LaTeX's table environments.
- Databases are properly recognized and iterated upon based on type and number of tails.

## Pending Blockers
- None at this time.

## Explicit Next Steps
- Verify the physical placement within `generated_tables.tex` fits cleanly alongside text.
- Consider exploring refined Hilbert series outputs in the tables or adding scaling logic if the quivers get too extensive.

**Date: 2026-09-16 (Update 1)**
- Migrated environment from Conda (`setup_env.sh` and `requirements.txt`) to `uv` (`pyproject.toml` and `uv.lock`). Dependencies are now managed via `uv sync` and scripts can be run via `uv run`. Missing development dependencies (`black`, `flake8`, `isort`, `py-spy`, `ruff`) that were present in Conda were added to `[dependency-groups] dev`.

**Date: 2026-09-16 (Update 2)**
- Tested the `uv` environment explicitly by running `uv run scripts/generate_tables.py databases_unrefined`. The execution completed successfully, outputting `generated_tables.tex`.
- Removed the obsolete Conda environment `mqtools` to fully commit to the `uv` ecosystem and clean up local resources.
- Updated `README.md` to document the installation process for both end users (global install/dependency) and developers (local setup) via `uv`.

**Date: 2026-09-29**
- Regenerated `docs/index.md` by parsing the package AST rather than hallucinating paths.
- Documented the `mqtools.quiver` module (`docs/mqtools_quiver.md`) utilizing the rigorous anti-ai-writing workflow, extracting the underlying physics, executing live verification scripts, and maintaining the user's scientific tone.
- Documented the `mqtools.physics` module (`docs/mqtools_physics.md`), detailing the physical properties computations (balance/excess, Coulomb branch dimension, Higgs branch dimension, classification) using the rigorous `@anti-ai-writing` workflow and executing live verification via a test script.
- Documented the `mqtools.core` module (`docs/mqtools_core.md`), detailing the `QuiverNode` and `Quiver` classes using the rigorous `@anti-ai-writing` workflow and executing live verification via a test script.
- Documented the `mqtools.generation_worker` module (`docs/mqtools_generation_worker.md`), detailing functions such as `process_hb_seeds` and `expand_batch` using the rigorous `@anti-ai-writing` workflow and executing live verification via a test script.
- Documented the `mqtools.analysis` module (`docs/mqtools_analysis.md`), detailing the structural and topological properties (connected components, scaled affine shapes, subgroups) using the rigorous `@anti-ai-writing` workflow and executing live verification via a test script.
- Documented the `mqtools.plotting` module (`docs/mqtools_plotting.md`), detailing the visual representation of physical data (gauge/flavor differentiation and color-coding by algebra) using the rigorous `@anti-ai-writing` workflow and executing live verification via a test script.
- Documented the `mqtools.queue` module (`docs/mqtools_queue.md`), detailing the disk-backed breadth-first search state-space management (`DiskQueue`) using the rigorous `@anti-ai-writing` workflow and executing live verification via a test script.

## 2026-09-29 - mqtools/docs/index.md restructuring
- **Completed Work**: 
  - Extracted inter-module dependencies across all `mqtools` Python files.
  - Calculated topological sort of the modules to order them hierarchically from standalone to dependent.
  - Restructured `docs/index.md` to reflect this order and injected a **Required Modules:** section before each module's function lists.
- **Current Project State**: `docs/index.md` is successfully reorganized and updated with module dependency metadata.
- **Pending Blockers**: None.
- **Next Steps**: Continue updating or generating documentation for remaining individual modules as requested by the user.

## 2026-09-29: mqtools.utils Documentation

- Drafted the mathematical and physical documentation for `mqtools.utils`.
- Successfully documented `sort_algebra_labels` with LaTeX formatting for priority evaluation and affine/finite classification.
- Ensured formatting compliance via `@anti-ai-writing` skill.
- Verified correct behavior using a temporary execution script.

### Pending Blockers
None.

### Next Steps
- Proceed with documenting the next modules in the queue.

## 2026-09-29: Refactoring node.py

- Analyzed the purpose of `mqtools/node.py` and identified it as a backward-compatibility alias for `QuiverNode`.
- Traced its usage exclusively to legacy modules in `mqtools/_legacy/`.
- Moved `node.py` to `mqtools/_legacy/node.py` and updated its import from `from .core` to `from ..core` to reflect the new structure and consolidate legacy code.

### Pending Blockers
None.

### Next Steps
- Continue with any outstanding refactoring or documentation tasks.

## 2026-09-29: mqtools.nilpotent_orbits.catalog Documentation

- Drafted the mathematical and physical documentation for mqtools.nilpotent_orbits.catalog.
- Successfully documented dual_partition and NilpotentOrbitCatalog methods with strict mathematical formatting.
- Ensured formatting compliance via @anti-ai-writing skill.
- Verified correct behavior using a temporary execution script.

### Pending Blockers
None.

### Next Steps
- Proceed with documenting the next modules in the queue.

## 2026-09-29: mqtools.hilbert_series.utils.plethystics Refactoring

- Reorganized `mqtools/hilbert_series/utils/plethystics.py` to logically group the helper functions (`fermionic_exponential_list`, `fermionic_logarithm_list`, `plethystic_exponential_list`, and `plethystic_logarithm_list`) right above the `PolySeries` class.
- Updated `docs/index.md` to reflect this new logical grouping in the module documentation outline.

### Pending Blockers
None.

### Next Steps
- Continue with any outstanding refactoring or documentation tasks.

## 2026-09-29: Unifying Plethystic Engines

- Refactored `mqtools/hilbert_series/utils/plethystics.py` to unify the `PE`, `PL`, `PEF`, and `PLF` operations.
- Utilized `functools.singledispatch` to dispatch mathematical logic cleanly based on input type (`list`, `sp.Expr`, `PolySeries`).
- Added `typing.overload` stubs to provide clear return type inferences (particularly tracking the `as_list` flag).
- Removed the old `*_list` helper functions and deprecated `_deprecated_*` functions, moving their exact logic directly into the `@register(list)` handlers.
- Cleaned up `__init__.py` imports and updated `docs/index.md` to reflect the removal of the underlying list functions.

### Pending Blockers
None.

### Next Steps
- Validate edge cases with massive SymPy expressions.

## 2026-09-29: mqtools.hilbert_series.utils.plethystics Documentation

- Successfully documented the plethystic algebra engines (`PE`, `PL`, `PEF`, `PLF`) and `PolySeries` methods by translating code implementations into proper physical formulations (e.g. Möbius inversion formulas, fermionic antisymmetrization, complex contour integration).
- Applied `@anti-ai-writing` checks and ran live scripts to generate example blocks for exact outputs.

### Pending Blockers
None.

### Next Steps
- Continue with documenting the remaining modules.

## 2026-09-29: Added API Parameters to mqtools.hilbert_series.utils.plethystics
- Performed a follow-up pass on the generated documentation to inject strict API signatures, including exact types, default values, and a clear directive about the `help()` native docstrings accessibility for all functions and classes.

## 2026-09-29: Added API Parameters to Remaining Module Documentation
- Retrofitted all remaining module documentation files in the `docs/` directory (`mqtools_analysis.md`, `mqtools_core.md`, `mqtools_generation_worker.md`, `mqtools_nilpotent_orbits.md`, `mqtools_physics.md`, `mqtools_plotting.md`, `mqtools_queue.md`, `mqtools_quiver.md`, `mqtools_utils.md`).
- Explicitly injected the **Arguments** sections and a note about `help()` accessibility to match the rigorous format established for the plethystics module.

## 2026-09-29: mqtools.hilbert_series.algebra.lieart Documentation

- Successfully documented the LieART engine in `mqtools.hilbert_series.algebra.lieart` (`docs/mqtools.hilbert_series.algebra.lieart.md`).
- Extracted mathematical formulations for RootSpaces (Weyl reflections, weight systems, orthogonal mappings) and Characters (FugRoots, FugRep, GetAdjointChar).
- Applied `@anti-ai-writing` checks and ran live scripts to generate example blocks for exact outputs.
- Included exact API signatures, arguments, and a clear directive about the `help()` native docstrings accessibility for all functions and classes.

### Pending Blockers
None.

### Next Steps
- Continue with documenting the remaining modules.

## 2026-09-29: mqtools.hilbert_series.utils.utils Documentation

- Successfully documented the utility functions in `mqtools.hilbert_series.utils.utils` (`docs/mqtools_hilbert_series_utils_utils.md`).
- Extracted mathematical formulations for algebraic operations (`collect_expansion`, `omega_Z2_replace`, `resume_it`).
- Applied `@anti-ai-writing` checks and ran live scripts to generate example blocks for exact outputs.
- Included exact API signatures, arguments, and a clear directive about the `help()` native docstrings accessibility for all functions.

### Pending Blockers
None.

### Next Steps
- Continue with documenting the remaining modules.

## 2026-09-29: mqtools.hilbert_series.algebra.lieart Refactoring and Documentation

- Identified that `docs/index.md` incorrectly listed functions in `mqtools.hilbert_series.algebra.lieart` that had been moved to `mqtools.hilbert_series.algebra.characters`.
- Updated `docs/index.md` to correctly distribute the functions between the two modules.
- Successfully documented the updated `mqtools.hilbert_series.algebra.lieart` module (`docs/mqtools_hilbert_series_algebra_lieart.md`).
- Extracted mathematical formulations for RootSpaces (Weyl reflections, weight systems, orthogonal mappings).
- Applied `@anti-ai-writing` checks and ran live scripts to generate example blocks for exact outputs.
- Included exact API signatures, arguments, and a clear directive about the `help()` native docstrings accessibility for all functions and classes.

### Pending Blockers
None.

### Next Steps
- Continue with documenting the remaining modules.

## 2026-09-29: mqtools.hilbert_series.algebra.characters Documentation

- Successfully documented the characters engine in `mqtools.hilbert_series.algebra.characters` (`docs/mqtools_hilbert_series_algebra_characters.md`).
- Formally mapped character algebraic expressions for representation evaluations (`FugRep`, `TFRep`, `higgs_bifundamental_character`), adjoint derivations, and Weyl permutations mapping (`FindWeylMapping`).
- Applied `@anti-ai-writing` checks to inject new native Python docstrings directly into the `.py` source file and generated the markdown documentation.
- Executed live testing script to generate exact output blocks.
- Included exact API signatures, arguments, and a clear directive about the `help()` native docstrings accessibility.

### Pending Blockers
None.

### Next Steps
- Continue with documenting the remaining modules.

## 2026-09-29: general.py Archiving

- Checked the `mqtools` codebase for imports and usages of `mqtools.hilbert_series.algebra.general` and its specific physics evaluation functions (e.g., `vector_dim`, `prefactor_U`) and U(N) definitions.
- Confirmed that the `general.py` module is unreferenced dead code, superseded by `lieart.py` and `characters.py` for algebra logic, and by `coulomb/utils.py` and `coulomb/evaluation.py` for monopole dimension formulas.
- Safely moved `general.py` to `mqtools/_legacy/general.py` to clean up the active algebra package.

## 2026-09-29: group_theory.py Archiving

- Identified that `mqtools.hilbert_series.algebra.group_theory.haar_measure` structurally belongs in `characters.py` as it computes SymPy polynomials from abstract roots.
- Relocated `haar_measure` to `characters.py`, updated dependent imports in `higgs.py` and `__init__.py`.
- Archived `group_theory.py` to `mqtools/_legacy/` and updated the documentation index accordingly.

### Pending Blockers
None.

### Next Steps
- Continue with outstanding tasks and remaining documentation.

# Skills Document
**Date:** 2026-09-15

## Newly Developed Logic
- Introduced polar coordinate based dynamic quiver rendering within Python using `mqtools.generation.merging.TRhoSigmaMerger` and Tkiz representations.
- Handled distance logic specific for horizontal (0.6), vertical (0.4) and diagonal (0.5) placements.
- Enabled auto table grouping based on regex parsing of number of tails `T` from `JSON` database filenames.
- Refactored `scripts/generate_tables.py` to support dynamic multi-file collection, nested sections based on `T` groups, and custom sequential processing of subsections for A, D, C, and B types.
- Discovered and addressed LaTeX compiler limitations (`TeX capacity exceeded` / 5M words) on massive `longtable` documents (4000+ TikZ node objects) by adopting a chunking mechanism (50-rows limits separated by `\clearpage`) within the generator script.

**Date: 2026-09-16 (Update 1)**
- Switched dependency management to `uv`, adopting `uv sync` to manage `.venv` and resolving dependencies with `uv.lock`. Standardized `pyproject.toml` configurations for `dev` dependencies.

**Date: 2026-09-16 (Update 2)**
- Verified execution of project scripts via `uv run`, ensuring that the environment resolution through `uv.lock` correctly supports the LaTeX table generation workflow without the need to manually activate virtual environments.
- Cleaned up obsolete local Conda environments (`conda env remove -n mqtools`) to finalize the migration to `uv`.
- Documented `uv` installation instructions distinguishing between end users and developers in the project's README.

**Date: 2026-09-29**
- Added a procedural logic for generating modular class documentation using AST parsing for structure generation and `@anti-ai-writing` for rigorous scientific text.
- Successfully applied the `@anti-ai-writing` Chain-of-Thought constraints (Physicist, Editor, Reviewer) and live execution tests via `uv run` to generate the documentation for the `mqtools.physics` module.
- Successfully documented the core internal data structures (`QuiverNode`, `Quiver`) in `mqtools.core` by generating live execution tests (`uv run`) and adhering to the `@anti-ai-writing` physicist style.
- Successfully documented the generation worker logic in `mqtools.generation_worker` (`docs/mqtools_generation_worker.md`) by generating live execution tests (`uv run`) and adhering to the `@anti-ai-writing` physicist style, maintaining the strict formulation of variables like $d_H$ and $N$.
- Successfully documented the topological analysis functions in `mqtools.analysis` (`docs/mqtools_analysis.md`) by generating live execution tests (`uv run`) and adhering to the `@anti-ai-writing` physicist style, exposing implicit physical logic (like computing graph Laplacians for connectivity and symmetries).
- Successfully documented the plotting and visualization functions in `mqtools.plotting` (`docs/mqtools_plotting.md`) by generating live execution tests (`uv run`) and adhering to the `@anti-ai-writing` physicist style, mapping graphical structures (Kamada-Kawai layout, geometric shapes, node colors) back to their physical meaning.
- Successfully documented the disk-based queue system in `mqtools.queue` (`docs/mqtools_queue.md`) by generating live execution tests (`uv run`) and adhering to the `@anti-ai-writing` physicist style, phrasing the breadth-first search mechanics natively in set notation.

## 2026-09-29 - Dependency Extraction and Topological Sorting
- **Procedural Logic**: Developed a robust Python AST parser script (`scratch/process_docs.py`) to accurately resolve relative and absolute internal imports within the `mqtools` codebase without triggering Google Drive recursive traversal timeouts. Used `networkx` to handle and break cyclic dependencies for topological sorting.

## 2026-09-29: mqtools.utils Documentation

- Applied strict mathematically formal definition to sorting algorithms, turning algorithmic heuristics (like sorting priority keys) into clean piecewise mathematical functions.

## 2026-09-29: Refactoring node.py

- No new skills added. Performed standard file structure refactoring for legacy components.

## 2026-09-29: mqtools.nilpotent_orbits.catalog Documentation

- Successfully documented the nilpotent orbits catalog functions by extracting the mathematical definitions of dimensions and mapping them to their explicit partition formulas.

## 2026-09-29: Unifying Plethystic Engines

- Applied `functools.singledispatch` combined with `typing.overload` for clean, type-safe API refactoring of mathematical engines. By isolating the list-based operations inside `@register(list)` blocks, we abstract the low-level loops away from the end user while maintaining optimal static typing.

## 2026-09-29: mqtools.hilbert_series.utils.plethystics Documentation

- Extracted continuous integration properties from the discrete array indices algorithm used by `integrate_vars` by mapping them mathematically to complex contour integrals over $U(1)$ Haar measures.

## 2026-09-29: Added API Parameters to mqtools.hilbert_series.utils.plethystics
- Enforced completeness of technical documentation by extracting exact API typing hints and default variable resolutions, keeping the document rigorous without sacrificing practical coding context.

## 2026-09-29: Added API Parameters to Remaining Module Documentation
- Extended the API signature extraction (exact typing hints, default variable resolutions, `help()` directives) systematically across all remaining `.md` files in `docs/` to ensure uniformity and rigor throughout the package documentation.

## 2026-09-29: mqtools.hilbert_series.algebra.lieart Documentation
- Extracted and formalized the underlying mathematical formulations for the LieART algorithmic root space implementation, turning loop-based inner products and weight mappings into transparent matrix formulations and Weyl reflection formulas.

## 2026-09-29: mqtools.hilbert_series.utils.utils Documentation
- Formally mapped symbolic polynomial truncation operations and combinatorial subset selections into rigorous rational function representation reconstructions in the plethystic context.

## 2026-09-29: mqtools.hilbert_series.algebra.lieart Refactoring and Documentation
- Refined LieART root space representations by correctly organizing documentation across modules and formalizing loop-based matrix formulations and Weyl reflection formulas.

## 2026-09-29: mqtools.hilbert_series.algebra.characters Documentation
- Translated complex character expansions and Weyl permutation mapping algorithms into formal, representation-theoretic formulas, enforcing explicit variable notation over algorithmic loops.

## 2026-09-29: general.py Archiving

- Safely archived legacy `general.py` dead code that was superseded by direct combinatoric implementations of monopole formulas and proper reductive group treatment natively.

## 2026-09-29: group_theory.py Archiving

- Extracted Molien integration measure formulas (`haar_measure`) and merged them into the characters module, consolidating all SymPy polynomial construction from abstract Lie algebra representations into a single domain.

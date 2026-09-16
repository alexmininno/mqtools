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

# Skills and Procedures Document

**Date:** 2026-08-18

## Environment Changes
- Replaced the environment configuration procedure in `setup_env.sh` to explicitly depend on `requirements.txt` instead of dynamically resolving `.in` files, ensuring environment reproducibility.

## New Procedural Logic
- Identified and established a required constraint that code executed in a background/headless context (e.g., SLURM clusters or CI pipelines) must not use `input()`. This was enforced by flagging `mqtools/hilbert_series/branches/coulomb.py` during code review.
- Established strict exception handling conventions via code review for database merging components (e.g., `mqtools/generation/search.py`) where exceptions shouldn't be silently swallowed, as well as resource lifecycle conventions for open file descriptors (e.g., `mqtools/queue.py`).

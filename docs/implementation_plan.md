# Implementation Plan: Merging PyHS into mqtools

## Goal
To merge the `hilbert_series` functionalities from the `PyHS` project into `mqtools`, make the dependencies compatible, set up global terminal activation for the `mqtools` environment, and cleanly remove the `PyHS` folder.

---

## 1. Merging Configuration & Hierarchy

### Move `hilbert_series` Modules
We will migrate `PyHS/src/hilbert_series/` directly into our python package `mqtools/`.
*   [x] `mqtools/hilbert_series/` (Migrated from `PyHS/src/hilbert_series`)

### Refactoring Python File Imports
The relative imports inside `hilbert_series` are already correctly formed (e.g. `from .lieart import ...`). However, absolute cross-module imports must point to the `mqtools` namespace.
*   [x] `mqtools/hilbert_series/branches/coulomb.py`
    *   Find: `from quiver.quiver import Quiver`
    *   Replace: `from mqtools.quiver import Quiver`

*   [x] The `PyHS/quiver/*.py` files are exactly identical to our updated `mqtools/*.py` files except for the `quiver_fi` -> `mqtools` namespace refactor. There are no missing functionalities in `mqtools` that were exclusively inside `PyHS/quiver`. We will seamlessly integrate `hilbert_series` alongside the current codebase.

### Updating Dependencies
`PyHS/requirements.txt` has extensive GUI and IDE packages, but the essential packages for calculation (alongside our current requirements like `networkx`, `numpy`, `matplotlib`) are `sympy` and `mpmath`.
*   [x] `/Code/Alessandro/requirements.txt`:
    *   We will ensure mathematical prerequisites like `sympy==1.14.0`, `mpmath==1.3.0`, and `scipy` are officially added to the requirements manifest to power `hilbert_series`.

---

## 2. Global Environment Setup

To allow the user to activate the `mqtools` virtual environment from **anywhere** on their Macbook and successfully `import mqtools`, we will:

*   [x] `/Code/Alessandro/install.sh`:
    *   We will append logic to the end of `install.sh` that detects the user's shell configuration (`~/.zshrc` and `~/.bash_profile` or `~/.bashrc`).
    *   It will add an alias specifically pointing to the absolute path of the environment.
    *   **Alias Example**: `alias mqtools_env="source $(pwd)/mqtools_venv/bin/activate"`
    *   Once the environment is active, `pip install -e .` handles the absolute path linking, ensuring `from mqtools import ...` executes globally from any working directory on the Macbook!

---

## 3. Final Cleanup

Once `install.sh` has successfully tested the `mqtools.hilbert_series` import and dependencies:

*   [x] `/Code/Alessandro/PyHS/`:
    *   The entire folder including the duplicate `.nb` files and `.venv` arrays will be deleted, leaving an organized overarching `Code/Alessandro/` root structure.

---

## User Review Required
Please review this implementation plan in `docs/implementation_plan.md`. If you are satisfied with this architecture, let me know so I can proceed with the execution phase!

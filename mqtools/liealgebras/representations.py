"""Irreducible representations, weight systems, invariants, and conjugation.

This module focuses on individual irreducible representations (irreps) of
Lie algebras. It provides algorithms for evaluating weight systems and
multiplicities via Freudenthal's recursion formula, computing algebraic
invariants (Weyl dimension, quadratic Casimir, Dynkin index), testing
representation reality/complexity, and finding canonical names.

Note:
    For formal direct sums of representations and Clebsch–Gordan tensor product
    decompositions, see `mqtools.liealgebras.tensor_products`.
"""

import ast
import collections
import math
import re
from typing import Any

import numpy as np
import sympy as sp

from .properties import (
    canonicalize_algebra,
    dim_of,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
    rank_of,
)
from .root_space import RootSpace, _coerce_root_space


__all__ = [
    "HighestWeight",
    "Representation",
    "RepresentationList",
    "adjoint_highest_weight",
    "casimir_invariant",
    "find_highest_weights_by_dimension",
    "find_name_by_highest_weights",
    "frobenius_schur_indicator",
    "get_conjugate_irrep",
    "get_conjugate_weight",
    "index_of",
    "irrep",
    "is_complex_irrep",
    "is_real_irrep",
    "resolve_representation",
    "weyl_dimension",
]


def _flatten_weight_if_nested(weight: tuple | list) -> tuple[int, ...]:
    """Flatten a nested tuple of component Dynkin weights into a flat tuple.

    Args:
        weight (tuple | list): Flat or nested component weight sequence.

    Returns:
        tuple[int, ...]: Flat integer Dynkin weight tuple.
    """
    if weight and all(isinstance(x, (tuple, list)) for x in weight):
        out: list[int] = []
        for sub in weight:
            out.extend(int(v) for v in sub)
        return tuple(out)
    return tuple(int(x) for x in weight)


# ===========================================================================
# Section 1: Representation & Weight Data Structures
# ===========================================================================


class HighestWeight(tuple):
    r"""Highest weight Dynkin vector carrying representation metadata.

    Subclasses `tuple` to maintain exact interoperability with Dynkin
    coordinate arithmetic, sequence unpacking, coordinate indexing, and
    hashing, while associating canonical representation nomenclature,
    dimensions, and fluent representation methods.

    Attributes:
        name (str): Canonical LaTeX/Slansky representation identifier
            (e.g., `"15"`, `r"\overline{15}"`, `"16_s"`).
        dim (int): Representation dimension given by the Weyl dimension formula.
        algebra (str): Cartan identifier of the underlying Lie algebra.
    """

    _name: str
    _dim: int
    algebra: str
    _slansky: bool

    def __new__(
        cls,
        coords: tuple | list,
        name: str = "",
        dim: int = 0,
        algebra: str = "",
        slansky: bool = False,
    ):
        """Initializes a HighestWeight instance.

        Args:
            coords (tuple | list): Sequence of integers representing Dynkin
                coefficients.
            name (str): Canonical LaTeX/Slansky representation identifier.
            dim (int): Representation dimension given by the Weyl dimension
                formula.
            algebra (str): Cartan identifier of the underlying Lie algebra.
            slansky (bool): Whether coordinates use Slansky numbering.

        Returns:
            HighestWeight: Instantiated highest weight tuple.
        """
        obj = super().__new__(cls, coords)
        obj._name = name
        obj._dim = dim
        obj.algebra = canonicalize_algebra(algebra) if algebra else ""
        obj._slansky = slansky
        return obj

    def _require_algebra(self) -> str:
        """Return `self.algebra` or raise `ValueError` if unbound.

        Returns:
            str: Canonical Lie algebra identifier bound to `self`.

        Raises:
            ValueError: If `self.algebra` is empty.
        """
        if not self.algebra:
            raise ValueError(
                "HighestWeight is not bound to a Lie algebra; "
                "specify `algebra` or construct via `resolve_representation`."
            )
        return self.algebra

    def to_representation(self) -> "Representation":
        """Promote this `HighestWeight` into a full `Representation` instance.

        Returns:
            Representation: Instantiated `Representation` bound to
            `self.algebra`.
        """
        alg = self._require_algebra()
        return Representation(alg, self, slansky=self._slansky)

    def irrep(self) -> "Representation":
        """Alias for `to_representation` returning a `Representation` instance.

        Returns:
            Representation: Instantiated `Representation` bound to
            `self.algebra`.
        """
        return self.to_representation()

    @property
    def highest_weight(self) -> "HighestWeight":
        """Return `self` for symmetry with `Representation.highest_weight`.

        Returns:
            HighestWeight: This `HighestWeight` instance.
        """
        return self

    @property
    def dim(self) -> int:
        """Returns the dimension of the representation.

        Returns:
            int: Representation dimension evaluated via the Weyl dimension
                formula.
        """
        if not self._dim and self.algebra:
            if self.algebra == "U1":
                self._dim = 1
            else:
                self._dim = weyl_dimension(
                    self.algebra, tuple(self), slansky=self._slansky
                )
        return self._dim

    @dim.setter
    def dim(self, value: int) -> None:
        """Updates the cached representation dimension.

        Args:
            value (int): Representation dimension.
        """
        self._dim = value

    @property
    def dimension(self) -> int:
        """Alias for `dim` returning the dimension of the representation.

        Returns:
            int: Representation dimension.
        """
        return self.dim

    @property
    def name(self) -> str:
        """Returns the canonical Slansky representation name.

        Returns:
            str: Canonical Slansky representation name.
        """
        if not self._name and self.algebra:
            if self.algebra == "U1":
                self._name = str(self[0]) if len(self) == 1 else ""
            else:
                self._name = find_name_by_highest_weights(
                    self.algebra, tuple(self), slansky=self._slansky
                )
        return self._name

    @name.setter
    def name(self, value: str) -> None:
        """Updates the cached canonical representation name.

        Args:
            value (str): Canonical Slansky representation name.
        """
        self._name = value

    @property
    def casimir(self) -> sp.Rational:
        """Return the exact quadratic Casimir invariant `C_2(lambda)`.

        Returns:
            sp.Rational: Exact quadratic Casimir invariant.
        """
        alg = self._require_algebra()
        return casimir_invariant(alg, tuple(self), slansky=self._slansky)

    @property
    def index(self) -> int:
        """Return the Dynkin index of the representation.

        Returns:
            int: Dynkin index of the representation.
        """
        alg = self._require_algebra()
        return index_of(alg, tuple(self), slansky=self._slansky)

    @property
    def is_real(self) -> bool:
        """Return True if the representation is real or pseudo-real.

        Returns:
            bool: True if self-conjugate (`bar(lambda) == lambda`).
        """
        alg = self._require_algebra()
        return is_real_irrep(alg, tuple(self), slansky=self._slansky)

    @property
    def is_complex(self) -> bool:
        """Return True if the representation is complex.

        Returns:
            bool: True if not self-conjugate (`bar(lambda) != lambda`).
        """
        alg = self._require_algebra()
        return is_complex_irrep(alg, tuple(self), slansky=self._slansky)

    @property
    def frobenius_schur(self) -> int:
        """Return the Frobenius--Schur indicator (`-1`, `0`, or `+1`).

        Returns:
            int: `+1` if strictly real (orthogonal), `-1` if pseudoreal
                (symplectic), or `0` if complex.
        """
        alg = self._require_algebra()
        return frobenius_schur_indicator(
            alg, tuple(self), slansky=self._slansky
        )

    @property
    def conjugate_weight(self) -> "HighestWeight":
        """Return the `HighestWeight` of the complex-conjugate representation.

        Returns:
            HighestWeight: Conjugated highest weight tuple.
        """
        alg = self._require_algebra()
        cw = get_conjugate_weight(alg, tuple(self), slansky=self._slansky)
        return HighestWeight(
            cw,
            dim=self.dim,
            algebra=alg,
            slansky=self._slansky,
        )

    @property
    def conjugate(self) -> "HighestWeight":
        """Return the complex-conjugate `HighestWeight`.

        Returns:
            HighestWeight: Conjugated highest weight tuple with resolved name.
        """
        cw = self.conjugate_weight
        _ = cw.name
        return cw

    @property
    def dominant_weights(self) -> list[tuple[int, ...]]:
        """Return the dominant weight system of this representation.

        Returns:
            list[tuple[int, ...]]: Dominant weight vectors in Dynkin labels.
        """
        return self.to_representation().dominant_weights

    @property
    def weights(self) -> dict["HighestWeight", int]:
        """Return the full weight system `{HighestWeight: multiplicity}`.

        Returns:
            dict[HighestWeight, int]: Weight vectors mapped to multiplicities.
        """
        return self.to_representation().weights

    @property
    def orthogonal_weights(self) -> dict[tuple, int]:
        """Return the full weight system in the orthogonal basis.

        Returns:
            dict[tuple, int]: Orthogonal weights mapped to multiplicities.
        """
        return self.to_representation().orthogonal_weights

    def weight_multiplicity(
        self,
        weight: tuple[int, ...] | list[int],
        slansky: bool | None = None,
    ) -> int:
        """Return the multiplicity of `weight` in this representation.

        Args:
            weight (tuple[int, ...] | list[int]): Weight vector in Dynkin
                labels.
            slansky (bool | None, optional): Convention for `weight`. If `None`,
                inherits `self._slansky`. Defaults to None.

        Returns:
            int: Multiplicity of `weight`.
        """
        use_slansky = self._slansky if slansky is None else slansky
        return self.to_representation().weight_multiplicity(
            weight, slansky=use_slansky
        )

    def character(self, fugacities: list | tuple | None = None) -> Any:
        """Compute the character polynomial of this representation.

        Args:
            fugacities (list | tuple | None, optional): Optional sequence of
                Cartan fugacities. Defaults to None.

        Returns:
            Any: Character wrapped in a `SeriesResult`.
        """
        return self.to_representation().character(fugacities=fugacities)

    def branch_to(
        self,
        target_algebra: str | RootSpace,
        rule_index: int = 0,
        slansky: bool = False,
        *,
        embedding_type: str | None = None,
        embedding_index: int | None = None,
    ) -> Any:
        """Decompose this representation into irreps of `target_algebra`.

        Args:
            target_algebra (str | RootSpace): Subalgebra identifier or
                `RootSpace`.
            rule_index (int, optional): Legacy alias for `embedding_index`.
                Defaults to 0.
            slansky (bool, optional): If True, returns decomposed weights in
                Slansky numbering. Defaults to False.
            embedding_type (str | None, optional): Optional filter (`"R"`,
                `"S"`, `"D"`, `"regular"`, `"special"`, `"diagonal"`).
                Defaults to None.
            embedding_index (int | None, optional): Zero-based index selecting
                among inequivalent embeddings. Defaults to None.

        Returns:
            Any: Branched `RepSum` in `target_algebra`.
        """
        return self.to_representation().branch_to(
            target_algebra,
            rule_index=rule_index,
            slansky=slansky,
            embedding_type=embedding_type,
            embedding_index=embedding_index,
        )

    def plot_dynkin(
        self,
        *,
        slansky: bool | None = None,
        show_indices: bool = False,
        highlight_nonzero: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Plot the Dynkin diagram decorated with this highest weight's labels.

        Args:
            slansky (bool | None, optional): Numbering convention override.
                When `None`, inherits `self._slansky`. Defaults to None.
            show_indices (bool, optional): Display 1-based simple-root indices
                inside the node circles. Defaults to False.
            highlight_nonzero (bool, optional): Highlight nodes carrying
                non-zero Dynkin coordinates. Defaults to True.
            **kwargs (Any): Additional styling arguments forwarded to
                `plot_dynkin`.

        Returns:
            Any: Matplotlib `Figure` when `return_fig=True`, otherwise `None`.
        """
        from .plotting import plot_dynkin

        return plot_dynkin(
            self,
            slansky=slansky,
            show_indices=show_indices,
            highlight_nonzero=highlight_nonzero,
            **kwargs,
        )

    def plot_weights(
        self,
        *,
        slansky: bool | None = None,
        show_shells: bool = True,
        show_labels: bool | str = "auto",
        **kwargs: Any,
    ) -> Any:
        """Plot the 2D weight diagram and Freudenthal multiplicity rings.

        Args:
            slansky (bool | None, optional): Numbering convention override.
                Defaults to None.
            show_shells (bool, optional): Connect Weyl-orbit polygons or
                Coxeter shells. Defaults to True.
            show_labels (bool | str, optional): Toggle Dynkin coordinate
                annotations (`True`, `False`, or `"auto"`). Defaults to
                `"auto"`.
            **kwargs (Any): Additional styling arguments forwarded to
                `plot_weights`.

        Returns:
            Any: Matplotlib `Figure` when `return_fig=True`, otherwise `None`.
        """
        from .plotting import plot_weights

        return plot_weights(
            self,
            slansky=slansky,
            show_shells=show_shells,
            show_labels=show_labels,
            **kwargs,
        )

    def plot_branching(
        self,
        target_or_chain: Any,
        *,
        embedding_type: Any = None,
        embedding_index: Any = 0,
        slansky: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        """Plot a symmetry-breaking decomposition tree starting from `self`.

        Args:
            target_or_chain (Any): Target subalgebra or sequence of subalgebras
                along a branching chain.
            embedding_type (Any, optional): Uniform or per-step embedding type
                filter (`"R"`, `"S"`, `"D"`). Defaults to None.
            embedding_index (Any, optional): Uniform or per-step embedding
                index. Defaults to 0.
            slansky (bool | None, optional): Numbering convention override.
                Defaults to None.
            **kwargs (Any): Additional styling arguments forwarded to
                `plot_branching`.

        Returns:
            Any: Matplotlib `Figure` when `return_fig=True`, otherwise `None`.
        """
        from .plotting import plot_branching

        return plot_branching(
            self,
            target_or_chain,
            embedding_type=embedding_type,
            embedding_index=embedding_index,
            slansky=slansky,
            **kwargs,
        )

    def __mul__(self, other: object) -> Any:
        """Multiply tuple by integer or compute tensor product with an irrep.

        When `other` is an integer, preserves standard `tuple` repetition
        semantics. When `other` is a `HighestWeight`, `Representation`, or
        `RepSum`, evaluates the Clebsch--Gordan tensor product decomposition.

        Args:
            other (object): Right-hand operand (`int`, `HighestWeight`,
                `Representation`, or `RepSum`).

        Returns:
            Any: Repeated tuple or `RepSum` tensor product decomposition.
        """
        if isinstance(other, int) and not isinstance(other, bool):
            return super().__mul__(other)
        if isinstance(other, (HighestWeight, Representation)) or hasattr(
            other, "root_space"
        ):
            from .tensor_products import decompose_product

            return decompose_product(self, other)
        return NotImplemented

    def __repr__(self) -> str:
        """Returns string representation with representation name prefix.

        Returns:
            str: Formatted string with representation name prefix.
        """
        nm = self.name
        return f"{nm}: {super().__repr__()}" if nm else super().__repr__()

    def _repr_latex_(self) -> str:
        """Returns formatted LaTeX representation for IPython/Jupyter.

        Returns:
            str: Math-mode LaTeX string for the highest weight.
        """
        nm = self.name
        return (
            rf"${nm} = {super().__repr__()}$"
            if nm
            else rf"${super().__repr__()}$"
        )


class RepresentationList(list):
    """Sequence of highest weights returned for a Lie algebra and dimension.

    Subclasses `list` to preserve direct compatibility with list
    operations, tuple element extraction, slicing, and equality comparisons
    against lists of Dynkin tuples, while providing mapping accessors and
    formatted tabular displays.

    Attributes:
        algebra (str): Cartan identifier of the underlying Lie algebra.
        target_dim (int): Evaluated dimension of the representations.
    """

    algebra: str
    target_dim: int

    def __init__(
        self,
        weights: list[HighestWeight] | None = None,
        algebra: str = "",
        target_dim: int = 0,
    ):
        """Initializes a RepresentationList instance.

        Args:
            weights (list[HighestWeight] | None): List of highest weight
                vectors.
            algebra (str): Cartan identifier of the underlying Lie algebra.
            target_dim (int): Evaluated dimension of the representations.
        """
        super().__init__(weights or [])
        self.algebra = algebra
        self.target_dim = target_dim

    @property
    def names(self) -> list[str]:
        """Returns list of canonical representation names.

        Returns:
            list[str]: Canonical representation names for each entry.
        """
        return [getattr(w, "name", "") for w in self]

    @property
    def by_name(self) -> dict[str, HighestWeight]:
        """Maps canonical representation names to highest weight tuples.

        Returns:
            dict[str, HighestWeight]: Mapping from canonical representation
                name to highest weight tuple.
        """
        return {
            getattr(w, "name", ""): w for w in self if getattr(w, "name", "")
        }

    @property
    def by_weight(self) -> dict[tuple, str]:
        """Maps coordinate tuples to canonical representation names.

        Returns:
            dict[tuple, str]: Mapping from Dynkin coordinate tuple to
                canonical representation name.
        """
        return {tuple(w): getattr(w, "name", "") for w in self}

    def _repr_html_(self) -> str:
        """HTML table representation for Jupyter notebooks.

        Returns:
            str: HTML table markup of the representations.
        """
        rows = [
            f"<tr><td>${getattr(w, 'name', '')}$</td>"
            f"<td><code>{tuple(w)}</code></td>"
            f"<td>{getattr(w, 'dim', self.target_dim)}</td></tr>"
            for w in self
        ]
        return (
            "<table><thead><tr><th>Representation</th>"
            "<th>Highest Weight</th><th>Dimension</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )

    def _repr_latex_(self) -> str:
        """LaTeX table representation for Jupyter/LaTeX export.

        Returns:
            str: LaTeX array markup of the representations.
        """
        rows = [
            rf"{getattr(w, 'name', '')} & {tuple(w)} & "
            rf"{getattr(w, 'dim', self.target_dim)} \\"
            for w in self
        ]
        return (
            r"\begin{array}{ccc}"
            r"\text{Representation} & \text{Highest Weight} & \text{Dimension} "
            r"\\ \hline " + " ".join(rows) + r" \end{array}"
        )


def _get_metric_matrices(root_space: RootSpace) -> tuple[sp.Matrix, np.ndarray]:
    """Computes and caches the exact SymPy and float Cartan metric matrices.

    Args:
        root_space (RootSpace): Lie algebra root space instance.

    Returns:
        tuple[sp.Matrix, np.ndarray]: Pair `(G_sp, G_float)` of exact SymPy
            and floating-point Cartan metric matrices.
    """
    if hasattr(root_space, "_G_sp") and hasattr(root_space, "_G_float"):
        return root_space._G_sp, root_space._G_float

    n = root_space.rank
    if n == 0:
        g_sp = sp.zeros(0, 0)
        g_float = np.zeros((0, 0), dtype=float)
        root_space._G_sp = g_sp
        root_space._G_float = g_float
        return g_sp, g_float

    cartan = root_space.cartan_matrix
    d_diag_int = root_space.D_int.tolist()

    a_sp = sp.Matrix(cartan.tolist())
    d_sp = sp.diag(*d_diag_int)

    try:
        g_sp = a_sp.inv() * d_sp
    except ValueError:
        g_sp = a_sp.pinv() * d_sp
    g_float = np.array(g_sp.tolist(), dtype=float)
    root_space._G_sp = g_sp
    root_space._G_float = g_float
    return g_sp, g_float


class Representation:
    """Computes weights, multiplicities, and invariants for Lie algebra irreps.

    Implements the computation of weights and their multiplicities for a
    finite-dimensional irreducible representation of a semi-simple Lie algebra,
    alongside dimension, quadratic Casimir, Dynkin index, conjugation,
    character, and branching utilities.
    """

    def __init__(
        self,
        root_space: RootSpace | str,
        highest_weight: list | tuple | str | int | HighestWeight | Any,
        slansky: bool = False,
    ):
        """Initializes a representation defined by its highest weight or label.

        Args:
            root_space (RootSpace | str): RootSpace instance or algebra string
                (e.g., `"A2"`, `"SU(3)"`, `"E6"`).
            highest_weight (list | tuple | str | int | HighestWeight): Dynkin
                labels, Slansky dimension label (e.g., `"27"`, `"27bar"`,
                `"16_s"`), common name (`"fundamental"`, `"adjoint"`),
                or unambiguous integer dimension.
            slansky (bool): Whether input labels use Slansky numbering.
        """
        self.root_space = _coerce_root_space(root_space, slansky=slansky)
        resolved_name = ""
        resolved_dim = 0

        if isinstance(highest_weight, Representation):
            hw_tuple = tuple(highest_weight.highest_weight)
            slansky = highest_weight.root_space.slansky
            resolved_name = highest_weight._resolved_name
            resolved_dim = highest_weight._resolved_dim
        elif isinstance(highest_weight, (str, int)) or (
            isinstance(highest_weight, (tuple, list))
            and " + " in self.root_space.algebra
            and any(isinstance(x, str) for x in highest_weight)
        ):
            hw_obj = resolve_representation(
                root_space, highest_weight, slansky=slansky
            )
            hw_tuple = tuple(hw_obj)
            resolved_name = hw_obj._name
            resolved_dim = hw_obj._dim
        else:
            if isinstance(highest_weight, HighestWeight):
                resolved_name = highest_weight._name
                resolved_dim = highest_weight._dim
            hw_tuple = _flatten_weight_if_nested(highest_weight)

        if slansky != self.root_space.slansky:
            if slansky:
                hw_tuple = dynkin_slansky_to_bourbaki(
                    self.root_space.algebra, hw_tuple
                )
            else:
                hw_tuple = dynkin_bourbaki_to_slansky(
                    self.root_space.algebra, hw_tuple
                )

        self._resolved_name = resolved_name
        self._resolved_dim = resolved_dim
        self.highest_weight = HighestWeight(
            hw_tuple,
            name=resolved_name,
            dim=resolved_dim,
            algebra=self.root_space.algebra,
            slansky=self.root_space.slansky,
        )
        self._multiplicities = {}
        self._build_metric_matrix()

        self.dominant_weights = self.root_space.dominant_weight_system(
            tuple(self.highest_weight), slansky=self.root_space.slansky
        )

        def level(weight: tuple[int, ...]) -> int:
            """Computes the root lattice depth below the highest weight.

            Args:
                weight (tuple[int, ...]): Dominant weight Dynkin labels.

            Returns:
                int: Sum of simple root coefficients in `lambda - mu`.
            """
            if self.root_space.rank == 0:
                return 0
            diff_dynkin = np.array(self.highest_weight) - np.array(weight)
            c = np.dot(diff_dynkin, self.root_space.cartan_matrix_inv)
            return round(sum(c))

        self.dominant_weights.sort(key=level)

    def _build_metric_matrix(self):
        """Constructs the symmetric inner product metric `G`.

        Evaluates scalar products `(lambda, mu)` across the dominant weight
        lattice.
        """
        self.G_sp, self.G = _get_metric_matrices(self.root_space)

    @property
    def algebra(self) -> str:
        """Returns the canonical Cartan-Killing label of the Lie algebra.

        Returns:
            str: Canonical Cartan-Killing algebra identifier.
        """
        return self.root_space.algebra

    @property
    def dim(self) -> int:
        """Returns the dimension of the representation.

        Returns:
            int: Dimension of the irreducible representation.
        """
        return self.highest_weight.dim

    @property
    def dimension(self) -> int:
        """Alias for `dim` returning the dimension of the representation.

        Returns:
            int: Dimension of the irreducible representation.
        """
        return self.dim

    @property
    def name(self) -> str:
        """Returns the canonical Slansky/LaTeX name of the representation.

        Returns:
            str: Canonical Slansky representation name.
        """
        return self.highest_weight.name

    @property
    def casimir(self) -> sp.Rational:
        """Returns the exact quadratic Casimir invariant `C_2(lambda)`.

        Returns:
            sp.Rational: Exact quadratic Casimir invariant `C_2(lambda)`.
        """
        return casimir_invariant(
            self.root_space,
            tuple(self.highest_weight),
            slansky=self.root_space.slansky,
        )

    @property
    def index(self) -> int:
        """Returns the Dynkin index of the representation.

        Returns:
            int: Dynkin index of the representation.
        """
        return index_of(
            self.root_space,
            tuple(self.highest_weight),
            slansky=self.root_space.slansky,
        )

    @property
    def is_real(self) -> bool:
        """Returns True if the representation is real or pseudo-real.

        Returns:
            bool: True if the representation is self-conjugate.
        """
        return is_real_irrep(
            self.root_space.algebra,
            tuple(self.highest_weight),
            slansky=self.root_space.slansky,
        )

    @property
    def is_complex(self) -> bool:
        """Returns True if the representation is not self-conjugate.

        Returns:
            bool: True if the representation is complex.
        """
        return is_complex_irrep(
            self.root_space.algebra,
            tuple(self.highest_weight),
            slansky=self.root_space.slansky,
        )

    @property
    def frobenius_schur(self) -> int:
        """Returns the Frobenius--Schur indicator (`-1`, `0`, or `+1`).

        Returns:
            int: `+1` if strictly real (orthogonal), `-1` if pseudoreal
                (symplectic), or `0` if complex.
        """
        return frobenius_schur_indicator(
            self.root_space.algebra,
            tuple(self.highest_weight),
            slansky=self.root_space.slansky,
        )

    @property
    def conjugate_weight(self) -> HighestWeight:
        """Returns the highest weight of the conjugate representation.

        Returns:
            HighestWeight: Highest weight of the conjugate representation.
        """
        cw = get_conjugate_weight(
            self.root_space.algebra,
            tuple(self.highest_weight),
            slansky=self.root_space.slansky,
        )
        return HighestWeight(
            cw,
            dim=self.dim,
            algebra=self.root_space.algebra,
            slansky=self.root_space.slansky,
        )

    @property
    def conjugate(self) -> "Representation":
        """Returns the complex-conjugate `Representation` instance.

        Returns:
            Representation: Complex-conjugate irreducible representation.
        """
        return Representation(
            self.root_space,
            self.conjugate_weight,
            slansky=self.root_space.slansky,
        )

    @property
    def weights(self) -> dict[HighestWeight, int]:
        """Returns the full weight system `{HighestWeight: multiplicity}`.

        Returns:
            dict[HighestWeight, int]: Mapping from weight vectors in the
                Dynkin basis to their integer multiplicities.
        """
        full = self.generate_full_weight_system(slansky=self.root_space.slansky)
        return {
            HighestWeight(
                w,
                algebra=self.root_space.algebra,
                slansky=self.root_space.slansky,
            ): int(m)
            for w, m in full
        }

    @property
    def orthogonal_weights(self) -> dict[tuple, int]:
        """Returns the full weight system in the orthogonal basis.

        Returns:
            dict[tuple, int]: Mapping from orthogonal weight coordinates to
                their integer multiplicities.
        """
        return {
            w_ort: int(m)
            for w_ort, m in self.generate_orthogonal_weight_system()
        }

    def weight_multiplicity(
        self, weight: tuple[int, ...] | list[int], slansky: bool = False
    ) -> int:
        """Returns the multiplicity of any weight (dominant or non-dominant).

        Args:
            weight (tuple[int, ...] | list[int]): Weight vector in the Dynkin
                basis.
            slansky (bool): If True, interprets `weight` in Slansky numbering.

        Returns:
            int: Multiplicity of `weight` in the representation.
        """
        weight = _flatten_weight_if_nested(weight)
        dom_w = self.reflect_to_dominant(weight, slansky=slansky)
        if slansky != self.root_space.slansky:
            if slansky:
                dom_w = dynkin_slansky_to_bourbaki(
                    self.root_space.algebra, dom_w
                )
            else:
                dom_w = dynkin_bourbaki_to_slansky(
                    self.root_space.algebra, dom_w
                )
        if dom_w not in self.dominant_weights:
            return 0
        return int(
            self.weight_multiplicity_dominant(
                dom_w, slansky=self.root_space.slansky
            )
        )

    def character(self, fugacities: list | tuple | None = None) -> Any:
        """Computes the character of the representation as a `SeriesResult`.

        Args:
            fugacities (list | tuple | None): Optional sequence of symbolic
                Cartan fugacities.

        Returns:
            Any: Character polynomial wrapped in a `SeriesResult`.
        """
        from .characters import irrep_character

        return irrep_character(
            self.root_space.algebra,
            tuple(self.highest_weight),
            fugacities=fugacities,
            slansky=self.root_space.slansky,
        )

    def branch_to(
        self,
        target_algebra: str | RootSpace,
        rule_index: int = 0,
        slansky: bool = False,
        *,
        embedding_type: str | None = None,
        embedding_index: int | None = None,
    ) -> Any:
        """Decomposes the representation into irreps of a subalgebra.

        Args:
            target_algebra (str | RootSpace): Subalgebra identifier or
                `RootSpace` instance.
            rule_index (int, optional): Legacy alias for `embedding_index`.
                Defaults to 0.
            slansky (bool, optional): If True, returns decomposed weights in
                Slansky numbering. Defaults to False.
            embedding_type (str | None, optional): Optional filter (`"R"`,
                `"S"`, `"D"`, `"regular"`, `"special"`, `"diagonal"`).
                Defaults to None.
            embedding_index (int | None, optional): Zero-based index selecting
                among inequivalent embeddings. Defaults to None.

        Returns:
            Any: Direct-sum `RepSum` decomposition under `target_algebra`.
        """
        from .branching_rules import decompose_irrep

        use_slansky = slansky or self.root_space.slansky
        idx = embedding_index if embedding_index is not None else rule_index
        return decompose_irrep(
            self.root_space.algebra,
            canonicalize_algebra(target_algebra),
            tuple(self.highest_weight),
            embedding_type=embedding_type,
            embedding_index=idx,
            slansky=use_slansky,
        )

    def __eq__(self, other: object) -> bool:
        """Checks equality by algebra and Bourbaki highest weight.

        Args:
            other (object): Object to compare against.

        Returns:
            bool: True if both represent the same algebra and highest weight.
        """
        if not isinstance(other, Representation):
            return NotImplemented
        return self.root_space.algebra == other.root_space.algebra and tuple(
            self.highest_weight
        ) == tuple(other.highest_weight)

    def __hash__(self) -> int:
        """Returns hash over algebra and Bourbaki highest weight.

        Returns:
            int: Hash value derived from algebra and highest weight tuple.
        """
        return hash((self.root_space.algebra, tuple(self.highest_weight)))

    def __repr__(self) -> str:
        """Returns developer string representation.

        Returns:
            str: Unambiguous constructor-style string representation.
        """
        return (
            f"Representation({self.root_space.algebra!r}, "
            f"{tuple(self.highest_weight)}, name={self.name!r}, dim={self.dim})"
        )

    def __str__(self) -> str:
        """Returns human-readable string representation.

        Returns:
            str: Formatted summary with Slansky name, weight, and dimension.
        """
        hw_t = tuple(self.highest_weight)
        return (
            f"{self.name} {hw_t} of {self.root_space.algebra} (dim={self.dim})"
        )

    def _repr_latex_(self) -> str:
        r"""Returns LaTeX summary for IPython/Jupyter.

        Returns:
            str: Math-mode LaTeX string with dimension, Casimir, and index.
        """
        hw_t = tuple(self.highest_weight)
        alg = self.root_space.algebra
        return (
            rf"${self.name} = {hw_t}_{{{alg}}}"
            rf" \quad (\dim = {self.dim},\; C_2 = {sp.latex(self.casimir)},"
            rf"\; I = {self.index})$"
        )

    def _repr_html_(self) -> str:
        """Returns HTML summary table for Jupyter notebooks.

        Returns:
            str: HTML table markup displaying representation invariants.
        """
        reality = "Real / Pseudo-real" if self.is_real else "Complex"
        return (
            "<table>"
            "<thead><tr><th>Algebra</th><th>Name</th><th>Highest Weight</th>"
            "<th>Dimension</th><th>Casimir $C_2$</th><th>Index $I$</th>"
            "<th>Reality</th></tr></thead>"
            f"<tbody><tr><td>{self.root_space.algebra}</td>"
            f"<td>${self.name}$</td>"
            f"<td><code>{tuple(self.highest_weight)}</code></td>"
            f"<td>{self.dim}</td>"
            f"<td>${sp.latex(self.casimir)}$</td>"
            f"<td>{self.index}</td>"
            f"<td>{reality}</td></tr></tbody></table>"
        )

    def inner_product(
        self,
        weight1: tuple[int, ...] | list[int],
        weight2: tuple[int, ...] | list[int],
        slansky: bool = False,
    ) -> float:
        """Computes inner product between two weights using Cartan metric.

        Evaluates the inner product in the Dynkin basis (floating point for
        performance).

        Args:
            weight1 (tuple[int, ...] | list[int]): First weight vector in
                Dynkin labels.
            weight2 (tuple[int, ...] | list[int]): Second weight vector in
                Dynkin labels.
            slansky (bool): If True, interprets weights in Slansky numbering.

        Returns:
            float: Floating-point Cartan metric inner product.
        """
        if slansky != self.root_space.slansky:
            if slansky:
                weight1 = dynkin_slansky_to_bourbaki(
                    self.root_space.algebra, weight1
                )
                weight2 = dynkin_slansky_to_bourbaki(
                    self.root_space.algebra, weight2
                )
            else:
                weight1 = dynkin_bourbaki_to_slansky(
                    self.root_space.algebra, weight1
                )
                weight2 = dynkin_bourbaki_to_slansky(
                    self.root_space.algebra, weight2
                )
        v1 = np.array(weight1, dtype=float)
        v2 = np.array(weight2, dtype=float)
        return float(np.dot(v1, np.dot(self.G, v2)))

    def exact_inner_product(
        self,
        weight1: tuple[int, ...] | list[int],
        weight2: tuple[int, ...] | list[int],
        slansky: bool = False,
    ) -> sp.Rational:
        """Computes exact rational inner product between two weights.

        Uses the exact SymPy Cartan metric in the Dynkin basis.

        Args:
            weight1 (tuple[int, ...] | list[int]): First weight vector in
                Dynkin labels.
            weight2 (tuple[int, ...] | list[int]): Second weight vector in
                Dynkin labels.
            slansky (bool): If True, interprets weights in Slansky numbering.

        Returns:
            sp.Rational: Exact rational Cartan metric inner product.
        """
        if slansky != self.root_space.slansky:
            if slansky:
                weight1 = dynkin_slansky_to_bourbaki(
                    self.root_space.algebra, weight1
                )
                weight2 = dynkin_slansky_to_bourbaki(
                    self.root_space.algebra, weight2
                )
            else:
                weight1 = dynkin_bourbaki_to_slansky(
                    self.root_space.algebra, weight1
                )
                weight2 = dynkin_bourbaki_to_slansky(
                    self.root_space.algebra, weight2
                )
        v1 = sp.Matrix(weight1).T
        v2 = sp.Matrix(weight2)
        return (v1 * self.G_sp * v2)[0, 0]

    def reflect_to_dominant(
        self,
        weight: tuple[int, ...] | list[int],
        slansky: bool = False,
    ) -> tuple[int, ...]:
        """Reflects a weight into the dominant Weyl chamber.

        Sequentially applies Weyl reflections on coordinates with negative
        Dynkin labels until the resulting weight lies in the dominant chamber.

        Args:
            weight (tuple[int, ...] | list[int]): Weight vector in Dynkin
                labels.
            slansky (bool): If True, interprets and returns weight in Slansky
                numbering.

        Returns:
            tuple[int, ...]: Dominant weight representative in the Weyl orbit.
        """
        if slansky != self.root_space.slansky:
            if slansky:
                weight = dynkin_slansky_to_bourbaki(
                    self.root_space.algebra, weight
                )
            else:
                weight = dynkin_bourbaki_to_slansky(
                    self.root_space.algebra, weight
                )
        curr = tuple(weight)
        while not all(
            curr[i] >= 0
            for i in range(self.root_space.rank)
            if self.root_space.cartan_matrix[i, i] > 0
        ):
            for i in range(self.root_space.rank):
                if self.root_space.cartan_matrix[i, i] > 0 and curr[i] < 0:
                    curr = self.root_space.weyl_reflect(
                        curr, i, slansky=self.root_space.slansky
                    )
        if slansky != self.root_space.slansky:
            if slansky:
                curr = dynkin_bourbaki_to_slansky(self.root_space.algebra, curr)
            else:
                curr = dynkin_slansky_to_bourbaki(self.root_space.algebra, curr)
        return curr

    def weight_multiplicity_dominant(
        self,
        dominant_weight: tuple[int, ...] | list[int],
        slansky: bool = False,
    ) -> int | sp.Rational:
        """Computes multiplicity of a dominant weight via Freudenthal's formula.

        Evaluates Freudenthal's multiplicity formula recursively.

        Args:
            dominant_weight (tuple[int, ...] | list[int]): Dominant weight
                vector in Dynkin labels.
            slansky (bool): If True, interprets `dominant_weight` in Slansky
                numbering.

        Returns:
            int | sp.Rational: Multiplicity of the dominant weight.
        """
        if slansky != self.root_space.slansky:
            if slansky:
                dominant_weight = dynkin_slansky_to_bourbaki(
                    self.root_space.algebra, dominant_weight
                )
            else:
                dominant_weight = dynkin_bourbaki_to_slansky(
                    self.root_space.algebra, dominant_weight
                )

        if dominant_weight in self._multiplicities:
            return self._multiplicities[dominant_weight]

        if dominant_weight == tuple(self.highest_weight):
            self._multiplicities[dominant_weight] = sp.Rational(1)
            return sp.Rational(1)

        rho = tuple(
            1 if self.root_space.cartan_matrix[i, i] > 0 else 0
            for i in range(self.root_space.rank)
        )
        lambda_rho = tuple(
            x + y for x, y in zip(self.highest_weight, rho, strict=False)
        )
        mu_rho = tuple(
            x + y for x, y in zip(dominant_weight, rho, strict=False)
        )

        denom = self.inner_product(
            lambda_rho, lambda_rho, slansky=self.root_space.slansky
        ) - self.inner_product(mu_rho, mu_rho, slansky=self.root_space.slansky)
        if denom == 0:
            return sp.Rational(0)

        total = sp.Rational(0)
        pos_roots_d = self.root_space.get_positive_roots_dynkin()

        for alpha in pos_roots_d:
            k = 1
            while True:
                w_k = tuple(
                    dominant_weight[i] + k * alpha[i]
                    for i in range(self.root_space.rank)
                )
                ref_w_k = self.reflect_to_dominant(
                    w_k, slansky=self.root_space.slansky
                )
                if ref_w_k not in self.dominant_weights:
                    break
                m_wk = self.weight_multiplicity_dominant(
                    ref_w_k, slansky=self.root_space.slansky
                )
                if m_wk == 0:
                    break
                term = m_wk * self.inner_product(
                    w_k, alpha, slansky=self.root_space.slansky
                )
                total += term
                k += 1

        mult = round((2 * total) / denom)
        self._multiplicities[dominant_weight] = mult
        return mult

    def generate_full_weight_system(
        self, slansky: bool = False
    ) -> list[tuple[tuple[int, ...], int | sp.Rational]]:
        """Generates complete set of weights and multiplicities.

        Constructs the full Weyl orbits of the dominant weights.

        Args:
            slansky (bool): If True, returns weights in Slansky numbering.

        Returns:
            list[tuple[tuple[int, ...], int | sp.Rational]]: Sequence of
                `(weight, multiplicity)` pairs spanning all Weyl orbits.
        """
        system = []
        for dom_w in self.dominant_weights:
            m = self.weight_multiplicity_dominant(
                dom_w, slansky=self.root_space.slansky
            )
            if m > 0:
                orbit = {dom_w}
                queue = collections.deque([dom_w])
                while queue:
                    w = queue.popleft()
                    for i in range(self.root_space.rank):
                        if (
                            self.root_space.cartan_matrix[i, i] > 0
                            and w[i] != 0
                        ):
                            new_w = self.root_space.weyl_reflect(
                                w, i, slansky=self.root_space.slansky
                            )
                            if new_w not in orbit:
                                orbit.add(new_w)
                                queue.append(new_w)
                for w in orbit:
                    if slansky != self.root_space.slansky:
                        if slansky:
                            w = dynkin_bourbaki_to_slansky(
                                self.root_space.algebra, w
                            )
                        else:
                            w = dynkin_slansky_to_bourbaki(
                                self.root_space.algebra, w
                            )
                    system.append((w, m))
        return system

    def generate_orthogonal_weight_system(
        self,
    ) -> list[tuple[tuple[Any, ...], int | sp.Rational]]:
        """Maps full weight system from Dynkin basis to orthogonal basis.

        Uses the Omega matrix for coordinate transformation.

        Returns:
            list[tuple[tuple[Any, ...], int | sp.Rational]]: Sequence of
                `(orthogonal_weight, multiplicity)` pairs.
        """
        system = self.generate_full_weight_system(
            slansky=self.root_space.slansky
        )
        omega = self.root_space.get_omega_matrix()
        ort_system = []
        for w, m in system:
            c = sp.Matrix(w).T
            w_ort = c * omega
            ort_system.append((tuple(w_ort.tolist()[0]), m))
        return ort_system

    def __mul__(self, other: object) -> Any:
        """Computes tensor product decomposition with another representation.

        Args:
            other (object): Right-hand operand (`Representation`,
                `HighestWeight`, or `RepSum`).

        Returns:
            Any: Direct-sum `RepSum` tensor product decomposition, or
                `NotImplemented`.
        """
        if isinstance(other, (Representation, HighestWeight)) or hasattr(
            other, "root_space"
        ):
            from .tensor_products import decompose_product

            return decompose_product(self, other)
        return NotImplemented

    def plot_dynkin(
        self,
        *,
        slansky: bool | None = None,
        show_indices: bool = False,
        highlight_nonzero: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Plot the Dynkin diagram decorated with this representation's labels.

        Args:
            slansky (bool | None, optional): Numbering convention override.
                When `None`, inherits `self.root_space.slansky`. Defaults to
                None.
            show_indices (bool, optional): Display 1-based simple-root indices
                inside the node circles. Defaults to False.
            highlight_nonzero (bool, optional): Highlight nodes carrying
                non-zero Dynkin coordinates. Defaults to True.
            **kwargs (Any): Additional styling arguments forwarded to
                `plot_dynkin`.

        Returns:
            Any: Matplotlib `Figure` when `return_fig=True`, otherwise `None`.
        """
        from .plotting import plot_dynkin

        return plot_dynkin(
            self,
            slansky=slansky,
            show_indices=show_indices,
            highlight_nonzero=highlight_nonzero,
            **kwargs,
        )

    def plot_weights(
        self,
        *,
        slansky: bool | None = None,
        show_shells: bool = True,
        show_labels: bool | str = "auto",
        **kwargs: Any,
    ) -> Any:
        """Plot the 2D weight diagram and Freudenthal multiplicity rings.

        Args:
            slansky (bool | None, optional): Numbering convention override.
                Defaults to None.
            show_shells (bool, optional): Connect Weyl-orbit polygons or
                Coxeter shells. Defaults to True.
            show_labels (bool | str, optional): Toggle Dynkin coordinate
                annotations (`True`, `False`, or `"auto"`). Defaults to
                `"auto"`.
            **kwargs (Any): Additional styling arguments forwarded to
                `plot_weights`.

        Returns:
            Any: Matplotlib `Figure` when `return_fig=True`, otherwise `None`.
        """
        from .plotting import plot_weights

        return plot_weights(
            self,
            slansky=slansky,
            show_shells=show_shells,
            show_labels=show_labels,
            **kwargs,
        )

    def plot_branching(
        self,
        target_or_chain: Any,
        *,
        embedding_type: Any = None,
        embedding_index: Any = 0,
        slansky: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        """Plot a symmetry-breaking decomposition tree starting from `self`.

        Args:
            target_or_chain (Any): Target subalgebra or sequence of subalgebras
                along a branching chain.
            embedding_type (Any, optional): Uniform or per-step embedding type
                filter (`"R"`, `"S"`, `"D"`). Defaults to None.
            embedding_index (Any, optional): Uniform or per-step embedding
                index. Defaults to 0.
            slansky (bool | None, optional): Numbering convention override.
                Defaults to None.
            **kwargs (Any): Additional styling arguments forwarded to
                `plot_branching`.

        Returns:
            Any: Matplotlib `Figure` when `return_fig=True`, otherwise `None`.
        """
        from .plotting import plot_branching

        return plot_branching(
            self,
            target_or_chain,
            embedding_type=embedding_type,
            embedding_index=embedding_index,
            slansky=slansky,
            **kwargs,
        )


def irrep(
    algebra: str | RootSpace,
    spec: Any,
    slansky: bool = False,
) -> Representation:
    """Instantiate an irreducible `Representation` of `algebra`.

    Convenience factory accepting Cartan or physics algebra names alongside
    Dynkin tuples, Slansky dimensional strings (`"27"`, `"27bar"`, `"16_s"`),
    symbolic aliases (`"fundamental"`, `"adjoint"`, `"spinor"`), or
    unambiguous integer dimensions.

    Args:
        algebra (str | RootSpace): Lie algebra identifier or `RootSpace`.
        spec (Any): Representation specification.
        slansky (bool, optional): If True, interprets `spec` in the Slansky
            numbering convention. Defaults to False.

    Returns:
        Representation: Instantiated `Representation`.
    """
    return Representation(algebra, spec, slansky=slansky)


# ===========================================================================
# Section 2: Algebraic Invariants & Metric Operations
# ===========================================================================


def _coerce_rs_and_weight(
    root_space: RootSpace | str | Representation | HighestWeight,
    highest_weight: Any = None,
    slansky: bool = False,
) -> tuple[RootSpace, tuple[int, ...], bool]:
    """Coerces `(root_space, highest_weight)` into `(RootSpace, tuple)`.

    Args:
        root_space (RootSpace | str | Representation | HighestWeight): Lie
            algebra root space, Cartan string, `Representation`, or bound
            `HighestWeight` instance.
        highest_weight (Any): Highest weight tuple, dimension, or label when
            `root_space` is not a `Representation` or bound `HighestWeight`.
        slansky (bool): Whether input coordinates use Slansky numbering.

    Returns:
        tuple[RootSpace, tuple[int, ...], bool]: Coerced `(RootSpace, weight,
            slansky)` triple.

    Raises:
        ValueError: If `highest_weight` is omitted when `root_space` is not a
            `Representation` or bound `HighestWeight`.
    """
    if isinstance(root_space, Representation) and highest_weight is None:
        return (
            root_space.root_space,
            tuple(root_space.highest_weight),
            root_space.root_space.slansky,
        )
    if (
        isinstance(root_space, HighestWeight)
        and highest_weight is None
        and root_space.algebra
    ):
        rs = RootSpace(root_space.algebra, slansky=root_space._slansky)
        return rs, _flatten_weight_if_nested(root_space), root_space._slansky

    rs = _coerce_root_space(root_space, slansky=slansky)
    if highest_weight is None:
        raise ValueError("highest_weight specification must be provided.")
    if isinstance(highest_weight, (str, int, Representation)) or (
        isinstance(highest_weight, (tuple, list))
        and " + " in rs.algebra
        and any(isinstance(x, str) for x in highest_weight)
    ):
        hw = tuple(
            resolve_representation(root_space, highest_weight, slansky=slansky)
        )
    else:
        hw = _flatten_weight_if_nested(highest_weight)
    return rs, hw, slansky


def weyl_dimension(
    root_space: RootSpace | str | Representation | HighestWeight,
    highest_weight: tuple | list | str | int | None = None,
    slansky: bool = False,
) -> int:
    r"""Computes dimension of an irrep via the Weyl dimension formula.

    Scales inner products by the diagonal Cartan metric to account for
    non-simply laced root systems, computing the product over all positive
    roots natively.

    Args:
        root_space (RootSpace | str | Representation | HighestWeight): Lie
            algebra root space instance, algebra string, `Representation`, or
            bound `HighestWeight`.
        highest_weight (tuple | list | str | int | None): Highest weight Dynkin
            coefficients or representation spec.
        slansky (bool): If True, interprets labels in Slansky convention.

    Returns:
        int: Dimension of the irreducible representation.
    """
    root_space, highest_weight, slansky = _coerce_rs_and_weight(
        root_space, highest_weight, slansky=slansky
    )
    if slansky != root_space.slansky:
        if slansky:
            highest_weight = dynkin_slansky_to_bourbaki(
                root_space.algebra, highest_weight
            )
        else:
            highest_weight = dynkin_bourbaki_to_slansky(
                root_space.algebra, highest_weight
            )
    rho = np.ones(root_space.rank, dtype=int)
    hw_rho = np.array(highest_weight) + rho
    pos_roots_simple = root_space.get_positive_roots_simple()

    if not pos_roots_simple:
        return 1

    pos_roots_matrix = np.array(pos_roots_simple)  # shape: (num_roots, n)
    d_int = root_space.D_int
    hw_rho_scaled = hw_rho * d_int
    rho_scaled = rho * d_int

    num_dots = np.dot(pos_roots_matrix, hw_rho_scaled).astype(object)
    den_dots = np.dot(pos_roots_matrix, rho_scaled).astype(object)

    num = np.prod(num_dots)
    den = np.prod(den_dots)
    return int(num // den)


def casimir_invariant(
    root_space: RootSpace | str | Representation | HighestWeight,
    highest_weight: tuple | list | str | int | None = None,
    slansky: bool = False,
) -> sp.Rational:
    """Computes quadratic Casimir `C_2(lambda)` for a representation.

    Evaluates inner product `(1/2) <lambda, lambda + 2*rho>` in the Dynkin
    basis using the Cartan metric `G`.

    Args:
        root_space (RootSpace | str | Representation | HighestWeight): Lie
            algebra root space instance, algebra string, `Representation`, or
            bound `HighestWeight`.
        highest_weight (tuple | list | str | int | None): Highest weight Dynkin
            coefficients or representation spec.
        slansky (bool): If True, interprets labels in Slansky convention.

    Returns:
        sp.Rational: Exact quadratic Casimir invariant.
    """
    root_space, highest_weight, slansky = _coerce_rs_and_weight(
        root_space, highest_weight, slansky=slansky
    )
    if slansky != root_space.slansky:
        if slansky:
            highest_weight = dynkin_slansky_to_bourbaki(
                root_space.algebra, highest_weight
            )
        else:
            highest_weight = dynkin_bourbaki_to_slansky(
                root_space.algebra, highest_weight
            )
    if root_space.rank == 0:
        return sp.Rational(0)
    g_sp, _ = _get_metric_matrices(root_space)
    rho = tuple(
        1 if root_space.cartan_matrix[i, i] > 0 else 0
        for i in range(root_space.rank)
    )
    highest_weight_plus_2rho = tuple(
        highest_weight[i] + 2 * rho[i] for i in range(root_space.rank)
    )
    v1 = sp.Matrix(highest_weight).T
    v2 = sp.Matrix(highest_weight_plus_2rho)
    val = (v1 * g_sp * v2)[0, 0]
    return sp.Rational(val, 2)


def _simple_long_root_index(algebra: str, hw_bourbaki: tuple[int, ...]) -> int:
    """Compute exact long-root-normalized Dynkin index `l(R) = 2*T(R)` on `g`.

    Args:
        algebra (str): Simple Cartan--Killing identifier (`"A1"`, `"G2"`, ...).
        hw_bourbaki (tuple[int, ...]): Dominant highest weight in Bourbaki
            ordering.

    Returns:
        int: Non-negative integer Dynkin index normalized so `l(adj) = 2*h^v`.
    """
    rs = RootSpace(algebra, slansky=False)
    dim = weyl_dimension(rs, hw_bourbaki, slansky=False)
    c2_short = casimir_invariant(rs, hw_bourbaki, slansky=False)
    max_d = int(np.max(rs.D_int)) if len(rs.D_int) > 0 else 1
    return int((dim * c2_short * 2) / (max_d * dim_of(algebra)))


def index_of(
    root_space: RootSpace | str | Representation | HighestWeight,
    highest_weight: tuple | list | str | int | None = None,
    slansky: bool = False,
    *,
    per_factor: bool = False,
) -> int | tuple[int, ...]:
    """Computes the long-root-normalized integer Dynkin index `l(lambda)`.

    For a simple Lie algebra `g` with `(alpha_long, alpha_long) = 2`, evaluates
    `l(lambda) = 2 * T(lambda) = (2 * dim(lambda) * C_2_short(lambda)) /
    (max(D_int) * dim(g))`, satisfying `l(adj) = 2 * h^v(g)` across all nine
    Cartan series. For composite or reductive direct-sum algebras `g = +_a g_a`
    (including `D_2 ~= A_1 + A_1` and `U(N) ~= A_{N-1} + U(1)`), evaluates each
    simple ideal's exact index `l_{g_a}(V_a) * prod_{b != a} dim(V_b)` and
    returns their sum (or the per-ideal tuple when `per_factor=True`).

    Args:
        root_space (RootSpace | str | Representation | HighestWeight): Lie
            algebra root space instance, algebra string, `Representation`, or
            bound `HighestWeight`.
        highest_weight (tuple | list | str | int | None): Highest weight Dynkin
            coefficients or representation spec.
        slansky (bool): If True, interprets labels in Slansky convention.
        per_factor (bool, optional): If True, returns a tuple of per-ideal
            Dynkin indices instead of their scalar sum. Defaults to False.

    Returns:
        int | tuple[int, ...]: Integer Dynkin index (or per-ideal tuple when
            `per_factor=True`).
    """
    root_space, highest_weight, slansky = _coerce_rs_and_weight(
        root_space, highest_weight, slansky=slansky
    )
    if slansky != root_space.slansky:
        if slansky:
            highest_weight = dynkin_slansky_to_bourbaki(
                root_space.algebra, highest_weight
            )
        else:
            highest_weight = dynkin_bourbaki_to_slansky(
                root_space.algebra, highest_weight
            )

    alg = root_space.algebra
    if alg == "A0" or root_space.rank == 0:
        return () if per_factor else 0
    if alg == "U1":
        return (0,) if per_factor else 0

    hw_bourbaki = (
        dynkin_slansky_to_bourbaki(alg, highest_weight)
        if root_space.slansky
        else tuple(int(x) for x in highest_weight)
    )

    if alg == "D2" or " + " in alg:
        raw_comps = (
            ["D2"]
            if alg == "D2"
            else [c.strip() for c in alg.split("+") if c.strip()]
        )
        ideals: list[str] = []
        for comp in raw_comps:
            if comp == "D2":
                ideals.extend(["A1", "A1"])
            elif comp != "A0":
                ideals.append(comp)
        if not ideals:
            return () if per_factor else 0

        sub_hws: list[tuple[int, ...]] = []
        dims: list[int] = []
        offset = 0
        for ideal in ideals:
            rk_i = rank_of(ideal)
            sub_w = hw_bourbaki[offset : offset + rk_i]
            offset += rk_i
            sub_hws.append(sub_w)
            dims.append(
                1
                if ideal in ("U1", "A0")
                else weyl_dimension(ideal, sub_w, slansky=False)
            )

        factor_indices: list[int] = []
        for idx_a, (ideal, sub_w) in enumerate(
            zip(ideals, sub_hws, strict=True)
        ):
            if ideal in ("U1", "A0"):
                factor_indices.append(0)
            else:
                l_a = _simple_long_root_index(ideal, sub_w)
                spec_dim = math.prod(
                    dims[idx_b]
                    for idx_b in range(len(ideals))
                    if idx_b != idx_a
                )
                factor_indices.append(int(l_a * spec_dim))
        return tuple(factor_indices) if per_factor else int(sum(factor_indices))

    val = _simple_long_root_index(alg, hw_bourbaki)
    return (val,) if per_factor else val


# ===========================================================================
# Section 3: Outer Automorphisms & Reality Properties
# ===========================================================================


def get_conjugate_weight(
    algebra: str | RootSpace, highest_weight: Any, slansky: bool = False
) -> tuple:
    """Computes highest weight of conjugate representation `bar(lambda)`.

    The conjugation automorphism is explicitly applied onto the Dynkin labels,
    operating natively within the Bourbaki convention. Supports composite
    direct-sum algebras (`" + "`) with either flat or nested component weight
    tuples.

    Args:
        algebra (str | RootSpace): Cartan identifier or RootSpace of the
            Lie algebra.
        highest_weight (tuple | list | str | int): Highest weight Dynkin
            coefficients or representation spec.
        slansky (bool): If True, interprets and returns labels in Slansky
            convention.

    Returns:
        tuple: Conjugated highest weight Dynkin coefficients.
    """
    algebra = canonicalize_algebra(algebra)
    if " + " in algebra:
        comps = [c.strip() for c in algebra.split("+") if c.strip()]
        if (
            isinstance(highest_weight, (tuple, list))
            and len(highest_weight) == len(comps)
            and all(isinstance(x, (tuple, list)) for x in highest_weight)
        ):
            return tuple(
                get_conjugate_weight(c, w, slansky=slansky)
                for c, w in zip(comps, highest_weight, strict=True)
            )
        if isinstance(highest_weight, (str, int, Representation)):
            highest_weight = tuple(
                resolve_representation(algebra, highest_weight, slansky=slansky)
            )
        else:
            highest_weight = _flatten_weight_if_nested(highest_weight)
        out: list[int] = []
        offset = 0
        for c in comps:
            rk = rank_of(c)
            sub_w = highest_weight[offset : offset + rk]
            out.extend(get_conjugate_weight(c, sub_w, slansky=slansky))
            offset += rk
        return tuple(out)

    if isinstance(highest_weight, (str, int, Representation)):
        highest_weight = tuple(
            resolve_representation(algebra, highest_weight, slansky=slansky)
        )

    if slansky and algebra not in ("U1", "A0"):
        highest_weight = dynkin_slansky_to_bourbaki(algebra, highest_weight)

    if algebra == "A0":
        res: tuple[int, ...] = ()
    elif algebra == "U1":
        res = tuple(-x for x in highest_weight)
    else:
        fam = algebra[0]
        n = int(algebra[1:]) if len(algebra) > 1 else 0

        if fam == "A":
            res = tuple(highest_weight[::-1])
        elif fam == "D" and n % 2 != 0:
            res = tuple(
                list(highest_weight[:-2])
                + [highest_weight[-1], highest_weight[-2]]
            )
        elif fam == "E" and n == 6:
            # Bourbaki E6 conjugation swaps nodes 1 <-> 6, 3 <-> 5
            res = (
                highest_weight[5],
                highest_weight[1],
                highest_weight[4],
                highest_weight[3],
                highest_weight[2],
                highest_weight[0],
            )
        else:
            # B, C, F, G, E7, E8, and even-n D are self-conjugate
            res = tuple(highest_weight)

    if slansky and algebra not in ("U1", "A0"):
        res = dynkin_bourbaki_to_slansky(algebra, res)
    return res


def get_conjugate_irrep(
    algebra: str | object,
    irrep: tuple | object | None = None,
    slansky: bool = False,
) -> tuple | object:
    """Evaluates conjugation transformation over a representation structure.

    Serves as the LieART equivalent to `Bar` and `ConjugateIrrep`. Maps the
    conjugation automorphism across the entire weight space, translating
    keys `lambda -> bar(lambda)` while preserving multiplicities.

    Args:
        algebra (str | object): Cartan algebra string, `Representation`,
            bound `HighestWeight`, or self-contained `RepSum` instance.
        irrep (tuple | object | None): Highest-weight Dynkin tuple or `RepSum`
            instance when `algebra` is a string.
        slansky (bool): If True, interprets and returns Dynkin labels in the
            Slansky convention.

    Returns:
        tuple | object: Conjugated highest-weight tuple, `Representation`, or
            `RepSum` instance.

    Raises:
        ValueError: If `irrep` is omitted when `algebra` is a string.
    """
    if isinstance(algebra, Representation) and irrep is None:
        return algebra.conjugate
    if isinstance(irrep, Representation):
        return irrep.conjugate
    if isinstance(algebra, HighestWeight) and irrep is None and algebra.algebra:
        return algebra.conjugate
    if hasattr(algebra, "root_space") and isinstance(algebra, dict):
        rep_obj = algebra
        result = type(rep_obj)(rep_obj.root_space)
        alg = rep_obj.root_space.algebra
        use_slansky = slansky or getattr(rep_obj.root_space, "slansky", False)
        for w, m in rep_obj.items():
            result[get_conjugate_weight(alg, w, slansky=use_slansky)] = m
        return result
    if hasattr(irrep, "root_space") and isinstance(irrep, dict):
        result = type(irrep)(irrep.root_space)
        alg = irrep.root_space.algebra
        use_slansky = slansky or getattr(irrep.root_space, "slansky", False)
        for w, m in irrep.items():
            result[get_conjugate_weight(alg, w, slansky=use_slansky)] = m
        return result
    if irrep is None:
        raise ValueError("irrep must be provided when algebra is a string.")
    return get_conjugate_weight(algebra, irrep, slansky=slansky)


def is_real_irrep(
    algebra: str | RootSpace | Representation | HighestWeight,
    highest_weight: Any = None,
    slansky: bool = False,
) -> bool:
    """Assesses whether an irreducible representation is real or pseudo-real.

    Verifies if it is invariant under conjugation `bar(lambda) = lambda`.

    Args:
        algebra (str | RootSpace | Representation | HighestWeight): Cartan
            identifier, `RootSpace`, `Representation`, or bound `HighestWeight`.
        highest_weight (tuple | str | int | None): Highest weight Dynkin
            coefficients or representation spec.
        slansky (bool): If True, interprets labels in Slansky convention.

    Returns:
        bool: True if the representation is self-conjugate (real or
            pseudo-real).
    """
    if isinstance(algebra, Representation) and highest_weight is None:
        return algebra.is_real
    if (
        isinstance(algebra, HighestWeight)
        and highest_weight is None
        and algebra.algebra
    ):
        return algebra.is_real
    alg = canonicalize_algebra(algebra)
    if isinstance(highest_weight, (str, int, Representation)) or (
        isinstance(highest_weight, (tuple, list))
        and " + " in alg
        and any(isinstance(x, str) for x in highest_weight)
    ):
        highest_weight = tuple(
            resolve_representation(alg, highest_weight, slansky=slansky)
        )
    else:
        highest_weight = _flatten_weight_if_nested(highest_weight)
    return tuple(highest_weight) == get_conjugate_weight(
        alg, highest_weight, slansky=slansky
    )


def is_complex_irrep(
    algebra: str | RootSpace | Representation | HighestWeight,
    highest_weight: Any = None,
    slansky: bool = False,
) -> bool:
    """Assesses whether an irreducible representation is complex.

    Verifies if it transforms under conjugation `bar(lambda) != lambda`.

    Args:
        algebra (str | RootSpace | Representation | HighestWeight): Cartan
            identifier, `RootSpace`, `Representation`, or bound `HighestWeight`.
        highest_weight (tuple | str | int | None): Highest weight Dynkin
            coefficients or representation spec.
        slansky (bool): If True, interprets labels in Slansky convention.

    Returns:
        bool: True if the representation is complex.
    """
    return not is_real_irrep(algebra, highest_weight, slansky=slansky)


def frobenius_schur_indicator(
    algebra: str | RootSpace | Representation | HighestWeight,
    highest_weight: Any = None,
    slansky: bool = False,
) -> int:
    """Compute the Frobenius--Schur indicator (`-1`, `0`, or `+1`) of an irrep.

    For an irreducible representation `V(lambda)` of a compact simple,
    semisimple, or reductive Lie algebra:
      - Returns `0` if `bar(lambda) != lambda` (complex representation,
        including any non-zero `U(1)` charge `q != 0`).
      - Returns `(-1)^(<lambda, 2*rho^v>)` in `{+1, -1}` when
        `bar(lambda) == lambda` and all `U(1)` charges vanish, where
        `2*rho^v = A_ss^(-1) * (2, ..., 2)^T` in Bourbaki coordinates (`+1` for
        real / orthogonal representations and `-1` for pseudoreal /
        symplectic representations). On composite algebras `g = +_a g_a`, the
        indicator multiplies across tensor factors `prod_a FS(V_a)`.

    Args:
        algebra (str | RootSpace | Representation | HighestWeight): Lie algebra
            identifier, `RootSpace`, `Representation`, or bound `HighestWeight`.
        highest_weight (tuple | list | str | int | None, optional): Highest
            weight Dynkin coefficients or representation spec when `algebra` is
            not a `Representation` or bound `HighestWeight`. Defaults to None.
        slansky (bool, optional): If True, interprets Dynkin labels in Slansky
            numbering. Defaults to False.

    Returns:
        int: `+1` (real), `-1` (pseudoreal), or `0` (complex).

    Raises:
        ValueError: If `highest_weight` is omitted when `algebra` is a string
            or `RootSpace`.
    """
    if isinstance(algebra, Representation) and highest_weight is None:
        raw_alg: str | RootSpace = algebra.root_space
        hw = tuple(algebra.highest_weight)
        eff_slansky = algebra.root_space.slansky
    elif (
        isinstance(algebra, HighestWeight)
        and highest_weight is None
        and algebra.algebra
    ):
        raw_alg = algebra.algebra
        hw = _flatten_weight_if_nested(algebra)
        eff_slansky = algebra._slansky
    else:
        if highest_weight is None:
            raise ValueError("highest_weight specification must be provided.")
        raw_alg = algebra
        eff_slansky = (
            algebra.slansky if isinstance(algebra, RootSpace) else slansky
        )
        alg_tmp = canonicalize_algebra(raw_alg)
        if isinstance(highest_weight, (str, int, Representation)) or (
            isinstance(highest_weight, (tuple, list))
            and " + " in alg_tmp
            and any(isinstance(x, str) for x in highest_weight)
        ):
            hw = tuple(
                resolve_representation(raw_alg, highest_weight, slansky=slansky)
            )
            eff_slansky = slansky
        else:
            hw = _flatten_weight_if_nested(highest_weight)
            eff_slansky = slansky

    alg = canonicalize_algebra(raw_alg)
    if alg == "A0":
        return 1
    if alg == "U1":
        q = int(hw[0]) if hw else 0
        return 1 if q == 0 else 0

    hw_b = (
        dynkin_slansky_to_bourbaki(alg, hw)
        if eff_slansky
        else tuple(int(x) for x in hw)
    )
    if hw_b != get_conjugate_weight(alg, hw_b, slansky=False):
        return 0

    if alg == "D2":
        return frobenius_schur_indicator(
            "A1", (hw_b[0],), slansky=False
        ) * frobenius_schur_indicator("A1", (hw_b[1],), slansky=False)

    if " + " in alg:
        comps = [c.strip() for c in alg.split("+") if c.strip()]
        prod_fs = 1
        offset = 0
        for comp in comps:
            rk_c = rank_of(comp)
            sub_w = hw_b[offset : offset + rk_c]
            offset += rk_c
            fs_c = frobenius_schur_indicator(comp, sub_w, slansky=False)
            if fs_c == 0:
                return 0
            prod_fs *= fs_c
        return prod_fs

    rs = RootSpace(alg, slansky=False)
    if rs.rank == 0:
        return 1
    a_sp = sp.Matrix(rs.cartan_matrix.tolist())
    two_rho_vee = a_sp.inv() * (2 * sp.ones(rs.rank, 1))
    pairing = sum(int(hw_b[i]) * int(two_rho_vee[i, 0]) for i in range(rs.rank))
    return -1 if (pairing % 2 != 0) else 1


def adjoint_highest_weight(
    algebra: str | RootSpace, slansky: bool = False
) -> tuple:
    """Returns Dynkin labels of highest weight of adjoint representation.

    Strictly adheres to the Bourbaki convention for a given algebra.

    Args:
        algebra (str | RootSpace): Cartan identifier or RootSpace of the
            Lie algebra.
        slansky (bool): If True, returns labels in Slansky convention.

    Returns:
        tuple: Highest weight Dynkin labels of the adjoint representation.
    """
    algebra = canonicalize_algebra(algebra)
    if " + " in algebra:
        comps = [c.strip() for c in algebra.split("+") if c.strip()]
        out: list[int] = []
        for c in comps:
            out.extend(adjoint_highest_weight(c, slansky=slansky))
        return tuple(out)

    if algebra == "A0":
        return ()
    if algebra == "U1":
        return (0,)
    fam = algebra[0]
    n = rank_of(algebra)
    hw = [0] * n
    if fam == "A":
        if n == 1:
            hw[0] = 2
        else:
            hw[0] = 1
            hw[-1] = 1
    elif fam == "B":
        if n == 2:
            hw[1] = 2
        else:
            hw[1] = 1
    elif fam == "C":
        hw[0] = 2
    elif fam == "D":
        if n == 2:
            hw[0] = 2
        elif n == 3:
            hw[1] = 1
            hw[2] = 1
        else:
            hw[1] = 1
    elif fam == "E":
        if n == 6:
            hw[1] = 1
        elif n == 7:
            hw[0] = 1
        elif n == 8:
            hw[7] = 1
    elif fam == "F":
        hw[0] = 1
    elif fam == "G":
        hw[1] = 1

    res = tuple(hw)
    if slansky:
        res = dynkin_bourbaki_to_slansky(algebra, res)
    return res


def _is_so3_b1_alias(algebra: Any) -> bool:
    """Return True if raw string `algebra` denotes `SO(3)` / `Spin(3)` / `B_1`.

    Args:
        algebra (Any): Raw algebra argument before Cartan canonicalization.

    Returns:
        bool: True when `algebra` is an orthogonal `B_1` / `SO(3)` alias.
    """
    if not isinstance(algebra, str):
        return False
    s = algebra.strip()
    return bool(
        re.match(r"^(?:SO|Spin|O)\s*\(\s*3\s*\)$", s, re.IGNORECASE)
        or re.match(r"^B_?1$", s, re.IGNORECASE)
    )


def _split_raw_algebra_components(algebra: Any) -> list[str]:
    """Split `algebra` into component tokens while preserving raw `SO(3)`/`B1`.

    Args:
        algebra (Any): Raw algebra string or `RootSpace` instance.

    Returns:
        list[str]: Component list aligned 1-to-1 with `canonicalize_algebra`
        direct-sum factors, retaining raw `"SO(3)"`/`"B1"` tokens.
    """
    if not isinstance(algebra, str):
        alg_c = canonicalize_algebra(algebra)
        return [c.strip() for c in alg_c.split("+") if c.strip()]
    s = algebra.replace("\\oplus", "+").replace("⊕", "+")
    s = re.sub(r"(?i)(?<=\))\s*x\s*(?=[A-Za-z])", " + ", s)
    s = s.replace("\\times", "+").replace("×", "+")
    out: list[str] = []
    for raw_part in s.split("+"):
        tok = raw_part.strip()
        if not tok:
            continue
        c_tok = canonicalize_algebra(tok)
        if c_tok == "A0":
            continue
        if " + " in c_tok:
            out.extend(p.strip() for p in c_tok.split("+") if p.strip())
        elif _is_so3_b1_alias(tok):
            out.append(tok)
        else:
            out.append(c_tok)
    return out if out else ["A0"]


def _fundamental_highest_weight(
    algebra: str | RootSpace, slansky: bool = False
) -> tuple[int, ...]:
    """Returns the Dynkin labels of the fundamental/minimal representation.

    Args:
        algebra (str | RootSpace): Cartan identifier or `RootSpace` instance.
        slansky (bool): If True, returns labels in Slansky numbering.

    Returns:
        tuple[int, ...]: Highest weight Dynkin labels of the fundamental irrep.
    """
    is_b1 = _is_so3_b1_alias(algebra)
    raw_comps = _split_raw_algebra_components(algebra)
    algebra = canonicalize_algebra(algebra)
    if " + " in algebra:
        out: list[int] = []
        for c in raw_comps:
            out.extend(_fundamental_highest_weight(c, slansky=slansky))
        return tuple(out)
    if algebra == "A0":
        return ()
    if algebra == "U1":
        return (1,)
    if is_b1:
        return (2,)
    if algebra == "D2":
        return (1, 1)
    fam = algebra[0]
    n = rank_of(algebra)
    hw = [0] * n
    if fam in ("A", "B", "C", "D"):
        hw[0] = 1
    elif fam == "E":
        if n == 6:
            hw[0] = 1
        elif n == 7:
            hw[6] = 1
        elif n == 8:
            hw[7] = 1
    elif fam == "F":
        hw[3] = 1
    elif fam == "G":
        hw[0] = 1
    res = tuple(hw)
    if slansky:
        res = dynkin_bourbaki_to_slansky(algebra, res)
    return res


def _parse_slansky_string(spec: str) -> tuple[int, bool, str, str] | None:
    """Parses a Slansky/dimension string into `(dim, is_barred, primes, sub)`.

    Args:
        spec (str): Representation string specification (e.g., `"27bar"`).

    Returns:
        tuple[int, bool, str, str] | None: Parsed `(dim, is_barred, primes,
            subscript)` tuple, or `None` if `spec` does not match.
    """
    s = spec.strip()
    is_barred = False

    m_over = re.match(r"^\\(?:overline|bar)\s*\{\s*(\d+)\s*\}(.*)$", s)
    if m_over:
        is_barred = True
        dim_val = int(m_over.group(1))
        rest = m_over.group(2).strip()
    else:
        m_plain = re.match(r"^(\d+)(.*)$", s)
        if not m_plain:
            return None
        dim_val = int(m_plain.group(1))
        rest = m_plain.group(2).strip()

    if "bar" in rest.lower() or "*" in rest:
        is_barred = True
        rest = re.sub(r"(?i)bar|\*", "", rest).strip()

    primes = "'" * rest.count("'")
    rest_no_primes = rest.replace("'", "").strip()

    subscript = ""
    if rest_no_primes:
        m_sub = re.match(r"^_?\{?\s*([vscVSC])\s*\}?$", rest_no_primes)
        if not m_sub:
            return None
        subscript = m_sub.group(1).lower()

    return dim_val, is_barred, primes, subscript


def resolve_representation(
    algebra: str | RootSpace, spec: Any, slansky: bool = False
) -> HighestWeight:
    r"""Resolves a flexible representation specification into a `HighestWeight`.

    Accepts:
        - Dynkin label tuple or list: `(1, 0, 0, 0, 0, 0)` or `[1, 0]`
        - `HighestWeight` or `Representation` instance
        - Dimension / Slansky string: `"27"`, `"27bar"`, `"27*"`,
          `r"\overline{27}"`, `"15'"`, `"16_s"`, `"8_v"`
        - Common name: `"trivial"`, `"singlet"`, `"fundamental"`,
          `"antifundamental"`, `"adjoint"`, `"vector"`, `"spinor"`,
          `"cospinor"`
        - Integer dimension: `27` (when unambiguous; raises `ValueError`
          listing candidate irreps if ambiguous, e.g., `8_v, 8_s, 8_c` in D_4)
        - For composite direct-sum algebras (`"A2 + A1 + U1"`), either a flat
          Dynkin tuple `(1, 0, 1, 2)` or a sequence of per-component specs
          `((1, 0), (1,), (2,))` or `("3", "2", 2)`.

    Args:
        algebra (str | RootSpace): Algebra identifier or `RootSpace`.
        spec (Any): Representation specification.
        slansky (bool): If True, interprets and returns Dynkin labels in the
            Slansky numbering convention.

    Returns:
        HighestWeight: Resolved highest weight tuple with `.name`, `.dim`, and
            `.algebra` metadata.

    Raises:
        ValueError: If `spec` cannot be resolved or is an ambiguous integer
            dimension.
    """
    is_b1_raw = _is_so3_b1_alias(algebra)
    alg = canonicalize_algebra(algebra)
    if alg == "A0":
        if isinstance(spec, (tuple, list)) and len(spec) == 0:
            return HighestWeight(
                (), name="1", dim=1, algebra="A0", slansky=slansky
            )
        if (
            isinstance(spec, int)
            and not isinstance(spec, bool)
            and spec in (0, 1)
        ):
            return HighestWeight(
                (), name="1", dim=1, algebra="A0", slansky=slansky
            )
        if isinstance(spec, str) and spec.strip().lower() in (
            "trivial",
            "singlet",
            "fundamental",
            "fund",
            "vector",
            "vec",
            "antifundamental",
            "antifund",
            "anti-fundamental",
            "adjoint",
            "adj",
            "1",
            "()",
            "[]",
        ):
            return HighestWeight(
                (), name="1", dim=1, algebra="A0", slansky=slansky
            )
        raise ValueError(
            f"Cannot resolve representation specification {spec!r} for 'A0'."
        )
    if alg == "U1":
        if isinstance(spec, int):
            return HighestWeight((spec,), name=str(spec), dim=1, algebra="U1")
        if isinstance(spec, (tuple, list)) and len(spec) == 1:
            q = int(spec[0])
            return HighestWeight((q,), name=str(q), dim=1, algebra="U1")
        if isinstance(spec, str):
            s_low = spec.strip().lower()
            if s_low in ("trivial", "singlet", "adjoint", "adj", "0"):
                return HighestWeight((0,), name="0", dim=1, algebra="U1")
            if s_low in ("fundamental", "fund"):
                return HighestWeight((1,), name="1", dim=1, algebra="U1")
            if s_low in ("antifundamental", "antifund", "anti-fundamental"):
                return HighestWeight((-1,), name="-1", dim=1, algebra="U1")
            try:
                q = int(spec.strip())
                return HighestWeight((q,), name=str(q), dim=1, algebra="U1")
            except ValueError as err:
                raise ValueError(
                    f"Cannot resolve U(1) charge specification {spec!r}."
                ) from err

    root_space = _coerce_root_space(algebra, slansky=slansky)
    rk = root_space.rank

    if isinstance(spec, Representation):
        hw = tuple(spec.highest_weight)
        if spec.root_space.slansky != slansky:
            if slansky:
                hw = dynkin_bourbaki_to_slansky(root_space.algebra, hw)
            else:
                hw = dynkin_slansky_to_bourbaki(root_space.algebra, hw)
        return HighestWeight(
            hw,
            name=spec.name,
            dim=spec.dim,
            algebra=root_space.algebra,
            slansky=slansky,
        )

    if " + " in alg and isinstance(spec, (tuple, list)):
        comps = _split_raw_algebra_components(algebra)
        if len(spec) == len(comps) and (
            any(isinstance(x, (tuple, list, str)) for x in spec)
            or rk != len(comps)
        ):
            comp_hws = [
                resolve_representation(c, s_comp, slansky=slansky)
                for c, s_comp in zip(comps, spec, strict=True)
            ]
            flat_hw: list[int] = []
            tot_dim = 1
            comp_names: list[str] = []
            for ch in comp_hws:
                flat_hw.extend(int(v) for v in ch)
                tot_dim *= ch.dim
                comp_names.append(ch.name)
            return HighestWeight(
                tuple(flat_hw),
                name=f"({', '.join(comp_names)})",
                dim=tot_dim,
                algebra=alg,
                slansky=slansky,
            )

    if isinstance(spec, (tuple, list)):
        if len(spec) != rk:
            raise ValueError(
                f"Expected {rk} Dynkin labels for {root_space.algebra}, "
                f"got {len(spec)}: {spec!r}."
            )
        hw = tuple(int(x) for x in spec)
        if " + " in alg:
            off_chk = 0
            for c_chk in (c.strip() for c in alg.split("+") if c.strip()):
                rk_chk = rank_of(c_chk)
                if c_chk != "U1" and any(
                    v < 0 for v in hw[off_chk : off_chk + rk_chk]
                ):
                    raise ValueError(
                        "Semisimple Dynkin labels must be non-negative "
                        f"integers, got {spec!r} for {root_space.algebra}."
                    )
                off_chk += rk_chk
        elif any(v < 0 for v in hw):
            raise ValueError(
                "Dominant Dynkin labels must be non-negative integers, "
                f"got {spec!r} for {root_space.algebra}."
            )
        if (
            isinstance(spec, HighestWeight)
            and spec.algebra == root_space.algebra
        ):
            return spec
        dim_val = weyl_dimension(root_space, hw, slansky=slansky)
        name_val = find_name_by_highest_weights(root_space, hw, slansky=slansky)
        return HighestWeight(
            hw,
            name=name_val,
            dim=dim_val,
            algebra=root_space.algebra,
            slansky=slansky,
        )

    if isinstance(spec, int) and not isinstance(spec, bool):
        if spec < 1:
            raise ValueError(
                f"Representation dimension must be >= 1, got {spec}."
            )
        reps = find_highest_weights_by_dimension(
            root_space, spec, slansky=slansky
        )
        if not reps:
            raise ValueError(
                f"No representation of dimension {spec} exists for "
                f"{root_space.algebra}."
            )
        if len(reps) == 1:
            return reps[0]
        if (
            len(reps) == 2
            and str(spec) in reps.by_name
            and rf"\overline{{{spec}}}" in reps.by_name
        ):
            return reps.by_name[str(spec)]
        candidates = ", ".join(f"{w.name}: {tuple(w)}" for w in reps)
        raise ValueError(
            f"Ambiguous dimension {spec} for {root_space.algebra}; "
            f"multiple inequivalent representations exist: {candidates}. "
            "Specify a Slansky string label or Dynkin tuple."
        )

    if isinstance(spec, str):
        s = spec.strip()
        if (s.startswith("(") and s.endswith(")")) or (
            s.startswith("[") and s.endswith("]")
        ):
            parsed_seq = ast.literal_eval(s)
            if isinstance(parsed_seq, (tuple, list)):
                return resolve_representation(
                    root_space, parsed_seq, slansky=slansky
                )

        s_low = s.lower()
        if s_low in ("trivial", "singlet", "1"):
            hw = (0,) * rk
            triv_parts = ["0" if c == "U1" else "1" for c in alg.split(" + ")]
            name_triv = f"({', '.join(triv_parts)})" if " + " in alg else "1"
            return HighestWeight(
                hw,
                name=name_triv,
                dim=1,
                algebra=root_space.algebra,
                slansky=slansky,
            )
        if s_low in ("adjoint", "adj"):
            hw = adjoint_highest_weight(root_space.algebra, slansky=slansky)
            return resolve_representation(root_space, hw, slansky=slansky)
        if s_low in ("fundamental", "fund", "vector", "vec"):
            hw = (
                (2,)
                if is_b1_raw
                else _fundamental_highest_weight(algebra, slansky=slansky)
            )
            return resolve_representation(root_space, hw, slansky=slansky)
        if s_low in (
            "antifundamental",
            "antifund",
            "anti-fundamental",
            "bar_fundamental",
        ):
            hw = (
                (2,)
                if is_b1_raw
                else _fundamental_highest_weight(algebra, slansky=slansky)
            )
            cw = get_conjugate_weight(root_space.algebra, hw, slansky=slansky)
            return resolve_representation(root_space, cw, slansky=slansky)
        if s_low in ("spinor", "spin"):
            fam = root_space.algebra[0]
            if is_b1_raw:
                hw = (1,)
            elif fam == "B":
                hw = tuple([0] * (rk - 1) + [1])
            elif fam == "D":
                hw = tuple([0] * (rk - 2) + [1, 0])
            else:
                raise ValueError(
                    f"Spinor representation is only defined for B_n / D_n, "
                    f"not {root_space.algebra}."
                )
            if slansky:
                hw = dynkin_bourbaki_to_slansky(root_space.algebra, hw)
            return resolve_representation(root_space, hw, slansky=slansky)
        if s_low in ("cospinor", "cospin", "conjugate_spinor"):
            fam = root_space.algebra[0]
            if is_b1_raw:
                hw = (1,)
            elif fam in ("D", "B"):
                hw = tuple([0] * (rk - 1) + [1])
            else:
                raise ValueError(
                    f"Cospinor representation is only defined for D_n / B_n, "
                    f"not {root_space.algebra}."
                )
            if slansky:
                hw = dynkin_bourbaki_to_slansky(root_space.algebra, hw)
            return resolve_representation(root_space, hw, slansky=slansky)

        parsed = _parse_slansky_string(s)
        if parsed is not None:
            dim_val, is_barred, primes, subscript = parsed
            reps = find_highest_weights_by_dimension(
                root_space, dim_val, slansky=slansky
            )
            if not reps:
                raise ValueError(
                    f"No representation of dimension {dim_val} exists for "
                    f"{root_space.algebra}."
                )
            base_str = rf"\overline{{{dim_val}}}" if is_barred else str(dim_val)
            canon_name = f"{base_str}{primes}" + (
                f"_{{{subscript}}}" if subscript else ""
            )
            by_name = reps.by_name
            if canon_name in by_name:
                return by_name[canon_name]
            if (
                len(reps) == 1
                and not is_barred
                and not primes
                and not subscript
            ):
                return reps[0]
            candidates = ", ".join(f"{w.name}: {tuple(w)}" for w in reps)
            raise ValueError(
                f"Representation {spec!r} could not be uniquely matched for "
                f"{root_space.algebra}. Available irreps of dimension "
                f"{dim_val}: {candidates}."
            )

    raise ValueError(
        f"Cannot resolve representation specification {spec!r} "
        f"for {root_space.algebra}."
    )


# ===========================================================================
# Section 4: Weight Lattice Search & Canonical Slansky Nomenclature
# ===========================================================================


def _assign_rep_names(
    root_space: RootSpace, weights: list[tuple], dim: int
) -> list[str]:
    """Batch resolves canonical Slansky names for highest weights.

    Enforces LieART and Slansky naming and sorting conventions across an
    entire list of degenerate weights sharing dimension `dim`. Evaluates
    complex conjugation, orthogonal subscripts (`v, s, c`), and assigns prime
    superscripts based on quadratic Casimir ordering in a single `O(k log k)`
    pass without redundant breadth-first search.

    Args:
        root_space (RootSpace): Lie algebra root space instance.
        weights (list[tuple]): Highest weight tuples in the basis corresponding
            to `root_space.slansky`.
        dim (int): Representation dimension.

    Returns:
        list[str]: Canonical LaTeX/Slansky representation names corresponding
            element-wise to `weights`.
    """
    algebra = root_space.algebra
    if root_space.slansky:
        weights_bourbaki = [
            dynkin_slansky_to_bourbaki(algebra, w) for w in weights
        ]
    else:
        weights_bourbaki = list(weights)

    if algebra == "A0":
        return ["1" for _ in weights]
    alg_fam = algebra[0]
    n = root_space.rank
    if algebra == "D2":
        hw_v: tuple[int, ...] | None = (1, 1)
        hw_s: tuple[int, ...] | None = (1, 0)
        hw_c: tuple[int, ...] | None = (0, 1)
    elif alg_fam in ["B", "D"] and n >= 1:
        hw_v = tuple([1] + [0] * (n - 1))
        hw_s = (
            tuple([0] * (n - 2) + [1, 0])
            if alg_fam == "D"
            else tuple([0] * (n - 1) + [1])
        )
        hw_c = tuple([0] * (n - 1) + [1]) if alg_fam == "D" else None
    else:
        hw_v = hw_s = hw_c = None

    def get_subscript(highest_weight: tuple) -> str:
        """Returns the orthogonal/spinor subscript (`v`, `s`, `c`, or `""`).

        Args:
            highest_weight (tuple): Highest weight in Bourbaki Dynkin labels.

        Returns:
            str: Subscript label for B_n / D_n fundamental irreps, or `""`.
        """
        if alg_fam in ["B", "D"]:
            if highest_weight == hw_v:
                return "v"
            if highest_weight == hw_s:
                return "s"
            if hw_c is not None and highest_weight == hw_c:
                return "c"
        return ""

    conjugates = {
        w: get_conjugate_weight(algebra, w, slansky=False)
        for w in weights_bourbaki
    }

    def is_unbarred(highest_weight: tuple) -> bool:
        """Checks whether `highest_weight` is the unbarred conjugate member.

        Args:
            highest_weight (tuple): Highest weight in Bourbaki Dynkin labels.

        Returns:
            bool: True if `highest_weight` precedes its conjugate in reversed
                lexicographical order.
        """
        wc = conjugates.get(
            highest_weight,
            get_conjugate_weight(algebra, highest_weight, slansky=False),
        )
        return tuple(reversed(highest_weight)) <= tuple(reversed(wc))

    is_barred: dict[tuple, bool] = {
        w: (w != conjugates[w] and not is_unbarred(w)) for w in weights_bourbaki
    }
    subscripts: dict[tuple, str] = {
        w: get_subscript(w) for w in weights_bourbaki
    }

    unbarred_w = [
        w for w in weights_bourbaki if not is_barred[w] and not subscripts[w]
    ]

    def sort_key(highest_weight: tuple) -> tuple[sp.Rational, tuple]:
        """Computes the Slansky prime-ordering key `(C_2, reversed_weight)`.

        Args:
            highest_weight (tuple): Highest weight in Bourbaki Dynkin labels.

        Returns:
            tuple[sp.Rational, tuple]: Pair of quadratic Casimir and reversed
                Dynkin tuple.
        """
        c2 = casimir_invariant(root_space, highest_weight, slansky=False)
        return (c2, tuple(reversed(highest_weight)))

    unbarred_sorted = sorted(unbarred_w, key=sort_key)
    prime_indices = {w: idx for idx, w in enumerate(unbarred_sorted)}

    names: list[str] = []
    for w in weights_bourbaki:
        sub = subscripts[w]
        barred = is_barred[w]
        rep_unbarred = w if not barred else conjugates[w]
        prime_idx = prime_indices.get(rep_unbarred, 0)
        primes = "'" * prime_idx if not sub else ""

        base_dim = str(dim)
        if barred:
            base_dim = rf"\overline{{{base_dim}}}"
        name = f"{base_dim}{primes}"
        if sub:
            name += f"_{{{sub}}}"
        names.append(name)
    return names


def find_highest_weights_by_dimension(
    algebra: str | RootSpace, target_dim: int, slansky: bool = False
) -> RepresentationList:
    """Finds highest weights corresponding to a specified dimension.

    Uses a breadth-first search across the highest weight lattice. Since the
    Weyl dimension formula is strictly monotonically increasing with respect
    to the addition of any fundamental weight, the search is mathematically
    guaranteed to safely terminate once the evaluated dimensions exceed the
    `target_dim` without needing arbitrary combinatorial bounds.

    Returns a `RepresentationList` containing `HighestWeight` tuples equipped
    with canonical Slansky representation nomenclature, supporting tuple
    coordinate arithmetic and indexing alongside name lookup.

    Args:
        algebra (str | RootSpace): Lie algebra string identifier or RootSpace.
        target_dim (int): Target representation dimension to search for.
        slansky (bool): If True, interprets and returns weights in Slansky
            Dynkin label convention.

    Returns:
        RepresentationList: Sequence of highest weights matching `target_dim`.
    """
    if isinstance(algebra, str):
        algebra = canonicalize_algebra(algebra)
        root_space = RootSpace(algebra, slansky=slansky)
    else:
        root_space = algebra

    rank = root_space.rank

    if target_dim == 1:
        res = [tuple([0] * rank)]
        if slansky:
            res = [
                dynkin_bourbaki_to_slansky(root_space.algebra, w) for w in res
            ]
        names = _assign_rep_names(root_space, res, target_dim)
        items = [
            HighestWeight(
                w,
                name=n,
                dim=target_dim,
                algebra=root_space.algebra,
                slansky=slansky,
            )
            for w, n in zip(res, names, strict=False)
        ]
        return RepresentationList(
            items, algebra=root_space.algebra, target_dim=target_dim
        )

    results = []
    visited = set()
    queue = [tuple([0] * rank)]

    while queue:
        current_w = queue.pop(0)

        for i in range(rank):
            new_w = list(current_w)
            new_w[i] += 1
            new_w = tuple(new_w)

            if new_w not in visited:
                visited.add(new_w)
                dim = weyl_dimension(
                    root_space, new_w, slansky=root_space.slansky
                )

                if dim == target_dim:
                    results.append(new_w)
                elif dim < target_dim:
                    queue.append(new_w)

    names = _assign_rep_names(root_space, results, target_dim)

    if slansky != root_space.slansky:
        if slansky:
            results = [
                dynkin_bourbaki_to_slansky(root_space.algebra, w)
                for w in results
            ]
        else:
            results = [
                dynkin_slansky_to_bourbaki(root_space.algebra, w)
                for w in results
            ]

    items = [
        HighestWeight(
            w,
            name=n,
            dim=target_dim,
            algebra=root_space.algebra,
            slansky=slansky,
        )
        for w, n in zip(results, names, strict=False)
    ]
    return RepresentationList(
        items, algebra=root_space.algebra, target_dim=target_dim
    )


def find_name_by_highest_weights(
    algebra: str | RootSpace, highest_weight: tuple, slansky: bool = False
) -> str:
    r"""Generates canonical LaTeX string for a given highest weight.

    Enforces LieART/Slansky naming and sorting conventions
    (e.g., `r"\overline{16}_s"`, `"105'"`). Supports composite direct-sum
    algebras (`" + "`) and `"U1"` factors.

    Args:
        algebra (str | RootSpace): Lie algebra string identifier or RootSpace.
        highest_weight (tuple): Highest weight Dynkin coefficients.
        slansky (bool): Whether Dynkin labels are in Slansky convention.

    Returns:
        str: Canonical representation name.
    """
    if isinstance(algebra, str):
        algebra = canonicalize_algebra(algebra)
        root_space = RootSpace(algebra, slansky=slansky)
    else:
        root_space = algebra

    if root_space.algebra == "A0":
        return "1"
    if root_space.algebra == "U1":
        hw_flat = _flatten_weight_if_nested(highest_weight)
        return str(hw_flat[0]) if hw_flat else "0"

    if " + " in root_space.algebra:
        comps = [c.strip() for c in root_space.algebra.split("+") if c.strip()]
        hw_flat = _flatten_weight_if_nested(highest_weight)
        comp_names: list[str] = []
        offset = 0
        for c in comps:
            rk = rank_of(c)
            sub_w = hw_flat[offset : offset + rk]
            comp_names.append(
                find_name_by_highest_weights(c, sub_w, slansky=slansky)
            )
            offset += rk
        return f"({', '.join(comp_names)})"

    highest_weight = tuple(highest_weight)
    dim = weyl_dimension(root_space, highest_weight, slansky=slansky)
    reps = find_highest_weights_by_dimension(root_space, dim, slansky=slansky)
    return reps.by_weight.get(highest_weight, str(dim))

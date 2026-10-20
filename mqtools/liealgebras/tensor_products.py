"""Tensor products and representation sums for Lie algebras.

This module provides data structures and algorithms for formal direct sums
of representations (`RepSum`) and Clebsch-Gordan series decomposition
of tensor products (`decompose_product`) via Klimyk's formula.
"""

from typing import TYPE_CHECKING, Any

import numpy as np
import sympy as sp

from .properties import (
    canonicalize_algebra,
    dynkin_bourbaki_to_slansky,
    rank_of,
)
from .representations import HighestWeight, Representation, weyl_dimension
from .root_space import RootSpace, _coerce_root_space


if TYPE_CHECKING:
    from ..hilbert_series.result import SeriesResult


class RepSum(dict):
    """Formal sum of irreducible representations of a semi-simple Lie algebra.

    The `RepSum` class models a formal direct sum of irreducible
    representations, functioning as a dictionary mapping each highest weight
    (`HighestWeight`) to its integer multiplicity. Standard algebraic
    operations including scalar multiplication, addition, and subtraction are
    supported, alongside Slansky name lookup, total dimension verification,
    character evaluation, and rich notebook formatting.
    """

    def __init__(self, root_space=None, *args, **kwargs):
        """Initializes the formal representation sum over a root space.

        Args:
            root_space (RootSpace | str | dict | None): Root space instance,
                algebra string, or mapping dictionary ``{weight: mult}``.
            *args: Positional arguments forwarded to `dict.__init__`.
            **kwargs: Keyword arguments forwarded to `dict.__init__`.
        """
        super().__init__()
        if isinstance(root_space, dict):
            self.root_space = getattr(root_space, "root_space", None)
            for k, v in root_space.items():
                self[k] = v
            if args or kwargs:
                temp = dict(*args, **kwargs)
                for k, v in temp.items():
                    self[k] = v
        else:
            if isinstance(root_space, str):
                self.root_space = RootSpace(root_space)
            else:
                self.root_space = root_space
            if args or kwargs:
                temp = dict(*args, **kwargs)
                for k, v in temp.items():
                    self[k] = v

    def _components_and_ranks(self) -> tuple[list[str], list[int]]:
        """Returns canonical component names and their ranks.

        Returns:
            tuple[list[str], list[int]]: Pair of canonical algebra component
                strings and their integer ranks.
        """
        if self.root_space is None:
            return [], []
        comps = [
            s.strip() for s in self.root_space.algebra.split("+") if s.strip()
        ]
        ranks = [1 if c == "U1" else rank_of(c) for c in comps]
        return comps, ranks

    def _coerce_key(self, key: Any) -> Any:
        """Coerces a weight tuple key into `HighestWeight`.

        Args:
            key (Any): Raw highest weight tuple, list, or `HighestWeight`.

        Returns:
            Any: Coerced `HighestWeight` or nested tuple of `HighestWeight`
                instances.
        """
        if self.root_space is None:
            return tuple(key) if isinstance(key, list) else key

        comps, ranks = self._components_and_ranks()
        slansky = self.root_space.slansky

        if len(comps) <= 1:
            alg = comps[0] if comps else self.root_space.algebra
            if isinstance(key, HighestWeight) and key.algebra == alg:
                return key
            if isinstance(key, (tuple, list)):
                if (
                    len(key) == 1
                    and isinstance(key[0], (tuple, list))
                    and len(key[0]) == ranks[0]
                ):
                    key = key[0]
                return HighestWeight(
                    tuple(int(x) for x in key),
                    algebra=alg,
                    slansky=slansky,
                )
            return key

        # Composite algebra (len(comps) > 1)
        if isinstance(key, (tuple, list)):
            if len(key) == len(comps) and all(
                isinstance(x, (tuple, list)) for x in key
            ):
                return tuple(
                    HighestWeight(
                        tuple(int(v) for v in chunk),
                        algebra=comp,
                        slansky=slansky,
                    )
                    for comp, chunk in zip(comps, key, strict=False)
                )
            if len(key) == sum(ranks) and all(
                isinstance(x, (int, np.integer)) for x in key
            ):
                chunks = []
                curr = 0
                for comp, r in zip(comps, ranks, strict=False):
                    chunk = key[curr : curr + r]
                    chunks.append(
                        HighestWeight(
                            tuple(int(v) for v in chunk),
                            algebra=comp,
                            slansky=slansky,
                        )
                    )
                    curr += r
                return tuple(chunks)
        return key

    def __setitem__(self, key: Any, value: int) -> None:
        """Sets multiplicity while coercing the key to `HighestWeight`.

        Args:
            key (Any): Highest weight key.
            value (int): Integer multiplicity of the irreducible summand.
        """
        ckey = self._coerce_key(key)
        if ckey in self:
            super().pop(ckey)
        super().__setitem__(ckey, value)

    def __getitem__(self, key: Any) -> int:
        """Retrieves multiplicity, supporting flat and nested tuple keys.

        Args:
            key (Any): Highest weight key.

        Returns:
            int: Multiplicity of the irreducible summand.
        """
        if super().__contains__(key):
            return super().__getitem__(key)
        ckey = self._coerce_key(key)
        return super().__getitem__(ckey)

    def __contains__(self, key: object) -> bool:
        """Checks membership for either raw or coerced tuple keys.

        Args:
            key (object): Highest weight key to test.

        Returns:
            bool: True if `key` is present in the direct sum.
        """
        if super().__contains__(key):
            return True
        try:
            ckey = self._coerce_key(key)
            return super().__contains__(ckey)
        except (TypeError, ValueError, KeyError):
            return False

    def get(self, key: Any, default: Any = None) -> Any:
        """Returns multiplicity for `key` if present, else `default`.

        Args:
            key (Any): Highest weight key.
            default (Any): Fallback value returned if `key` is absent.

        Returns:
            Any: Multiplicity of `key`, or `default`.
        """
        if super().__contains__(key):
            return super().__getitem__(key)
        try:
            ckey = self._coerce_key(key)
            if super().__contains__(ckey):
                return super().__getitem__(ckey)
        except (TypeError, ValueError, KeyError):
            pass
        return default

    def _term_dim(self, w: Any) -> int:
        """Computes the dimension of a single representation key `w`.

        Args:
            w (Any): Highest weight key.

        Returns:
            int: Dimension of the irreducible representation `w`.
        """
        if isinstance(w, HighestWeight) and w.algebra:
            return w.dim
        if self.root_space is None:
            return 0
        comps, _ = self._components_and_ranks()
        if len(comps) <= 1:
            if self.root_space.algebra == "U1":
                return 1
            return weyl_dimension(
                self.root_space, tuple(w), slansky=self.root_space.slansky
            )
        prod_dim = 1
        for comp, chunk in zip(comps, w, strict=False):
            if comp == "U1":
                continue
            if isinstance(chunk, HighestWeight) and chunk.algebra:
                prod_dim *= chunk.dim
            else:
                prod_dim *= weyl_dimension(
                    comp, tuple(chunk), slansky=self.root_space.slansky
                )
        return prod_dim

    def _term_name(self, w: Any) -> str:
        """Computes the Slansky/LaTeX name for a single representation key.

        Args:
            w (Any): Highest weight key.

        Returns:
            str: Canonical Slansky representation name.
        """
        if isinstance(w, HighestWeight) and w.algebra:
            return w.name
        if self.root_space is None:
            return str(tuple(w))
        comps, _ = self._components_and_ranks()
        if len(comps) <= 1:
            hw = self._coerce_key(w)
            return hw.name if isinstance(hw, HighestWeight) else str(tuple(w))
        hw_tup = self._coerce_key(w)
        parts = [
            chunk.name if isinstance(chunk, HighestWeight) else str(chunk)
            for chunk in hw_tup
        ]
        return "(" + ", ".join(parts) + ")"

    def _term_weight_str(self, w: Any) -> str:
        """Formats the pure Dynkin tuple representation of a key `w`.

        Args:
            w (Any): Highest weight key.

        Returns:
            str: Formatted Dynkin coordinate tuple string.
        """
        if (
            isinstance(w, tuple)
            and w
            and all(isinstance(x, tuple) for x in w)
        ):
            return "(" + ", ".join(str(tuple(x)) for x in w) + ")"
        return str(tuple(w))

    @property
    def total_dimension(self) -> int:
        """Returns the sum of dimensions weighted by multiplicities.

        Returns:
            int: Total dimension of the direct sum representation.
        """
        return sum(int(m) * self._term_dim(w) for w, m in self.items())

    @property
    def dim(self) -> int:
        """Alias for `total_dimension`.

        Returns:
            int: Total dimension of the direct sum representation.
        """
        return self.total_dimension

    @property
    def dimension(self) -> int:
        """Alias for `total_dimension`.

        Returns:
            int: Total dimension of the direct sum representation.
        """
        return self.total_dimension

    @property
    def by_name(self) -> dict[str, int]:
        """Returns a dictionary mapping Slansky names to multiplicities.

        Returns:
            dict[str, int]: Mapping from canonical Slansky name to integer
                multiplicity.
        """
        out: dict[str, int] = {}
        for w, m in self.items():
            nm = self._term_name(w)
            out[nm] = out.get(nm, 0) + int(m)
        return out

    def character(self, fugacities: Any = None) -> "SeriesResult":
        """Evaluates the character of the direct sum as a `SeriesResult`.

        Args:
            fugacities (Any): Optional sequence of symbolic Cartan fugacities.

        Returns:
            SeriesResult: Character polynomial wrapped in a `SeriesResult`.

        Raises:
            ValueError: If `self.root_space` is `None`.
        """
        if self.root_space is None:
            raise ValueError(
                "Cannot evaluate character on a RepSum without a root_space."
            )
        from ..hilbert_series.result import SeriesResult
        from .characters import _coerce_character_fugacities, irrep_character

        comps, ranks = self._components_and_ranks()
        total_rank = sum(ranks)
        fugs = _coerce_character_fugacities(fugacities, total_rank)

        total_expr = sp.Integer(0)
        for w, m in self.items():
            if len(comps) <= 1:
                ch = irrep_character(
                    self.root_space.algebra,
                    tuple(w),
                    fugs,
                    slansky=self.root_space.slansky,
                )
                total_expr += int(m) * ch.expr
            else:
                term_expr = sp.Integer(1)
                curr = 0
                for comp, r, chunk in zip(comps, ranks, w, strict=False):
                    sub_fugs = fugs[curr : curr + r]
                    ch = irrep_character(
                        comp,
                        tuple(chunk),
                        sub_fugs,
                        slansky=self.root_space.slansky,
                    )
                    term_expr *= ch.expr
                    curr += r
                total_expr += int(m) * sp.expand(term_expr)

        return SeriesResult(
            sp.expand(total_expr),
            fugacities=tuple(fugs),
            branch="character",
        )

    def _sort_key(self, item: tuple[Any, int]) -> tuple[int, int, tuple]:
        """Sorting key ordering representations by dimension / weight.

        Args:
            item (tuple[Any, int]): Pair `(weight, multiplicity)`.

        Returns:
            tuple[int, int, tuple]: Sort key `(-dim, -sum(weight), weight)`.
        """
        w, _ = item
        if (
            isinstance(w, tuple)
            and w
            and all(isinstance(x, tuple) for x in w)
        ):
            flat = tuple(v for chunk in w for v in chunk)
            return (-self._term_dim(w), -sum(flat), flat)
        return (-self._term_dim(w), -sum(w), tuple(w))

    def format(self, style: str = "both") -> str:
        """Formats the representation sum according to `style`.

        Args:
            style (str): One of ``"weights"`` (``"1*(0, 0) + 1*(1, 1)"``),
                ``"names"`` (``"1*1 + 1*8"``), or ``"both"``
                (``"1*1 (0, 0) + 1*8 (1, 1)"``).

        Returns:
            str: Formatted string representation.

        Raises:
            ValueError: If `style` is not `'weights'`, `'names'`, or `'both'`.
        """
        if not self:
            return "0"
        style_low = style.lower()
        if style_low not in ("weights", "names", "both"):
            raise ValueError(
                f"Invalid style {style!r}; expected 'weights', 'names', "
                "or 'both'."
            )
        terms = []
        for w, m in sorted(self.items(), key=self._sort_key):
            w_str = self._term_weight_str(w)
            if style_low == "weights" or self.root_space is None:
                terms.append(f"{m}*{w_str}")
            elif style_low == "names":
                nm = self._term_name(w)
                terms.append(f"{m}*{nm}")
            else:
                nm = self._term_name(w)
                terms.append(f"{m}*{nm} {w_str}")
        return " + ".join(terms)

    def __str__(self) -> str:
        """Returns plain-text weight representation of the direct sum.

        Returns:
            str: Plain-text weight representation.
        """
        return self.format(style="weights")

    def __repr__(self) -> str:
        """Returns developer string representation of the direct sum.

        Returns:
            str: Developer string representation.
        """
        return self.format(style="weights")

    def to_latex(self) -> str:
        r"""Returns LaTeX representation (without surrounding `$`).

        Returns:
            str: LaTeX representation of the direct sum.
        """
        if not self:
            return "0"
        terms = []
        for w, m in sorted(self.items(), key=self._sort_key):
            w_str = self._term_weight_str(w)
            if self.root_space is not None:
                nm = self._term_name(w)
                label = rf"\mathbf{{{nm}}}\,{w_str}"
            else:
                label = w_str
            if m == 1:
                terms.append(label)
            else:
                terms.append(rf"{m} \times {label}")
        return r" \oplus ".join(terms)

    def _repr_latex_(self) -> str:
        r"""Returns math-mode LaTeX representation for IPython/Jupyter.

        Returns:
            str: Math-mode LaTeX string.
        """
        return f"${self.to_latex()}$"

    def _repr_html_(self) -> str:
        """Returns HTML table representation for Jupyter notebooks.

        Returns:
            str: HTML table markup of the direct sum.
        """
        if not self:
            return "<p>0</p>"
        rows = []
        for w, m in sorted(self.items(), key=self._sort_key):
            w_str = self._term_weight_str(w)
            nm = self._term_name(w) if self.root_space is not None else ""
            dim_val = self._term_dim(w) if self.root_space is not None else ""
            rows.append(
                f"<tr><td>{m}</td><td>${nm}$</td>"
                f"<td><code>{w_str}</code></td><td>{dim_val}</td></tr>"
            )
        alg_hdr = (
            f" ({self.root_space.algebra}, total dim = {self.total_dimension})"
            if self.root_space is not None
            else ""
        )
        return (
            f"<div><strong>RepSum{alg_hdr}</strong>"
            "<table><thead><tr><th>Mult</th><th>Representation</th>"
            "<th>Highest Weight</th><th>Dimension</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div>"
        )

    def to_mathematica(self) -> str:
        """Returns Mathematica representation of the direct sum.

        Returns:
            str: Mathematica expression string.
        """
        if not self:
            return "0"
        terms = []
        for w, m in sorted(self.items(), key=self._sort_key):
            w_str = (
                self._term_weight_str(w).replace("(", "{").replace(")", "}")
            )
            terms.append(f"{m}*{w_str}")
        return " + ".join(terms)

    def __add__(self, other: Any) -> "RepSum":
        """Add two representation sums sharing the same root space.

        Args:
            other (Any): Right-hand `RepSum` addend.

        Returns:
            RepSum: Combined direct sum with summed multiplicities.

        Raises:
            TypeError: If `other` is not a `RepSum`.
            ValueError: If `self` and `other` have incompatible root spaces.
        """
        if not isinstance(other, RepSum):
            raise TypeError("Can only add RepSum to RepSum.")
        if (
            self.root_space is not None
            and other.root_space is not None
            and self.root_space.algebra != other.root_space.algebra
        ):
            raise ValueError("Root spaces must match.")
        rs = self.root_space or other.root_space
        res = RepSum(rs)
        for w, m in self.items():
            res[w] = m
        for w, m in other.items():
            res[w] = res.get(w, 0) + m
        for w in list(res.keys()):
            if res[w] == 0:
                del res[w]
        return res

    def __sub__(self, other: Any) -> "RepSum":
        """Subtract one representation sum from another.

        Args:
            other (Any): Subtrahend `RepSum`.

        Returns:
            RepSum: Difference direct sum with zero-multiplicity terms removed.

        Raises:
            TypeError: If `other` is not a `RepSum`.
            ValueError: If `self` and `other` have incompatible root spaces.
        """
        if not isinstance(other, RepSum):
            raise TypeError("Can only subtract RepSum from RepSum.")
        if (
            self.root_space is not None
            and other.root_space is not None
            and self.root_space.algebra != other.root_space.algebra
        ):
            raise ValueError("Root spaces must match.")
        rs = self.root_space or other.root_space
        res = RepSum(rs)
        for w, m in self.items():
            res[w] = m
        for w, m in other.items():
            res[w] = res.get(w, 0) - m
        for w in list(res.keys()):
            if res[w] == 0:
                del res[w]
        return res

    def __rmul__(self, scalar: int) -> "RepSum":
        """Scale representation multiplicities by an integer scalar.

        Args:
            scalar (int): Integer multiplier.

        Returns:
            RepSum: Scaled direct sum representation.

        Raises:
            TypeError: If `scalar` is not an integer.
        """
        if not isinstance(scalar, int):
            raise TypeError("Scalar multiplication must be an integer.")
        res = RepSum(self.root_space)
        for w, m in self.items():
            res[w] = m * scalar
        return res

    def __mul__(self, scalar: int) -> "RepSum":
        """Scale representation multiplicities by an integer scalar.

        Args:
            scalar (int): Integer multiplier.

        Returns:
            RepSum: Scaled direct sum representation.
        """
        return self.__rmul__(scalar)


def _repsum_to_slansky(irrep_sum: RepSum) -> RepSum:
    """Maps keys of a RepSum from Bourbaki to Slansky convention.

    Args:
        irrep_sum (RepSum): Formal direct sum of irreducible representations
            keyed by Bourbaki Dynkin labels.

    Returns:
        RepSum: Formal direct sum with keys converted to Slansky ordering.
    """
    rs = irrep_sum.root_space
    slansky_rs = RootSpace(rs.algebra, slansky=True) if rs is not None else None
    comps = [s.strip() for s in rs.algebra.split("+") if s.strip()]
    ranks = [1 if comp == "U1" else rank_of(comp) for comp in comps]

    new_res = RepSum(slansky_rs)
    for w, m in irrep_sum.items():
        if (
            isinstance(w, tuple)
            and w
            and all(isinstance(x, tuple) for x in w)
        ):
            flat_w = tuple(v for chunk in w for v in chunk)
        else:
            flat_w = tuple(w)
        chunked_w = []
        curr = 0
        for comp, r in zip(comps, ranks, strict=False):
            chunk = flat_w[curr : curr + r]
            if comp != "U1":
                chunk = dynkin_bourbaki_to_slansky(comp, chunk)
            chunked_w.extend(chunk)
            curr += r
        new_res[tuple(chunked_w)] = m
    return new_res


def decompose_product(
    algebra_or_irrep1: Any,
    irrep2_or_spec1: Any,
    spec2_or_slansky: Any = None,
    slansky: bool = False,
) -> RepSum:
    """Computes Clebsch--Gordan decomposition via Klimyk's formula.

    Supports both two-argument
    ``decompose_product(irrep1, irrep2, slansky=...)`` and three-argument
    ``decompose_product(algebra, rep1_spec, rep2_spec, slansky=...)``
    calling conventions.

    Shifts the full weight system of the first representation by the Weyl vector
    and the highest weight of the second representation.
    The algorithm reflects each resulting weight into the dominant Weyl chamber,
    tracking the parity of the number of reflections to adjust the multiplicity.

    Args:
        algebra_or_irrep1 (Representation | RootSpace | str): First
            `Representation` instance, or the Lie algebra identifier/RootSpace.
        irrep2_or_spec1 (Representation | tuple | str | int): Second
            `Representation` instance (in 2-arg mode) or first representation
            spec (in 3-arg mode).
        spec2_or_slansky (tuple | str | int | bool | None): Second
            representation spec (in 3-arg mode) or `slansky` boolean flag
            (in 2-arg mode).
        slansky (bool): If True, converts the resulting `RepSum` keys to the
            Slansky convention.

    Returns:
        RepSum: Direct sum decomposition of the tensor product.

    Raises:
        ValueError: If `spec2_or_slansky` is omitted in 3-argument mode or if
            the representations belong to different Lie algebras.
    """
    if isinstance(algebra_or_irrep1, Representation) and isinstance(
        irrep2_or_spec1, Representation
    ):
        irrep1 = algebra_or_irrep1
        irrep2 = irrep2_or_spec1
        if isinstance(spec2_or_slansky, bool):
            slansky = spec2_or_slansky
    else:
        if spec2_or_slansky is None:
            raise ValueError(
                "When passing an algebra as the first argument, both "
                "rep1_spec and rep2_spec must be provided."
            )
        rs = _coerce_root_space(
            canonicalize_algebra(algebra_or_irrep1), slansky=False
        )
        irrep1 = Representation(rs, irrep2_or_spec1, slansky=slansky)
        irrep2 = Representation(rs, spec2_or_slansky, slansky=slansky)

    if irrep1.root_space.algebra != irrep2.root_space.algebra:
        raise ValueError("Representations must belong to the same root space.")

    rs = irrep1.root_space
    system1 = irrep1.generate_full_weight_system()
    hw2 = np.array(irrep2.highest_weight)
    rho = np.ones(rs.rank, dtype=int)

    result = RepSum(rs)

    for w, m in system1:
        xi = np.array(w) + hw2 + rho

        curr = tuple(xi)
        num_refl = 0

        while not all(x >= 0 for x in curr):
            for i in range(rs.rank):
                if curr[i] < 0:
                    curr = rs.weyl_reflect(curr, i)
                    num_refl += 1
                    break

        if any(x == 0 for x in curr):
            continue

        dom_weight = tuple(int(x - 1) for x in curr)

        contribution = int(m * ((-1) ** num_refl))
        result[dom_weight] = result.get(dom_weight, 0) + contribution

    for w in list(result.keys()):
        if result[w] == 0:
            del result[w]

    if slansky:
        result = _repsum_to_slansky(result)

    return result


__all__ = [
    "RepSum",
    "_repsum_to_slansky",
    "decompose_product",
]

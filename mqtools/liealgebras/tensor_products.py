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
    dynkin_slansky_to_bourbaki,
    rank_of,
)
from .representations import (
    HighestWeight,
    Representation,
    _validate_dominant_dynkin_tuple,
    index_of,
    weyl_dimension,
)
from .root_space import RootSpace


if TYPE_CHECKING:
    from ..hilbert_series.result import SeriesResult


__all__ = [
    "RepSum",
    "decompose_product",
]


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
                algebra string, or mapping dictionary `{weight: mult}`.
            *args: Positional arguments forwarded to `dict.__init__`.
            **kwargs: Keyword arguments forwarded to `dict.__init__` (plus
                optional `slansky: bool` when `root_space` is an algebra string
                or `RootSpace`).
        """
        super().__init__()
        if isinstance(root_space, dict):
            in_rs = getattr(root_space, "root_space", None)
            slansky_kw = (
                kwargs.pop("slansky", None)
                if isinstance(kwargs.get("slansky"), bool) and in_rs is not None
                else None
            )
            self.root_space = (
                RootSpace(in_rs.algebra, slansky=bool(slansky_kw))
                if slansky_kw is not None and in_rs is not None
                else in_rs
            )
            for k, v in root_space.items():
                self[k] = v
            if args or kwargs:
                temp = dict(*args, **kwargs)
                for k, v in temp.items():
                    self[k] = v
        else:
            slansky_kw = (
                kwargs.pop("slansky", None)
                if isinstance(kwargs.get("slansky"), bool)
                or kwargs.get("slansky") is None
                and "slansky" in kwargs
                else None
            )
            if isinstance(root_space, str):
                self.root_space = RootSpace(
                    root_space,
                    slansky=(
                        bool(slansky_kw) if slansky_kw is not None else False
                    ),
                )
            elif isinstance(root_space, RootSpace):
                self.root_space = RootSpace(root_space, slansky=slansky_kw)
            else:
                self.root_space = root_space
            if args or kwargs:
                temp = dict(*args, **kwargs)
                for k, v in temp.items():
                    self[k] = v

    def __reduce__(self) -> tuple[Any, tuple[Any, dict[Any, int]]]:
        """Serialize `RepSum` with `root_space` bound before key coercion.

        Returns:
            tuple[Any, tuple[Any, dict[Any, int]]]: Callable and constructor
            arguments for `pickle`.
        """
        return (
            self.__class__,
            (getattr(self, "root_space", None), dict(self)),
        )

    @property
    def slansky(self) -> bool:
        """Return whether `self.root_space` uses Slansky root numbering.

        Returns:
            bool: `True` if bound to a Slansky `RootSpace`, else `False`.
        """
        rs = getattr(self, "root_space", None)
        return bool(rs.slansky) if rs is not None else False

    def _components_and_ranks(self) -> tuple[list[str], list[int]]:
        """Returns canonical component names and their ranks.

        Returns:
            tuple[list[str], list[int]]: Pair of canonical algebra component
                strings and their integer ranks.
        """
        rs = getattr(self, "root_space", None)
        if rs is None:
            return [], []
        comps = [s.strip() for s in rs.algebra.split("+") if s.strip()]
        ranks = [1 if c == "U1" else rank_of(c) for c in comps]
        return comps, ranks

    def _coerce_key(self, key: Any) -> Any:
        """Coerces a weight tuple key into `HighestWeight` in `self`'s basis.

        Args:
            key (Any): Raw highest weight tuple, list, `HighestWeight`, or
                `Representation`.

        Returns:
            Any: Coerced `HighestWeight` or nested tuple of `HighestWeight`
                instances matching `self.root_space.slansky`.

        Raises:
            ValueError: If `key` has an incompatible algebra or invalid Dynkin
                coordinates.
        """
        rs = getattr(self, "root_space", None)
        if rs is None:
            return tuple(key) if isinstance(key, list) else key

        if isinstance(key, Representation):
            if key.root_space.algebra != rs.algebra:
                raise ValueError(
                    f"Representation algebra {key.root_space.algebra!r} does "
                    f"not match RepSum algebra {rs.algebra!r}."
                )
            key = key.highest_weight

        comps, ranks = self._components_and_ranks()
        slansky = rs.slansky

        if len(comps) <= 1:
            alg = comps[0] if comps else rs.algebra
            if isinstance(key, HighestWeight) and key.algebra:
                if key.algebra != alg:
                    raise ValueError(
                        f"HighestWeight algebra {key.algebra!r} does not "
                        f"match RepSum algebra {alg!r}."
                    )
                key_sl = bool(getattr(key, "_slansky", slansky))
                if key_sl == slansky:
                    return key
                conv = (
                    dynkin_bourbaki_to_slansky(alg, tuple(key))
                    if slansky
                    else dynkin_slansky_to_bourbaki(alg, tuple(key))
                )
                return HighestWeight(
                    tuple(int(x) for x in conv),
                    name=key._name,
                    dim=key._dim,
                    algebra=alg,
                    slansky=slansky,
                )
            if isinstance(key, (tuple, list)):
                if (
                    ranks
                    and len(key) == 1
                    and isinstance(key[0], (tuple, list))
                    and len(key[0]) == ranks[0]
                ):
                    key = key[0]
                clean_w = _validate_dominant_dynkin_tuple(
                    key, rs, context="RepSum"
                )
                return HighestWeight(
                    clean_w,
                    algebra=alg,
                    slansky=slansky,
                )
            return key

        # Composite algebra (len(comps) > 1)
        if isinstance(key, HighestWeight) and key.algebra:
            if key.algebra != rs.algebra:
                raise ValueError(
                    f"HighestWeight algebra {key.algebra!r} does not match "
                    f"RepSum algebra {rs.algebra!r}."
                )
            key_sl = bool(getattr(key, "_slansky", slansky))
            flat_hw = tuple(int(v) for v in key)
            if key_sl != slansky:
                flat_hw = tuple(
                    int(v)
                    for v in (
                        dynkin_bourbaki_to_slansky(rs.algebra, flat_hw)
                        if slansky
                        else dynkin_slansky_to_bourbaki(rs.algebra, flat_hw)
                    )
                )
            key = flat_hw

        if isinstance(key, (tuple, list)):
            if len(key) == len(comps) and all(
                isinstance(x, (tuple, list)) for x in key
            ):
                nested_chunks: list[HighestWeight] = []
                for comp, chunk in zip(comps, key, strict=True):
                    if isinstance(chunk, HighestWeight) and chunk.algebra:
                        if chunk.algebra != comp:
                            raise ValueError(
                                f"Component HighestWeight algebra "
                                f"{chunk.algebra!r} does not match {comp!r}."
                            )
                        ch_sl = bool(getattr(chunk, "_slansky", slansky))
                        ch_coords = tuple(int(v) for v in chunk)
                        if ch_sl != slansky:
                            ch_coords = tuple(
                                int(v)
                                for v in (
                                    dynkin_bourbaki_to_slansky(comp, ch_coords)
                                    if slansky
                                    else dynkin_slansky_to_bourbaki(
                                        comp, ch_coords
                                    )
                                )
                            )
                        nested_chunks.append(
                            HighestWeight(
                                ch_coords,
                                name=chunk._name,
                                dim=chunk._dim,
                                algebra=comp,
                                slansky=slansky,
                            )
                        )
                    else:
                        clean_chunk = _validate_dominant_dynkin_tuple(
                            chunk, comp, context="RepSum"
                        )
                        nested_chunks.append(
                            HighestWeight(
                                clean_chunk,
                                algebra=comp,
                                slansky=slansky,
                            )
                        )
                return tuple(nested_chunks)
            if len(key) == sum(ranks) and all(
                isinstance(x, (int, np.integer, sp.Integer))
                and not isinstance(x, bool)
                for x in key
            ):
                clean_flat = _validate_dominant_dynkin_tuple(
                    key, rs, context="RepSum"
                )
                chunks = []
                curr = 0
                for comp, r in zip(comps, ranks, strict=True):
                    chunk = clean_flat[curr : curr + r]
                    chunks.append(
                        HighestWeight(
                            chunk,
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
        if super().__contains__(ckey):
            super().pop(ckey)
        super().__setitem__(ckey, value)

    def __getitem__(self, key: Any) -> int:
        """Retrieves multiplicity, supporting flat and nested tuple keys.

        Args:
            key (Any): Highest weight key.

        Returns:
            int: Multiplicity of the irreducible summand.
        """
        if getattr(self, "root_space", None) is None and super().__contains__(
            key
        ):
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
        if getattr(self, "root_space", None) is None:
            try:
                return super().__contains__(key)
            except TypeError:
                return False
        try:
            ckey = self._coerce_key(key)
            return super().__contains__(ckey)
        except (TypeError, ValueError):
            # Non-integer/malformed weight sequences raise ValueError/TypeError
            # in _coerce_key, and unhashable objects raise TypeError in dict;
            # both indicate that `key` is not a member of this RepSum.
            return False

    def get(self, key: Any, default: Any = None) -> Any:
        """Returns multiplicity for `key` if present, else `default`.

        Args:
            key (Any): Highest weight key.
            default (Any): Fallback value returned if `key` is absent.

        Returns:
            Any: Multiplicity of `key`, or `default`.
        """
        if getattr(self, "root_space", None) is None:
            try:
                if super().__contains__(key):
                    return super().__getitem__(key)
            except TypeError:
                return default
            return default
        try:
            ckey = self._coerce_key(key)
            if super().__contains__(ckey):
                return super().__getitem__(ckey)
        except (TypeError, ValueError):
            # Malformed weight tuples fail coercion and unhashable keys fail
            # dict lookup; return `default` cleanly without propagating.
            return default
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
        if isinstance(w, tuple) and w and all(isinstance(x, tuple) for x in w):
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
    def index(self) -> int:
        """Returns the total long-root-normalized Dynkin index of `self`.

        Returns:
            int: Linearly summed Dynkin index across all summands.
        """
        val = index_of(self, per_factor=False)
        assert isinstance(val, int)
        return val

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

    @property
    def names(self) -> list[str]:
        """Returns canonical Slansky names in sorted display order.

        Returns:
            list[str]: Canonical Slansky representation names for each summand.
        """
        return [
            self._term_name(w)
            for w, _ in sorted(self.items(), key=self._sort_key)
        ]

    @property
    def conjugate(self) -> "RepSum":
        """Returns the complex-conjugate `RepSum`.

        Returns:
            RepSum: Direct sum with every irreducible summand conjugated.
        """
        from .representations import get_conjugate_irrep

        return get_conjugate_irrep(self)

    def branch_to(
        self,
        target_algebra: str | RootSpace,
        rule_index: int = 0,
        slansky: bool | None = None,
        *,
        embedding_type: str | None = None,
        embedding_index: int | None = None,
    ) -> "RepSum":
        """Decompose every summand of this `RepSum` into `target_algebra`.

        Args:
            target_algebra (str | RootSpace): Subalgebra identifier or
                `RootSpace`.
            rule_index (int, optional): Legacy alias for `embedding_index`.
                Defaults to 0.
            slansky (bool | None, optional): Numbering convention override.
                When `None`, inherits `self.root_space.slansky`. Defaults to
                None.
            embedding_type (str | None, optional): Optional filter (`"R"`,
                `"S"`, `"D"`, `"regular"`, `"special"`, `"diagonal"`).
                Defaults to None.
            embedding_index (int | None, optional): Zero-based index selecting
                among inequivalent embeddings. Defaults to None.

        Returns:
            RepSum: Linearly combined branched representation sum in
            `target_algebra`.

        Raises:
            ValueError: If `self.root_space` is `None`.
        """
        if self.root_space is None:
            raise ValueError(
                "Cannot branch a RepSum without an associated root_space."
            )
        from .branching_rules import decompose_irrep

        use_slansky = (
            self.root_space.slansky if slansky is None else bool(slansky)
        )
        idx = embedding_index if embedding_index is not None else rule_index
        return decompose_irrep(
            self.root_space.algebra,
            target_algebra,
            self,
            embedding_type=embedding_type,
            embedding_index=idx,
            slansky=use_slansky,
        )

    def character(
        self,
        fugacities: Any = None,
        *,
        variables: Any = None,
    ) -> "SeriesResult":
        """Evaluates the character of the direct sum as a `SeriesResult`.

        Args:
            fugacities (Any, optional): Optional sequence of symbolic Cartan
                fugacities. Defaults to None.
            variables (Any, optional): Alias for `fugacities`. Defaults to
                None.

        Returns:
            SeriesResult: Character polynomial wrapped in a `SeriesResult`.

        Raises:
            ValueError: If `self.root_space` is `None` or both `fugacities` and
                `variables` are supplied.
        """
        if variables is not None:
            if fugacities is not None:
                raise ValueError(
                    "Specify at most one of 'fugacities' and 'variables'."
                )
            fugacities = variables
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

    def plot_weights(
        self,
        *,
        slansky: bool | None = None,
        show_shells: bool = True,
        show_labels: bool | str = "auto",
        **kwargs: Any,
    ) -> Any:
        """Plot the combined 2D weight diagram of this `RepSum`.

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

    def _sort_key(self, item: tuple[Any, int]) -> tuple[int, int, tuple]:
        """Sorting key ordering representations by dimension / weight.

        Args:
            item (tuple[Any, int]): Pair `(weight, multiplicity)`.

        Returns:
            tuple[int, int, tuple]: Sort key `(-dim, -sum(weight), weight)`.
        """
        w, _ = item
        if isinstance(w, tuple) and w and all(isinstance(x, tuple) for x in w):
            flat = tuple(v for chunk in w for v in chunk)
            return (-self._term_dim(w), -sum(flat), flat)
        return (-self._term_dim(w), -sum(w), tuple(w))

    def format(self, style: str = "both") -> str:
        """Formats the representation sum according to `style`.

        Args:
            style (str): One of `"weights"` / `"dynkin"`
                (`"1*(0, 0) + 1*(1, 1)"`), `"names"` (`"1*1 + 1*8"`), or
                `"both"` (`"1*1 (0, 0) + 1*8 (1, 1)"`).

        Returns:
            str: Formatted string representation.

        Raises:
            ValueError: If `style` is not `'weights'`, `'dynkin'`, `'names'`,
                or `'both'`.
        """
        if not self:
            return "0"
        style_low = style.lower()
        if style_low == "dynkin":
            style_low = "weights"
        if style_low not in ("weights", "names", "both"):
            raise ValueError(
                f"Invalid style {style!r}; expected 'weights', 'dynkin', "
                "'names', or 'both'."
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
        """Returns LaTeX representation (without surrounding `$`).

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
        """Returns math-mode LaTeX representation for IPython/Jupyter.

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
            w_str = self._term_weight_str(w).replace("(", "{").replace(")", "}")
            terms.append(f"{m}*{w_str}")
        return " + ".join(terms)

    def _bourbaki_dict(self) -> dict[tuple[int, ...], int]:
        """Return nonzero `(bourbaki_flat_weight, multiplicity)` pairs.

        Returns:
            dict[tuple[int, ...], int]: Canonical Bourbaki-normalized mapping.
        """
        rs = getattr(self, "root_space", None)
        out: dict[tuple[int, ...], int] = {}
        for w, m in self.items():
            m_int = int(m)
            if m_int == 0:
                continue
            if (
                isinstance(w, tuple)
                and w
                and all(isinstance(x, tuple) for x in w)
            ):
                flat = tuple(int(v) for chunk in w for v in chunk)
            else:
                flat = tuple(int(v) for v in w)
            if rs is not None and rs.slansky and rs.algebra not in ("U1", "A0"):
                flat = tuple(
                    int(v) for v in dynkin_slansky_to_bourbaki(rs.algebra, flat)
                )
            out[flat] = out.get(flat, 0) + m_int
        return {k: v for k, v in out.items() if v != 0}

    def __eq__(self, other: object) -> bool:
        """Compare `RepSum` instances up to Bourbaki-Slansky basis convention.

        Args:
            other (object): Object to compare against.

        Returns:
            bool: True if both direct sums represent the same multiplicities.
        """
        if isinstance(other, RepSum):
            rs_self = getattr(self, "root_space", None)
            rs_other = getattr(other, "root_space", None)
            if rs_self is not None and rs_other is not None:
                if rs_self.algebra != rs_other.algebra:
                    return False
                return self._bourbaki_dict() == other._bourbaki_dict()
        return super().__eq__(other)

    @staticmethod
    def _coerce_operand_to_repsum(other: Any) -> "RepSum | None":
        """Coerce a `RepSum`, `Representation`, or bound `HighestWeight`.

        Args:
            other (Any): Candidate summand operand.

        Returns:
            RepSum | None: Equivalent `RepSum`, or `None` if unsupported.
        """
        if isinstance(other, RepSum):
            return other
        if isinstance(other, Representation):
            tmp = RepSum(other.root_space)
            tmp[other.highest_weight] = 1
            return tmp
        if isinstance(other, HighestWeight) and other.algebra:
            rs_hw = RootSpace(
                other.algebra, slansky=bool(getattr(other, "_slansky", False))
            )
            tmp = RepSum(rs_hw)
            tmp[other] = 1
            return tmp
        return None

    @staticmethod
    def _convert_key_slansky(
        w: Any, alg: str, src_slansky: bool, dst_slansky: bool
    ) -> Any:
        """Convert a `RepSum` key `w` between `src_slansky` and `dst_slansky`.

        Args:
            w (Any): Key stored in a `RepSum` with convention `src_slansky`.
            alg (str): Canonical Lie algebra string.
            src_slansky (bool): Source Slansky flag.
            dst_slansky (bool): Destination Slansky flag.

        Returns:
            Any: Flat weight tuple expressed in `dst_slansky` numbering.
        """
        if isinstance(w, tuple) and w and all(isinstance(x, tuple) for x in w):
            flat = tuple(int(v) for chunk in w for v in chunk)
        else:
            flat = tuple(int(v) for v in w)
        if src_slansky == dst_slansky or alg in ("U1", "A0"):
            return flat
        if dst_slansky:
            return tuple(int(v) for v in dynkin_bourbaki_to_slansky(alg, flat))
        return tuple(int(v) for v in dynkin_slansky_to_bourbaki(alg, flat))

    def __add__(self, other: Any) -> "RepSum":
        """Add two representation sums or a `Representation` / `HighestWeight`.

        Args:
            other (Any): Right-hand `RepSum`, `Representation`, or bound
                `HighestWeight` addend.

        Returns:
            RepSum: Combined direct sum with summed multiplicities.

        Raises:
            TypeError: If `other` is not a supported representation addend.
            ValueError: If `self` and `other` have incompatible root spaces.
        """
        if other == 0 and not isinstance(other, bool):
            return 1 * self
        other_sum = self._coerce_operand_to_repsum(other)
        if other_sum is None:
            raise TypeError(
                "Can only add RepSum, Representation, or bound HighestWeight."
            )
        if (
            self.root_space is not None
            and other_sum.root_space is not None
            and self.root_space.algebra != other_sum.root_space.algebra
        ):
            raise ValueError("Root spaces must match.")
        rs = self.root_space or other_sum.root_space
        res = RepSum(rs)
        for w, m in self.items():
            res[w] = int(m)
        dst_sl = rs.slansky if rs is not None else False
        src_sl = (
            other_sum.root_space.slansky
            if other_sum.root_space is not None
            else dst_sl
        )
        alg_str = rs.algebra if rs is not None else ""
        for w, m in other_sum.items():
            w_conv = (
                self._convert_key_slansky(w, alg_str, src_sl, dst_sl)
                if rs is not None and src_sl != dst_sl
                else w
            )
            res[w_conv] = res.get(w_conv, 0) + int(m)
        for w in list(res.keys()):
            if res[w] == 0:
                del res[w]
        return res

    def __radd__(self, other: Any) -> "RepSum":
        """Support `0 + repsum` (`sum(...)`) and `rep + repsum`.

        Args:
            other (Any): Left-hand addend (`0`, `Representation`, or bound
                `HighestWeight`).

        Returns:
            RepSum: Combined direct sum.

        Raises:
            TypeError: If `other` is not a supported representation addend.
        """
        if other == 0 and not isinstance(other, bool):
            return 1 * self
        other_sum = self._coerce_operand_to_repsum(other)
        if other_sum is None:
            raise TypeError(
                "Can only add RepSum, Representation, or bound HighestWeight."
            )
        return other_sum + self

    def __sub__(self, other: Any) -> "RepSum":
        """Subtract a `RepSum`, `Representation`, or bound `HighestWeight`.

        Args:
            other (Any): Subtrahend `RepSum`, `Representation`, or bound
                `HighestWeight`.

        Returns:
            RepSum: Difference direct sum with zero-multiplicity terms removed.

        Raises:
            TypeError: If `other` is not a supported representation operand.
            ValueError: If `self` and `other` have incompatible root spaces.
        """
        if other == 0 and not isinstance(other, bool):
            return 1 * self
        other_sum = self._coerce_operand_to_repsum(other)
        if other_sum is None:
            raise TypeError(
                "Can only subtract RepSum, Representation, or bound "
                "HighestWeight."
            )
        if (
            self.root_space is not None
            and other_sum.root_space is not None
            and self.root_space.algebra != other_sum.root_space.algebra
        ):
            raise ValueError("Root spaces must match.")
        rs = self.root_space or other_sum.root_space
        res = RepSum(rs)
        for w, m in self.items():
            res[w] = int(m)
        dst_sl = rs.slansky if rs is not None else False
        src_sl = (
            other_sum.root_space.slansky
            if other_sum.root_space is not None
            else dst_sl
        )
        alg_str = rs.algebra if rs is not None else ""
        for w, m in other_sum.items():
            w_conv = (
                self._convert_key_slansky(w, alg_str, src_sl, dst_sl)
                if rs is not None and src_sl != dst_sl
                else w
            )
            res[w_conv] = res.get(w_conv, 0) - int(m)
        for w in list(res.keys()):
            if res[w] == 0:
                del res[w]
        return res

    def __rsub__(self, other: Any) -> "RepSum":
        """Support `0 - repsum` and `rep - repsum`.

        Args:
            other (Any): Minuend (`0`, `Representation`, or bound
                `HighestWeight`).

        Returns:
            RepSum: Difference direct sum.

        Raises:
            TypeError: If `other` is not a supported representation operand.
        """
        if other == 0 and not isinstance(other, bool):
            return -1 * self
        other_sum = self._coerce_operand_to_repsum(other)
        if other_sum is None:
            raise TypeError(
                "Can only subtract RepSum from RepSum, Representation, or "
                "bound HighestWeight."
            )
        return other_sum - self

    def __neg__(self) -> "RepSum":
        """Negate all summand multiplicities in `self`.

        Returns:
            RepSum: Negated direct sum `-1 * self`.
        """
        return -1 * self

    def __rmul__(self, other: Any) -> "RepSum":
        """Scale multiplicities by an integer or multiply by a representation.

        Args:
            other (Any): Integer scalar or representation operand.

        Returns:
            RepSum: Scaled or tensor-product `RepSum`.

        Raises:
            TypeError: If `other` is not an integer or representation object.
        """
        if isinstance(other, (int, np.integer)) and not isinstance(other, bool):
            res = RepSum(self.root_space)
            factor = int(other)
            if factor == 0:
                return res
            for w, m in self.items():
                scaled = int(m) * factor
                if scaled != 0:
                    res[w] = scaled
            return res
        if isinstance(other, (RepSum, Representation, HighestWeight)):
            return decompose_product(other, self)
        raise TypeError(
            "Multiplication requires an integer scalar or a representation."
        )

    def __mul__(self, other: Any) -> "RepSum":
        """Scale multiplicities by an integer or compute a tensor product.

        Args:
            other (Any): Integer multiplier, `RepSum`, `Representation`, or
                bound `HighestWeight`.

        Returns:
            RepSum: Scaled or tensor-product `RepSum`.

        Raises:
            TypeError: If `other` is not an integer or representation-like
                object.
        """
        if isinstance(other, (int, np.integer)) and not isinstance(other, bool):
            return self.__rmul__(other)
        if isinstance(other, (RepSum, Representation, HighestWeight)):
            return decompose_product(self, other)
        raise TypeError(
            "Multiplication requires an integer scalar or a representation."
        )

    def save(
        self,
        path: Any,
        format: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Save this `RepSum` to disk in `.mqdb`, `.json`, or `.pkl` format.

        Args:
            path (str | Path): Destination filesystem path.
            format (str | None, optional): Explicit format override (`"mqdb"`,
                `"json"`, or `"pickle"`). Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from mqtools.io import save as _save_mqtools

        return _save_mqtools(self, path, format=format, **kwargs)


def _repsum_to_slansky(irrep_sum: RepSum) -> RepSum:
    """Maps keys of a RepSum from Bourbaki to Slansky convention.

    Args:
        irrep_sum (RepSum): Formal direct sum of irreducible representations
            keyed by Bourbaki Dynkin labels.

    Returns:
        RepSum: Formal direct sum with keys converted to Slansky ordering.
    """
    rs = irrep_sum.root_space
    if rs is None:
        return RepSum(None, dict(irrep_sum))
    slansky_rs = RootSpace(rs.algebra, slansky=True)
    comps = [s.strip() for s in rs.algebra.split("+") if s.strip()]
    ranks = [1 if comp == "U1" else rank_of(comp) for comp in comps]

    new_res = RepSum(slansky_rs)
    for w, m in irrep_sum.items():
        if isinstance(w, tuple) and w and all(isinstance(x, tuple) for x in w):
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


def _is_bound_rep_like(obj: Any) -> bool:
    """Return True if `obj` is a bound representation or `RepSum`.

    Args:
        obj (Any): Candidate object to inspect.

    Returns:
        bool: True if `obj` carries a bound Lie algebra context.
    """
    if isinstance(obj, Representation):
        return True
    if isinstance(obj, RepSum) and obj.root_space is not None:
        return True
    return bool(isinstance(obj, HighestWeight) and obj.algebra)


def _extract_algebra_and_slansky(obj: Any) -> tuple[str, bool]:
    """Return `(algebra, slansky)` from a bound representation-like object.

    Args:
        obj (Any): Bound `Representation`, `RepSum`, or `HighestWeight`.

    Returns:
        tuple[str, bool]: Pair `(algebra, slansky)` extracted from `obj`.

    Raises:
        ValueError: If `obj` does not carry a bound Lie algebra.
    """
    if isinstance(obj, Representation):
        return obj.root_space.algebra, obj.root_space.slansky
    if isinstance(obj, RepSum) and obj.root_space is not None:
        return obj.root_space.algebra, obj.root_space.slansky
    if isinstance(obj, HighestWeight) and obj.algebra:
        return obj.algebra, getattr(obj, "_slansky", False)
    raise ValueError(f"Cannot extract algebra from {obj!r}.")


def decompose_product(
    algebra_or_irrep1: Any,
    irrep2_or_spec1: Any,
    spec2_or_slansky: Any = None,
    slansky: bool | None = None,
) -> RepSum:
    """Computes Clebsch--Gordan decomposition via Klimyk's formula.

    Supports both two-argument
    `decompose_product(irrep1, irrep2, slansky=...)` and three-argument
    `decompose_product(algebra, rep1_spec, rep2_spec, slansky=...)`
    calling conventions, accepting `Representation`, bound `HighestWeight`,
    or `RepSum` instances (distributing linearly across `RepSum` summands).

    Shifts the full weight system of the first representation by the Weyl vector
    and the highest weight of the second representation.
    The algorithm reflects each resulting weight into the dominant Weyl chamber,
    tracking the parity of the number of reflections to adjust the multiplicity.

    Args:
        algebra_or_irrep1 (Any): First representation/sum instance, or the Lie
            algebra identifier/RootSpace.
        irrep2_or_spec1 (Any): Second representation/sum instance (in 2-arg
            mode) or first representation spec (in 3-arg mode).
        spec2_or_slansky (tuple | str | int | bool | None): Second
            representation spec (in 3-arg mode) or `slansky` boolean flag
            (in 2-arg mode).
        slansky (bool | None, optional): Output numbering convention override.
            When `None`, inherits from bound `RootSpace` or representation
            operands, else defaults to `False`. Defaults to None.

    Returns:
        RepSum: Direct sum decomposition of the tensor product.

    Raises:
        ValueError: If `spec2_or_slansky` is omitted in 3-argument mode or if
            the representations belong to different Lie algebras.
    """
    if _is_bound_rep_like(algebra_or_irrep1) and (
        spec2_or_slansky is None or isinstance(spec2_or_slansky, bool)
    ):
        alg1, sl1 = _extract_algebra_and_slansky(algebra_or_irrep1)
        if _is_bound_rep_like(irrep2_or_spec1):
            alg2, sl2 = _extract_algebra_and_slansky(irrep2_or_spec1)
            if alg1 != alg2:
                raise ValueError(
                    "Representations must belong to the same root space."
                )
        else:
            sl2 = sl1
        if isinstance(spec2_or_slansky, bool):
            use_slansky = spec2_or_slansky
        elif slansky is not None:
            use_slansky = bool(slansky)
        else:
            use_slansky = sl1 or sl2
        return decompose_product(
            alg1,
            algebra_or_irrep1,
            irrep2_or_spec1,
            slansky=use_slansky,
        )

    if spec2_or_slansky is None:
        raise ValueError(
            "When passing an algebra as the first argument, both "
            "rep1_spec and rep2_spec must be provided."
        )

    alg_canon = canonicalize_algebra(algebra_or_irrep1)
    if slansky is not None:
        use_slansky = bool(slansky)
    elif isinstance(algebra_or_irrep1, RootSpace):
        use_slansky = algebra_or_irrep1.slansky
    elif _is_bound_rep_like(irrep2_or_spec1) or _is_bound_rep_like(
        spec2_or_slansky
    ):
        sl_a = (
            _extract_algebra_and_slansky(irrep2_or_spec1)[1]
            if _is_bound_rep_like(irrep2_or_spec1)
            else False
        )
        sl_b = (
            _extract_algebra_and_slansky(spec2_or_slansky)[1]
            if _is_bound_rep_like(spec2_or_slansky)
            else False
        )
        use_slansky = sl_a or sl_b
    else:
        use_slansky = False

    if isinstance(irrep2_or_spec1, RepSum):
        rs_out = RootSpace(alg_canon, slansky=use_slansky)
        total = RepSum(rs_out)
        s1 = (
            irrep2_or_spec1.root_space.slansky
            if irrep2_or_spec1.root_space is not None
            else use_slansky
        )
        for w1, m1 in irrep2_or_spec1.items():
            rep1_obj = Representation(alg_canon, w1, slansky=s1)
            sub = decompose_product(
                alg_canon, rep1_obj, spec2_or_slansky, slansky=use_slansky
            )
            total = total + (int(m1) * sub)
        return total

    if isinstance(spec2_or_slansky, RepSum):
        rs_out = RootSpace(alg_canon, slansky=use_slansky)
        total = RepSum(rs_out)
        s2 = (
            spec2_or_slansky.root_space.slansky
            if spec2_or_slansky.root_space is not None
            else use_slansky
        )
        for w2, m2 in spec2_or_slansky.items():
            rep2_obj = Representation(alg_canon, w2, slansky=s2)
            sub = decompose_product(
                alg_canon, irrep2_or_spec1, rep2_obj, slansky=use_slansky
            )
            total = total + (int(m2) * sub)
        return total

    rs_b = RootSpace(alg_canon, slansky=False)
    s1_in = (
        irrep2_or_spec1.root_space.slansky
        if isinstance(irrep2_or_spec1, Representation)
        else getattr(irrep2_or_spec1, "_slansky", use_slansky)
    )
    s2_in = (
        spec2_or_slansky.root_space.slansky
        if isinstance(spec2_or_slansky, Representation)
        else getattr(spec2_or_slansky, "_slansky", use_slansky)
    )
    irrep1 = Representation(alg_canon, irrep2_or_spec1, slansky=s1_in)
    irrep2_in = Representation(alg_canon, spec2_or_slansky, slansky=s2_in)
    irrep2 = Representation(rs_b, irrep2_in, slansky=False)

    if irrep1.root_space.algebra != irrep2.root_space.algebra:
        raise ValueError("Representations must belong to the same root space.")

    system1 = irrep1.generate_full_weight_system(slansky=False)
    hw2 = np.array(irrep2.highest_weight, dtype=int)
    semisimple_indices = [
        i for i in range(rs_b.rank) if rs_b.cartan_matrix[i, i] > 0
    ]
    rho = np.array(
        [1 if rs_b.cartan_matrix[i, i] > 0 else 0 for i in range(rs_b.rank)],
        dtype=int,
    )

    result = RepSum(rs_b)

    for w, m in system1:
        xi = np.array(w, dtype=int) + hw2 + rho

        curr = tuple(int(x) for x in xi)
        num_refl = 0

        while not all(curr[i] >= 0 for i in semisimple_indices):
            for i in semisimple_indices:
                if curr[i] < 0:
                    curr = rs_b.weyl_reflect(curr, i, slansky=False)
                    num_refl += 1
                    break

        if any(curr[i] == 0 for i in semisimple_indices):
            continue

        dom_weight = tuple(int(curr[i] - rho[i]) for i in range(rs_b.rank))

        contribution = int(m * ((-1) ** num_refl))
        result[dom_weight] = result.get(dom_weight, 0) + contribution

    for w in list(result.keys()):
        if result[w] == 0:
            del result[w]

    if use_slansky:
        result = _repsum_to_slansky(result)

    return result

r"""Base classes and topological traversal algorithms for quiver deformations.

Provides abstract deformer interfaces and graph-walking routines, including
external leg identification and subgraph matching for Kraft--Procesi
transitions.
"""

from __future__ import annotations

from collections.abc import Generator, Iterable
from typing import Any

import networkx as nx

from ..generation.dynkin import AffineDynkinQuivers, DynkinDiagram
from ..liealgebras.properties import canonicalize_algebra
from ..quiver import Quiver
from ..utils import sort_algebra_labels
from .subquiver import SubQuiver


def _normalize_slice_token(label: str) -> str:
    """Normalize a slice or algebra label for case-insensitive matching.

    Args:
        label (str): Slice or algebra label string.

    Returns:
        str: Lowercase alphanumeric slice token stripped of affine/OS
            suffixes.
    """
    s = label.strip().lower()
    if s.endswith("^(1)"):
        s = s[:-4]
    if s.endswith("_os"):
        s = s[:-3]
    return s.replace("_", "").replace(" ", "")


def _canonical_slice_algebra(label: str) -> str:
    """Attempt to map a slice or group label to its Cartan identifier.

    Args:
        label (str): Slice or Lie group label string.

    Returns:
        str: Canonical lowercase Cartan identifier, or normalized token if
            unmapped.
    """
    norm = _normalize_slice_token(label)
    try:
        return canonicalize_algebra(norm.upper()).lower().replace(" ", "")
    except (ValueError, KeyError, TypeError):
        return norm


def _find_match_by_name(
    matches: Iterable[SubtractionMatch], query: str
) -> SubtractionMatch:
    """Find the first SubtractionMatch matching ``query`` by slice/group name.

    Checks exact case-insensitive equality first, then affine/OS-stripped token
    equality, and finally canonical Cartan algebra equivalence.

    Args:
        matches (Iterable[SubtractionMatch]): Candidate matches to search.
        query (str): Target slice or algebra name (e.g. ``"a2"``, ``"E6^(1)"``,
            ``"SU(2)"``).

    Returns:
        SubtractionMatch: The first matching transition.

    Raises:
        ValueError: If no match corresponds to ``query``.
    """
    match_list = list(matches)
    q_exact = query.strip().lower()
    for m in match_list:
        if m.name.strip().lower() == q_exact:
            return m

    q_norm = _normalize_slice_token(query)
    for m in match_list:
        if _normalize_slice_token(m.name) == q_norm:
            return m

    q_canon = _canonical_slice_algebra(query)
    for m in match_list:
        if _canonical_slice_algebra(m.name) == q_canon:
            return m

    available = [m.name for m in match_list]
    raise ValueError(
        f"No subtraction matching {query!r} found. "
        f"Available subtractions: {available}"
    )


class SubtractionMatch(tuple):
    r"""Hybrid :class:`tuple` subclass encoding a quiver subtraction match.

    Unpacks positionally as the 3-tuple ``(name, subquiver, template)`` for
    :class:`~mqtools.deformation.subtraction.QuiverSubtraction` and
    :class:`~mqtools.deformation.quotient.BaseQuotientSubtraction`, and as the
    5-tuple ``(name, subquiver, template, multiplier, result)`` for
    :class:`~mqtools.deformation.deformer.QuiverDeformer`. Alongside tuple
    unpacking, exposes uniform attributes (``.name``, ``.nodes``, ``.mapping``,
    ``.subquiver``, ``.template``, ``.mode``, ``.multiplicity``, ``.result``)
    and a one-step :meth:`apply` execution method.
    """

    _mode: str
    _deformer: BaseDeformer | None
    _multiplicity: int
    _result: Quiver | None

    def __new__(
        cls,
        items: tuple | list,
        *,
        mode: str = "subtract",
        deformer: BaseDeformer | None = None,
        multiplicity: int | None = None,
        result: Quiver | None = None,
    ) -> SubtractionMatch:
        """Construct a SubtractionMatch tuple wrapper.

        Args:
            items (tuple | list): Positional tuple elements for unpacking.
            mode (str): Transition mode (``"subtract"``, ``"deform"``, or
                ``"quotient"``). Defaults to ``"subtract"``.
            deformer (BaseDeformer | None): Parent deformer engine used by
                :meth:`apply`. Defaults to ``None``.
            multiplicity (int | None): Template rank multiplier $m$. Defaults
                to ``items[3]`` when present or ``1``.
            result (Quiver | None): Pre-evaluated resulting quiver. Defaults to
                ``items[4]`` when present or ``None``.

        Returns:
            SubtractionMatch: Instantiated match tuple.
        """
        obj = super().__new__(cls, items)
        obj._mode = mode
        obj._deformer = deformer
        if multiplicity is not None:
            obj._multiplicity = multiplicity
        elif len(items) >= 4 and isinstance(items[3], int):
            obj._multiplicity = items[3]
        else:
            obj._multiplicity = 1
        if result is not None:
            obj._result = result
        elif len(items) >= 5 and isinstance(items[4], Quiver):
            obj._result = items[4]
        else:
            obj._result = None
        return obj

    @property
    def name(self) -> str:
        """Returns the slice or template algebra name.

        Returns:
            str: Slice or template algebra name.
        """
        return str(self[0])

    @property
    def subquivers(self) -> list[SubQuiver]:
        """Returns the list of matched subquiver branches.

        Returns:
            list[SubQuiver]: List of matched subquiver branches.
        """
        raw = self[1]
        if isinstance(raw, list):
            return list(raw)
        if isinstance(raw, SubQuiver):
            return [raw]
        return []

    @property
    def subquiver(self) -> SubQuiver | list[SubQuiver]:
        """Returns the matched subquiver (or union list).

        Returns:
            SubQuiver | list[SubQuiver]: Matched subquiver or list of branch
                subquivers.
        """
        raw = self[1]
        if isinstance(raw, list):
            return raw[0] if len(raw) == 1 else raw
        return raw

    @property
    def mapping(self) -> dict[int, int]:
        """Returns the node map ``{parent_node_idx: template_node_idx}``.

        Returns:
            dict[int, int]: Node index mapping dictionary.
        """
        raw = self[1]
        if isinstance(raw, SubQuiver):
            return dict(getattr(raw, "mapping", {}) or {})
        if isinstance(raw, list) and raw:
            return dict(getattr(raw[0], "mapping", {}) or {})
        if isinstance(raw, dict):
            return dict(raw)
        return {}

    @property
    def mappings(self) -> list[dict[int, int]]:
        """Returns all branch mappings in a union match.

        Returns:
            list[dict[int, int]]: List of node index mapping dictionaries.
        """
        subs = self.subquivers
        if subs:
            return [dict(getattr(s, "mapping", {}) or {}) for s in subs]
        m = self.mapping
        return [m] if m else []

    @property
    def nodes(self) -> list[int]:
        """Returns the matched parent quiver node indices.

        Returns:
            list[int]: Matched parent quiver node indices.
        """
        subs = self.subquivers
        if len(subs) == 1:
            m = self.mapping
            return list(m.keys()) if m else list(subs[0].node_indices)
        if len(subs) > 1:
            seen: list[int] = []
            for s in subs:
                keys = getattr(s, "mapping", None) or s.node_indices
                for idx in keys:
                    if idx not in seen:
                        seen.append(idx)
            return seen
        return list(self.mapping.keys())

    @property
    def template(self) -> Quiver:
        """Returns the Dynkin or quotient template quiver.

        Returns:
            Quiver: Template quiver instance.
        """
        return self[2]

    @property
    def mode(self) -> str:
        """Returns the transition mode.

        Returns:
            str: Transition mode (``"subtract"``, ``"deform"``, or
                ``"quotient"``).
        """
        return self._mode

    @property
    def multiplicity(self) -> int:
        r"""Returns the rank scaling factor $m$ applied to the template.

        Returns:
            int: Template rank scaling factor $m$.
        """
        return self._multiplicity

    @property
    def multiplier(self) -> int:
        """Alias for :attr:`multiplicity`.

        Returns:
            int: Template rank scaling factor $m$.
        """
        return self._multiplicity

    @property
    def deformer(self) -> BaseDeformer | None:
        """Returns the parent deformation engine.

        Returns:
            BaseDeformer | None: Parent deformer instance, or None.
        """
        return self._deformer

    @property
    def result(self) -> Quiver | None:
        """Returns the resulting quiver after applying the subtraction.

        Returns:
            Quiver | None: Resulting quiver after subtraction, or None.
        """
        if self._result is None and self._deformer is not None:
            self._result = self.apply()
        return self._result

    def apply(self, **kwargs: Any) -> Quiver | None:
        """Execute this subtraction on the parent quiver and return the result.

        Args:
            **kwargs (Any): Optional keyword arguments forwarded to the parent
                deformer's ``apply_subtraction`` method.

        Returns:
            Quiver | None: Resulting quiver after subtraction and rebalancing.

        Raises:
            RuntimeError: If no parent deformer is attached to this match.
        """
        if self._result is not None and not kwargs:
            return self._result
        if self._deformer is None:
            raise RuntimeError(
                "No parent deformer attached to this SubtractionMatch."
            )
        res = self._deformer.apply_subtraction(self, **kwargs)
        if not kwargs:
            self._result = res
        return res

    def __repr__(self) -> str:
        """Return a concise readable summary of the subtraction match.

        Returns:
            str: Developer summary string.
        """
        if self._multiplicity != 1:
            return (
                f"SubtractionMatch(name={self.name!r}, nodes={self.nodes}, "
                f"mode={self.mode!r}, multiplicity={self.multiplicity})"
            )
        return (
            f"SubtractionMatch(name={self.name!r}, nodes={self.nodes}, "
            f"mode={self.mode!r})"
        )

    def _repr_html_(self) -> str:
        """Render an HTML summary row for Jupyter notebooks.

        Returns:
            str: HTML table string.
        """
        return (
            "<table><thead><tr><th>Name</th><th>Mode</th>"
            "<th>Multiplicity</th><th>Matched Nodes</th>"
            "<th>Template Nodes</th></tr></thead><tbody>"
            f"<tr><td><code>{self.name}</code></td>"
            f"<td><code>{self.mode}</code></td>"
            f"<td>{self.multiplicity}</td>"
            f"<td><code>{self.nodes}</code></td>"
            f"<td>{self.template.n}</td></tr></tbody></table>"
        )


class SubtractionMatchList(list):
    r"""List of :class:`SubtractionMatch` returned by ``find_subtractions``.

    Subclasses :class:`list` to preserve iteration, indexing, slicing, and
    boolean length checks while providing lookup helpers (``.names``,
    ``.by_name``, :meth:`filter`), batch application (:meth:`apply_all`), and
    HTML table rendering in Jupyter notebooks.
    """

    @property
    def names(self) -> list[str]:
        """Returns the slice/template names of all matches in order.

        Returns:
            list[str]: Ordered list of slice/template names.
        """
        return [m.name for m in self]

    @property
    def by_name(self) -> dict[str, SubtractionMatch]:
        """Returns a map of slice names to their first match.

        Returns:
            dict[str, SubtractionMatch]: Dictionary mapping slice names and
                normalized tokens to `SubtractionMatch` instances.
        """
        out: dict[str, SubtractionMatch] = {}
        for m in self:
            if m.name not in out:
                out[m.name] = m
            norm = _normalize_slice_token(m.name)
            if norm not in out:
                out[norm] = m
        return out

    def filter(
        self, name: str | None = None, mode: str | None = None
    ) -> SubtractionMatchList:
        """Filter matches by slice/algebra name and/or transition mode.

        Args:
            name (str | None): Optional slice or algebra name filter.
            mode (str | None): Optional mode filter (``"subtract"``,
                ``"deform"``, or ``"quotient"``).

        Returns:
            SubtractionMatchList: Filtered list of matches.
        """
        items: list[SubtractionMatch] = list(self)
        if mode is not None:
            mode_low = mode.strip().lower()
            items = [m for m in items if m.mode.lower() == mode_low]
        if name is not None:
            q_norm = _normalize_slice_token(name)
            q_canon = _canonical_slice_algebra(name)
            items = [
                m
                for m in items
                if _normalize_slice_token(m.name) == q_norm
                or _canonical_slice_algebra(m.name) == q_canon
            ]
        return SubtractionMatchList(items)

    def apply_all(self, **kwargs: Any) -> list[Quiver]:
        """Apply every match in the list and return the resulting quivers.

        Args:
            **kwargs (Any): Keyword arguments forwarded to
                :meth:`SubtractionMatch.apply`.

        Returns:
            list[Quiver]: Resulting subtracted/deformed quivers.
        """
        results: list[Quiver] = []
        for m in self:
            res = m.apply(**kwargs)
            if res is not None:
                results.append(res)
        return results

    def _repr_html_(self) -> str:
        """Render an HTML table of all subtraction matches for Jupyter.

        Returns:
            str: HTML table string.
        """
        if not self:
            return "<p><em>SubtractionMatchList([])</em></p>"
        rows = [
            f"<tr><td>{idx}</td><td><code>{m.name}</code></td>"
            f"<td><code>{m.mode}</code></td><td>{m.multiplicity}</td>"
            f"<td><code>{m.nodes}</code></td><td>{m.template.n}</td></tr>"
            for idx, m in enumerate(self)
        ]
        return (
            "<table><thead><tr><th>#</th><th>Name</th><th>Mode</th>"
            "<th>Multiplicity</th><th>Matched Nodes</th>"
            "<th>Template Nodes</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )


class BaseDeformer:
    """Base class for Quiver deformations and subtractions.

    This class provides shared logic for identifying subquivers and matching
    them against finite or affine Dynkin templates. It is intended to be
    subclassed by specific deformation implementations (e.g.,
    `QuiverSubtraction`, `QuiverDeformer`).
    """

    def __init__(self, quiver: Quiver, rebalancing_mode: str = "unitary"):
        """Initializes the `BaseDeformer` with a specified `Quiver` instance.

        Establishes the topological structure of the gauge theory for
        subsequent deformation evaluations.

        Args:
            quiver (Quiver): The physical quiver defining the gauge and flavor
                nodes of the theory.
            rebalancing_mode (str, optional): Rebalancing node convention
                (e.g. ``"unitary"`` or ``"orthosymplectic"``). Defaults to
                ``"unitary"``.
        """
        self.quiver = quiver
        self.rebalancing_mode = rebalancing_mode

    def _get_templates(
        self,
        rank_limit: int,
        algebra: str | list[str] | None = None,
        include_affine: bool = True,
        include_finite: bool = False,
    ) -> list[tuple[str, Quiver]]:
        """Retrieves and sorts Dynkin quiver templates based on criteria.

        Args:
            rank_limit (int): The maximum rank (size) of the templates to
                generate.
            algebra (Union[str, List[str]], optional): Specific algebra
                families to include (e.g., 'A', 'D', 'E'). If None, all are
                included.
            include_affine (bool): Whether to include affine Dynkin diagrams.
                Defaults to True.
            include_finite (bool): Whether to include finite Dynkin diagrams.
                Defaults to False.

        Returns:
            List[Tuple[str, Quiver]]: A sorted list of tuples containing the
                template name and the `Quiver` object.
        """
        templates = []
        if include_finite:
            templates.extend(
                list(DynkinDiagram.get_templates(rank_limit, algebra))
            )
        if include_affine:
            templates.extend(
                list(AffineDynkinQuivers.get_templates(rank_limit, algebra))
            )

        # Sort by algebra priority
        templates.sort(key=lambda t: sort_algebra_labels([t[0]])[0])
        return templates

    def _match_subgraph(
        self, subquiver: SubQuiver, template: Quiver
    ) -> Generator[dict]:
        """Yields isomorphic mappings from subquiver nodes to template nodes.

        The matching considers the graph connectivity and numerical edge
        weights.

        Args:
            subquiver (SubQuiver): The subquiver to match.
            template (Quiver): The Dynkin template to match against.

        Yields:
            dict: A mapping dictionary of the form
                `{parent_node_idx: template_node_idx}`.
        """
        # Match by connectivity and edge weights
        em = nx.isomorphism.numerical_edge_match("weight", 1)
        sub_g = getattr(subquiver, "subgraph", subquiver.graph)
        template_g = template.graph

        matcher = nx.isomorphism.GraphMatcher(sub_g, template_g, edge_match=em)

        if matcher.is_isomorphic():
            yield from matcher.isomorphisms_iter()

    def _is_physically_valid(self, subquiver: SubQuiver) -> bool:
        """Checks if the subquiver contains a physical (non-rebalancing) node.

        A subquiver consisting entirely of rebalancing nodes (U(1) gauge
        nodes added during previous subtractions) is usually not physically
        meaningful to subtract again.

        Args:
            subquiver (SubQuiver): The subquiver to check.

        Returns:
            bool: True if it contains at least one physical node, False
                otherwise.
        """
        for q_idx in subquiver.node_indices:
            q_node = self.quiver.graph.nodes[q_idx]["data"]
            if not q_node.is_rebalancing:
                return True
        return False

    def _find_external_legs(self) -> list[list[int]]:
        r"""Traces the quiver graph to extract all external legs.

        An external leg constitutes a one-dimensional sub-quiver extending
        from a leaf node to the nearest junction node. We initiate a
        depth-first search starting from every node $n_i$ with degree
        $\text{deg}(n_i) = 1$. The walk proceeds strictly along adjacent
        nodes $n_j$ satisfying $\text{deg}(n_j) \leq 2$. It terminates
        immediately upon intersecting a junction node $n_k$ where
        $\text{deg}(n_k) > 2$.

        Returns:
            List[List[int]]: A collection of paths, explicitly delineating
                the topological sequence $n_i \to \dots \to n_k$ for each leg.
        """
        legs = []
        g = self.quiver.graph

        leaf_nodes = [n for n in g.nodes() if g.degree(n) == 1]

        for leaf in leaf_nodes:
            current = leaf
            path = [current]
            visited = {current}

            while True:
                neighbors = [
                    n for n in g.neighbors(current) if n not in visited
                ]
                if not neighbors:
                    break

                next_node = neighbors[0]
                path.append(next_node)
                visited.add(next_node)

                if g.degree(next_node) > 2:
                    break

                current = next_node

            legs.append(path)

        return legs

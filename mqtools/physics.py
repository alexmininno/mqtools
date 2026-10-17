r"""Physical invariants and moduli space dimensions for quiver gauge theories.

Computes node balance vectors, global flavor symmetry ranks, and exact
Higgs and Coulomb branch quaternionic dimensions for 3d N=4 gauge theories.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from .quiver import Quiver


def _compute_node_excess(quiver: Quiver, node_idx: int) -> int:
    r"""Compute node excess for a single gauge node from algebra and neighbors.

    The excess number $e_i$ measures the flavor balance at node $i$:

    * $\mathrm{U}(N)$: $e_{\mathrm{U}(N)} = N_f - 2N$
    * $\mathrm{SU}(N)$: $e_{\mathrm{SU}(N)} = N_f - 2N + 1$
    * $\mathrm{SO}(N)$: $e_{\mathrm{SO}(N)} = \lfloor N_f / 2 \rfloor - N + 1$
    * $\mathrm{USp}(2r)$:
      $e_{\mathrm{USp}(2r)} = \lfloor N_f / 2 \rfloor - 2r - 1$

    where $N_f$ is the sum of neighbor fundamental dimensions $N_j$ weighted by
    edge multiplicity.

    Args:
        quiver (Quiver): The quiver object.
        node_idx (int): Graph index of the target node.

    Returns:
        int: Computed excess number $e_i$.
    """
    node_data = quiver.graph.nodes[node_idx]["data"]

    n_f = 0
    for neighbor in quiver.graph.neighbors(node_idx):
        w = quiver.graph.edges[node_idx, neighbor].get("weight", 1)
        w_val = 1 if isinstance(w, tuple) else w
        neigh_node = quiver.graph.nodes[neighbor]["data"]
        n_f += w_val * neigh_node.N

    if node_data.algebra == "SO":
        return (n_f // 2) - node_data.N + 1
    if node_data.algebra == "USp":
        return (n_f // 2) - node_data.N - 1
    if node_data.algebra == "SU":
        return n_f - 2 * node_data.N + 1
    return n_f - 2 * node_data.N


def compute_excess(quiver: Quiver) -> dict[int, int]:
    """Compute and assign excess numbers for all gauge nodes in the quiver.

    Updates ``excess_number`` in place on every gauge node (setting flavor
    nodes to ``None``) and returns a dictionary mapping gauge node indices to
    their computed excess numbers.

    Args:
        quiver (Quiver): The quiver object to update.

    Returns:
        dict[int, int]: Mapping ``{gauge_node_id: excess_number}``.
    """
    excess_map: dict[int, int] = {}
    for i in sorted(quiver.graph.nodes()):
        node = quiver.graph.nodes[i]["data"]
        if node.is_flavor:
            node.excess_number = None
        else:
            excess = _compute_node_excess(quiver, i)
            node.excess_number = excess
            excess_map[i] = excess
    return excess_map


def dim_cb(quiver: Quiver) -> int:
    r"""Compute the quaternionic dimension of the Coulomb branch.

    Evaluates $\dim_{\mathbb{H}} \mathcal{C} = \sum_{v \in \text{gauge}} r_v
    - \delta_{\text{decouple}}$, where $r_v$ is the Cartan rank of gauge node
    $v$ ($N$ for $\mathrm{U}(N)$, $N-1$ for $\mathrm{SU}(N)$, $\lfloor N/2
    \rfloor$ for $\mathrm{SO}(N)$, $r$ for $\mathrm{USp}(2r)$) and
    $\delta_{\text{decouple}} = 1$ if and only if the quiver is unframed and
    every gauge node is $\mathrm{U}(N)$.

    Args:
        quiver (Quiver): The quiver object.

    Returns:
        int: Quaternionic dimension of the Coulomb branch.
    """
    if quiver.n == 0:
        return 0

    gauge_nodes = [node for node in quiver.nodes if not node.is_flavor]
    if not gauge_nodes:
        return 0

    has_flavor = any(node.is_flavor and node.N > 0 for node in quiver.nodes)
    all_unitary = all(node.algebra == "U" for node in gauge_nodes)

    decouple = 1 if (not has_flavor and all_unitary) else 0

    return sum(node.rank for node in gauge_nodes) - decouple


def dim_hb(quiver: Quiver) -> int:
    r"""Compute the quaternionic dimension of the Higgs branch.

    For unitary and special unitary quivers, evaluates
    $\dim_{\mathbb{H}} \mathcal{H} = n_H - n_V$, where each $\mathrm{U}(N)$
    gauge node contributes $N^2$ to $n_V$, each $\mathrm{SU}(N)$ gauge node
    contributes $N^2 - 1$ to $n_V$, and an overall $\mathrm{U}(1)$ decouples
    ($-1$ to $n_V$) when all gauge nodes are $\mathrm{U}(N)$ and no flavor
    nodes are present. For orthosymplectic quivers, evaluates the half-hyper
    minus vector multiplet count and checks for parity anomalies.

    Args:
        quiver (Quiver): The quiver object.

    Returns:
        int: Quaternionic dimension of the Higgs branch.

    Raises:
        ValueError: If an orthosymplectic quiver has an odd number of
            half-hypermultiplets.
    """
    if quiver.n == 0:
        return 0

    gauge_nodes = [node for node in quiver.nodes if not node.is_flavor]
    is_orthosymplectic = any(
        node.algebra in ("SO", "USp") for node in quiver.nodes
    )

    if not is_orthosymplectic:
        has_flavor = any(
            node.is_flavor and node.N > 0 for node in quiver.nodes
        )
        all_unitary = (
            all(node.algebra == "U" for node in gauge_nodes)
            and len(gauge_nodes) > 0
        )
        decouple = -1 if (not has_flavor and all_unitary) else 0

        nv = decouple
        for node in gauge_nodes:
            if node.algebra == "SU":
                nv += (node.N**2 - 1) if node.N > 0 else 0
            else:
                nv += node.N**2

        nh = 0
        for u, v, data in quiver.graph.edges(data=True):
            w = data.get("weight", 1)
            w_val = 1 if isinstance(w, tuple) else w
            n_u = quiver.graph.nodes[u]["data"].N
            n_v = quiver.graph.nodes[v]["data"].N
            nh += n_u * n_v * w_val

        return nh - nv

    dim_h = 0.0

    for u, v, data in quiver.graph.edges(data=True):
        if u != v:
            w = data.get("weight", 1)
            w_val = 1 if isinstance(w, tuple) else w
            node_u = quiver.graph.nodes[u]["data"]
            node_v = quiver.graph.nodes[v]["data"]
            dim_h += 0.5 * w_val * node_u.N * node_v.N

    for i in quiver.graph.nodes():
        node = quiver.graph.nodes[i]["data"]
        if not node.is_flavor:
            if quiver.graph.has_edge(i, i):
                w_self = quiver.graph.edges[i, i].get("weight", 1)
                a_ii = 1 if isinstance(w_self, tuple) else w_self
            else:
                a_ii = 0

            e_i = getattr(node, "epsilon", 0)
            s_i = 1 if node.algebra == "USp" else -1
            dim_h += (a_ii - 1) * node.rank * (2 * node.rank + s_i + 2 * e_i)

    if dim_h % 1 != 0:
        raise ValueError(
            "Anomalous theory: odd number of half-hypermultiplets detected."
        )

    return int(dim_h)


def validate_excess(quiver: Quiver, strict: bool = False) -> None:
    """Validate whether any gauge node in the quiver has negative excess.

    Args:
        quiver (Quiver): The quiver object.
        strict (bool): If True, raises a ValueError when underbalanced nodes are
            found. Defaults to False.

    Raises:
        ValueError: If ``strict`` is True and the quiver is underbalanced.
    """
    ub_nodes = [
        i
        for i, node in quiver.graph.nodes(data=True)
        if node["data"].excess_number is not None
        and node["data"].excess_number < 0
        and not node["data"].is_flavor
    ]
    if ub_nodes and strict:
        msg = f"This is an underbalanced quiver. See nodes: {ub_nodes}"
        raise ValueError(msg)


def classify_quiver(quiver: Quiver) -> str:
    r"""Classify quiver balance from the excess numbers of its gauge nodes.

    Classes:
        - ``'Good'``: All gauge nodes satisfy $e_i \ge 0$.
        - ``'Ugly'``: At least one gauge node has $e_i = -1$ and none has
          $e_i < -1$.
        - ``'Bad'``: At least one gauge node has $e_i < -1$.

    Args:
        quiver (Quiver): The quiver object to classify.

    Returns:
        str: Classification label (``'Good'``, ``'Bad'``, or ``'Ugly'``).
    """
    has_ugly = False
    for _i, node in quiver.graph.nodes(data=True):
        exc = node["data"].excess_number
        if exc is not None and not node["data"].is_flavor:
            if exc < -1:
                return "Bad"
            if exc == -1:
                has_ugly = True

    return "Ugly" if has_ugly else "Good"

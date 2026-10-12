import itertools
import sympy as sp
import numpy as np
import networkx as nx
import functools
from mqtools.liealgebras import RootSpace, Representation

# --- U(N) Weights & Roots ---


def positive_roots_un(n):
    """
    Returns positive roots of U(N) as list of tuples.
    Mathematica: Flatten[Table[Normal[SparseArray[{{i}->1,{j}->-1},n]],{i,1,n-1},{j,i+1,n}],1]
    """
    roots = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            root = [0] * n
            root[i] = 1
            root[j] = -1
            roots.append(tuple(root))
    return roots


def get_weights_un(n, rep_type):
    """
    Mathematica mapping of UN weights.
    """
    if rep_type == "Fund":
        return [tuple(1 if j == i else 0 for j in range(n)) for i in range(n)]
    elif rep_type == "AntiFund":
        return [tuple(-1 if j == i else 0 for j in range(n)) for i in range(n)]
    elif rep_type == "Adj":
        weights = []
        for i in range(n):
            for j in range(n):
                w = [0] * n
                w[i] += 1
                w[j] -= 1
                weights.append(tuple(w))
        return weights
    elif rep_type == "Sym":
        weights = []
        for i in range(n):
            for j in range(i, n):
                w = [0] * n
                w[i] += 1
                w[j] += 1
                weights.append(tuple(w))
        return weights
    elif rep_type == "AntiSym":
        weights = []
        for i in range(n - 1):
            for j in range(i + 1, n):
                w = [0] * n
                w[i] += 1
                w[j] += 1
                weights.append(tuple(w))
        return weights
    else:
        raise ValueError(f"Unknown U(N) representation type: {rep_type}")


# --- Generic Weights Extractors ---


def get_weights(irrep):
    """
    GetWeights[RepUN[n_Integer,type_String]]:=WeightsUN[n,type];
    GetWeights[Irrep[U][q_]]:={{q}};
    GetWeights[irrep_?IrrepQ]:=List@@@OrthogonalBasis[WeightSystem[irrep]];

    In Python, irrep is described by a dict:
    e.g. {"group": "U", "rank": 3, "type": "Fund"}
    e.g. {"group": "U1", "charge": 2}
    """
    group = irrep.get("group", "").upper()
    if group == "U" or group == "UN":
        rank = irrep.get("rank")
        rep_type = irrep.get("type", "Fund")
        return get_weights_un(rank, rep_type)
    elif group == "U1":
        charge = irrep.get("charge", 1)
        return [(charge,)]
    else:
        rank = irrep.get("rank")
        if rank is None:
            alg_str = group
        else:
            alg_str = f"{group}{rank}"

        hw = irrep.get("highest_weight")
        if hw is None:
            raise ValueError(f"highest_weight must be provided for {alg_str}")

        rs = RootSpace(alg_str)
        rep = Representation(rs, hw)

        ort_system = rep.generate_orthogonal_weight_system()
        weights = []
        for w, mult in ort_system:
            for _ in range(int(mult)):
                weights.append(w)
        return weights


# --- Vector & Hyper Dimensions ---


def vector_dim(algebra_info, m_tuple):
    """
    VectorDim[algebra_?LieAlgebraQ,m_List]:=Simplify[-Total[Abs[#.m]&/@(List@@@OrthogonalBasis[PositiveRoots[algebra]])]];
    VectorDim[UN[n_Integer],m_List]:=Simplify[-Total[Abs[#.m]&/@PositiveRootsUN[n]]];
    VectorDim[Algebra[U][1],m_List]:=0;

    algebra_info: dict, e.g., {"group": "U", "rank": 3}
    m_tuple: tuple of fluxes
    """
    group = algebra_info.get("group", "").upper()

    if group == "U1":
        return sp.Rational(0)

    if group == "U" or group == "UN":
        n = algebra_info.get("rank")
        pos_roots = positive_roots_un(n)

        # -Total[Abs[#.m]&/@PositiveRootsUN[n]]
        res = 0
        for root in pos_roots:
            dot_product = sum(r * m for r, m in zip(root, m_tuple))
            res += abs(dot_product)
        return -sp.Rational(res)

    else:
        rank = algebra_info.get("rank")
        if rank is None:
            alg_str = group
        else:
            alg_str = f"{group}{rank}"

        rs = RootSpace(alg_str)
        pos_roots = rs.get_orthogonal_positive_roots()

        res = 0
        for root in pos_roots:
            dot_product = sum(r * m for r, m in zip(root, m_tuple))
            res += abs(dot_product)
        return -sp.Rational(res)


def hyper_dim_single(irrep, m_tuple):
    """
    HyperDim[irrep_,m_List]:=Simplify[1/2*Total[Abs[#.m]&/@GetWeights[irrep]]];
    """
    weights = get_weights(irrep)
    res = 0
    for w in weights:
        dot_product = sum(x * y for x, y in zip(w, m_tuple))
        res += abs(dot_product)
    return sp.Rational(res, 2)


def hyper_dim_product(irreps, ms_lists):
    """
    HyperDim[irreps_List,ms_List]:=Module[{weightLists},weightLists=GetWeights/@irreps;
    Simplify[1/2*Total[Abs[Sum[#[[i]].ms[[i]],{i,1,Length[ms]}]]&/@Tuples[weightLists]]]];
    """
    weight_lists = [get_weights(irrep) for irrep in irreps]
    res = 0
    for weight_comb in itertools.product(*weight_lists):
        inner_sum = 0
        for i in range(len(ms_lists)):
            dot_product = sum(w * m for w, m in zip(weight_comb[i], ms_lists[i]))
            inner_sum += dot_product
        res += abs(inner_sum)
    return sp.Rational(res, 2)


# --- Prefactors ---


def prefactor_U(fluxes, t):
    """
    Backward-compatible wrapper mapping U(N) prefactor logic explicitly routing fluxes
    evaluating differences mapping graph Casimir limits identically without complex
    nested loops mapping algebraic bounds safely replacing old partitions.
    """
    return prefactor_general("U", fluxes, t)


def casimir_degrees(algebra: str, n: int) -> list:
    if algebra == "A":
        return list(range(2, n + 2))
    elif algebra == "B":
        return list(range(2, 2 * n + 1, 2))
    elif algebra == "C":
        return list(range(2, 2 * n + 1, 2))
    elif algebra == "D":
        degs = list(range(2, 2 * n - 2 + 1, 2)) + [n]
        return sorted(degs)
    elif algebra == "E":
        if n == 6:
            return [2, 5, 6, 8, 9, 12]
        if n == 7:
            return [2, 6, 8, 10, 12, 14, 18]
        if n == 8:
            return [2, 8, 12, 14, 18, 20, 24, 30]
    elif algebra == "F" and n == 4:
        return [2, 6, 8, 12]
    elif algebra == "G" and n == 2:
        return [2, 6]
    return []


def recognize_component(sub_adj) -> list:
    n = len(sub_adj)
    if n == 0:
        return []
    if n == 1:
        return casimir_degrees("A", 1)

    adj = np.array(sub_adj)
    unitize_adj = (adj != 0).astype(int)
    degs = np.sum(unitize_adj, axis=1) - 1
    max_deg = np.max(degs)
    max_edge = np.max(adj - 2 * np.eye(n))

    if max_deg == 3:
        center_node = np.where(degs == 3)[0][0]
        G = nx.from_numpy_array(unitize_adj)
        G.remove_node(center_node)
        branches = sorted([len(c) for c in nx.connected_components(G)])
        if branches == [1, 1, n - 3]:
            return casimir_degrees("D", n)
        return casimir_degrees("E", n)

    if max_edge == 3:
        return casimir_degrees("G", 2)

    if max_edge == 2:
        double_nodes = np.unique(np.where(adj - 2 * np.eye(n) == 2)[0])
        if n == 4 and sorted(degs[double_nodes]) == [2, 2]:
            return casimir_degrees("F", 4)
        return casimir_degrees("B", n)

    return casimir_degrees("A", n)


@functools.lru_cache(maxsize=None)
def build_general_casimir_rule(algebra: str, rank: int):
    cm = np.eye(rank) * 2
    if algebra == "A":
        for i in range(rank - 1):
            cm[i, i + 1] = cm[i + 1, i] = -1
    elif algebra == "B":
        for i in range(rank - 2):
            cm[i, i + 1] = cm[i + 1, i] = -1
        if rank > 1:
            cm[rank - 2, rank - 1] = -2
            cm[rank - 1, rank - 2] = -1
    elif algebra == "C":
        for i in range(rank - 2):
            cm[i, i + 1] = cm[i + 1, i] = -1
        if rank > 1:
            cm[rank - 2, rank - 1] = -1
            cm[rank - 1, rank - 2] = -2
    elif algebra == "D":
        for i in range(rank - 2):
            cm[i, i + 1] = cm[i + 1, i] = -1
        if rank > 2:
            cm[rank - 3, rank - 1] = cm[rank - 1, rank - 3] = -1
    elif algebra == "E":
        for i in range(rank - 1):
            cm[i, i + 1] = cm[i + 1, i] = -1
        if rank >= 4:
            cm[2, rank - 1] = cm[rank - 1, 2] = -1
    elif algebra == "F":
        cm = np.array([[2, -1, 0, 0], [-1, 2, -2, 0], [0, -1, 2, -1], [0, 0, -1, 2]])
    elif algebra == "G":
        cm = np.array([[2, -1], [-3, 2]])

    adj = np.zeros((rank, rank))
    for i in range(rank):
        for j in range(rank):
            if i == j:
                adj[i, j] = 2
            else:
                adj[i, j] = cm[i, j] * cm[j, i]

    rules = {}
    masks = itertools.product(*[[0, 1] for _ in range(rank)])
    for mask in masks:
        kept = [i for i, m in enumerate(mask) if m == 0]
        sub_adj = adj[np.ix_(kept, kept)]

        G = nx.from_numpy_array(sub_adj)
        casimirs = []
        for comp in nx.connected_components(G):
            comp_list = list(comp)
            comp_adj = sub_adj[np.ix_(comp_list, comp_list)]
            casimirs.extend(recognize_component(comp_adj))

        casimirs = sorted(casimirs)
        casimirs += [1] * (rank - len(casimirs))
        rules[mask] = casimirs

    return rules


def prefactor_general(group, fluxes, t):
    rank = len(fluxes)
    mask = tuple(1 if x != 0 else 0 for x in fluxes)
    rules = build_general_casimir_rule(group, rank)
    casimirs = rules[mask]

    res = 1
    for d in casimirs:
        res *= (1 - t**d) ** (-1)
    return res


def prefactor(group, fluxes, t):
    """
    Dispatcher assigning generic graph mappings over specific nodes
    efficiently computing prefactors for U, A, B, C, D, E, F, G natively using
    NetworkX components.
    """
    group = group.upper()
    if group in ("U", "UU", "UN"):
        return prefactor_general("U", fluxes, t)
    else:
        base_group = group[0]  # Map A, B, C, F4, G2 etc.
        return prefactor_general(base_group, fluxes, t)

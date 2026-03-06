from .lieart import (
    FugRoots,
    FugRep,
    TFRep,
    FindWeylMapping,
    IdentifyAndMap,
    find_lie_algebras_by_dimension,
    MakeItCharacter,
)

__all__ = [
    "FugRoots",
    "FugRep",
    "TFRep",
    "FindWeylMapping",
    "IdentifyAndMap",
    "find_lie_algebras_by_dimension",
    "MakeItCharacter",
]


def higgs_bifundamental_character(
    u_rep_str, u_dynkin, v_rep_str, v_dynkin, x_vars_u, x_vars_v
):
    r"""
    Computes \sum_a \sum_b (u_a/v_b + v_b/u_a)
    using the characters FugRep.
    Actually, character of Bifundamental is Character(U) * Character(V_bar)
    For hypermultiplet it is T * (Char(U)Char(Vbar) + Char(Ubar)Char(V)).
    """
    char_u = FugRep(u_rep_str, u_dynkin, x_vars_u)
    char_v = FugRep(v_rep_str, v_dynkin, x_vars_v)

    # We may need to know how to conjugate representations (e.g. x_i -> 1/x_i)
    # or just use the Character!
    # For now, just expose the LieART equivalents.
    return char_u, char_v

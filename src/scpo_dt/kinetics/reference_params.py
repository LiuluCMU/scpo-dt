from scpo_dt import load_config
from scpo_dt.kinetics.lemaire import LemaireParameters


def biomd0000000278() -> LemaireParameters:
    cfg = load_config("physics")
    lem = cfg["lemaire"]
    hill = cfg["hill"]
    return LemaireParameters(
        D_R=float(lem["D_R"]),
        D_B=float(lem["D_B"]),
        D_C=float(lem["D_C"]),
        k_B=float(lem["k_B"]),
        k_L=float(lem["k_L"]),
        d_OC=float(lem["d_OC"]),
        k_form=float(lem["k_form"]),
        k_res=float(lem["k_res"]),
        S_TGF=float(lem["S_TGF"]),
        K_OPG=float(hill["K_OPG"]),
        K_RANKL=float(hill["K_RANKL"]),
    )

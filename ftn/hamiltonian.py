"""Anderson Impurity Model Hamiltonian construction via AutoMPO."""
import numpy as np
from tenax import AutoMPO, TensorNetwork, fermion_site_ops


def aim_site_ordering(n_bath: int) -> dict:
    """Return site ordering for single-orbital AIM on MPS.

    Layout: [bath_Nb_up, ..., bath_1_up, imp_up, imp_down, bath_1_down, ..., bath_Nb_down]

    bath_up[i] and bath_down[i] are MPS site indices for bath site i
    (where i=0 is the lowest-energy bath site, at the edge).
    """
    L = 2 * (n_bath + 1)
    imp_up = n_bath
    imp_down = n_bath + 1
    bath_up = list(range(n_bath))
    bath_down = list(range(2 * n_bath + 1, n_bath + 1, -1))

    return {
        "L": L,
        "imp_up": imp_up,
        "imp_down": imp_down,
        "bath_up": bath_up,
        "bath_down": bath_down,
    }


def build_aim_mpo(
    epsilon_0: float,
    U: float,
    epsilons: np.ndarray,
    hoppings: np.ndarray,
) -> TensorNetwork:
    """Build single-orbital AIM Hamiltonian as MPO using AutoMPO.

    H = eps0*(n_up + n_down) + U*n_up*n_down
      + sum_l eps_l*(n_l_up + n_l_down)
      + sum_l V_l*(cd_imp_sigma * c_l_sigma + h.c.)
    """
    n_bath = len(epsilons)
    ordering = aim_site_ordering(n_bath)
    L = ordering["L"]

    auto = AutoMPO(L, d=2, site_ops=fermion_site_ops(), fermionic_ops={"C", "Cd"})

    imp_up = ordering["imp_up"]
    imp_down = ordering["imp_down"]

    # Impurity on-site energy
    auto.add_term(epsilon_0, "N", imp_up)
    auto.add_term(epsilon_0, "N", imp_down)

    # Coulomb interaction
    if abs(U) > 1e-15:
        auto.add_term(U, "N", imp_up, "N", imp_down)

    # Bath
    for i in range(n_bath):
        eps_l = epsilons[i]
        V_l = hoppings[i]
        site_up = ordering["bath_up"][i]
        site_down = ordering["bath_down"][i]

        auto.add_term(eps_l, "N", site_up)
        auto.add_term(eps_l, "N", site_down)

        auto.add_term(V_l, "Cd", imp_up, "C", site_up)
        auto.add_term(V_l, "Cd", site_up, "C", imp_up)
        auto.add_term(V_l, "Cd", imp_down, "C", site_down)
        auto.add_term(V_l, "Cd", site_down, "C", imp_down)

    return auto.to_mpo(compress=True)

"""Hamiltonian construction for the fork tensor network."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from tenax import AutoMPO, fermion_site_ops


def _extract_mpo_arrays(mpo_tn, L):
    """Extract MPO tensors as numpy arrays from Tenax TensorNetwork."""
    return [np.array(mpo_tn.get_tensor(i).todense()) for i in range(L)]


def build_chain_mpos(epsilons, hoppings, epsilon_0, n_orbitals):
    """Build one chain MPO per spin-orbital channel.
    Each chain: Nb+1 sites (imp at 0, bath at 1..Nb).
    epsilon_0 split equally across 2M channels."""
    n_bath = len(epsilons)
    n_channels = 2 * n_orbitals
    L_chain = n_bath + 1
    ops = fermion_site_ops()
    chain_mpos = []
    for alpha in range(n_channels):
        auto = AutoMPO(L_chain, d=2, site_ops=ops, fermionic_ops={"C", "Cd"})
        auto.add_term(epsilon_0 / n_channels, "N", 0)
        for l in range(n_bath):
            auto.add_term(epsilons[l], "N", l + 1)
            auto.add_term(hoppings[l], "Cd", 0, "C", l + 1)
            auto.add_term(hoppings[l], "Cd", l + 1, "C", 0)
        chain_mpos.append(_extract_mpo_arrays(auto.to_mpo(compress=True), L_chain))
    return chain_mpos


def build_spine_mpo(n_orbitals, U, J, epsilon_0):
    """Build Kanamori MPO on 2M-site spine. Ordering: [orb0_up, orb0_dn, orb1_up, orb1_dn, ...]"""
    n_ch = 2 * n_orbitals
    ops = fermion_site_ops()
    auto = AutoMPO(n_ch, d=2, site_ops=ops, fermionic_ops={"C", "Cd"})
    # Always add at least one term so AutoMPO.to_mpo() does not raise.
    auto.add_term(0.0, "N", 0)
    for m in range(n_orbitals):
        up, dn = 2 * m, 2 * m + 1
        if abs(U) > 1e-15:
            auto.add_term(U, "N", up, "N", dn)
        for mp in range(m + 1, n_orbitals):
            up_p, dn_p = 2 * mp, 2 * mp + 1
            auto.add_term(U - 2 * J, "N", up, "N", dn_p)
            auto.add_term(U - 2 * J, "N", dn, "N", up_p)
            auto.add_term(U - 3 * J, "N", up, "N", up_p)
            auto.add_term(U - 3 * J, "N", dn, "N", dn_p)
            if abs(J) > 1e-15:
                auto.add_term(J, "Cd", up, "C", dn, "Cd", dn_p, "C", up_p)
                auto.add_term(J, "Cd", up_p, "C", dn_p, "Cd", dn, "C", up)
                auto.add_term(-J, "Cd", up, "Cd", dn, "C", up_p, "C", dn_p)
                auto.add_term(-J, "Cd", up_p, "Cd", dn_p, "C", up, "C", dn)
    return _extract_mpo_arrays(auto.to_mpo(compress=True), n_ch)


@dataclass
class ForkHamiltonian:
    chain_mpos: list[list[np.ndarray]]  # 2M chains, each Nb+1 tensors (w,d,d,w)
    spine_mpo: list[np.ndarray]         # 2M spine tensors (w,d,d,w)

    @staticmethod
    def build(n_orbitals, n_bath, epsilon_0, U, J, epsilons, hoppings):
        return ForkHamiltonian(
            chain_mpos=build_chain_mpos(epsilons, hoppings, epsilon_0, n_orbitals),
            spine_mpo=build_spine_mpo(n_orbitals, U, J, epsilon_0),
        )

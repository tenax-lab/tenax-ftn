"""Validate ESPRIT pipeline against exact diagonalization.

Uses n_bath=1 AIM (L=4, dim=16) with U>0 — small enough for ED,
complex enough to test the full Green's function pipeline.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ftn.bath import discretize_bath
from ftn.hamiltonian import build_aim_mpo, aim_site_ordering
from ftn.greens_function import compute_greens_function
import jax
from tenax import FiniteMPS, dmrg, DMRGConfig, fermion_site_ops


# ------------------------------------------------------------------ #
# ED utilities                                                         #
# ------------------------------------------------------------------ #


def mpo_to_full_matrix(mpo_tn, L):
    """Contract MPO TensorNetwork into full (2^L, 2^L) Hamiltonian matrix."""
    mpo_arrs = [np.array(mpo_tn.get_tensor(i).todense()) for i in range(L)]
    dim = 2**L
    H = np.zeros((dim, dim))
    for s_bra in range(dim):
        bra = [(s_bra >> (L - 1 - i)) & 1 for i in range(L)]
        for s_ket in range(dim):
            ket = [(s_ket >> (L - 1 - i)) & 1 for i in range(L)]
            bond = np.array([1.0])
            for i in range(L):
                bond = bond @ mpo_arrs[i][:, ket[i], bra[i], :]
            H[s_bra, s_ket] = float(bond[0])
    return H


def build_cd_operator(L, site):
    """Build c†_site with Jordan-Wigner string in many-body Fock basis."""
    dim = 2**L
    Cd = np.zeros((dim, dim))
    for s in range(dim):
        bits = [(s >> (L - 1 - j)) & 1 for j in range(L)]
        if bits[site] == 0:
            new_bits = list(bits)
            new_bits[site] = 1
            s_new = sum(b << (L - 1 - j) for j, b in enumerate(new_bits))
            sign = (-1) ** sum(bits[j] for j in range(site))
            Cd[s_new, s] = sign
    return Cd


def ed_spectral_function(H, Cd, omega, eta=0.05):
    """Compute exact spectral function A(ω) via Lehmann representation.

    A(ω) = A_>(ω) + A_<(ω) where:
      A_>(ω) = Σ_n |<n|c†|gs>|² δ(ω - (E_n - E_gs))   [particle addition]
      A_<(ω) = Σ_n |<n|c|gs>|²  δ(ω + (E_n - E_gs))   [particle removal]
    """
    eigvals, eigvecs = np.linalg.eigh(H)
    E_gs = eigvals[0]
    gs = eigvecs[:, 0]

    C = Cd.T  # annihilation = (creation)^T for real operators

    # Particle addition: c†|gs>
    psi_cd = Cd @ gs
    # Particle removal: c|gs>
    psi_c = C @ gs

    A = np.zeros_like(omega)
    for n in range(len(eigvals)):
        En = eigvals[n]
        psi_n = eigvecs[:, n]

        # A_>(ω): weight at ω = E_n - E_gs
        w_gt = abs(np.dot(psi_n, psi_cd)) ** 2
        if w_gt > 1e-15:
            A += w_gt * eta / (np.pi * ((omega - (En - E_gs)) ** 2 + eta**2))

        # A_<(ω): weight at ω = -(E_n - E_gs)
        w_lt = abs(np.dot(psi_n, psi_c)) ** 2
        if w_lt > 1e-15:
            A += w_lt * eta / (np.pi * ((omega + (En - E_gs)) ** 2 + eta**2))

    return A


# ------------------------------------------------------------------ #
# Run comparison                                                       #
# ------------------------------------------------------------------ #


def run_validation():
    n_bath = 1
    U = 4.0
    epsilon_0 = -U / 2  # half-filling
    epsilons = np.array([0.0])
    hoppings = np.array([0.5])

    mpo = build_aim_mpo(epsilon_0=epsilon_0, U=U, epsilons=epsilons, hoppings=hoppings)
    ordering = aim_site_ordering(n_bath)
    L = ordering["L"]  # 4
    imp = ordering["imp_up"]

    print(f"System: n_bath={n_bath}, U={U}, eps0={epsilon_0}, L={L}")
    print(f"Impurity site: {imp}")

    # --- ED reference ---
    H = mpo_to_full_matrix(mpo, L)
    eigvals = np.linalg.eigvalsh(H)
    print(f"ED eigenvalues: {eigvals[:6]}")
    print(f"ED ground state energy: {eigvals[0]:.8f}")
    print(f"Gap: {eigvals[1] - eigvals[0]:.6f}")

    Cd = build_cd_operator(L, imp)
    omega = np.linspace(-5, 7, 600)
    eta = 0.1
    A_ed = ed_spectral_function(H, Cd, omega, eta=eta)
    print(f"ED sum rule: {np.trapezoid(A_ed, omega):.4f}")

    # --- DMRG + TDVP + ESPRIT ---
    mps = FiniteMPS.random(L, d=2, chi=8, key=jax.random.PRNGKey(42))
    config = DMRGConfig(max_bond_dim=32, num_sweeps=20, convergence_tol=1e-12)
    result = dmrg(mpo, mps, config)
    print(f"\nDMRG energy: {result.energy:.8f}")

    # ESPRIT method
    omega_solver, A_esprit = compute_greens_function(
        result.mps, mpo, imp_site=imp, E0=result.energy,
        dt=0.1, n_steps=80, complex_angle=0.3,
        omega_min=-5, omega_max=7, n_omega=600,
        max_bond_dim=32, esprit_tol=1e-6,
        method="esprit", eta=eta,
    )

    # Direct FT method (real time, no ESPRIT)
    _, A_direct = compute_greens_function(
        result.mps, mpo, imp_site=imp, E0=result.energy,
        dt=0.05, n_steps=200, complex_angle=0.0,
        omega_min=-5, omega_max=7, n_omega=600,
        max_bond_dim=32, method="direct", eta=eta,
    )

    print(f"ESPRIT sum rule:    {np.trapezoid(A_esprit, omega_solver):.4f}")
    print(f"Direct FT sum rule: {np.trapezoid(A_direct, omega_solver):.4f}")

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(omega, A_ed, "k-", lw=2, label="ED (exact)")
    ax.plot(omega_solver, A_esprit, "r--", lw=1.5, label="ESPRIT")
    ax.plot(omega_solver, A_direct, "b:", lw=1.5, label="Direct FT")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$A(\omega)$")
    ax.set_title(f"n_bath={n_bath}, U={U}, $\\epsilon_0$={epsilon_0}")
    ax.legend()
    ax.set_xlim(-5, 7)

    ax = axes[1]
    ax.plot(omega_solver, A_esprit - np.interp(omega_solver, omega, A_ed),
            "r-", lw=1.5, label="ESPRIT - ED")
    ax.plot(omega_solver, A_direct - np.interp(omega_solver, omega, A_ed),
            "b--", lw=1.5, label="Direct FT - ED")
    ax.axhline(0, color="k", ls=":", lw=0.5)
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$\Delta A(\omega)$")
    ax.set_title("Error vs ED")
    ax.legend()
    ax.set_xlim(-5, 7)

    plt.tight_layout()
    plt.savefig("examples/validate_esprit.png", dpi=150)
    print("\nPlot saved to examples/validate_esprit.png")


if __name__ == "__main__":
    run_validation()

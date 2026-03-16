"""Benchmark: non-interacting AIM (U=0) on Bethe lattice bath.

The exact spectral function for U=0 with discrete bath is:
  G_0(omega) = 1 / (omega + i*eta - eps_0 - sum_l V_l^2 / (omega + i*eta - eps_l))
  A(omega) = -1/pi * Im G_0(omega)

This provides a clean reference to validate the solver pipeline
(bath discretization -> DMRG -> TDVP -> ESPRIT -> A(omega)).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ftn import AIMSolver, discretize_bath


def exact_spectral_function(omega, epsilon_0, epsilons, hoppings, eta=0.05):
    """Exact non-interacting spectral function for discrete AIM."""
    omega_c = omega + 1j * eta
    hybridization = np.sum(hoppings**2 / (omega_c[:, None] - epsilons[None, :]), axis=1)
    G0 = 1.0 / (omega_c - epsilon_0 - hybridization)
    return -1.0 / np.pi * G0.imag


def bethe_dos(omega, D=1.0):
    """Exact Bethe lattice DOS: (2/pi D^2) sqrt(D^2 - omega^2)."""
    omega = np.asarray(omega)
    result = np.zeros_like(omega)
    mask = np.abs(omega) < D
    result[mask] = (2.0 / (np.pi * D**2)) * np.sqrt(D**2 - omega[mask]**2)
    return result


def run_benchmark():
    D = 1.0  # half-bandwidth
    epsilon_0 = 0.0
    n_bath = 29

    # Bath spectral function for Bethe lattice
    def rho(omega):
        omega = np.asarray(omega)
        mask = np.abs(omega) < D
        result = np.zeros_like(omega)
        result[mask] = (2.0 / (np.pi * D**2)) * np.sqrt(D**2 - omega[mask]**2)
        return result

    # Get bath parameters for exact reference
    epsilons, hoppings = discretize_bath(rho, -D, D, n_bath)

    # Run solver
    print("Running AIM solver (U=0, Bethe lattice, Nb=29)...")
    solver = AIMSolver(
        epsilon_0=epsilon_0,
        U=0.0,
        bath_spectral=rho,
        omega_min=-D,
        omega_max=D,
        n_bath=n_bath,
        max_bond_dim=32,
        dmrg_sweeps=12,
        dt=0.15,
        n_time_steps=40,
        complex_angle=0.3,
        spectral_omega_min=-2.0,
        spectral_omega_max=2.0,
        n_omega=500,
    )
    result = solver.solve()
    print(f"  Ground state energy: {result.energy:.8f}")

    # Exact references
    omega = result.omega
    A_exact_discrete = exact_spectral_function(omega, epsilon_0, epsilons, hoppings, eta=0.05)
    A_bethe = bethe_dos(omega, D)

    # Exact energy from single-particle spectrum
    h_sp = np.diag(list(epsilons) + [epsilon_0])
    for i in range(n_bath):
        h_sp[i, n_bath] = hoppings[i]
        h_sp[n_bath, i] = hoppings[i]
    eigvals = np.linalg.eigvalsh(h_sp)
    exact_energy = 2.0 * np.sum(eigvals[eigvals < 0])
    print(f"  Exact energy:        {exact_energy:.8f}")
    print(f"  Energy error:        {abs(result.energy - exact_energy):.2e}")

    # Sum rules
    total_weight = np.trapezoid(result.spectral_function, omega)
    exact_weight = np.trapezoid(A_exact_discrete, omega)
    print(f"  Solver int A(w) dw: {total_weight:.4f}")
    print(f"  Exact  int A(w) dw: {exact_weight:.4f}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    ax.plot(omega, result.spectral_function, "r-", lw=2, label="FTN solver")
    ax.plot(omega, A_exact_discrete, "b--", lw=1.5, label="Exact (discrete bath)")
    ax.plot(omega, A_bethe, "k:", lw=1, label="Bethe DOS (continuous)")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$A(\omega)$")
    ax.set_title("U=0 Spectral Function")
    ax.legend()
    ax.set_xlim(-2, 2)

    ax = axes[1]
    ax.plot(omega, result.spectral_function - A_exact_discrete, "r-", lw=1.5)
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$A_{solver} - A_{exact}$")
    ax.set_title("Error vs exact discrete-bath result")
    ax.axhline(0, color="k", ls=":", lw=0.5)
    ax.set_xlim(-2, 2)

    plt.tight_layout()
    plt.savefig("examples/benchmark_u0.png", dpi=150)
    print("\nPlot saved to examples/benchmark_u0.png")


if __name__ == "__main__":
    run_benchmark()

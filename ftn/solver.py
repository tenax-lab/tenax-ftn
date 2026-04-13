"""Main Anderson Impurity Model solver."""
from dataclasses import dataclass
from typing import NamedTuple
import numpy as np

from ftn.bath import discretize_bath
from ftn.hamiltonian import build_aim_mpo, aim_site_ordering
from ftn.greens_function import compute_greens_function
import jax
from tenax import FiniteMPS, dmrg, DMRGConfig


class SolverResult(NamedTuple):
    energy: float
    omega: np.ndarray
    spectral_function: np.ndarray
    epsilons: np.ndarray
    hoppings: np.ndarray


@dataclass
class AIMSolver:
    """Single-orbital Anderson Impurity Model solver.

    Uses complex-time TDVP evolution with ESPRIT analytic continuation.
    """
    epsilon_0: float
    U: float
    bath_spectral: callable
    omega_min: float
    omega_max: float
    n_bath: int = 29
    max_bond_dim: int = 64
    dmrg_sweeps: int = 10
    dt: float = 0.1
    n_time_steps: int = 50
    complex_angle: float = 0.3
    spectral_omega_min: float = -5.0
    spectral_omega_max: float = 5.0
    n_omega: int = 500
    krylov_dim: int = 15
    esprit_tol: float = 1e-5
    seed: int = 42

    def solve(self) -> SolverResult:
        """Run the full impurity solver pipeline."""
        # 1. Discretize bath
        epsilons, hoppings = discretize_bath(
            self.bath_spectral, self.omega_min, self.omega_max, self.n_bath
        )

        # 2. Build Hamiltonian
        mpo = build_aim_mpo(
            epsilon_0=self.epsilon_0, U=self.U,
            epsilons=epsilons, hoppings=hoppings,
        )
        ordering = aim_site_ordering(self.n_bath)
        L = ordering["L"]

        # 3. DMRG ground state
        mps_init = FiniteMPS.random(
            L, d=2, chi=min(8, self.max_bond_dim), key=jax.random.PRNGKey(self.seed)
        )
        config = DMRGConfig(
            max_bond_dim=self.max_bond_dim,
            num_sweeps=self.dmrg_sweeps,
            convergence_tol=1e-10,
        )
        dmrg_result = dmrg(mpo, mps_init, config)

        # 4. Compute spectral function
        omega, A_omega = compute_greens_function(
            dmrg_result.mps, mpo,
            imp_site=ordering["imp_up"],
            E0=dmrg_result.energy,
            dt=self.dt,
            n_steps=self.n_time_steps,
            complex_angle=self.complex_angle,
            omega_min=self.spectral_omega_min,
            omega_max=self.spectral_omega_max,
            n_omega=self.n_omega,
            max_bond_dim=self.max_bond_dim,
            krylov_dim=self.krylov_dim,
            esprit_tol=self.esprit_tol,
        )

        return SolverResult(
            energy=dmrg_result.energy,
            omega=omega,
            spectral_function=A_omega,
            epsilons=epsilons,
            hoppings=hoppings,
        )

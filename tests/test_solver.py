"""Tests for the integrated AIM solver."""
import numpy as np
import pytest
from ftn.solver import AIMSolver


class TestAIMSolverNoninteracting:
    def test_runs_without_error(self, bethe_bath_spectral):
        """Basic smoke test: solver completes without error."""
        rho, D = bethe_bath_spectral
        solver = AIMSolver(
            epsilon_0=0.0, U=0.0,
            bath_spectral=rho, omega_min=-D, omega_max=D,
            n_bath=5, max_bond_dim=16, dmrg_sweeps=8,
            dt=0.2, n_time_steps=20, complex_angle=0.3,
        )
        result = solver.solve()
        assert result.energy is not None
        assert result.omega is not None
        assert result.spectral_function is not None
        assert len(result.omega) == len(result.spectral_function)

    def test_spectral_function_nonnegative(self, bethe_bath_spectral):
        """Spectral function should be non-negative."""
        rho, D = bethe_bath_spectral
        solver = AIMSolver(
            epsilon_0=0.0, U=0.0,
            bath_spectral=rho, omega_min=-D, omega_max=D,
            n_bath=5, max_bond_dim=16, dmrg_sweeps=8,
            dt=0.2, n_time_steps=20, complex_angle=0.3,
        )
        result = solver.solve()
        assert np.all(result.spectral_function >= -1e-10)

    def test_exact_noninteracting_energy(self, bethe_bath_spectral):
        """U=0 ground state energy should match single-particle calculation."""
        rho, D = bethe_bath_spectral
        solver = AIMSolver(
            epsilon_0=0.0, U=0.0,
            bath_spectral=rho, omega_min=-D, omega_max=D,
            n_bath=5, max_bond_dim=32, dmrg_sweeps=12,
            dt=0.2, n_time_steps=10, complex_angle=0.3,
        )
        result = solver.solve()

        # Compute exact energy from single-particle spectrum
        from ftn.bath import discretize_bath
        epsilons, hoppings = discretize_bath(rho, -D, D, 5)
        n_bath = 5
        h_sp = np.diag(list(epsilons) + [0.0])
        for i in range(n_bath):
            h_sp[i, n_bath] = hoppings[i]
            h_sp[n_bath, i] = hoppings[i]
        eigvals = np.linalg.eigvalsh(h_sp)
        exact_energy = 2.0 * np.sum(eigvals[eigvals < 0])

        np.testing.assert_allclose(result.energy, exact_energy, atol=1e-4)

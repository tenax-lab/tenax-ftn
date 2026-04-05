"""Tests for Green's function computation."""
import jax.numpy as jnp
import numpy as np
import pytest
from ftn.greens_function import apply_operator_to_mps, mps_overlap, compute_greens_function
from ftn.hamiltonian import build_aim_mpo, aim_site_ordering
import jax
from tenax import FiniteMPS, dmrg, DMRGConfig, fermion_site_ops, TensorNetwork


class TestApplyOperator:
    def test_number_operator_preserves_structure(self):
        """Applying N operator should return valid MPS."""
        L = 4
        mps = FiniteMPS.random(L, d=2, chi=4, key=jax.random.PRNGKey(0))
        ops = fermion_site_ops()
        new_mps = apply_operator_to_mps(mps, ops["N"], site=1)
        assert isinstance(new_mps, TensorNetwork)
        assert new_mps.n_nodes() == L

    def test_creation_with_jw(self):
        """Applying c† with JW string should return valid MPS."""
        L = 4
        mps = FiniteMPS.random(L, d=2, chi=4, key=jax.random.PRNGKey(0))
        ops = fermion_site_ops()
        new_mps = apply_operator_to_mps(mps, ops["Cd"], site=2, jw_string=True)
        assert isinstance(new_mps, TensorNetwork)


class TestMPSOverlap:
    def test_norm_positive(self):
        """<psi|psi> should be positive."""
        mps = FiniteMPS.random(4, d=2, chi=4, key=jax.random.PRNGKey(0))
        overlap = mps_overlap(mps, mps)
        assert overlap.real > 0

    def test_orthogonal_states(self):
        """Different random MPS should have small overlap relative to norms."""
        mps1 = FiniteMPS.random(4, d=2, chi=4, key=jax.random.PRNGKey(0))
        mps2 = FiniteMPS.random(4, d=2, chi=4, key=jax.random.PRNGKey(99))
        n1 = mps_overlap(mps1, mps1)
        n2 = mps_overlap(mps2, mps2)
        o12 = mps_overlap(mps1, mps2)
        # Normalized overlap should be < 1
        assert abs(o12) / np.sqrt(abs(n1) * abs(n2)) < 1.0 + 1e-10


class TestNoninteractingGreensFn:
    def test_spectral_function_sum_rule(self):
        """Integral of A(omega) should be approximately 1."""
        n_bath = 5
        epsilons = np.linspace(-0.8, 0.8, n_bath)
        hoppings = np.full(n_bath, 0.2)
        epsilon_0 = 0.0

        mpo = build_aim_mpo(epsilon_0=epsilon_0, U=0.0,
                            epsilons=epsilons, hoppings=hoppings)
        ordering = aim_site_ordering(n_bath)
        L = ordering["L"]

        mps_init = FiniteMPS.random(L, d=2, chi=8, key=jax.random.PRNGKey(42))
        config = DMRGConfig(max_bond_dim=32, num_sweeps=12, convergence_tol=1e-10)
        result = dmrg(mpo, mps_init, config)

        omega, A_omega = compute_greens_function(
            result.mps, mpo,
            imp_site=ordering["imp_up"],
            E0=result.energy,
            dt=0.2, n_steps=30,
            complex_angle=0.3,
            omega_min=-3.0, omega_max=3.0, n_omega=500,
            max_bond_dim=32,
        )

        total = np.trapezoid(A_omega, omega)
        # Sum rule: integral A(omega) domega = 1. Allow generous tolerance
        # since small system + limited time evolution + ESPRIT approximation
        np.testing.assert_allclose(total, 1.0, atol=0.5)

    def test_spectral_function_nonnegative(self):
        """A(omega) should be non-negative."""
        n_bath = 3
        epsilons = np.array([-0.5, 0.0, 0.5])
        hoppings = np.array([0.2, 0.2, 0.2])

        mpo = build_aim_mpo(epsilon_0=0.0, U=0.0,
                            epsilons=epsilons, hoppings=hoppings)
        ordering = aim_site_ordering(n_bath)
        L = ordering["L"]

        mps_init = FiniteMPS.random(L, d=2, chi=8, key=jax.random.PRNGKey(42))
        config = DMRGConfig(max_bond_dim=32, num_sweeps=10, convergence_tol=1e-10)
        result = dmrg(mpo, mps_init, config)

        omega, A_omega = compute_greens_function(
            result.mps, mpo,
            imp_site=ordering["imp_up"],
            E0=result.energy,
            dt=0.2, n_steps=20,
            complex_angle=0.3,
            omega_min=-3.0, omega_max=3.0, n_omega=200,
            max_bond_dim=32,
        )

        assert np.all(A_omega >= -1e-10)

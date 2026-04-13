"""Tests for AIM Hamiltonian construction."""
import numpy as np
import jax.numpy as jnp
import pytest
from ftn.hamiltonian import build_aim_mpo, aim_site_ordering
import jax
from tenax import dmrg, DMRGConfig, FiniteMPS, expectation_value, fermion_site_ops


class TestSiteOrdering:
    def test_total_sites(self):
        n_bath = 5
        ordering = aim_site_ordering(n_bath)
        assert ordering["L"] == 2 * (n_bath + 1)

    def test_impurity_positions(self):
        n_bath = 5
        ordering = aim_site_ordering(n_bath)
        assert ordering["imp_up"] == n_bath
        assert ordering["imp_down"] == n_bath + 1

    def test_bath_positions(self):
        n_bath = 3
        ordering = aim_site_ordering(n_bath)
        assert len(ordering["bath_up"]) == n_bath
        assert len(ordering["bath_down"]) == n_bath


class TestBuildAIMMPO:
    def test_noninteracting_ground_state_energy(self):
        """U=0: ground state energy = sum of negative single-particle energies."""
        n_bath = 3
        epsilons = np.array([-0.6, 0.0, 0.6])
        hoppings = np.array([0.3, 0.3, 0.3])
        epsilon_0 = -0.5

        mpo = build_aim_mpo(epsilon_0=epsilon_0, U=0.0,
                            epsilons=epsilons, hoppings=hoppings)
        L = 2 * (n_bath + 1)

        # Single-particle Hamiltonian in star geometry
        # Site ordering: bath_up[i]=i gets epsilons[i], imp_up=n_bath gets epsilon_0
        h_single = np.diag(list(epsilons) + [epsilon_0])
        for i in range(n_bath):
            h_single[i, n_bath] = hoppings[i]
            h_single[n_bath, i] = hoppings[i]

        eigvals = np.linalg.eigvalsh(h_single)
        exact_energy = 2.0 * np.sum(eigvals[eigvals < 0])  # factor 2 for spin

        # DMRG
        mps = FiniteMPS.random(L, d=2, chi=8, key=jax.random.PRNGKey(42))
        config = DMRGConfig(max_bond_dim=32, num_sweeps=10, convergence_tol=1e-10)
        result = dmrg(mpo, mps, config)

        np.testing.assert_allclose(result.energy, exact_energy, atol=1e-6)

    def test_mpo_is_tensor_network(self):
        epsilons = np.array([-0.5, 0.5])
        hoppings = np.array([0.3, 0.3])
        mpo = build_aim_mpo(epsilon_0=0.0, U=2.0,
                            epsilons=epsilons, hoppings=hoppings)
        from tenax import TensorNetwork
        assert isinstance(mpo, TensorNetwork)

    def test_half_filling_particle_number(self):
        """At half-filling (eps0 = -U/2), expect N = Nb+1."""
        n_bath = 3
        U = 2.0
        epsilons = np.array([-0.5, 0.0, 0.5])
        hoppings = np.array([0.2, 0.2, 0.2])
        epsilon_0 = -U / 2

        mpo = build_aim_mpo(epsilon_0=epsilon_0, U=U,
                            epsilons=epsilons, hoppings=hoppings)
        L = 2 * (n_bath + 1)
        mps = FiniteMPS.random(L, d=2, chi=16, key=jax.random.PRNGKey(42))
        config = DMRGConfig(max_bond_dim=64, num_sweeps=15, convergence_tol=1e-10)
        result = dmrg(mpo, mps, config)

        ops = fermion_site_ops()
        total_n = sum(
            expectation_value(result.mps, ops["N"], site=i) for i in range(L)
        )
        expected_n = n_bath + 1
        np.testing.assert_allclose(total_n, expected_n, atol=0.1)

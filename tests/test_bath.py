"""Tests for bath discretization."""
import numpy as np
import pytest
from ftn.bath import discretize_bath


class TestDiscretizeBath:
    def test_sum_rule(self, bethe_bath_spectral):
        """Total spectral weight: sum V^2_l = integral rho(omega) domega."""
        rho, D = bethe_bath_spectral
        epsilons, hoppings = discretize_bath(rho, -D, D, n_bath=50)
        total_weight = np.sum(hoppings**2)
        np.testing.assert_allclose(total_weight, 1.0, atol=1e-10)

    def test_first_moment(self, bethe_bath_spectral):
        """First moment: sum V^2_l eps_l = integral omega rho(omega) domega = 0 for symmetric DOS."""
        rho, D = bethe_bath_spectral
        epsilons, hoppings = discretize_bath(rho, -D, D, n_bath=50)
        first_moment = np.sum(hoppings**2 * epsilons)
        np.testing.assert_allclose(first_moment, 0.0, atol=1e-10)

    def test_output_shapes(self, bethe_bath_spectral):
        rho, D = bethe_bath_spectral
        epsilons, hoppings = discretize_bath(rho, -D, D, n_bath=20)
        assert epsilons.shape == (20,)
        assert hoppings.shape == (20,)

    def test_energies_sorted(self, bethe_bath_spectral):
        """Bath energies should be sorted ascending."""
        rho, D = bethe_bath_spectral
        epsilons, hoppings = discretize_bath(rho, -D, D, n_bath=30)
        assert np.all(np.diff(epsilons) > 0)

    def test_hoppings_positive(self, bethe_bath_spectral):
        rho, D = bethe_bath_spectral
        epsilons, hoppings = discretize_bath(rho, -D, D, n_bath=30)
        assert np.all(hoppings > 0)

    def test_asymmetric_dos(self):
        """Test with asymmetric bath spectral function."""
        def rho(omega):
            omega = np.asarray(omega)
            mask = (omega > -1) & (omega < 2)
            result = np.zeros_like(omega)
            result[mask] = 0.5
            return result

        epsilons, hoppings = discretize_bath(rho, -1.0, 2.0, n_bath=30)
        total_weight = np.sum(hoppings**2)
        np.testing.assert_allclose(total_weight, 1.5, atol=1e-8)

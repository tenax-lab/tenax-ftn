"""Shared test fixtures for FTN solver tests."""
import numpy as np
import pytest


@pytest.fixture
def bethe_bath_spectral():
    """Bath spectral function for Bethe lattice: -1/pi Im Delta(omega) = (2/piD^2)sqrt(D^2-omega^2)."""
    D = 1.0  # half-bandwidth

    def bath_spectral(omega):
        omega = np.asarray(omega)
        mask = np.abs(omega) < D
        result = np.zeros_like(omega)
        result[mask] = (2.0 / (np.pi * D**2)) * np.sqrt(D**2 - omega[mask] ** 2)
        return result

    return bath_spectral, D


@pytest.fixture
def small_aim_params():
    """Small AIM for quick tests: 5 bath sites per spin, U=0."""
    return {
        "epsilon_0": 0.0,
        "U": 0.0,
        "n_bath": 5,
        "half_bandwidth": 1.0,
    }

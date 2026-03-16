"""Tests for ESPRIT exponential fitting algorithm."""
import numpy as np
import pytest
from ftn.esprit import esprit_fit


class TestESPRIT:
    def test_single_exponential(self):
        """Recover a single decaying exponential."""
        xi = -0.5 + 2.0j
        C = 1.0 + 0.5j
        dt = 0.1
        t = np.arange(100) * dt
        signal = C * np.exp(xi * t)

        poles, weights = esprit_fit(signal, dt, tol=1e-8)

        assert len(poles) >= 1
        idx = np.argmin(np.abs(poles - xi))
        np.testing.assert_allclose(poles[idx], xi, atol=1e-4)
        np.testing.assert_allclose(weights[idx], C, atol=1e-4)

    def test_two_exponentials(self):
        """Recover two exponentials with different frequencies."""
        xi1 = -0.3 + 1.0j
        xi2 = -0.8 + 3.0j
        C1, C2 = 1.0, 0.7
        dt = 0.05
        t = np.arange(200) * dt
        signal = C1 * np.exp(xi1 * t) + C2 * np.exp(xi2 * t)

        poles, weights = esprit_fit(signal, dt, tol=1e-8)

        assert len(poles) >= 2
        idx1 = np.argmin(np.abs(poles - xi1))
        idx2 = np.argmin(np.abs(poles - xi2))
        np.testing.assert_allclose(poles[idx1], xi1, atol=1e-3)
        np.testing.assert_allclose(poles[idx2], xi2, atol=1e-3)

    def test_reconstruction_accuracy(self):
        """Reconstructed signal should match original."""
        xi1 = -0.2 + 1.5j
        xi2 = -0.5 + 4.0j
        C1, C2 = 1.0 + 0.3j, 0.5 - 0.2j
        dt = 0.05
        t = np.arange(150) * dt
        signal = C1 * np.exp(xi1 * t) + C2 * np.exp(xi2 * t)

        poles, weights = esprit_fit(signal, dt, tol=1e-8)

        reconstructed = sum(w * np.exp(p * t) for p, w in zip(poles, weights))
        np.testing.assert_allclose(reconstructed, signal, atol=1e-4)

    def test_filters_growing_modes(self):
        """Growing modes (Re(xi) > 0) should be filtered out."""
        xi1 = -0.5 + 1.0j
        C1 = 1.0
        dt = 0.1
        t = np.arange(100) * dt
        signal = C1 * np.exp(xi1 * t)
        rng = np.random.default_rng(42)
        signal += 1e-6 * rng.standard_normal(len(signal))

        poles, weights = esprit_fit(signal, dt, tol=1e-4, filter_growing=True)

        for p in poles:
            assert p.real <= 1e-10, f"Growing mode not filtered: Re(xi) = {p.real}"

    def test_noisy_signal(self):
        """Should work with moderate noise."""
        xi = -0.3 + 2.0j
        C = 1.0
        dt = 0.05
        t = np.arange(200) * dt
        signal = C * np.exp(xi * t)
        rng = np.random.default_rng(42)
        signal += 1e-4 * rng.standard_normal(len(signal))

        poles, weights = esprit_fit(signal, dt, tol=1e-3)
        idx = np.argmin(np.abs(poles - xi))
        np.testing.assert_allclose(poles[idx], xi, atol=0.1)

"""Tests for Fork Tensor Product State data structure."""
import jax.numpy as jnp
import numpy as np
import pytest
from ftn.ftps import FTPS


class TestFTPSCreation:
    def test_create_random(self):
        ftps = FTPS.random(n_orbitals=2, n_bath=3, chi_spine=4, chi_bath=4, seed=0)
        assert ftps.n_orbitals == 2
        assert ftps.n_channels == 4
        assert len(ftps.tn.node_ids()) == 4 + 4*3  # 4 spine + 12 bath
        assert ftps.n_bath == 3

    def test_spine_tensor_ranks(self):
        ftps = FTPS.random(n_orbitals=2, n_bath=3, chi_spine=4, chi_bath=8, seed=0)
        # Left endpoint: 3 legs
        assert ftps.get_imp(0).todense().ndim == 3
        # Interior: 4 legs
        assert ftps.get_imp(1).todense().ndim == 4
        # Right endpoint: 3 legs
        assert ftps.get_imp(3).todense().ndim == 3

    def test_bath_tensor_ranks(self):
        ftps = FTPS.random(n_orbitals=1, n_bath=5, chi_spine=4, chi_bath=8, seed=0)
        for alpha in range(2):
            for j in range(5):
                assert ftps.get_bath(alpha, j).todense().ndim == 3
                assert ftps.get_bath(alpha, j).todense().shape[1] == 2  # d

    def test_total_sites(self):
        ftps = FTPS.random(n_orbitals=3, n_bath=10, chi_spine=4, chi_bath=4, seed=0)
        assert ftps.total_sites == 66

    def test_single_channel(self):
        """Single orbital = 2 channels."""
        ftps = FTPS.random(n_orbitals=1, n_bath=2, chi_spine=4, chi_bath=4, seed=0)
        assert ftps.n_channels == 2
        # Both spine sites are endpoints (left and right)
        assert ftps.get_imp(0).todense().ndim == 3
        assert ftps.get_imp(1).todense().ndim == 3


class TestFTPSNorm:
    def test_norm_positive(self):
        ftps = FTPS.random(n_orbitals=1, n_bath=3, chi_spine=4, chi_bath=4, seed=42)
        assert ftps.norm() > 0

    def test_normalize(self):
        ftps = FTPS.random(n_orbitals=1, n_bath=3, chi_spine=4, chi_bath=4, seed=42)
        ftps_n = ftps.normalized()
        np.testing.assert_allclose(ftps_n.norm(), 1.0, atol=1e-12)

    def test_norm_two_orbitals(self):
        ftps = FTPS.random(n_orbitals=2, n_bath=2, chi_spine=4, chi_bath=4, seed=42)
        assert ftps.norm() > 0


class TestFTPSOverlap:
    def test_self_overlap_equals_norm_sq(self):
        ftps = FTPS.random(n_orbitals=1, n_bath=3, chi_spine=4, chi_bath=4, seed=42)
        np.testing.assert_allclose(ftps.overlap(ftps), ftps.norm()**2, atol=1e-12)

    def test_overlap_different_states(self):
        ftps1 = FTPS.random(n_orbitals=1, n_bath=2, chi_spine=4, chi_bath=4, seed=0)
        ftps2 = FTPS.random(n_orbitals=1, n_bath=2, chi_spine=4, chi_bath=4, seed=99)
        ov = abs(ftps1.overlap(ftps2))**2
        bound = ftps1.overlap(ftps1).real * ftps2.overlap(ftps2).real
        assert ov <= bound + 1e-10

    def test_overlap_two_orbitals(self):
        ftps = FTPS.random(n_orbitals=2, n_bath=2, chi_spine=4, chi_bath=4, seed=42)
        np.testing.assert_allclose(ftps.overlap(ftps), ftps.norm()**2, atol=1e-12)

"""Tests for fork Hamiltonian construction."""
import numpy as np
import pytest
from ftn.fork_hamiltonian import ForkHamiltonian


class TestForkHamiltonian:
    def test_chain_mpo_count(self):
        H = ForkHamiltonian.build(
            n_orbitals=2, n_bath=3,
            epsilon_0=0.0, U=4.0, J=0.6,
            epsilons=np.array([-0.5, 0.0, 0.5]),
            hoppings=np.array([0.2, 0.2, 0.2]),
        )
        assert len(H.chain_mpos) == 4

    def test_chain_mpo_length(self):
        H = ForkHamiltonian.build(
            n_orbitals=1, n_bath=5,
            epsilon_0=0.0, U=0.0, J=0.0,
            epsilons=np.linspace(-0.8, 0.8, 5),
            hoppings=np.full(5, 0.2),
        )
        for mpo in H.chain_mpos:
            assert len(mpo) == 6

    def test_chain_mpo_shapes(self):
        H = ForkHamiltonian.build(
            n_orbitals=1, n_bath=3,
            epsilon_0=0.0, U=0.0, J=0.0,
            epsilons=np.array([-0.5, 0.0, 0.5]),
            hoppings=np.array([0.2, 0.2, 0.2]),
        )
        for mpo in H.chain_mpos:
            for W in mpo:
                assert W.ndim == 4
                assert W.shape[1] == 2
                assert W.shape[2] == 2

    def test_spine_mpo_length(self):
        H = ForkHamiltonian.build(
            n_orbitals=2, n_bath=3,
            epsilon_0=0.0, U=4.0, J=0.6,
            epsilons=np.array([-0.5, 0.0, 0.5]),
            hoppings=np.array([0.2, 0.2, 0.2]),
        )
        assert len(H.spine_mpo) == 4

    def test_single_orbital_spine(self):
        H = ForkHamiltonian.build(
            n_orbitals=1, n_bath=2,
            epsilon_0=-1.0, U=4.0, J=0.0,
            epsilons=np.array([-0.5, 0.5]),
            hoppings=np.array([0.3, 0.3]),
        )
        assert len(H.spine_mpo) == 2

    def test_chain_mpo_boundary_dims(self):
        """Left boundary w_l=1, right boundary w_r=1."""
        H = ForkHamiltonian.build(
            n_orbitals=1, n_bath=3,
            epsilon_0=0.0, U=0.0, J=0.0,
            epsilons=np.array([-0.5, 0.0, 0.5]),
            hoppings=np.array([0.2, 0.2, 0.2]),
        )
        for mpo in H.chain_mpos:
            assert mpo[0].shape[0] == 1   # left boundary
            assert mpo[-1].shape[3] == 1  # right boundary

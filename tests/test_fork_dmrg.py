"""Tests for fork DMRG."""
import numpy as np
import pytest
from ftn.ftps import FTPS
from ftn.fork_hamiltonian import ForkHamiltonian
from ftn.fork_dmrg import fork_dmrg, ForkDMRGConfig


class TestForkDMRG:
    def test_noninteracting_energy_single_orbital(self):
        """U=0 single-orbital: fork DMRG energy should match exact."""
        n_bath = 3
        epsilons = np.array([-0.5, 0.0, 0.5])
        hoppings = np.array([0.3, 0.3, 0.3])
        H = ForkHamiltonian.build(
            n_orbitals=1, n_bath=n_bath,
            epsilon_0=0.0, U=0.0, J=0.0,
            epsilons=epsilons, hoppings=hoppings,
        )
        ftps = FTPS.random(n_orbitals=1, n_bath=n_bath, chi_spine=4, chi_bath=8, seed=42)
        config = ForkDMRGConfig(max_bond_dim=16, num_sweeps=10)
        result = fork_dmrg(ftps, H, config)

        h_sp = np.diag([0.0] + list(epsilons))
        for i in range(n_bath):
            h_sp[0, i + 1] = hoppings[i]
            h_sp[i + 1, 0] = hoppings[i]
        eigvals = np.linalg.eigvalsh(h_sp)
        exact_energy = 2.0 * np.sum(eigvals[eigvals < 0])
        np.testing.assert_allclose(result.energy, exact_energy, atol=5e-4)

    def test_energy_decreases(self):
        """The best energy found should be lower than the initial random state."""
        H = ForkHamiltonian.build(
            n_orbitals=1, n_bath=3,
            epsilon_0=-1.0, U=2.0, J=0.0,
            epsilons=np.array([-0.5, 0.0, 0.5]),
            hoppings=np.array([0.2, 0.2, 0.2]),
        )
        ftps = FTPS.random(n_orbitals=1, n_bath=3, chi_spine=4, chi_bath=8, seed=42)
        config = ForkDMRGConfig(max_bond_dim=16, num_sweeps=5)
        result = fork_dmrg(ftps, H, config)
        # Best energy should be significantly negative (well below 0)
        assert result.energy < -1.0
        # Energy should improve from the first recorded value
        assert result.energy < result.energies[0]

    def test_two_orbital_runs(self):
        """Two-orbital system runs without error."""
        H = ForkHamiltonian.build(
            n_orbitals=2, n_bath=2,
            epsilon_0=-1.0, U=4.0, J=0.6,
            epsilons=np.array([-0.5, 0.5]),
            hoppings=np.array([0.3, 0.3]),
        )
        ftps = FTPS.random(n_orbitals=2, n_bath=2, chi_spine=4, chi_bath=4, seed=42)
        config = ForkDMRGConfig(max_bond_dim=8, num_sweeps=3)
        result = fork_dmrg(ftps, H, config)
        assert result.energy < 0

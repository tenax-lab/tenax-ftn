"""Tests for fork environment building and matvecs."""
import jax.numpy as jnp
import numpy as np
import pytest
from ftn.ftps import FTPS
from ftn.fork_hamiltonian import ForkHamiltonian
from ftn.fork_env import (
    build_chain_right_envs,
    build_chain_left_envs,
    build_bath_transfer_matrices,
    build_spine_left_envs,
    build_spine_right_envs,
    bath_site_matvec,
    impurity_matvec,
    bond_matvec,
    compute_spine_chain_env,
    move_center_to_bath,
    move_center_to_spine_right,
    move_center_to_spine_left,
    update_chain_left_env,
    update_chain_right_env,
)


@pytest.fixture
def small_fork():
    ftps = FTPS.random(n_orbitals=1, n_bath=3, chi_spine=4, chi_bath=4, seed=42)
    H = ForkHamiltonian.build(
        n_orbitals=1, n_bath=3,
        epsilon_0=0.0, U=0.0, J=0.0,
        epsilons=np.array([-0.5, 0.0, 0.5]),
        hoppings=np.array([0.2, 0.2, 0.2]),
    )
    return ftps, H


def _get_chain_arrays(ftps, alpha):
    """Extract bath chain as list of raw arrays."""
    return [np.array(ftps.get_bath(alpha, j).todense()) for j in range(ftps.n_bath)]


class TestUpdateChainEnvs:
    def test_left_env_shape(self, small_fork):
        ftps, H = small_fork
        chain = _get_chain_arrays(ftps, 0)
        B = chain[0]  # shape (chi_bath, d, chi_bath)
        W = H.chain_mpos[0][1]  # shape (w_l, d, d, w_r) -- bath site 0 in chain = MPO site 1
        L = jnp.ones((1, 1, 1))  # trivial left boundary
        # But we need the actual MPO site for chain site 0 = MPO site 1
        # and left boundary from MPO site 0 (impurity).
        # For simplicity, just test shape consistency with random L.
        chi_b = B.shape[0]
        w_l = W.shape[0]
        L = jnp.ones((chi_b, w_l, chi_b))
        result = update_chain_left_env(L, B, W)
        assert result.ndim == 3
        assert result.shape == (B.shape[2], W.shape[3], B.shape[2])

    def test_right_env_shape(self, small_fork):
        ftps, H = small_fork
        chain = _get_chain_arrays(ftps, 0)
        B = chain[2]  # last bath site, shape (chi_bath, d, 1)
        W = H.chain_mpos[0][3]  # last MPO site, shape (w, d, d, 1)
        R = jnp.ones((1, 1, 1))  # trivial right boundary
        result = update_chain_right_env(R, B, W)
        assert result.ndim == 3
        assert result.shape == (B.shape[0], W.shape[0], B.shape[0])


class TestBathTransferMatrices:
    def test_shapes(self, small_fork):
        ftps, H = small_fork
        tms = build_bath_transfer_matrices(ftps)
        assert len(tms) == 2
        for tm in tms:
            assert tm.ndim == 2

    def test_positive_diagonal(self, small_fork):
        ftps, H = small_fork
        tms = build_bath_transfer_matrices(ftps)
        for tm in tms:
            assert jnp.all(jnp.diag(tm).real > 0)


class TestChainEnvs:
    def test_right_env_count(self, small_fork):
        ftps, H = small_fork
        chain = _get_chain_arrays(ftps, 0)
        r_envs = build_chain_right_envs(chain, H.chain_mpos[0])
        assert len(r_envs) == 3

    def test_right_env_ndim(self, small_fork):
        ftps, H = small_fork
        chain = _get_chain_arrays(ftps, 0)
        r_envs = build_chain_right_envs(chain, H.chain_mpos[0])
        for env in r_envs:
            assert env.ndim == 3

    def test_left_env_count(self, small_fork):
        ftps, H = small_fork
        chain = _get_chain_arrays(ftps, 0)
        S = np.array(ftps.get_imp(0).todense())
        spine_chain_env = compute_spine_chain_env(S, H.chain_mpos[0][0])
        l_envs = build_chain_left_envs(chain, H.chain_mpos[0], spine_chain_env)
        assert len(l_envs) == 3

    def test_left_env_ndim(self, small_fork):
        ftps, H = small_fork
        chain = _get_chain_arrays(ftps, 0)
        S = np.array(ftps.get_imp(0).todense())
        spine_chain_env = compute_spine_chain_env(S, H.chain_mpos[0][0])
        l_envs = build_chain_left_envs(chain, H.chain_mpos[0], spine_chain_env)
        for env in l_envs:
            assert env.ndim == 3


class TestBathSiteMatvec:
    def test_output_shape(self, small_fork):
        ftps, H = small_fork
        chain = _get_chain_arrays(ftps, 0)
        B = chain[1]
        r_envs = build_chain_right_envs(chain, H.chain_mpos[0])
        L = jnp.ones((B.shape[0], H.chain_mpos[0][2].shape[0], B.shape[0]))
        result = bath_site_matvec(B.ravel(), B.shape, L, H.chain_mpos[0][2], r_envs[1])
        assert result.shape == B.ravel().shape


class TestBondMatvec:
    def test_output_shape(self, small_fork):
        ftps, H = small_fork
        # Test bond matvec between two bath sites
        chi_l, chi_r = 4, 4
        w_l, w_r = 3, 3  # some MPO bond dims
        L = jnp.ones((chi_l, w_l, chi_l))
        R = jnp.ones((chi_r, w_r, chi_r))
        C = jnp.ones((chi_l, chi_r))
        result = bond_matvec(C.ravel(), C.shape, L, R)
        assert result.shape == C.ravel().shape


class TestImpurityMatvec:
    def test_output_shape(self, small_fork):
        ftps, H = small_fork
        S = np.array(ftps.get_imp(0).todense())
        L_spine = jnp.ones((1, H.spine_mpo[0].shape[0], 1))
        R_spine = jnp.ones((1, H.spine_mpo[0].shape[3], 1))
        R_bath = jnp.ones((S.shape[-1], H.chain_mpos[0][-1].shape[3], S.shape[-1]))
        result = impurity_matvec(
            S.ravel(), S.shape, L_spine, H.spine_mpo[0], R_spine,
            H.chain_mpos[0][0], R_bath,
        )
        assert result.shape == S.ravel().shape

    def test_interior_impurity(self):
        """Interior spine site (rank-4) matvec."""
        ftps = FTPS.random(n_orbitals=2, n_bath=2, chi_spine=4, chi_bath=4, seed=42)
        H = ForkHamiltonian.build(
            n_orbitals=2, n_bath=2,
            epsilon_0=0.0, U=4.0, J=0.6,
            epsilons=np.array([-0.5, 0.5]),
            hoppings=np.array([0.3, 0.3]),
        )
        S = np.array(ftps.get_imp(1).todense())  # interior, rank-4
        assert S.ndim == 4
        L_spine = jnp.ones((S.shape[0], H.spine_mpo[1].shape[0], S.shape[0]))
        R_spine = jnp.ones((S.shape[2], H.spine_mpo[1].shape[3], S.shape[2]))
        R_bath = jnp.ones((S.shape[3], H.chain_mpos[1][-1].shape[3], S.shape[3]))
        result = impurity_matvec(
            S.ravel(), S.shape, L_spine, H.spine_mpo[1], R_spine,
            H.chain_mpos[1][0], R_bath,
        )
        assert result.shape == S.ravel().shape

    def test_right_endpoint(self):
        """Right endpoint (rank-3, spine_l on left)."""
        ftps = FTPS.random(n_orbitals=1, n_bath=3, chi_spine=4, chi_bath=4, seed=42)
        H = ForkHamiltonian.build(
            n_orbitals=1, n_bath=3,
            epsilon_0=0.0, U=4.0, J=0.0,
            epsilons=np.array([-0.5, 0.0, 0.5]),
            hoppings=np.array([0.2, 0.2, 0.2]),
        )
        S = np.array(ftps.get_imp(1).todense())  # right endpoint for n_orbitals=1
        assert S.ndim == 3
        # Right endpoint: shape (chi_spine, d, chi_bath)
        L_spine = jnp.ones((S.shape[0], H.spine_mpo[1].shape[0], S.shape[0]))
        R_spine = jnp.ones((1, H.spine_mpo[1].shape[3], 1))
        R_bath = jnp.ones((S.shape[-1], H.chain_mpos[1][-1].shape[3], S.shape[-1]))
        result = impurity_matvec(
            S.ravel(), S.shape, L_spine, H.spine_mpo[1], R_spine,
            H.chain_mpos[1][0], R_bath,
        )
        assert result.shape == S.ravel().shape


class TestCanonicalMoves:
    def test_move_to_bath(self, small_fork):
        ftps, H = small_fork
        S = ftps.get_imp(0)
        Q, R = move_center_to_bath(S, alpha=0)
        # Q should not have bath label, R should
        assert "chain_0_l0" not in Q.labels()

    def test_move_to_spine_right(self):
        ftps = FTPS.random(n_orbitals=2, n_bath=2, chi_spine=4, chi_bath=4, seed=0)
        S = ftps.get_imp(0)  # left endpoint, has spine_l1
        Q, R = move_center_to_spine_right(S, alpha=0)
        assert "spine_l1" not in Q.labels()

    def test_move_to_spine_left(self):
        ftps = FTPS.random(n_orbitals=2, n_bath=2, chi_spine=4, chi_bath=4, seed=0)
        S = ftps.get_imp(1)  # interior, has spine_l1 (left)
        Q, R = move_center_to_spine_left(S, alpha=1)
        assert "spine_l1" not in Q.labels()


class TestSpineChainEnv:
    def test_shape(self, small_fork):
        ftps, H = small_fork
        S = np.array(ftps.get_imp(0).todense())
        env = compute_spine_chain_env(S, H.chain_mpos[0][0])
        # Should be (chi_bath, w_chain_r, chi_bath)
        assert env.ndim == 3
        assert env.shape[0] == S.shape[-1]  # chi_bath

    def test_interior_shape(self):
        ftps = FTPS.random(n_orbitals=2, n_bath=2, chi_spine=4, chi_bath=4, seed=42)
        H = ForkHamiltonian.build(
            n_orbitals=2, n_bath=2,
            epsilon_0=0.0, U=4.0, J=0.6,
            epsilons=np.array([-0.5, 0.5]),
            hoppings=np.array([0.3, 0.3]),
        )
        S = np.array(ftps.get_imp(1).todense())  # interior, rank-4
        env = compute_spine_chain_env(S, H.chain_mpos[1][0])
        assert env.ndim == 3
        assert env.shape[0] == S.shape[-1]  # chi_bath


class TestSpineEnvs:
    def test_left_envs_count(self):
        ftps = FTPS.random(n_orbitals=2, n_bath=2, chi_spine=4, chi_bath=4, seed=42)
        H = ForkHamiltonian.build(
            n_orbitals=2, n_bath=2,
            epsilon_0=0.0, U=4.0, J=0.6,
            epsilons=np.array([-0.5, 0.5]),
            hoppings=np.array([0.3, 0.3]),
        )
        # Build bath transfer matrices
        tms = build_bath_transfer_matrices(ftps)
        spine_arrays = [np.array(ftps.get_imp(a).todense()) for a in range(4)]
        l_envs = build_spine_left_envs(spine_arrays, H.spine_mpo, tms)
        assert len(l_envs) == 4

    def test_right_envs_count(self):
        ftps = FTPS.random(n_orbitals=2, n_bath=2, chi_spine=4, chi_bath=4, seed=42)
        H = ForkHamiltonian.build(
            n_orbitals=2, n_bath=2,
            epsilon_0=0.0, U=4.0, J=0.6,
            epsilons=np.array([-0.5, 0.5]),
            hoppings=np.array([0.3, 0.3]),
        )
        tms = build_bath_transfer_matrices(ftps)
        spine_arrays = [np.array(ftps.get_imp(a).todense()) for a in range(4)]
        r_envs = build_spine_right_envs(spine_arrays, H.spine_mpo, tms)
        assert len(r_envs) == 4

    def test_left_env_ndim(self):
        ftps = FTPS.random(n_orbitals=2, n_bath=2, chi_spine=4, chi_bath=4, seed=42)
        H = ForkHamiltonian.build(
            n_orbitals=2, n_bath=2,
            epsilon_0=0.0, U=4.0, J=0.6,
            epsilons=np.array([-0.5, 0.5]),
            hoppings=np.array([0.3, 0.3]),
        )
        tms = build_bath_transfer_matrices(ftps)
        spine_arrays = [np.array(ftps.get_imp(a).todense()) for a in range(4)]
        l_envs = build_spine_left_envs(spine_arrays, H.spine_mpo, tms)
        for env in l_envs:
            assert env.ndim == 3

    def test_right_env_ndim(self):
        ftps = FTPS.random(n_orbitals=2, n_bath=2, chi_spine=4, chi_bath=4, seed=42)
        H = ForkHamiltonian.build(
            n_orbitals=2, n_bath=2,
            epsilon_0=0.0, U=4.0, J=0.6,
            epsilons=np.array([-0.5, 0.5]),
            hoppings=np.array([0.3, 0.3]),
        )
        tms = build_bath_transfer_matrices(ftps)
        spine_arrays = [np.array(ftps.get_imp(a).todense()) for a in range(4)]
        r_envs = build_spine_right_envs(spine_arrays, H.spine_mpo, tms)
        for env in r_envs:
            assert env.ndim == 3

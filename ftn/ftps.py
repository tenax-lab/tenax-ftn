"""Fork Tensor Product State (FTPS) data structure for multi-orbital impurity solver.

The FTPS is a tree tensor network stored as a Tenax TensorNetwork.

Fork topology::

    imp[0] — imp[1] — ... — imp[2M-1]     (spine)
      |        |              |
    chain0   chain1      chain[2M-1]       (bath chains, Nb sites each)

Node IDs: ("imp", alpha) for spine, ("bath", alpha, j) for bath sites.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from tenax import DenseTensor, FlowDirection, TensorIndex, TensorNetwork, U1Symmetry

_IN = FlowDirection.IN
_OUT = FlowDirection.OUT


def _make_index(dim: int, flow: FlowDirection, label: str) -> TensorIndex:
    """Create a TensorIndex with trivial U1 symmetry (all charges zero)."""
    return TensorIndex.from_charges(U1Symmetry(), np.zeros(dim, dtype=int), flow, label)


def _spine_label(alpha: int) -> str:
    """Label for the spine bond between imp[alpha-1] and imp[alpha]."""
    return f"spine_l{alpha}"


def _chain_label(alpha: int, j: int) -> str:
    """Label for the bath chain bond between bath site j-1 and j of chain alpha.

    j=0 is the link connecting the spine (imp[alpha]) to the first bath site.
    """
    return f"chain_{alpha}_l{j}"


@dataclass
class FTPS:
    """Fork Tensor Product State stored as a Tenax TensorNetwork.

    Parameters
    ----------
    n_orbitals:
        Number of orbitals (M). The spine has 2M sites (n_channels = 2M).
    n_bath:
        Number of bath sites per channel chain (Nb).
    tn:
        The underlying TensorNetwork.
    """

    n_orbitals: int
    n_bath: int
    tn: TensorNetwork

    @property
    def n_channels(self) -> int:
        """Total number of channels (= 2 * n_orbitals)."""
        return 2 * self.n_orbitals

    @property
    def total_sites(self) -> int:
        """Total number of sites: spine + bath (= n_channels * (n_bath + 1))."""
        return self.n_channels * (self.n_bath + 1)

    def get_imp(self, alpha: int) -> DenseTensor:
        """Return the spine (impurity) tensor at position alpha."""
        return self.tn.get_tensor(("imp", alpha))

    def get_bath(self, alpha: int, j: int) -> DenseTensor:
        """Return bath site tensor j in chain alpha."""
        return self.tn.get_tensor(("bath", alpha, j))

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @staticmethod
    def random(
        n_orbitals: int,
        n_bath: int,
        chi_spine: int,
        chi_bath: int,
        seed: int = 0,
        d_imp: int = 2,
        d_bath: int = 2,
    ) -> "FTPS":
        """Create an FTPS with random tensors.

        Parameters
        ----------
        n_orbitals:
            Number of orbitals M. Spine length = 2M.
        n_bath:
            Number of bath sites per chain.
        chi_spine:
            Bond dimension along the spine.
        chi_bath:
            Bond dimension along bath chains.
        seed:
            JAX random seed.
        d_imp:
            Local Hilbert-space dimension at impurity sites (default 2).
        d_bath:
            Local Hilbert-space dimension at bath sites (default 2).
        """
        n_channels = 2 * n_orbitals
        key = jax.random.PRNGKey(seed)
        tn = TensorNetwork()

        # ------------------------------------------------------------------
        # Build spine tensors
        # ------------------------------------------------------------------
        # For alpha=0 (left endpoint):
        #   legs: (p_imp_0[OUT], spine_l1[OUT], chain_0_l0[OUT])
        # For 0 < alpha < 2M-1 (interior):
        #   legs: (spine_l{alpha}[IN], p_imp_alpha[OUT], spine_l{alpha+1}[OUT], chain_alpha_l0[OUT])
        # For alpha=2M-1 (right endpoint):
        #   legs: (spine_l{2M-1}[IN], p_imp_{2M-1}[OUT], chain_{2M-1}_l0[OUT])

        for alpha in range(n_channels):
            is_left = alpha == 0
            is_right = alpha == n_channels - 1

            if is_left and is_right:
                # Degenerate case: single spine site (n_channels=1, not physically meaningful
                # but handle gracefully). Treat as both left and right endpoint.
                shape = (d_imp, chi_bath)
                key, subkey = jax.random.split(key)
                data = jax.random.normal(subkey, shape)
                indices = (
                    _make_index(d_imp, _OUT, f"p_imp_{alpha}"),
                    _make_index(chi_bath, _OUT, _chain_label(alpha, 0)),
                )
            elif is_left:
                # 3 legs: (p_imp_0, spine_l1, chain_0_l0)
                shape = (d_imp, chi_spine, chi_bath)
                key, subkey = jax.random.split(key)
                data = jax.random.normal(subkey, shape)
                indices = (
                    _make_index(d_imp, _OUT, f"p_imp_{alpha}"),
                    _make_index(chi_spine, _OUT, _spine_label(alpha + 1)),
                    _make_index(chi_bath, _OUT, _chain_label(alpha, 0)),
                )
            elif is_right:
                # 3 legs: (spine_l{2M-1}, p_imp_{2M-1}, chain_{2M-1}_l0)
                shape = (chi_spine, d_imp, chi_bath)
                key, subkey = jax.random.split(key)
                data = jax.random.normal(subkey, shape)
                indices = (
                    _make_index(chi_spine, _IN, _spine_label(alpha)),
                    _make_index(d_imp, _OUT, f"p_imp_{alpha}"),
                    _make_index(chi_bath, _OUT, _chain_label(alpha, 0)),
                )
            else:
                # 4 legs: (spine_l{alpha}, p_imp_alpha, spine_l{alpha+1}, chain_alpha_l0)
                shape = (chi_spine, d_imp, chi_spine, chi_bath)
                key, subkey = jax.random.split(key)
                data = jax.random.normal(subkey, shape)
                indices = (
                    _make_index(chi_spine, _IN, _spine_label(alpha)),
                    _make_index(d_imp, _OUT, f"p_imp_{alpha}"),
                    _make_index(chi_spine, _OUT, _spine_label(alpha + 1)),
                    _make_index(chi_bath, _OUT, _chain_label(alpha, 0)),
                )

            tensor = DenseTensor(data, indices)
            tn.add_node(("imp", alpha), tensor)

        # ------------------------------------------------------------------
        # Build bath chain tensors
        # ------------------------------------------------------------------
        # For each channel alpha, chain has n_bath sites indexed j=0..n_bath-1.
        # Bath site (alpha, j):
        #   legs: (chain_alpha_lj[IN], p_alpha_j[OUT], chain_alpha_l{j+1}[OUT])
        # The last bath site j=n_bath-1 has its right leg open with dim=1.

        for alpha in range(n_channels):
            for j in range(n_bath):
                left_dim = chi_bath
                right_dim = chi_bath if j < n_bath - 1 else 1
                shape = (left_dim, d_bath, right_dim)
                key, subkey = jax.random.split(key)
                data = jax.random.normal(subkey, shape)
                indices = (
                    _make_index(left_dim, _IN, _chain_label(alpha, j)),
                    _make_index(d_bath, _OUT, f"p_{alpha}_{j}"),
                    _make_index(right_dim, _OUT, _chain_label(alpha, j + 1)),
                )
                tensor = DenseTensor(data, indices)
                tn.add_node(("bath", alpha, j), tensor)

        # ------------------------------------------------------------------
        # Connect the network
        # ------------------------------------------------------------------
        # Connect spine bonds
        for alpha in range(1, n_channels):
            tn.connect_by_shared_label(("imp", alpha - 1), ("imp", alpha))

        # Connect spine to first bath site
        for alpha in range(n_channels):
            tn.connect_by_shared_label(("imp", alpha), ("bath", alpha, 0))

        # Connect consecutive bath sites
        for alpha in range(n_channels):
            for j in range(n_bath - 1):
                tn.connect_by_shared_label(("bath", alpha, j), ("bath", alpha, j + 1))

        return FTPS(n_orbitals=n_orbitals, n_bath=n_bath, tn=tn)

    # ------------------------------------------------------------------
    # Overlap / norm
    # ------------------------------------------------------------------

    def overlap(self, other: "FTPS") -> float:
        """Compute <self|other> by contracting bath chains then the spine.

        Strategy:
        1. For each channel alpha, contract the bath chain into a transfer matrix
           T_alpha[i, j] where i is the bra index (self) and j is the ket index (other)
           connecting to the spine.
        2. Contract the spine left-to-right, incorporating the bath transfer matrices.
        """
        n_channels = self.n_channels

        # Step 1: build bath transfer matrices T_alpha of shape (chi_spine_self, chi_spine_other)
        # Actually shape is (chi_bath_self, chi_bath_other) at the chain_alpha_l0 bond.
        bath_tms = []
        for alpha in range(n_channels):
            tm = self._bath_transfer_matrix(alpha, other)
            bath_tms.append(tm)

        # Step 2: contract spine left-to-right
        result = self._contract_spine(other, bath_tms)
        return float(result.real)

    def _bath_transfer_matrix(self, alpha: int, other: "FTPS") -> jnp.ndarray:
        """Compute the bath transfer matrix for channel alpha.

        Contracts all n_bath bath sites from the tail to the head (j=0 side).
        Returns a matrix of shape (chi_bath_self, chi_bath_other) representing
        the contraction sum over all physical and internal bath indices.

        For the last bath site (j=n_bath-1), both bra and ket have right dim=1,
        so the boundary condition is a (1, 1) identity.
        """
        n_bath = self.n_bath

        # Initialize boundary at the tail: shape (1, 1) = [[1]]
        tm = jnp.ones((1, 1))

        # Contract from tail to head (j = n_bath-1 down to 0)
        for j in range(n_bath - 1, -1, -1):
            A = self.get_bath(alpha, j).todense()    # (left, d, right)
            B = other.get_bath(alpha, j).todense()   # (left, d, right)
            # tm currently has shape (right_self, right_other)
            # Contract: new_tm[left_self, left_other] =
            #   sum_{d, right_self, right_other} A[left_self, d, right_self]
            #                                    * B[left_other, d, right_other]
            #                                    * tm[right_self, right_other]
            tm = jnp.einsum("idr,jds,rs->ij", A, B, tm)

        return tm  # shape (chi_bath_self, chi_bath_other)

    def _contract_spine(self, other: "FTPS", bath_tms: list) -> jnp.ndarray:
        """Contract the spine left-to-right with bath TMs folded in.

        Returns a scalar (the overlap value).

        Tensor leg ordering (self):
          - Left endpoint alpha=0:  (p_imp_0, spine_r, chain_l0)  [3 legs]
          - Interior alpha:         (spine_l, p_imp, spine_r, chain_l0)  [4 legs]
          - Right endpoint alpha=2M-1: (spine_l, p_imp, chain_l0)  [3 legs]

        The 'boundary' accumulator (left_env) has shape (chi_spine_self, chi_spine_other).
        At each site alpha:
          1. Absorb bath TM into the impurity tensor legs.
          2. Contract with conjugate impurity tensor from 'other'.
          3. Update left_env.
        """
        n_channels = self.n_channels

        # We contract site by site. The running environment has shape (chi_self, chi_other)
        # representing the partial overlap from sites 0..alpha-1.
        # At alpha=0 there is no left spine leg, so left_env is a scalar (shape ()).
        left_env = None

        for alpha in range(n_channels):
            A = self.get_imp(alpha).todense()   # bra tensor
            B = other.get_imp(alpha).todense()  # ket tensor
            T = bath_tms[alpha]  # shape (chi_bath_self, chi_bath_other)

            is_left = alpha == 0
            is_right = alpha == n_channels - 1

            if is_left and is_right:
                # Degenerate single-site spine (n_channels=1)
                # A shape: (d, chi_bath)
                # B shape: (d, chi_bath)
                # T shape: (chi_bath_self, chi_bath_other)
                result = jnp.einsum("di,dj,ij->", A, B, T)
                return result

            elif is_left:
                # A shape: (d, spine_r, chain_l0) — 3 legs
                # B shape: (d, spine_r, chain_l0)
                # T shape: (chi_bath_self, chi_bath_other)
                # Absorb bath TM into chain legs, then leave spine_r open
                # left_env[spine_r_self, spine_r_other] =
                #   sum_{d, chain_l0_self, chain_l0_other}
                #     A[d, spine_r_self, chain_l0_self]
                #     * B[d, spine_r_other, chain_l0_other]
                #     * T[chain_l0_self, chain_l0_other]
                left_env = jnp.einsum("dik,djl,kl->ij", A, B, T)

            elif is_right:
                # A shape: (spine_l, d, chain_l0) — 3 legs
                # B shape: (spine_l, d, chain_l0)
                # left_env shape: (chi_spine_self, chi_spine_other)
                # T shape: (chi_bath_self, chi_bath_other)
                result = jnp.einsum("ij,idk,jdl,kl->", left_env, A, B, T)
                return result

            else:
                # A shape: (spine_l, d, spine_r, chain_l0) — 4 legs
                # B shape: (spine_l, d, spine_r, chain_l0)
                # left_env shape: (chi_spine_self, chi_spine_other)
                # T shape: (chi_bath_self, chi_bath_other)
                # new left_env[spine_r_self, spine_r_other] =
                #   sum_{spine_l, d, chain} left_env[spine_l_self, spine_l_other]
                #     * A[spine_l_self, d, spine_r_self, chain_self]
                #     * B[spine_l_other, d, spine_r_other, chain_other]
                #     * T[chain_self, chain_other]
                left_env = jnp.einsum(
                    "ij,iakm,jbln,mn,ab->kl",
                    left_env, A, B, T,
                    jnp.eye(A.shape[1]),
                )

        # Should not reach here for n_channels >= 2
        raise RuntimeError("Unexpected end of spine contraction")

    def norm(self) -> float:
        """Compute the norm ||FTPS||."""
        return float(jnp.sqrt(jnp.abs(self.overlap(self))))

    def normalized(self) -> "FTPS":
        """Return a new FTPS normalized to unit norm.

        Scales the imp[0] tensor by 1/norm.
        """
        n = self.norm()
        scale = 1.0 / n

        # Build a new TensorNetwork with all tensors copied, imp[0] scaled
        new_tn = TensorNetwork()
        n_channels = self.n_channels

        # Add all spine tensors (scale imp[0])
        for alpha in range(n_channels):
            old_tensor = self.get_imp(alpha)
            data = old_tensor.todense()
            indices = old_tensor.indices
            if alpha == 0:
                data = data * scale
            new_tn.add_node(("imp", alpha), DenseTensor(data, indices))

        # Add all bath tensors
        for alpha in range(n_channels):
            for j in range(self.n_bath):
                old_tensor = self.get_bath(alpha, j)
                data = old_tensor.todense()
                indices = old_tensor.indices
                new_tn.add_node(("bath", alpha, j), DenseTensor(data, indices))

        # Reconnect: spine bonds
        for alpha in range(1, n_channels):
            new_tn.connect_by_shared_label(("imp", alpha - 1), ("imp", alpha))

        # Reconnect: spine to first bath site
        for alpha in range(n_channels):
            new_tn.connect_by_shared_label(("imp", alpha), ("bath", alpha, 0))

        # Reconnect: consecutive bath sites
        for alpha in range(n_channels):
            for j in range(self.n_bath - 1):
                new_tn.connect_by_shared_label(("bath", alpha, j), ("bath", alpha, j + 1))

        return FTPS(n_orbitals=self.n_orbitals, n_bath=self.n_bath, tn=new_tn)

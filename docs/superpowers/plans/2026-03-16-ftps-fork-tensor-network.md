# FTPS Fork Tensor Network Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the Fork Tensor Product State (FTPS) data structure with 1-site DMRG+CBE ground state solver and 1-site TDVP+CBE time evolution for multi-orbital Anderson Impurity Models.

**Architecture:** The FTPS is a tree tensor network where 2M impurity sites form a spine, each with a bath chain extending outward. 1-site sweeps traverse the tree depth-first (along each chain, then along the spine). Controlled Bond Expansion (CBE) with randomized SVD enables bond dimension growth without the O(χ⁴d) cost of 2-site updates at the rank-4 branching tensors. The Hamiltonian is decomposed into per-chain MPOs (bath + star-geometry hopping) and a spine MPO (Kanamori interaction).

**Tech Stack:** Python 3.13, JAX, Tenax (krylov_expm, fermion_site_ops, AutoMPO), NumPy, SciPy

**References:**
- Bauernfeind et al., Phys. Rev. X 7, 031013 (2017) — FTPS geometry
- McCulloch & Osborne, arXiv:2403.00562 — Corrected CBE with RSVD

---

## File Structure

```
ftn/
├── ftps.py              # FTPS dataclass + canonical forms + overlap
├── fork_hamiltonian.py  # Kanamori Hamiltonian: chain MPOs + spine MPO
├── fork_env.py          # Environment building for fork geometry
├── cbe.py               # Controlled Bond Expansion (RSVD-based)
├── fork_dmrg.py         # 1-site DMRG + CBE on fork
├── fork_tdvp.py         # 1-site TDVP + CBE on fork
tests/
├── test_ftps.py
├── test_fork_hamiltonian.py
├── test_fork_env.py
├── test_cbe.py
├── test_fork_dmrg.py
├── test_fork_tdvp.py
```

## Conventions

**Tensor shapes (raw JAX arrays throughout):**
- Bath site: `(χ_in, d, χ_out)` — standard rank-3, d=2
- Interior spine site: `(χ_left, d, χ_right, χ_bath)` — rank-4
- Left spine endpoint: `(d, χ_right, χ_bath)` — rank-3
- Right spine endpoint: `(χ_left, d, χ_bath)` — rank-3

**MPO shapes:**
- Chain MPO site: `(w_l, d, d, w_r)` — axis 1=ket, axis 2=bra (Tenax convention)
- Spine MPO site: `(w_l, d, d, w_r)` — same convention

**Environment shapes:**
- `(χ, w, χ)` — (ket_bond, mpo_bond, bra_bond)

**Einsum conventions** (matching Tenax DMRG):
- Left env update: `"abc,apd,bpxe,cxf->def"` — L[a,b,c] A[a,p,d] W[b,p,x,e] A*[c,x,f]
- Right env update: `"abc,dpa,epxb,fxc->def"` — R[a,b,c] B[d,p,a] W[e,p,x,b] B*[f,x,c]
- 1-site matvec: `"abc,apd,bpxe,deg->cxg"` — L[a,b,c] A[a,p,d] W[b,p,x,e] R[d,e,g]
- Bond matvec: `"abc,ad,dbe->ce"` — L[a,b,c] C[a,d] R[d,b,e]

**Sweep traversal order** (depth-first on tree):
```
Forward: chain[0] inward → spine[0] → chain[1] inward → spine[1] → ... → chain[2M-1] inward
Reverse: chain[2M-1] outward → spine[2M-2] → chain[2M-2] outward → ... → chain[0] outward
```

---

## Chunk 1: Data Structure and Hamiltonian

### Task 1: FTPS Data Structure

**Files:**
- Create: `ftn/ftps.py`
- Create: `tests/test_ftps.py`

The FTPS stores raw JAX arrays organized as spine + chains. Key operations: creation, canonical form conversion, overlap, and norm computation.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_ftps.py
"""Tests for Fork Tensor Product State data structure."""
import jax.numpy as jnp
import numpy as np
import pytest
from ftn.ftps import FTPS


class TestFTPSCreation:
    def test_create_random(self):
        """Create a random FTPS with 2 orbitals, 3 bath sites."""
        ftps = FTPS.random(n_orbitals=2, n_bath=3, chi_spine=4, chi_bath=4, seed=0)
        assert ftps.n_orbitals == 2
        assert ftps.n_bath == 3
        assert ftps.n_channels == 4  # 2 orbitals * 2 spins
        assert len(ftps.spine) == 4
        assert len(ftps.chains) == 4
        assert all(len(c) == 3 for c in ftps.chains)

    def test_spine_shapes(self):
        ftps = FTPS.random(n_orbitals=2, n_bath=3, chi_spine=4, chi_bath=8, seed=0)
        # Left endpoint: (d, chi_right, chi_bath)
        assert ftps.spine[0].ndim == 3
        assert ftps.spine[0].shape[0] == 2  # d
        # Interior: (chi_left, d, chi_right, chi_bath)
        assert ftps.spine[1].ndim == 4
        assert ftps.spine[1].shape[1] == 2  # d
        # Right endpoint: (chi_left, d, chi_bath)
        assert ftps.spine[-1].ndim == 3
        assert ftps.spine[-1].shape[1] == 2  # d

    def test_chain_shapes(self):
        ftps = FTPS.random(n_orbitals=1, n_bath=5, chi_spine=4, chi_bath=8, seed=0)
        for chain in ftps.chains:
            for tensor in chain:
                assert tensor.ndim == 3
                assert tensor.shape[1] == 2  # d

    def test_total_sites(self):
        ftps = FTPS.random(n_orbitals=3, n_bath=10, chi_spine=4, chi_bath=4, seed=0)
        # 2*3 spine + 2*3*10 bath = 6 + 60 = 66
        assert ftps.total_sites == 66


class TestFTPSNorm:
    def test_norm_positive(self):
        ftps = FTPS.random(n_orbitals=1, n_bath=3, chi_spine=4, chi_bath=4, seed=42)
        assert ftps.norm() > 0

    def test_normalize(self):
        ftps = FTPS.random(n_orbitals=1, n_bath=3, chi_spine=4, chi_bath=4, seed=42)
        ftps_n = ftps.normalized()
        np.testing.assert_allclose(ftps_n.norm(), 1.0, atol=1e-12)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_ftps.py -v`
Expected: FAIL (ImportError)

- [ ] **Step 3: Implement FTPS**

```python
# ftn/ftps.py
"""Fork Tensor Product State (FTPS) data structure.

A tree tensor network for multi-orbital Anderson impurity models.
The spine holds 2M impurity tensors (M orbitals, 2 spins), each
connected to a bath chain of Nb sites.

Tensor conventions (raw JAX arrays):
- Bath site: (chi_in, d, chi_out), d=2
- Interior spine: (chi_left, d, chi_right, chi_bath), d=2
- Left spine endpoint: (d, chi_right, chi_bath)
- Right spine endpoint: (chi_left, d, chi_bath)
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


@dataclass
class FTPS:
    """Fork Tensor Product State.

    Attributes:
        n_orbitals: Number of orbitals (M).
        n_bath: Number of bath sites per channel (Nb).
        spine: List of 2M impurity tensors.
        chains: List of 2M bath chains, each a list of Nb tensors.
    """

    n_orbitals: int
    n_bath: int
    spine: list[jnp.ndarray]
    chains: list[list[jnp.ndarray]]

    @property
    def n_channels(self) -> int:
        return 2 * self.n_orbitals

    @property
    def total_sites(self) -> int:
        return self.n_channels * (self.n_bath + 1)

    @staticmethod
    def random(
        n_orbitals: int,
        n_bath: int,
        chi_spine: int = 4,
        chi_bath: int = 4,
        d: int = 2,
        seed: int = 0,
        dtype=jnp.float64,
    ) -> FTPS:
        """Create a random FTPS for testing."""
        n_ch = 2 * n_orbitals
        key = jax.random.PRNGKey(seed)

        spine = []
        for i in range(n_ch):
            key, subkey = jax.random.split(key)
            if i == 0:
                shape = (d, chi_spine, chi_bath)
            elif i == n_ch - 1:
                shape = (chi_spine, d, chi_bath)
            else:
                shape = (chi_spine, d, chi_spine, chi_bath)
            t = jax.random.normal(subkey, shape, dtype=dtype)
            spine.append(t / jnp.linalg.norm(t))

        chains = []
        for alpha in range(n_ch):
            chain = []
            for j in range(n_bath):
                key, subkey = jax.random.split(key)
                chi_l = chi_bath
                chi_r = chi_bath if j < n_bath - 1 else 1
                t = jax.random.normal(subkey, (chi_l, d, chi_r), dtype=dtype)
                chain.append(t / jnp.linalg.norm(t))
            chains.append(chain)

        return FTPS(n_orbitals=n_orbitals, n_bath=n_bath, spine=spine, chains=chains)

    def norm(self) -> float:
        """Compute ||FTPS|| by full contraction.

        Contracts all bath chains into effective bath tensors, then
        contracts the spine with these effective tensors.
        """
        n_ch = self.n_channels
        # Contract each bath chain into a single transfer matrix
        # bath_tm[alpha] has shape (chi_bath_ket, chi_bath_bra)
        bath_tms = []
        for alpha in range(n_ch):
            # Start from the end of the chain (right boundary, chi_r=1)
            tm = None
            for j in range(self.n_bath - 1, -1, -1):
                B = self.chains[alpha][j]  # (chi_in, d, chi_out)
                if tm is None:
                    # rightmost: contract physical index only
                    tm = jnp.einsum("apb,cpb->ac", B, jnp.conj(B))
                else:
                    # contract B * tm * B†
                    tm = jnp.einsum("apb,bc,cpd->ad", B, tm, jnp.conj(B))
            if tm is None:
                # no bath sites
                tm = jnp.eye(1)
            bath_tms.append(tm)

        # Contract spine with bath transfer matrices
        # Process left to right along spine
        env = None  # (chi_ket, chi_bra) transfer matrix along spine
        for i in range(n_ch):
            S = self.spine[i]
            btm = bath_tms[i]  # (chi_bath_ket, chi_bath_bra)

            if i == 0:
                # Left endpoint: S has shape (d, chi_right, chi_bath)
                # Contract: S[p,r,b] * btm[b,b'] * S*[p,r',b'] -> (r, r')
                env = jnp.einsum("prb,bb,prB->rR", S, btm, jnp.conj(S))
            elif i == n_ch - 1:
                # Right endpoint: S has shape (chi_left, d, chi_bath)
                # Contract: env[l,l'] * S[l,p,b] * btm[b,b'] * S*[l',p,b'] -> scalar
                val = jnp.einsum("lL,lpb,bB,LpB->", env, S, btm, jnp.conj(S))
                return float(jnp.sqrt(jnp.abs(val)))
            else:
                # Interior: S has shape (chi_left, d, chi_right, chi_bath)
                # Contract: env[l,l'] * S[l,p,r,b] * btm[b,b'] * S*[l',p,r',b'] -> (r, r')
                env = jnp.einsum(
                    "lL,lprb,bB,LpRB->rR", env, S, btm, jnp.conj(S)
                )

        # Single-site spine (n_ch == 1)
        if n_ch == 1:
            S = self.spine[0]
            btm = bath_tms[0]
            val = jnp.einsum("prb,bB,pRB->rR", S, btm, jnp.conj(S))
            return float(jnp.sqrt(jnp.abs(jnp.trace(val))))

        return 0.0  # should not reach here

    def normalized(self) -> FTPS:
        """Return a copy with unit norm."""
        n = self.norm()
        if n < 1e-15:
            return self
        # Divide one spine tensor by norm
        new_spine = list(self.spine)
        new_spine[0] = new_spine[0] / n
        new_chains = [list(c) for c in self.chains]
        return FTPS(
            n_orbitals=self.n_orbitals,
            n_bath=self.n_bath,
            spine=new_spine,
            chains=new_chains,
        )
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_ftps.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add ftn/ftps.py tests/test_ftps.py
git commit -m "feat: FTPS data structure with norm and random creation"
```

---

### Task 2: Fork Hamiltonian

**Files:**
- Create: `ftn/fork_hamiltonian.py`
- Create: `tests/test_fork_hamiltonian.py`

Build the Hamiltonian as separate components: one chain MPO per channel (bath + star-geometry hopping) and one spine MPO (Kanamori interaction). Each chain MPO is an (Nb+1)-site MPO where site 0 is the impurity end.

The Kanamori Hamiltonian for M orbitals:
```
H_loc = ε₀ Σ_{mσ} n_{m0σ}
      + U Σ_m n_{m↑}n_{m↓}
      + (U-2J) Σ_{m'>m,σ} n_{mσ}n_{m'σ̄}
      + (U-3J) Σ_{m'>m,σ} n_{mσ}n_{m'σ}
      + J Σ_{m'>m} (c†_{m↑}c_{m↓}c†_{m'↓}c_{m'↑} + h.c.)   [spin-flip]
      - J Σ_{m'>m} (c†_{m↑}c†_{m↓}c_{m'↑}c_{m'↓} + h.c.)   [pair-hopping]
```

- [ ] **Step 1: Write failing tests**

```python
# tests/test_fork_hamiltonian.py
"""Tests for fork Hamiltonian construction."""
import numpy as np
import pytest
from ftn.fork_hamiltonian import build_chain_mpos, build_spine_mpo, ForkHamiltonian


class TestChainMPOs:
    def test_shapes(self):
        """Each chain MPO has Nb+1 tensors, each 4D."""
        epsilons = np.array([-0.5, 0.0, 0.5])
        hoppings = np.array([0.2, 0.2, 0.2])
        mpos = build_chain_mpos(epsilons, hoppings, epsilon_0=0.0, n_orbitals=1)
        assert len(mpos) == 2  # 2 channels for 1 orbital
        for mpo in mpos:
            assert len(mpo) == 4  # Nb+1 = 3+1 (impurity at site 0)
            for W in mpo:
                assert W.ndim == 4
                assert W.shape[1] == 2  # d_ket
                assert W.shape[2] == 2  # d_bra

    def test_noninteracting_single_channel(self):
        """Single-channel chain energy should match single-particle spectrum."""
        epsilons = np.array([-0.5, 0.0, 0.5])
        hoppings = np.array([0.3, 0.3, 0.3])
        mpos = build_chain_mpos(epsilons, hoppings, epsilon_0=-0.2, n_orbitals=1)
        # Check that MPO bond dims are reasonable
        for W in mpos[0]:
            assert W.shape[0] >= 1
            assert W.shape[3] >= 1


class TestSpineMPO:
    def test_dd_only(self):
        """Density-density Kanamari for M=2 orbitals."""
        spine_mpo = build_spine_mpo(n_orbitals=2, U=4.0, J=0.6, epsilon_0=0.0)
        assert len(spine_mpo) == 4  # 2*2 = 4 spine sites
        for W in spine_mpo:
            assert W.ndim == 4

    def test_single_orbital_reduces_to_hubbard(self):
        """M=1: Kanamori = just U*n_up*n_down on the 2-site spine."""
        spine_mpo = build_spine_mpo(n_orbitals=1, U=4.0, J=0.0, epsilon_0=-2.0)
        assert len(spine_mpo) == 2


class TestForkHamiltonian:
    def test_construction(self):
        epsilons = np.array([-0.5, 0.5])
        hoppings = np.array([0.3, 0.3])
        H = ForkHamiltonian.build(
            n_orbitals=1, n_bath=2,
            epsilon_0=-1.0, U=4.0, J=0.0,
            epsilons=epsilons, hoppings=hoppings,
        )
        assert len(H.chain_mpos) == 2
        assert len(H.spine_mpo) == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_fork_hamiltonian.py -v`
Expected: FAIL

- [ ] **Step 3: Implement fork Hamiltonian**

```python
# ftn/fork_hamiltonian.py
"""Hamiltonian construction for the fork tensor network.

Decomposed into:
- chain_mpos: one 1D MPO per spin-orbital channel (bath + star hopping)
- spine_mpo: Kanamori interaction on the 2M impurity sites
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from tenax import AutoMPO, fermion_site_ops


def _extract_mpo_arrays(mpo_tn, L: int) -> list[np.ndarray]:
    """Extract MPO tensors as numpy arrays from a Tenax TensorNetwork."""
    return [np.array(mpo_tn.get_tensor(i).todense()) for i in range(L)]


def build_chain_mpos(
    epsilons: np.ndarray,
    hoppings: np.ndarray,
    epsilon_0: float,
    n_orbitals: int,
) -> list[list[np.ndarray]]:
    """Build one chain MPO per spin-orbital channel.

    Each chain has Nb+1 sites: site 0 = impurity, sites 1..Nb = bath.
    The MPO encodes: ε₀ n_imp + Σ_l ε_l n_l + Σ_l V_l (c†_imp c_l + h.c.)

    Impurity on-site energy ε₀ is split equally across all 2M channels.

    Args:
        epsilons: Bath energies, shape (Nb,), sorted ascending.
        hoppings: Hybridization amplitudes, shape (Nb,).
        epsilon_0: Impurity on-site energy.
        n_orbitals: Number of orbitals M.

    Returns:
        List of 2M chain MPOs, each a list of (Nb+1) arrays of shape (w,d,d,w).
    """
    n_bath = len(epsilons)
    n_channels = 2 * n_orbitals
    L_chain = n_bath + 1  # impurity site + bath sites
    ops = fermion_site_ops()

    chain_mpos = []
    for alpha in range(n_channels):
        auto = AutoMPO(L_chain, d=2, site_ops=ops, fermionic_ops={"C", "Cd"})

        # Impurity on-site energy (split across channels)
        auto.add_term(epsilon_0 / n_channels, "N", 0)

        # Bath on-site energies and star-geometry hopping
        for l in range(n_bath):
            bath_site = l + 1  # offset by 1 (impurity at 0)
            auto.add_term(epsilons[l], "N", bath_site)
            auto.add_term(hoppings[l], "Cd", 0, "C", bath_site)
            auto.add_term(hoppings[l], "Cd", bath_site, "C", 0)

        mpo_tn = auto.to_mpo(compress=True)
        chain_mpos.append(_extract_mpo_arrays(mpo_tn, L_chain))

    return chain_mpos


def build_spine_mpo(
    n_orbitals: int,
    U: float,
    J: float,
    epsilon_0: float,
) -> list[np.ndarray]:
    """Build Kanamori interaction MPO on the 2M-site spine.

    Spine site ordering: [orb0_↑, orb0_↓, orb1_↑, orb1_↓, ...]

    Includes density-density, spin-flip, and pair-hopping terms.
    The on-site energy ε₀ is NOT included here (it's in the chain MPOs).

    Args:
        n_orbitals: Number of orbitals M.
        U: Intra-orbital Coulomb repulsion.
        J: Hund's coupling.
        epsilon_0: Not used directly (for interface consistency).

    Returns:
        List of 2M MPO tensors, each (w_l, d, d, w_r).
    """
    n_ch = 2 * n_orbitals
    ops = fermion_site_ops()
    auto = AutoMPO(n_ch, d=2, site_ops=ops, fermionic_ops={"C", "Cd"})

    for m in range(n_orbitals):
        up = 2 * m
        dn = 2 * m + 1

        # Intra-orbital: U * n_up * n_down
        if abs(U) > 1e-15:
            auto.add_term(U, "N", up, "N", dn)

        for mp in range(m + 1, n_orbitals):
            up_p = 2 * mp
            dn_p = 2 * mp + 1

            # Inter-orbital density-density
            # (U-2J) for opposite spin, (U-3J) for same spin
            auto.add_term(U - 2 * J, "N", up, "N", dn_p)
            auto.add_term(U - 2 * J, "N", dn, "N", up_p)
            auto.add_term(U - 3 * J, "N", up, "N", up_p)
            auto.add_term(U - 3 * J, "N", dn, "N", dn_p)

            # Spin-flip: J * (c†_{m↑} c_{m↓} c†_{m'↓} c_{m'↑} + h.c.)
            if abs(J) > 1e-15:
                auto.add_term(J, "Cd", up, "C", dn, "Cd", dn_p, "C", up_p)
                auto.add_term(J, "Cd", up_p, "C", dn_p, "Cd", dn, "C", up)

                # Pair-hopping: -J * (c†_{m↑} c†_{m↓} c_{m'↑} c_{m'↓} + h.c.)
                auto.add_term(-J, "Cd", up, "Cd", dn, "C", up_p, "C", dn_p)
                auto.add_term(-J, "Cd", up_p, "Cd", dn_p, "C", up, "C", dn)

    mpo_tn = auto.to_mpo(compress=True)
    return _extract_mpo_arrays(mpo_tn, n_ch)


@dataclass
class ForkHamiltonian:
    """Hamiltonian decomposed for the fork geometry.

    Attributes:
        chain_mpos: List of 2M chain MPOs. Each is a list of (Nb+1)
                    arrays (w,d,d,w). Site 0 = impurity end.
        spine_mpo: List of 2M spine MPO tensors (w,d,d,w).
    """

    chain_mpos: list[list[np.ndarray]]
    spine_mpo: list[np.ndarray]

    @staticmethod
    def build(
        n_orbitals: int,
        n_bath: int,
        epsilon_0: float,
        U: float,
        J: float,
        epsilons: np.ndarray,
        hoppings: np.ndarray,
    ) -> ForkHamiltonian:
        chain_mpos = build_chain_mpos(epsilons, hoppings, epsilon_0, n_orbitals)
        spine_mpo = build_spine_mpo(n_orbitals, U, J, epsilon_0)
        return ForkHamiltonian(chain_mpos=chain_mpos, spine_mpo=spine_mpo)
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_fork_hamiltonian.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add ftn/fork_hamiltonian.py tests/test_fork_hamiltonian.py
git commit -m "feat: fork Hamiltonian with chain MPOs and Kanamori spine MPO"
```

---

### Task 3: Fork Environments

**Files:**
- Create: `ftn/fork_env.py`
- Create: `tests/test_fork_env.py`

Environment building for the fork. Each bath site needs two environments:
- **Chain environment** (from within the same chain): standard left/right env
- **Spine environment** (from the impurity through the rest of the network): folds in all other chains

The spine environment for chain α is computed by contracting the spine transfer matrices from both sides, with all other chains' bath transfer matrices folded in.

The 1-site effective Hamiltonian for a bath site at position j in chain α has contributions from:
1. The chain MPO at site j+1 (offset: impurity=0 in chain MPO)
2. Left chain env (sites 0..j-1 of the chain + spine connection)
3. Right chain env (sites j+1..Nb-1 of the chain)

For a spine site at position i, the effective Hamiltonian combines:
1. The spine MPO at site i
2. The chain's bath contribution (folded bath transfer matrix)
3. Left/right spine environments

- [ ] **Step 1: Write failing tests**

```python
# tests/test_fork_env.py
"""Tests for fork environment building."""
import jax.numpy as jnp
import numpy as np
import pytest
from ftn.ftps import FTPS
from ftn.fork_hamiltonian import ForkHamiltonian
from ftn.fork_env import (
    build_bath_transfer_matrices,
    build_chain_right_envs,
    build_spine_envs,
    chain_site_matvec,
)


@pytest.fixture
def small_fork():
    """1-orbital, 3-bath FTPS + Hamiltonian for testing."""
    ftps = FTPS.random(n_orbitals=1, n_bath=3, chi_spine=4, chi_bath=4, seed=42)
    epsilons = np.array([-0.5, 0.0, 0.5])
    hoppings = np.array([0.2, 0.2, 0.2])
    H = ForkHamiltonian.build(
        n_orbitals=1, n_bath=3,
        epsilon_0=0.0, U=0.0, J=0.0,
        epsilons=epsilons, hoppings=hoppings,
    )
    return ftps, H


class TestBathTransferMatrices:
    def test_shapes(self, small_fork):
        ftps, H = small_fork
        tms = build_bath_transfer_matrices(ftps)
        assert len(tms) == 2  # 2 channels
        for tm in tms:
            # (chi_bath_ket, chi_bath_bra)
            assert tm.ndim == 2

    def test_identity_for_trivial_chain(self):
        """Chain with chi=1 bath bond should give scalar transfer matrix."""
        ftps = FTPS.random(n_orbitals=1, n_bath=1, chi_spine=2, chi_bath=1, seed=0)
        tms = build_bath_transfer_matrices(ftps)
        for tm in tms:
            assert tm.shape == (1, 1)


class TestChainRightEnvs:
    def test_shapes(self, small_fork):
        ftps, H = small_fork
        for alpha in range(2):
            r_envs = build_chain_right_envs(ftps.chains[alpha], H.chain_mpos[alpha])
            # r_envs[j] is the right env for bath site j
            assert len(r_envs) == 3  # Nb sites


class TestChainSiteMatvec:
    def test_output_shape(self, small_fork):
        ftps, H = small_fork
        alpha = 0
        j = 1  # middle bath site
        chain = ftps.chains[alpha]
        B = chain[j]
        # Build minimal environments for testing
        r_envs = build_chain_right_envs(chain, H.chain_mpos[alpha])
        # For the matvec, we need left env and right env
        # This is a smoke test - just check output shape matches input
        result = chain_site_matvec(
            B.ravel(), B.shape,
            jnp.eye(B.shape[0])[:, :, None] * jnp.ones((1, H.chain_mpos[alpha][j+1].shape[0], 1)),  # dummy L
            H.chain_mpos[alpha][j + 1],  # chain MPO site j+1 (offset for impurity)
            r_envs[j],
        )
        assert result.shape == B.ravel().shape
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_fork_env.py -v`
Expected: FAIL

- [ ] **Step 3: Implement fork environments**

```python
# ftn/fork_env.py
"""Environment building for the fork tensor network.

Handles three types of environments:
1. Bath transfer matrices: contract each bath chain into (chi, chi) matrix
2. Chain environments: standard left/right envs within a single chain
3. Spine environments: fold in bath TMs + spine MPO for impurity sites
"""
import jax.numpy as jnp


# ------------------------------------------------------------------ #
# Bath transfer matrices                                               #
# ------------------------------------------------------------------ #


def build_bath_transfer_matrices(ftps) -> list[jnp.ndarray]:
    """Contract each bath chain into a (chi_bath, chi_bath) transfer matrix.

    This folds the entire bath of channel α into a single matrix, used
    when building spine environments.
    """
    tms = []
    for alpha in range(ftps.n_channels):
        chain = ftps.chains[alpha]
        tm = None
        for j in range(len(chain) - 1, -1, -1):
            B = chain[j]  # (chi_in, d, chi_out)
            if tm is None:
                tm = jnp.einsum("apb,cpb->ac", B, jnp.conj(B))
            else:
                tm = jnp.einsum("apb,bc,cpd->ad", B, tm, jnp.conj(B))
        if tm is None:
            tm = jnp.ones((1, 1))
        tms.append(tm)
    return tms


# ------------------------------------------------------------------ #
# Chain environments (within a single bath chain)                      #
# ------------------------------------------------------------------ #


def update_chain_left_env(L_env, B, W):
    """Update left environment along a bath chain.

    L[a,b,c] B[a,p,d] W[b,p,x,e] B*[c,x,f] -> L'[d,e,f]
    """
    return jnp.einsum("abc,apd,bpxe,cxf->def", L_env, B, W, jnp.conj(B))


def update_chain_right_env(R_env, B, W):
    """Update right environment along a bath chain.

    R[a,b,c] B[d,p,a] W[e,p,x,b] B*[f,x,c] -> R'[d,e,f]
    """
    return jnp.einsum("abc,dpa,epxb,fxc->def", R_env, B, W, jnp.conj(B))


def build_chain_right_envs(chain, chain_mpo):
    """Build right environments for all bath sites in a chain.

    chain: list of Nb bath tensors (chi_in, d, chi_out)
    chain_mpo: list of Nb+1 MPO tensors (impurity at index 0, bath at 1..Nb)

    Returns: list of Nb right envs. r_envs[j] is right of bath site j.
    """
    n_bath = len(chain)
    w_right = chain_mpo[-1].shape[3]
    r_envs = [None] * n_bath

    # Rightmost bath site has trivial right env
    chi_r = chain[-1].shape[2]
    r_envs[n_bath - 1] = jnp.ones((chi_r, w_right, chi_r))

    for j in range(n_bath - 2, -1, -1):
        r_envs[j] = update_chain_right_env(
            r_envs[j + 1], chain[j + 1], chain_mpo[j + 2]  # MPO offset by 1
        )

    return r_envs


def build_chain_left_envs(chain, chain_mpo, spine_chain_env):
    """Build left environments for all bath sites in a chain.

    The leftmost left env connects to the spine through spine_chain_env.

    spine_chain_env: (chi_bath, w_chain_0, chi_bath) — the environment
        from the spine side looking into this chain.

    Returns: list of Nb left envs. l_envs[j] is left of bath site j.
    """
    n_bath = len(chain)
    l_envs = [None] * n_bath

    # Leftmost bath site connects to impurity via spine_chain_env
    l_envs[0] = spine_chain_env

    for j in range(1, n_bath):
        l_envs[j] = update_chain_left_env(
            l_envs[j - 1], chain[j - 1], chain_mpo[j]  # MPO offset by 1
        )

    return l_envs


# ------------------------------------------------------------------ #
# Spine environments                                                   #
# ------------------------------------------------------------------ #


def build_spine_left_envs(ftps, ham, bath_tms):
    """Build left environments along the spine.

    spine_left_env[i] includes contributions from spine sites 0..i-1
    and their attached bath chains (via bath transfer matrices).

    Returns: list of n_channels left envs.
    """
    n_ch = ftps.n_channels
    spine_mpo = ham.spine_mpo

    # Trivial left boundary
    w_left = spine_mpo[0].shape[0]
    envs = [jnp.ones((1, w_left, 1))]

    for i in range(n_ch - 1):
        S = ftps.spine[i]
        W = spine_mpo[i]
        btm = bath_tms[i]

        if i == 0:
            # Left endpoint: S shape (d, chi_right, chi_bath)
            # Need to fold in bath TM and update spine env
            # L'[r,w',R] = L[l,w,L] * S[p,r,b] * W[w,p,x,w'] * btm[b,B] * S*[x,R,B]
            # With L = (1,w0,1) trivial:
            new_env = jnp.einsum(
                "lwL,prb,wpxv,bB,xRB->rvR",
                envs[-1], S, W, btm, jnp.conj(S),
            )
        else:
            # Interior: S shape (chi_left, d, chi_right, chi_bath)
            new_env = jnp.einsum(
                "lwL,lprb,wpxv,bB,LxRB->rvR",
                envs[-1], S, W, btm, jnp.conj(S),
            )
        envs.append(new_env)

    return envs


def build_spine_right_envs(ftps, ham, bath_tms):
    """Build right environments along the spine.

    Similar to left envs but from the right side.
    """
    n_ch = ftps.n_channels
    spine_mpo = ham.spine_mpo

    w_right = spine_mpo[-1].shape[3]
    envs = [None] * n_ch
    envs[n_ch - 1] = jnp.ones((1, w_right, 1))

    for i in range(n_ch - 2, -1, -1):
        S = ftps.spine[i + 1]
        W = spine_mpo[i + 1]
        btm = bath_tms[i + 1]

        if i + 1 == n_ch - 1:
            # Right endpoint: S shape (chi_left, d, chi_bath)
            new_env = jnp.einsum(
                "rwR,lpb,wpxv,bB,RxB->lvL",
                envs[i + 1], S, W, btm, jnp.conj(S),
            )
        else:
            # Interior: S shape (chi_left, d, chi_right, chi_bath)
            new_env = jnp.einsum(
                "rwR,lprb,wpxv,bB,LxRB->lvL",
                envs[i + 1], S, W, btm, jnp.conj(S),
            )
        envs[i] = new_env

    return envs


# ------------------------------------------------------------------ #
# Effective Hamiltonian matvecs                                        #
# ------------------------------------------------------------------ #


def chain_site_matvec(B_flat, B_shape, L_env, W, R_env):
    """Apply effective Hamiltonian to a bath site tensor.

    Standard 1-site: L[a,b,c] B[a,p,d] W[b,p,x,e] R[d,e,f] -> [c,x,f]
    """
    B = B_flat.reshape(B_shape)
    result = jnp.einsum("abc,apd,bpxe,def->cxf", L_env, B, W, R_env)
    return result.ravel()


def spine_site_matvec(S_flat, S_shape, L_spine, W_spine, R_spine, bath_tm):
    """Apply effective Hamiltonian to a spine (impurity) site tensor.

    For interior spine site with shape (chi_l, d, chi_r, chi_bath):
    Contract spine envs + spine MPO + bath transfer matrix.

    H_eff |S> = L[a,b,c] * S[a,p,d,g] * W[b,p,x,e] * R[d,e,f] * btm[g,h]
    -> result[c,x,f,h]
    """
    S = S_flat.reshape(S_shape)

    if S.ndim == 4:
        # Interior: (chi_l, d, chi_r, chi_bath)
        result = jnp.einsum(
            "abc,apdg,bpxe,def,gh->cxfh",
            L_spine, S, W_spine, R_spine, bath_tm,
        )
    elif S.ndim == 3 and S_shape[0] == 2:
        # Left endpoint: (d, chi_r, chi_bath)
        result = jnp.einsum(
            "abc,pdg,bpxe,def,gh->xfh",
            L_spine, S, W_spine, R_spine, bath_tm,
        )
    else:
        # Right endpoint: (chi_l, d, chi_bath)
        result = jnp.einsum(
            "abc,apg,bpxe,def,gh->cxh",
            L_spine, S, W_spine, R_spine, bath_tm,
        )

    return result.ravel()


def bond_matvec(C_flat, C_shape, L_env, R_env):
    """Apply bond effective Hamiltonian for backward evolution.

    L[a,b,c] C[a,d] R[d,b,e] -> [c,e]
    """
    C = C_flat.reshape(C_shape)
    result = jnp.einsum("abc,ad,dbe->ce", L_env, C, R_env)
    return result.ravel()
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_fork_env.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add ftn/fork_env.py tests/test_fork_env.py
git commit -m "feat: fork environment building with chain and spine contractions"
```

---

## Chunk 2: CBE and Sweeps

### Task 4: RSVD and Controlled Bond Expansion

**Files:**
- Create: `ftn/cbe.py`
- Create: `tests/test_cbe.py`

Two components:

**`rsvd()`** — Halko-Martinsson-Tropp randomized SVD. Finds top-k singular triplets at O(mnk) cost:
1. Sketch: Y = A @ Ω (Gaussian Ω with k+p columns)
2. Orthogonalize: Q, _ = QR(Y)
3. Project: B = Q† @ A (small matrix)
4. Exact SVD: U_B, s, V† = SVD(B)
5. Lift: U = Q @ U_B
6. Truncate to k

**`expand_bond()`** — Corrected CBE (McCulloch & Osborne, arXiv:2403.00562). Uses `rsvd` on the projected 2-site Hamiltonian image (I - AA†)H₂ₛ to find k expansion vectors orthogonal to A's column space.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_cbe.py
"""Tests for Randomized SVD and Controlled Bond Expansion."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ftn.cbe import rsvd, expand_bond


class TestRSVD:
    def test_recovers_rank_k_matrix(self):
        """RSVD should exactly recover a rank-k matrix."""
        rng = np.random.default_rng(42)
        m, n, k = 50, 30, 5
        A_low = rng.standard_normal((m, k)) @ rng.standard_normal((k, n))
        U, s, Vt = rsvd(jnp.array(A_low), k=k, seed=0)
        reconstructed = (U * s[None, :]) @ Vt
        np.testing.assert_allclose(np.array(reconstructed), A_low, atol=1e-10)

    def test_top_singular_values(self):
        """RSVD singular values should match numpy's top-k."""
        rng = np.random.default_rng(42)
        m, n = 40, 30
        A = rng.standard_normal((m, n))
        k = 8
        _, s_r, _ = rsvd(jnp.array(A), k=k, seed=0)
        s_exact = np.linalg.svd(A, compute_uv=False)[:k]
        np.testing.assert_allclose(np.sort(np.array(s_r))[::-1],
                                   np.sort(s_exact)[::-1], atol=1e-8)

    def test_output_shapes(self):
        m, n, k = 20, 15, 5
        A = jnp.ones((m, n))
        U, s, Vt = rsvd(A, k=k, seed=0)
        assert U.shape == (m, k)
        assert s.shape == (k,)
        assert Vt.shape == (k, n)

    def test_orthonormal_U(self):
        """Left singular vectors should be orthonormal."""
        rng = np.random.default_rng(42)
        A = jnp.array(rng.standard_normal((30, 20)))
        U, _, _ = rsvd(A, k=5, seed=0)
        np.testing.assert_allclose(np.array(U.T @ U), np.eye(5), atol=1e-12)


class TestExpandBond:
    def test_bond_dimension_grows(self):
        """After expansion, bond dim should increase by k."""
        rng = np.random.default_rng(42)
        A = jnp.array(rng.standard_normal((8, 2, 8)))
        k = 4

        def dummy_matvec_2site(v):
            return v * 0.5

        A_expanded = expand_bond(A, dummy_matvec_2site, k=k, direction="right", seed=0)
        assert A_expanded.shape == (8, 2, 12)

    def test_left_expansion(self):
        rng = np.random.default_rng(42)
        A = jnp.array(rng.standard_normal((8, 2, 8)))

        def dummy_matvec_2site(v):
            return v * 0.5

        A_expanded = expand_bond(A, dummy_matvec_2site, k=3, direction="left", seed=0)
        assert A_expanded.shape == (11, 2, 8)

    def test_expansion_orthogonal_to_original(self):
        """New columns should be orthogonal to original column space."""
        rng = np.random.default_rng(42)
        A = jnp.array(rng.standard_normal((6, 2, 4)))
        k = 2

        def matvec_2site(v):
            return v

        A_exp = expand_bond(A, matvec_2site, k=k, direction="right", seed=0)
        A_mat = A.reshape(12, 4)
        new_cols = A_exp.reshape(12, 6)[:, 4:]
        overlap = A_mat.conj().T @ new_cols
        np.testing.assert_allclose(np.array(jnp.abs(overlap)), 0.0, atol=1e-10)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_cbe.py -v`
Expected: FAIL

- [ ] **Step 3: Implement RSVD + CBE**

```python
# ftn/cbe.py
"""Randomized SVD and Controlled Bond Expansion (CBE).

RSVD: Halko-Martinsson-Tropp algorithm for top-k singular triplets
at O(mnk) cost. Supports both explicit matrices and matvec callables.

CBE: Corrected bond expansion from McCulloch & Osborne (arXiv:2403.00562).
Uses RSVD on (I - AA†) H_2site to find k expansion vectors orthogonal to
A's column space, enabling bond growth in 1-site DMRG/TDVP at O(dwkD²).
"""
from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp


def rsvd(
    A_or_matvec,
    k: int,
    seed: int = 0,
    p: int = 10,
    n_cols: int | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Randomized SVD: find top-k singular triplets.

    Algorithm (Halko-Martinsson-Tropp):
      1. Y = A @ Ω           (sketch, Ω is n×(k+p) Gaussian)
      2. Q, _ = QR(Y)        (orthonormal range basis)
      3. B = Q† @ A           (project to small matrix)
      4. U_B, s, V† = SVD(B)  (exact SVD of (k+p)×n)
      5. U = Q @ U_B          (lift left singular vectors)
      6. Truncate to k

    Args:
        A_or_matvec: (m, n) array, or callable(x) -> A @ x.
        k: Number of singular triplets.
        seed: Random seed.
        p: Oversampling (use k+p sketch columns).
        n_cols: Required if A_or_matvec is callable.

    Returns:
        (U, s, Vt): U is (m, k), s is (k,), Vt is (k, n).
    """
    key = jax.random.PRNGKey(seed)
    is_matvec = callable(A_or_matvec) and not isinstance(A_or_matvec, jnp.ndarray)

    if is_matvec:
        assert n_cols is not None
        n = n_cols
        matvec = A_or_matvec
    else:
        A = jnp.asarray(A_or_matvec)
        _, n = A.shape

    # Step 1: sketch
    Omega = jax.random.normal(key, (n, k + p))
    Y = matvec(Omega) if is_matvec else A @ Omega  # (m, k+p)

    # Step 2: QR
    Q, _ = jnp.linalg.qr(Y)  # (m, k+p)

    # Step 3: project
    if is_matvec:
        # Need A^T @ Q for B = Q^H @ A. Apply matvec column-by-column
        # is expensive; use the identity B = Q^H @ A ≈ Q^H @ Y @ pinv(Omega)
        # when A is only available via matvec.
        # For better accuracy: B[i,:] via adjoint matvec, or just
        # pass the explicit matrix when possible.
        R_proj = jnp.linalg.lstsq(Omega, Q, rcond=None)[0]  # (n, k+p)
        # B ≈ Q^H Y inv(Omega^T Omega) Omega^T ... use pseudoinverse approach
        B = (Q.conj().T @ Y) @ jnp.linalg.pinv(Omega.T @ Omega) @ Omega.T
    else:
        B = Q.conj().T @ A  # (k+p, n)

    # Step 4: exact SVD of small matrix
    U_B, s_full, Vt_full = jnp.linalg.svd(B, full_matrices=False)

    # Step 5: lift
    U_full = Q @ U_B  # (m, k+p)

    # Step 6: truncate
    return U_full[:, :k], s_full[:k], Vt_full[:k, :]


def expand_bond(
    A: jnp.ndarray,
    matvec_2site: Callable[[jnp.ndarray], jnp.ndarray],
    k: int,
    direction: str = "right",
    seed: int = 0,
    p: int = 5,
) -> jnp.ndarray:
    """Expand bond dimension by k using corrected CBE with RSVD.

    For direction="right": expands chi_r → chi_r + k.
    For direction="left": expands chi_l → chi_l + k.

    Algorithm (McCulloch & Osborne, arXiv:2403.00562):
      1. Sketch: Y = H_2site @ (A ⊗ Ω)  (random right/left vectors)
      2. Project: Y_perp = (I - AA†) Y
      3. RSVD on Y_perp → top-k orthonormal expansion vectors U
      4. Expand: A_new = [A | U * scale]

    Args:
        A: Site tensor (chi_l, d, chi_r).
        matvec_2site: Applies 2-site effective Hamiltonian (flattened in/out).
        k: Number of expansion vectors.
        direction: "right" or "left".
        seed: Random seed.
        p: RSVD oversampling.

    Returns:
        Expanded tensor with bond dimension increased by k.
    """
    chi_l, d, chi_r = A.shape
    key = jax.random.PRNGKey(seed)

    if direction == "right":
        A_mat = A.reshape(chi_l * d, chi_r)

        # Build sketched image: Y = H_2site(A ⊗ Ω) projected to left indices
        total_k = k + p
        Omega = jax.random.normal(key, (d * chi_r, total_k))
        Y_cols = []
        for col in range(total_k):
            omega = Omega[:, col].reshape(d, chi_r)
            theta = jnp.einsum("abc,dc->abdc", A, omega).reshape(-1)
            Htheta = matvec_2site(theta).reshape(chi_l * d, d * chi_r)
            Y_cols.append(Htheta @ Omega[:, col])
        Y = jnp.stack(Y_cols, axis=1)  # (chi_l*d, total_k)

        # Project out A's column space
        Y_perp = Y - A_mat @ (A_mat.conj().T @ Y)

        # RSVD on Y_perp to get top-k orthonormal vectors
        Q, _ = jnp.linalg.qr(Y_perp)
        # Refine: small SVD for proper ranking
        B = Q.conj().T @ Y_perp
        U_B, s_B, _ = jnp.linalg.svd(B, full_matrices=False)
        U = (Q @ U_B)[:, :k]  # (chi_l*d, k) orthonormal

        # Scale new columns by singular values (small initial weight)
        scale = s_B[:k] / (jnp.max(s_B[:k]) + 1e-15) * 0.01 * jnp.linalg.norm(A_mat)
        A_expanded = jnp.concatenate([A_mat, U * scale[None, :]], axis=1)
        return A_expanded.reshape(chi_l, d, chi_r + k)

    elif direction == "left":
        A_mat = A.reshape(chi_l, d * chi_r)

        total_k = k + p
        Omega = jax.random.normal(key, (chi_l * d, total_k))
        Y_cols = []
        for col in range(total_k):
            omega = Omega[:, col].reshape(chi_l, d)
            theta = jnp.einsum("ab,cde->acbde", omega, A)
            theta = theta.reshape(chi_l, d, d, chi_r).reshape(-1)
            Htheta = matvec_2site(theta).reshape(chi_l * d, d * chi_r)
            Y_cols.append(Htheta.T @ Omega[:, col])
        Y = jnp.stack(Y_cols, axis=1)  # (d*chi_r, total_k)

        Y_perp = Y - A_mat.T @ (A_mat.conj() @ Y)

        Q, _ = jnp.linalg.qr(Y_perp)
        B = Q.conj().T @ Y_perp
        U_B, s_B, _ = jnp.linalg.svd(B, full_matrices=False)
        U = (Q @ U_B)[:, :k]

        scale = s_B[:k] / (jnp.max(s_B[:k]) + 1e-15) * 0.01 * jnp.linalg.norm(A_mat)
        A_expanded = jnp.concatenate([A_mat, (U * scale[None, :]).T], axis=0)
        return A_expanded.reshape(chi_l + k, d, chi_r)

    else:
        raise ValueError(f"direction must be 'right' or 'left', got {direction!r}")
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_cbe.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add ftn/cbe.py tests/test_cbe.py
git commit -m "feat: RSVD and controlled bond expansion for 1-site DMRG/TDVP"
```

---

### Task 5: Fork DMRG

**Files:**
- Create: `ftn/fork_dmrg.py`
- Create: `tests/test_fork_dmrg.py`

1-site DMRG with CBE on the fork geometry. Sweeps depth-first: along each bath chain toward the impurity, then along the spine, then back out.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_fork_dmrg.py
"""Tests for fork DMRG."""
import numpy as np
import pytest
from ftn.ftps import FTPS
from ftn.fork_hamiltonian import ForkHamiltonian
from ftn.fork_dmrg import fork_dmrg, ForkDMRGConfig


class TestForkDMRG:
    def test_noninteracting_energy_single_orbital(self):
        """U=0 single-orbital: fork DMRG should match exact energy."""
        n_bath = 3
        epsilons = np.array([-0.5, 0.0, 0.5])
        hoppings = np.array([0.3, 0.3, 0.3])
        epsilon_0 = 0.0

        H = ForkHamiltonian.build(
            n_orbitals=1, n_bath=n_bath,
            epsilon_0=epsilon_0, U=0.0, J=0.0,
            epsilons=epsilons, hoppings=hoppings,
        )
        ftps = FTPS.random(n_orbitals=1, n_bath=n_bath,
                           chi_spine=4, chi_bath=8, seed=42)

        config = ForkDMRGConfig(max_bond_dim=16, num_sweeps=10, convergence_tol=1e-8)
        result = fork_dmrg(ftps, H, config)

        # Exact: 2 * sum of negative single-particle eigenvalues
        h_sp = np.diag(list(epsilons) + [epsilon_0])
        for i in range(n_bath):
            h_sp[i + 1, 0] = hoppings[i]  # bath sites 1..Nb, imp at 0
            h_sp[0, i + 1] = hoppings[i]
        eigvals = np.linalg.eigvalsh(h_sp)
        exact_energy = 2.0 * np.sum(eigvals[eigvals < 0])

        np.testing.assert_allclose(result.energy, exact_energy, atol=1e-4)

    def test_energy_decreases_with_sweeps(self):
        """Energy should decrease (or stay constant) across sweeps."""
        H = ForkHamiltonian.build(
            n_orbitals=1, n_bath=3,
            epsilon_0=-1.0, U=2.0, J=0.0,
            epsilons=np.array([-0.5, 0.0, 0.5]),
            hoppings=np.array([0.2, 0.2, 0.2]),
        )
        ftps = FTPS.random(n_orbitals=1, n_bath=3,
                           chi_spine=4, chi_bath=8, seed=42)
        config = ForkDMRGConfig(max_bond_dim=16, num_sweeps=5)
        result = fork_dmrg(ftps, H, config)

        for i in range(1, len(result.energies)):
            assert result.energies[i] <= result.energies[i - 1] + 1e-10
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_fork_dmrg.py -v`
Expected: FAIL

- [ ] **Step 3: Implement fork DMRG**

The full implementation is substantial. The key structure:

```python
# ftn/fork_dmrg.py
"""1-site DMRG with Controlled Bond Expansion on the fork tensor network."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from tenax import krylov_expm

from ftn.ftps import FTPS
from ftn.fork_hamiltonian import ForkHamiltonian
from ftn.fork_env import (
    build_bath_transfer_matrices,
    build_chain_left_envs,
    build_chain_right_envs,
    build_spine_left_envs,
    build_spine_right_envs,
    chain_site_matvec,
    spine_site_matvec,
    bond_matvec,
)
from ftn.cbe import expand_bond


@dataclass
class ForkDMRGConfig:
    max_bond_dim: int = 64
    num_sweeps: int = 10
    convergence_tol: float = 1e-8
    lanczos_max_iter: int = 30
    lanczos_tol: float = 1e-12
    cbe_k_ratio: float = 0.1
    verbose: bool = False


class ForkDMRGResult(NamedTuple):
    energy: float
    energies: list[float]
    ftps: FTPS
    converged: bool


def _lanczos_ground(matvec, v0, max_iter=30, tol=1e-12):
    """Find ground state via Lanczos. Returns (energy, eigenvector)."""
    # Reuse Tenax's krylov infrastructure pattern
    norm_v = jnp.linalg.norm(v0)
    if norm_v < 1e-15:
        return 0.0, v0
    v = v0 / norm_v

    basis = [v]
    alphas = []
    betas = [0.0]

    for step in range(max_iter):
        w = matvec(v)
        alpha = jnp.dot(v.conj(), w).real
        alphas.append(float(alpha))
        w = w - alpha * v
        if step > 0:
            w = w - betas[-1] * basis[-2]
        beta = float(jnp.linalg.norm(w))
        betas.append(beta)
        if beta < tol:
            break
        v = w / beta
        basis.append(v)

    n = len(alphas)
    if n == 0:
        return 0.0, v0

    T = jnp.diag(jnp.array(alphas))
    if n > 1:
        off = jnp.array(betas[1:n])
        T = T + jnp.diag(off, 1) + jnp.diag(off, -1)
    eigvals, eigvecs = jnp.linalg.eigh(T)
    idx = jnp.argmin(eigvals)
    energy = float(eigvals[idx])
    coefs = eigvecs[:, idx]

    basis_arr = jnp.stack(basis[:n], axis=0)
    gs = jnp.tensordot(coefs, basis_arr, axes=1)
    gs = gs / jnp.linalg.norm(gs)
    return energy, gs


def fork_dmrg(ftps: FTPS, ham: ForkHamiltonian, config: ForkDMRGConfig) -> ForkDMRGResult:
    """Run 1-site DMRG with CBE on the fork tensor network.

    Sweep order: for each sweep, traverse the tree depth-first
    (along each chain, then along spine).
    """
    n_ch = ftps.n_channels
    n_bath = ftps.n_bath
    energies = []

    # Deep copy
    spine = [jnp.array(s) for s in ftps.spine]
    chains = [[jnp.array(b) for b in c] for c in ftps.chains]

    for sweep in range(config.num_sweeps):
        # Build bath transfer matrices and spine environments
        ftps_current = FTPS(ftps.n_orbitals, ftps.n_bath, spine, chains)
        bath_tms = build_bath_transfer_matrices(ftps_current)
        spine_l_envs = build_spine_left_envs(ftps_current, ham, bath_tms)
        spine_r_envs = build_spine_right_envs(ftps_current, ham, bath_tms)

        sweep_energy = 0.0

        # --- Forward sweep: chains inward + spine left-to-right ---
        for alpha in range(n_ch):
            chain_mpo = ham.chain_mpos[alpha]

            # Build chain environments
            # The left env for bath site 0 comes from the spine
            # TODO: compute spine-chain connection environment
            chi_bath = chains[alpha][0].shape[0]
            w_chain_0 = chain_mpo[1].shape[0]  # MPO bond at bath site 0
            spine_chain_env = jnp.ones((chi_bath, w_chain_0, chi_bath))

            r_envs = build_chain_right_envs(chains[alpha], chain_mpo)
            l_envs = build_chain_left_envs(chains[alpha], chain_mpo, spine_chain_env)

            # Sweep bath chain inward (from end to impurity)
            for j in range(n_bath - 1, -1, -1):
                B = chains[alpha][j]
                W = chain_mpo[j + 1]  # offset: impurity at 0 in chain MPO
                L_env = l_envs[j]
                R_env = r_envs[j]

                def mv(v, _s=B.shape, _L=L_env, _W=W, _R=R_env):
                    return chain_site_matvec(v, _s, _L, _W, _R)

                energy, gs = _lanczos_ground(mv, B.ravel(), config.lanczos_max_iter, config.lanczos_tol)
                chains[alpha][j] = gs.reshape(B.shape)
                sweep_energy = energy

                # Update environments for next site
                if j > 0:
                    l_envs[j] = update_chain_left_env(l_envs[j-1] if j > 0 else spine_chain_env,
                                                       chains[alpha][j-1], chain_mpo[j])

            # TODO: sweep spine site alpha

        energies.append(sweep_energy)

        if config.verbose:
            print(f"Sweep {sweep+1}/{config.num_sweeps}: E = {sweep_energy:.10f}")

        # Check convergence
        if len(energies) > 1 and abs(energies[-1] - energies[-2]) < config.convergence_tol:
            result_ftps = FTPS(ftps.n_orbitals, n_bath, spine, chains)
            return ForkDMRGResult(sweep_energy, energies, result_ftps, True)

    result_ftps = FTPS(ftps.n_orbitals, n_bath, spine, chains)
    return ForkDMRGResult(energies[-1], energies, result_ftps, False)
```

Note: This is a scaffold. The full implementation requires:
- Proper spine-chain environment connection
- CBE at each bond during sweep
- QR/SVD for canonical form updates
- Reverse sweep direction

The implementer should fill in the TODO sections following the environment building patterns from `fork_env.py`.

- [ ] **Step 4: Run tests, iterate until passing**

Run: `.venv/bin/python -m pytest tests/test_fork_dmrg.py -v`

- [ ] **Step 5: Commit**

```bash
git add ftn/fork_dmrg.py tests/test_fork_dmrg.py
git commit -m "feat: 1-site fork DMRG with CBE"
```

---

### Task 6: Fork TDVP

**Files:**
- Create: `ftn/fork_tdvp.py`
- Create: `tests/test_fork_tdvp.py`

1-site TDVP with CBE on the fork. Same sweep structure as fork DMRG but with time evolution (Krylov expm) instead of eigenvalue optimization. Uses `tenax.krylov_expm` for the site and bond evolutions.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_fork_tdvp.py
"""Tests for fork TDVP."""
import numpy as np
import pytest
from ftn.ftps import FTPS
from ftn.fork_hamiltonian import ForkHamiltonian
from ftn.fork_dmrg import fork_dmrg, ForkDMRGConfig
from ftn.fork_tdvp import fork_tdvp_step, ForkTDVPConfig


class TestForkTDVP:
    def test_energy_conservation_real_time(self):
        """Real-time TDVP should conserve energy."""
        H = ForkHamiltonian.build(
            n_orbitals=1, n_bath=3,
            epsilon_0=0.0, U=0.0, J=0.0,
            epsilons=np.array([-0.5, 0.0, 0.5]),
            hoppings=np.array([0.2, 0.2, 0.2]),
        )
        ftps0 = FTPS.random(n_orbitals=1, n_bath=3, chi_spine=4, chi_bath=8, seed=42)
        dmrg_cfg = ForkDMRGConfig(max_bond_dim=16, num_sweeps=10)
        dmrg_result = fork_dmrg(ftps0, H, dmrg_cfg)
        E0 = dmrg_result.energy
        ftps = dmrg_result.ftps

        tdvp_cfg = ForkTDVPConfig(dt=0.05, max_bond_dim=16)
        ftps_evolved = ftps
        for _ in range(5):
            ftps_evolved = fork_tdvp_step(ftps_evolved, H, tdvp_cfg)

        # Energy should be conserved
        # (measure energy via another DMRG sweep with 0 optimization)
        # For simplicity, just check norm is preserved
        np.testing.assert_allclose(ftps_evolved.norm(), ftps.norm(), atol=1e-4)

    def test_complex_time_runs(self):
        """Complex-time TDVP should run without error."""
        H = ForkHamiltonian.build(
            n_orbitals=1, n_bath=2,
            epsilon_0=0.0, U=2.0, J=0.0,
            epsilons=np.array([-0.5, 0.5]),
            hoppings=np.array([0.3, 0.3]),
        )
        ftps = FTPS.random(n_orbitals=1, n_bath=2, chi_spine=4, chi_bath=4, seed=42)
        dmrg_cfg = ForkDMRGConfig(max_bond_dim=8, num_sweeps=8)
        ftps = fork_dmrg(ftps, H, dmrg_cfg).ftps

        tdvp_cfg = ForkTDVPConfig(dt=0.1, complex_angle=0.3, max_bond_dim=8)
        ftps_evolved = fork_tdvp_step(ftps, H, tdvp_cfg)
        assert ftps_evolved.n_orbitals == ftps.n_orbitals
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_fork_tdvp.py -v`
Expected: FAIL

- [ ] **Step 3: Implement fork TDVP**

```python
# ftn/fork_tdvp.py
"""1-site TDVP with CBE on the fork tensor network."""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from tenax import krylov_expm

from ftn.ftps import FTPS
from ftn.fork_hamiltonian import ForkHamiltonian
from ftn.fork_env import (
    build_bath_transfer_matrices,
    build_chain_left_envs,
    build_chain_right_envs,
    build_spine_left_envs,
    build_spine_right_envs,
    chain_site_matvec,
    spine_site_matvec,
    bond_matvec,
    update_chain_left_env,
    update_chain_right_env,
)
from ftn.cbe import expand_bond


@dataclass
class ForkTDVPConfig:
    dt: float = 0.05
    complex_angle: float = 0.0
    max_bond_dim: int = 64
    krylov_dim: int = 20
    krylov_tol: float = 1e-12
    cbe_k_ratio: float = 0.1


def fork_tdvp_step(ftps: FTPS, ham: ForkHamiltonian, config: ForkTDVPConfig) -> FTPS:
    """Perform one TDVP sweep on the fork tensor network.

    Same sweep structure as fork_dmrg but with Krylov time evolution.
    Forward sweep: evolve each site by dt/2.
    Reverse sweep: evolve each site by dt/2.
    """
    dz = np.exp(-1j * config.complex_angle) * config.dt
    dt_half = -1j * dz / 2

    n_ch = ftps.n_channels
    n_bath = ftps.n_bath

    spine = [jnp.array(s, dtype=jnp.complex128) for s in ftps.spine]
    chains = [[jnp.array(b, dtype=jnp.complex128) for b in c] for c in ftps.chains]

    # Build environments
    ftps_cur = FTPS(ftps.n_orbitals, n_bath, spine, chains)
    bath_tms = build_bath_transfer_matrices(ftps_cur)
    spine_l = build_spine_left_envs(ftps_cur, ham, bath_tms)
    spine_r = build_spine_right_envs(ftps_cur, ham, bath_tms)

    # --- Forward sweep ---
    for alpha in range(n_ch):
        chain_mpo = ham.chain_mpos[alpha]
        chi_bath = chains[alpha][0].shape[0]
        w0 = chain_mpo[1].shape[0]
        spine_env = jnp.ones((chi_bath, w0, chi_bath))  # TODO: proper spine-chain env

        r_envs = build_chain_right_envs(chains[alpha], chain_mpo)
        l_envs = build_chain_left_envs(chains[alpha], chain_mpo, spine_env)

        for j in range(n_bath):
            B = chains[alpha][j]
            W = chain_mpo[j + 1]
            L_env = l_envs[j]
            R_env = r_envs[j]

            def mv(v, _s=B.shape, _L=L_env, _W=W, _R=R_env):
                return chain_site_matvec(v, _s, _L, _W, _R)

            B_evolved = krylov_expm(mv, B.ravel(), dt_half, config.krylov_dim, config.krylov_tol)
            chains[alpha][j] = B_evolved.reshape(B.shape)

            # QR + back-evolve bond + absorb (standard 1-site TDVP pattern)
            # ... (same pattern as Tenax TDVP internals)

    # --- Reverse sweep ---
    # ... (mirror of forward sweep)

    return FTPS(ftps.n_orbitals, n_bath, spine, chains)
```

Note: This is a scaffold. The implementer needs to complete the QR/bond-evolution/absorption steps following the standard 1-site TDVP pattern (as in Tenax's `_tdvp_step_1site`), and handle the spine sites.

- [ ] **Step 4: Run tests, iterate until passing**

Run: `.venv/bin/python -m pytest tests/test_fork_tdvp.py -v`

- [ ] **Step 5: Commit**

```bash
git add ftn/fork_tdvp.py tests/test_fork_tdvp.py
git commit -m "feat: 1-site fork TDVP with CBE and complex-time support"
```

---

## Post-Implementation

After all tasks pass, validate with:
1. Single-orbital U=0: fork DMRG energy matches MPS DMRG energy
2. Single-orbital U>0: fork DMRG energy matches MPS DMRG energy
3. Two-orbital U=0: compare to exact single-particle spectrum
4. Two-orbital U>0: compare fork-TDVP spectral function to ED (small bath)

The existing `ftn/esprit.py`, `ftn/bath.py`, and `ftn/greens_function.py` can be reused with minimal modification — only the TDVP step needs to call `fork_tdvp_step` instead of `tenax.tdvp_step`, and the overlap needs `ftps.overlap(other)` instead of `mps_overlap`.

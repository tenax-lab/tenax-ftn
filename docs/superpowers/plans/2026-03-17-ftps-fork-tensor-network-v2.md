# FTPS Fork Tensor Network Implementation Plan (v2)

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the Fork Tensor Product State (FTPS) with 1-site DMRG+CBE and 1-site TDVP+CBE for multi-orbital Anderson Impurity Models.

**Architecture:** The FTPS is a tree tensor network: 2M impurity sites form a spine, each with a bath chain. The Hamiltonian decomposes into per-chain MPOs (bath + star hopping) and a spine MPO (Kanamori). At bath sites, only the chain MPO contributes. At impurity sites, both spine and chain MPOs contribute via separate passes (additive cost). CBE uses `tenax.expand_bond` for bond growth in 1-site sweeps.

**Tech Stack:** Python 3.13, JAX, Tenax 0.2.0 (krylov_expm, expand_bond, rsvd, AutoMPO), NumPy

**References:**
- Bauernfeind et al., Phys. Rev. X 7, 031013 (2017) — FTPS geometry
- McCulloch & Osborne, arXiv:2403.00562 — Corrected CBE

---

## File Structure

```
ftn/
├── ftps.py              # FTPS dataclass + norm + overlap
├── fork_hamiltonian.py  # Chain MPOs + Kanamori spine MPO
├── fork_env.py          # Environment building + matvecs (Option B: two-pass)
├── fork_dmrg.py         # 1-site DMRG + CBE on fork
├── fork_tdvp.py         # 1-site TDVP + CBE on fork
tests/
├── test_ftps.py
├── test_fork_hamiltonian.py
├── test_fork_env.py
├── test_fork_dmrg.py
├── test_fork_tdvp.py
```

## Conventions

**Tenax Tensor objects throughout.** All tensors (spine, bath, MPO, environments) are `DenseTensor` or `SymmetricTensor` with named labels. This gives us:
- Label-based `tenax.qr(tensor, left_labels, right_labels)` for arbitrary leg groupings (including rank-4 impurity tensors)
- Block-sparse operations for free when using `SymmetricTensor` with U(1) symmetry
- Compatibility with `tenax.expand_bond`, `tenax.contract`, `tenax.svd`

**The FTPS is a `TensorNetwork`** with tree topology — not a custom dataclass. Nodes are identified by `("imp", α)` for spine sites and `("bath", α, j)` for bath sites. The fork is constructed by `add_node` + `connect`.

**Label conventions:**
- Bath site: legs `(f"chain_{α}_l{j}", f"p_{α}_{j}", f"chain_{α}_l{j+1}")`
- Interior spine: legs `(f"spine_l{i}", f"p_imp_{i}", f"spine_l{i+1}", f"chain_{i}_l0")`
- Left spine endpoint: legs `(f"p_imp_0", f"spine_l1", f"chain_0_l0")`
- Right spine endpoint: legs `(f"spine_l{2M-1}", f"p_imp_{2M-1}", f"chain_{2M-1}_l0")`

**MPO labels:** Each chain MPO and spine MPO is also a `TensorNetwork` (or list of `Tensor`), following Tenax's `(w_l, d_ket, d_bra, w_r)` convention.

**Environment labels:** `(env_ket, env_mpo, env_bra)` — same pattern as Tenax DMRG internals.

**QR at rank-4 impurity** uses Tenax natively:
```python
# Move center from bath into spine-right:
Q, R = tenax.qr(S, left_labels=["spine_l", "p_imp", "chain_l0"],
                   right_labels=["spine_r"])
# Q is isometric on (spine_l, p_imp, chain_l0) legs; R goes into next spine tensor

# Move center from spine into bath:
Q, R = tenax.qr(S, left_labels=["spine_l", "p_imp", "spine_r"],
                   right_labels=["chain_l0"])
# Q is spine-isometric; R goes into chain[0]
```

**Sweep order** (depth-first tree traversal):
```
Forward: chain[0] inward → imp[0] → chain[1] inward → imp[1] → ... → chain[2M-1] inward
Reverse: chain[2M-1] outward → imp[2M-2] → ... → chain[0] outward
```

## Canonical Form on the Fork

On a tree (no loops), the orthogonality center is a single site where all other tensors are isometric *toward* that site along the unique tree path. For the fork:

```
    imp[0] — imp[1] — imp[2] — imp[3]
      |        |        |        |
    chain0   chain1   chain2   chain3
```

If the center is at bath site j in chain α:
- Bath sites in chain α with index > j: right-canonical (isometric toward j)
- Bath sites in chain α with index < j: left-canonical (isometric toward j)
- Impurity α: isometric from `(χ_left, d, χ_right)` → `χ_bath` (spine legs out, bath leg toward center)
- Spine sites left of α: isometric left→right (toward α)
- Spine sites right of α: isometric right→left (toward α)
- All other chains: fully contracted (their bath TMs are scalars when canonical)

If the center is at spine site i:
- Bath chain i: all sites isometric toward impurity i
- Spine sites left of i: isometric left→right
- Spine sites right of i: isometric right→left
- Other chains: fully contracted

**QR moves at the rank-4 branching tensor:**

Moving the center across a bond requires QR. For rank-4 impurity tensors, `tenax.qr` handles the leg grouping directly via labels — no manual transpose/reshape:

```python
# Move center from bath → spine right (isometric on spine_l, phys, bath):
Q, R = tenax.qr(S, left_labels=["spine_l", "p_imp", "chain_l0"],
                   right_labels=["spine_r"],
                   new_bond_label="spine_r_new")
# Absorb R into spine[i+1] via tenax.contract

# Move center from spine → bath (isometric on spine_l, phys, spine_r):
Q, R = tenax.qr(S, left_labels=["spine_l", "p_imp", "spine_r"],
                   right_labels=["chain_l0"],
                   new_bond_label="chain_l0_new")
# Absorb R into chain[α][0] via tenax.contract
```

This works identically for `DenseTensor` (dense QR) and `SymmetricTensor` (block-sparse QR). Cost: O(χ³d) at the 2M impurity sites.

**When `compute_spine_chain_env` is valid:** This function traces over spine bonds through the impurity. It is valid when (a) the orthogonality center is in chain α being swept, and (b) the impurity tensor has been QR'd to be isometric on its spine legs. Under these conditions, tracing spine legs gives identity, and the chain-only contraction through the impurity is exact.

## Key Design: Two-Pass Impurity Matvec (Option B)

At the impurity site, both the spine MPO and chain MPO act on the same physical index `d`, but along different bond directions. Instead of fusing them (multiplicative cost), we compute two separate contractions and add:

```
H_eff |S⟩ = H_spine |S⟩ + H_chain |S⟩
```

**Pass 1 — Spine:** contracts L_spine, W_spine, R_spine; bath bond is identity
```python
# S shape: (χ_left, d, χ_right, χ_bath) for interior
r_spine = einsum("abc,apdg,bpxe,def->cxfg", L_spine, S, W_spine, R_spine)
```

**Pass 2 — Chain:** contracts W_chain_0 (impurity site of chain MPO) and R_bath (bath chain env); spine bonds are identity
```python
# W_chain_0[0,:,:,:] selects trivial left boundary of chain MPO
r_chain = einsum("apdg,pxw,gwh->axdh", S, W_chain_0[0,:,:,:], R_bath)
```

**Combined:** `result = r_spine + r_chain`

Cost: additive O(χ²w_spine d²) + O(χ²w_chain d²) instead of multiplicative O(χ⁴ w² d²).

---

## Task 1: FTPS Data Structure

**Files:**
- Create: `ftn/ftps.py`
- Create: `tests/test_ftps.py`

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
        ftps = FTPS.random(n_orbitals=2, n_bath=3, chi_spine=4, chi_bath=4, seed=0)
        assert ftps.n_orbitals == 2
        assert ftps.n_channels == 4
        assert len(ftps.spine) == 4
        assert len(ftps.chains) == 4
        assert all(len(c) == 3 for c in ftps.chains)

    def test_spine_shapes(self):
        ftps = FTPS.random(n_orbitals=2, n_bath=3, chi_spine=4, chi_bath=8, seed=0)
        assert ftps.spine[0].ndim == 3   # left endpoint: (d, χ_r, χ_bath)
        assert ftps.spine[1].ndim == 4   # interior: (χ_l, d, χ_r, χ_bath)
        assert ftps.spine[-1].ndim == 3  # right endpoint: (χ_l, d, χ_bath)

    def test_chain_shapes(self):
        ftps = FTPS.random(n_orbitals=1, n_bath=5, chi_spine=4, chi_bath=8, seed=0)
        for chain in ftps.chains:
            for tensor in chain:
                assert tensor.ndim == 3
                assert tensor.shape[1] == 2

    def test_total_sites(self):
        ftps = FTPS.random(n_orbitals=3, n_bath=10, chi_spine=4, chi_bath=4, seed=0)
        assert ftps.total_sites == 66  # 6*(10+1)


class TestFTPSNorm:
    def test_norm_positive(self):
        ftps = FTPS.random(n_orbitals=1, n_bath=3, chi_spine=4, chi_bath=4, seed=42)
        assert ftps.norm() > 0

    def test_normalize(self):
        ftps = FTPS.random(n_orbitals=1, n_bath=3, chi_spine=4, chi_bath=4, seed=42)
        ftps_n = ftps.normalized()
        np.testing.assert_allclose(ftps_n.norm(), 1.0, atol=1e-12)


class TestFTPSOverlap:
    def test_self_overlap_equals_norm_sq(self):
        ftps = FTPS.random(n_orbitals=1, n_bath=3, chi_spine=4, chi_bath=4, seed=42)
        np.testing.assert_allclose(ftps.overlap(ftps), ftps.norm()**2, atol=1e-12)

    def test_overlap_different_states(self):
        ftps1 = FTPS.random(n_orbitals=1, n_bath=2, chi_spine=4, chi_bath=4, seed=0)
        ftps2 = FTPS.random(n_orbitals=1, n_bath=2, chi_spine=4, chi_bath=4, seed=99)
        # Cauchy-Schwarz: |<a|b>|² ≤ <a|a><b|b>
        ov = abs(ftps1.overlap(ftps2))**2
        bound = ftps1.overlap(ftps1).real * ftps2.overlap(ftps2).real
        assert ov <= bound + 1e-10
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_ftps.py -v`

- [ ] **Step 3: Implement FTPS**

```python
# ftn/ftps.py
"""Fork Tensor Product State (FTPS) as a Tenax TensorNetwork.

The FTPS is a tree tensor network stored as a TensorNetwork with
node IDs ("imp", α) for spine sites and ("bath", α, j) for bath sites.
All tensors are Tenax DenseTensor (or SymmetricTensor) with named labels,
enabling label-based QR/SVD/contraction and block-sparse symmetry support.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from tenax import DenseTensor, TensorIndex, TensorNetwork, FlowDirection, U1Symmetry, contract


@dataclass
class FTPS:
    """Fork Tensor Product State for multi-orbital AIM.

    Attributes:
        n_orbitals: Number of orbitals M.
        n_bath: Number of bath sites per channel Nb.
        tn: TensorNetwork with tree topology.
    """
    n_orbitals: int
    n_bath: int
    tn: TensorNetwork

    @property
    def n_channels(self) -> int:
        return 2 * self.n_orbitals

    @property
    def total_sites(self) -> int:
        return self.n_channels * (self.n_bath + 1)

    def get_imp(self, alpha: int) -> DenseTensor:
        """Get impurity tensor for channel α."""
        return self.tn.get_tensor(("imp", alpha))

    def get_bath(self, alpha: int, j: int) -> DenseTensor:
        """Get bath tensor for channel α, site j."""
        return self.tn.get_tensor(("bath", alpha, j))

    @staticmethod
    def random(n_orbitals, n_bath, chi_spine=4, chi_bath=4, d=2, seed=0, dtype=jnp.float64):
        """Create a random FTPS as a TensorNetwork with tree topology."""
        n_ch = 2 * n_orbitals
        key = jax.random.PRNGKey(seed)
        sym = U1Symmetry()
        tn = TensorNetwork(name="FTPS")

        for i in range(n_ch):
            key, sk = jax.random.split(key)
            # Build labels and shapes depending on position
            labels = []
            shapes = []
            if i > 0:
                labels.append(f"spine_l{i}")
                shapes.append(chi_spine)
            labels.append(f"p_imp_{i}")
            shapes.append(d)
            if i < n_ch - 1:
                labels.append(f"spine_l{i+1}")
                shapes.append(chi_spine)
            labels.append(f"chain_{i}_l0")
            shapes.append(chi_bath)

            shape = tuple(shapes)
            data = jax.random.normal(sk, shape, dtype=dtype)
            data = data / jnp.linalg.norm(data)
            charges = [np.zeros(s, dtype=np.int32) for s in shape]
            # FlowDirection: IN for left/phys bonds, OUT for right bonds
            indices = tuple(
                TensorIndex(sym, c, FlowDirection.IN, label=l)
                for c, l in zip(charges, labels)
            )
            tn.add_node(("imp", i), DenseTensor(data, indices))

        for alpha in range(n_ch):
            for j in range(n_bath):
                key, sk = jax.random.split(key)
                chi_l = chi_bath
                chi_r = chi_bath if j < n_bath - 1 else 1
                l_label = f"chain_{alpha}_l{j}" if j == 0 else f"chain_{alpha}_l{j}"
                r_label = f"chain_{alpha}_l{j+1}"
                p_label = f"p_{alpha}_{j}"

                data = jax.random.normal(sk, (chi_l, d, chi_r), dtype=dtype)
                data = data / jnp.linalg.norm(data)
                indices = (
                    TensorIndex(sym, np.zeros(chi_l, np.int32), FlowDirection.IN, label=l_label),
                    TensorIndex(sym, np.zeros(d, np.int32), FlowDirection.IN, label=p_label),
                    TensorIndex(sym, np.zeros(chi_r, np.int32), FlowDirection.OUT, label=r_label),
                )
                tn.add_node(("bath", alpha, j), DenseTensor(data, indices))

        # Connect spine
        for i in range(n_ch - 1):
            tn.connect(("imp", i), f"spine_l{i+1}", ("imp", i + 1), f"spine_l{i+1}")
        # Connect chains to impurities
        for alpha in range(n_ch):
            tn.connect(("imp", alpha), f"chain_{alpha}_l0", ("bath", alpha, 0), f"chain_{alpha}_l0")
        # Connect within chains
        for alpha in range(n_ch):
            for j in range(n_bath - 1):
                tn.connect(("bath", alpha, j), f"chain_{alpha}_l{j+1}",
                           ("bath", alpha, j + 1), f"chain_{alpha}_l{j+1}")

        return FTPS(n_orbitals, n_bath, tn)

    def overlap(self, other: FTPS) -> complex:
        """Compute <self|other> by full contraction of the tree.

        Contracts bath chains into transfer matrices, then contracts
        the spine. Uses raw arrays for efficiency (avoids building
        a combined TensorNetwork for the overlap).
        """
        n_ch = self.n_channels
        # Contract bath chain overlaps
        bath_tms = []
        for alpha in range(n_ch):
            tm = None
            for j in range(self.n_bath - 1, -1, -1):
                B_ket = other.get_bath(alpha, j).todense()
                B_bra = jnp.conj(self.get_bath(alpha, j).todense())
                if tm is None:
                    tm = jnp.einsum("apb,cpb->ac", B_ket, B_bra)
                else:
                    tm = jnp.einsum("apb,bc,cpd->ad", B_ket, tm, B_bra)
            bath_tms.append(tm if tm is not None else jnp.ones((1, 1)))

        # Contract spine left to right, folding in bath TMs
        env = None
        for i in range(n_ch):
            S_ket = other.get_imp(i).todense()
            S_bra = jnp.conj(self.get_imp(i).todense())
            btm = bath_tms[i]
            if i == 0:
                env = jnp.einsum("prb,bB,pRB->rR", S_ket, btm, S_bra)
            elif i == n_ch - 1:
                if S_ket.ndim == 3:
                    val = jnp.einsum("lL,lpb,bB,LpB->", env, S_ket, btm, S_bra)
                else:
                    val = jnp.einsum("lL,lprb,bB,LpRB->", env, S_ket, btm, S_bra)
                return complex(val)
            else:
                env = jnp.einsum("lL,lprb,bB,LpRB->rR", env, S_ket, btm, S_bra)
        # n_ch == 1
        S_ket = other.get_imp(0).todense()
        S_bra = jnp.conj(self.get_imp(0).todense())
        return complex(jnp.einsum("prb,bB,pRB->", S_ket, bath_tms[0], S_bra))

    def norm(self) -> float:
        return float(jnp.sqrt(jnp.abs(self.overlap(self))))

    def normalized(self) -> FTPS:
        n = self.norm()
        if n < 1e-15:
            return self
        # Scale one tensor by 1/n
        imp0 = self.get_imp(0)
        new_data = imp0.todense() / n
        new_tn = TensorNetwork(name="FTPS")
        # Copy all nodes, replacing imp 0
        for node_id in self.tn.node_ids():
            if node_id == ("imp", 0):
                new_tn.add_node(node_id, DenseTensor(new_data, imp0.indices))
            else:
                new_tn.add_node(node_id, self.tn.get_tensor(node_id))
        # Reconnect all edges (copy topology)
        # ... (use connect_by_shared_label for all neighbor pairs)
        return FTPS(self.n_orbitals, self.n_bath, new_tn)
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_ftps.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add ftn/ftps.py tests/test_ftps.py
git commit -m "feat: FTPS data structure with norm and overlap"
```

---

## Task 2: Fork Hamiltonian

**Files:**
- Create: `ftn/fork_hamiltonian.py`
- Create: `tests/test_fork_hamiltonian.py`

Each chain MPO is an (Nb+1)-site MPO (impurity at site 0, bath at 1..Nb) built via AutoMPO. The spine MPO is a 2M-site MPO for Kanamori interaction. Spine ordering: [orb0_↑, orb0_↓, orb1_↑, orb1_↓, ...].

- [ ] **Step 1: Write failing tests**

```python
# tests/test_fork_hamiltonian.py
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
        assert len(H.chain_mpos) == 4  # 2*2 channels

    def test_chain_mpo_length(self):
        H = ForkHamiltonian.build(
            n_orbitals=1, n_bath=5,
            epsilon_0=0.0, U=0.0, J=0.0,
            epsilons=np.linspace(-0.8, 0.8, 5),
            hoppings=np.full(5, 0.2),
        )
        for mpo in H.chain_mpos:
            assert len(mpo) == 6  # Nb+1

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
                assert W.shape[1] == 2  # d_ket
                assert W.shape[2] == 2  # d_bra

    def test_spine_mpo_length(self):
        H = ForkHamiltonian.build(
            n_orbitals=2, n_bath=3,
            epsilon_0=0.0, U=4.0, J=0.6,
            epsilons=np.array([-0.5, 0.0, 0.5]),
            hoppings=np.array([0.2, 0.2, 0.2]),
        )
        assert len(H.spine_mpo) == 4  # 2*2

    def test_single_orbital_spine(self):
        """M=1: spine = 2 sites (up, down), just U*n_up*n_down."""
        H = ForkHamiltonian.build(
            n_orbitals=1, n_bath=2,
            epsilon_0=-1.0, U=4.0, J=0.0,
            epsilons=np.array([-0.5, 0.5]),
            hoppings=np.array([0.3, 0.3]),
        )
        assert len(H.spine_mpo) == 2
```

- [ ] **Step 2: Run tests, Step 3: Implement**

Implementation same as in the v1 plan (build_chain_mpos, build_spine_mpo, ForkHamiltonian dataclass). Use AutoMPO for each. The impurity on-site energy ε₀ is split equally across all 2M chain MPOs (each chain's impurity site gets ε₀/2M).

- [ ] **Step 4: Run tests, Step 5: Commit**

```bash
git add ftn/fork_hamiltonian.py tests/test_fork_hamiltonian.py
git commit -m "feat: fork Hamiltonian with chain MPOs and Kanamori spine MPO"
```

---

## Task 3: Fork Environments and Matvecs

**Files:**
- Create: `ftn/fork_env.py`
- Create: `tests/test_fork_env.py`

This is the core module. Implements:
1. Bath chain left/right environments (standard MPS pattern)
2. Spine left/right environments (fold in bath TMs from other chains)
3. Bath site matvec (chain MPO only)
4. Impurity site matvec (two-pass: spine + chain, additive)
5. Bond matvec (for TDVP backward evolution)

**The two-pass impurity matvec is the key design decision.** At the impurity, spine and chain MPOs act on the same physical index but along different bond directions. We compute two separate contractions and sum:

```python
def impurity_matvec(S_flat, S_shape, L_spine, W_spine, R_spine, W_chain_imp, R_bath):
    S = S_flat.reshape(S_shape)
    # Pass 1: spine contribution (bath bond = identity)
    # S: (χ_l, d, χ_r, χ_bath) interior
    r_spine = jnp.einsum("abc,apdg,bpxe,def->cxfg", L_spine, S, W_spine, R_spine)
    # Pass 2: chain contribution (spine bonds = identity)
    # W_chain_imp is the impurity slice W_chain[0,:,:,:] with trivial left boundary
    r_chain = jnp.einsum("apdg,pxw,gwh->axdh", S, W_chain_imp[0,:,:,:], R_bath)
    return (r_spine + r_chain).ravel()
```

- [ ] **Step 1: Write failing tests**

```python
# tests/test_fork_env.py
"""Tests for fork environment building and matvecs."""
import jax.numpy as jnp
import numpy as np
import pytest
from ftn.ftps import FTPS
from ftn.fork_hamiltonian import ForkHamiltonian
from ftn.fork_env import (
    build_chain_right_envs,
    build_chain_left_envs,
    build_spine_left_envs,
    build_spine_right_envs,
    bath_site_matvec,
    impurity_matvec,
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


class TestChainEnvs:
    def test_right_env_shapes(self, small_fork):
        ftps, H = small_fork
        for alpha in range(2):
            r_envs = build_chain_right_envs(ftps.chains[alpha], H.chain_mpos[alpha])
            assert len(r_envs) == 3
            # Each right env: (χ, w, χ)
            for env in r_envs:
                assert env.ndim == 3

    def test_right_env_boundary(self, small_fork):
        ftps, H = small_fork
        r_envs = build_chain_right_envs(ftps.chains[0], H.chain_mpos[0])
        # Rightmost env should be (1, w_right, 1) since chain ends with χ=1
        assert r_envs[-1].shape[0] == ftps.chains[0][-1].shape[2]


class TestBathSiteMatvec:
    def test_output_shape_matches_input(self, small_fork):
        ftps, H = small_fork
        B = ftps.chains[0][1]  # middle bath site
        r_envs = build_chain_right_envs(ftps.chains[0], H.chain_mpos[0])
        # dummy left env
        L = jnp.ones((B.shape[0], H.chain_mpos[0][2].shape[0], B.shape[0]))
        result = bath_site_matvec(B.ravel(), B.shape, L, H.chain_mpos[0][2], r_envs[1])
        assert result.shape == B.ravel().shape


class TestImpurityMatvec:
    def test_output_shape_matches_input(self, small_fork):
        ftps, H = small_fork
        S = ftps.spine[0]
        # Build minimal environments
        n_ch = ftps.n_channels
        bath_tms = ftps._contract_bath_tms()
        L_spine = jnp.ones((1, H.spine_mpo[0].shape[0], 1))
        R_spine = jnp.ones((1, H.spine_mpo[0].shape[3], 1))
        R_bath = jnp.ones((S.shape[-1], H.chain_mpos[0][-1].shape[3], S.shape[-1]))
        W_chain_imp = H.chain_mpos[0][0]  # impurity site of chain MPO
        result = impurity_matvec(
            S.ravel(), S.shape, L_spine, H.spine_mpo[0], R_spine, W_chain_imp, R_bath,
        )
        assert result.shape == S.ravel().shape
```

- [ ] **Step 2: Run tests to verify they fail**

- [ ] **Step 3: Implement fork_env.py**

```python
# ftn/fork_env.py
"""Environment building for the fork tensor network.

Key design: two-pass impurity matvec (Option B).
At impurity sites, spine and chain MPOs contribute separately and are summed.
"""
import jax.numpy as jnp


# ---- Standard chain environment updates (same as MPS) ----

def update_chain_left_env(L_env, B, W):
    """L[a,b,c] B[a,p,d] W[b,p,x,e] B*[c,x,f] -> L'[d,e,f]"""
    return jnp.einsum("abc,apd,bpxe,cxf->def", L_env, B, W, jnp.conj(B))


def update_chain_right_env(R_env, B, W):
    """R[a,b,c] B[d,p,a] W[e,p,x,b] B*[f,x,c] -> R'[d,e,f]"""
    return jnp.einsum("abc,dpa,epxb,fxc->def", R_env, B, W, jnp.conj(B))


def build_chain_right_envs(chain, chain_mpo):
    """Right envs for bath sites. chain_mpo[0]=impurity, chain_mpo[1..Nb]=bath."""
    n_bath = len(chain)
    w_right = chain_mpo[-1].shape[3]
    chi_r = chain[-1].shape[2]
    r_envs = [None] * n_bath
    r_envs[-1] = jnp.ones((chi_r, w_right, chi_r))
    for j in range(n_bath - 2, -1, -1):
        r_envs[j] = update_chain_right_env(r_envs[j + 1], chain[j + 1], chain_mpo[j + 2])
    return r_envs


def build_chain_left_envs(chain, chain_mpo, spine_chain_env):
    """Left envs for bath sites. spine_chain_env is the env from the impurity side."""
    n_bath = len(chain)
    l_envs = [None] * n_bath
    l_envs[0] = spine_chain_env
    for j in range(1, n_bath):
        l_envs[j] = update_chain_left_env(l_envs[j - 1], chain[j - 1], chain_mpo[j])
    return l_envs


# ---- Spine environments (fold in bath TMs from other chains) ----

def build_spine_left_envs(ftps, ham, bath_tms):
    """Spine left envs. Each folds in the bath TM of the corresponding channel."""
    n_ch = ftps.n_channels
    w_left = ham.spine_mpo[0].shape[0]
    envs = [jnp.ones((1, w_left, 1))]
    for i in range(n_ch - 1):
        S = ftps.spine[i]
        W = ham.spine_mpo[i]
        btm = bath_tms[i]
        if i == 0:
            # (d, χ_r, χ_bath)
            new = jnp.einsum("lwL,prb,wpxv,bB,xRB->rvR", envs[-1], S, W, btm, jnp.conj(S))
        else:
            # (χ_l, d, χ_r, χ_bath)
            new = jnp.einsum("lwL,lprb,wpxv,bB,LxRB->rvR", envs[-1], S, W, btm, jnp.conj(S))
        envs.append(new)
    return envs


def build_spine_right_envs(ftps, ham, bath_tms):
    """Spine right envs."""
    n_ch = ftps.n_channels
    w_right = ham.spine_mpo[-1].shape[3]
    envs = [None] * n_ch
    envs[-1] = jnp.ones((1, w_right, 1))
    for i in range(n_ch - 2, -1, -1):
        S = ftps.spine[i + 1]
        W = ham.spine_mpo[i + 1]
        btm = bath_tms[i + 1]
        if i + 1 == n_ch - 1:
            # (χ_l, d, χ_bath)
            new = jnp.einsum("rwR,lpb,wpxv,bB,RxB->lvL", envs[i + 1], S, W, btm, jnp.conj(S))
        else:
            # (χ_l, d, χ_r, χ_bath)
            new = jnp.einsum("rwR,lprb,wpxv,bB,LxRB->lvL", envs[i + 1], S, W, btm, jnp.conj(S))
        envs[i] = new
    return envs


# ---- Effective Hamiltonian matvecs ----

def bath_site_matvec(B_flat, B_shape, L_env, W, R_env):
    """Standard 1-site matvec for bath site. Only chain MPO contributes."""
    B = B_flat.reshape(B_shape)
    return jnp.einsum("abc,apd,bpxe,def->cxf", L_env, B, W, R_env).ravel()


def impurity_matvec(S_flat, S_shape, L_spine, W_spine, R_spine, W_chain_imp, R_bath):
    """Two-pass matvec for impurity site. H_eff = H_spine + H_chain.

    Pass 1 (spine): L_spine, W_spine, R_spine act along spine bonds; bath = identity.
    Pass 2 (chain): W_chain_imp, R_bath act along bath bond; spine = identity.

    Args:
        S_flat: Flattened impurity tensor.
        S_shape: Tensor shape (varies by position on spine).
        L_spine: Spine left env (χ_l, w_spine, χ_l).
        W_spine: Spine MPO at this site (w_l, d, d, w_r).
        R_spine: Spine right env (χ_r, w_spine, χ_r).
        W_chain_imp: Chain MPO impurity tensor (w_chain_l, d, d, w_chain_r).
                     Left boundary: w_chain_l=1 so W_chain_imp[0,:,:,:] is (d,d,w_r).
        R_bath: Bath chain right env (χ_bath, w_chain, χ_bath).
    """
    S = S_flat.reshape(S_shape)
    W_imp = W_chain_imp[0, :, :, :]  # (d_ket, d_bra, w_chain_r) — trivial left boundary

    if S.ndim == 4:
        # Interior: (χ_l, d, χ_r, χ_bath)
        r_spine = jnp.einsum("abc,apdg,bpxe,def->cxfg", L_spine, S, W_spine, R_spine)
        r_chain = jnp.einsum("apdg,pxw,gwh->axdh", S, W_imp, R_bath)
    elif S_shape[0] == 2:
        # Left endpoint: (d, χ_r, χ_bath)
        r_spine = jnp.einsum("abc,pdg,bpxe,def->xfg", L_spine, S, W_spine, R_spine)
        r_chain = jnp.einsum("pdg,pxw,gwh->xdh", S, W_imp, R_bath)
    else:
        # Right endpoint: (χ_l, d, χ_bath)
        r_spine = jnp.einsum("abc,apg,bpxe,def->cxg", L_spine, S, W_spine, R_spine)
        r_chain = jnp.einsum("apg,pxw,gwh->axh", S, W_imp, R_bath)

    return (r_spine + r_chain).ravel()


def bond_matvec(C_flat, C_shape, L_env, R_env):
    """Bond effective Hamiltonian for TDVP backward evolution."""
    C = C_flat.reshape(C_shape)
    return jnp.einsum("abc,ad,dbe->ce", L_env, C, R_env).ravel()


def compute_spine_chain_env(S, W_chain_imp):
    """Compute the left environment that chain α sees at its first bath site.

    PRECONDITION: The impurity tensor S must be isometric on its spine legs.
    This is guaranteed when the orthogonality center has just been moved
    into chain α via QR (move_center_spine_to_bath or equivalent).
    When S is spine-isometric, tracing over spine legs gives identity,
    and only the chain MPO contribution survives.

    Computes: L_chain[g, w_r, h] = Σ_{a,d,p,x} S[a,p,d,g] W[0,p,x,w_r] S*[a,x,d,h]

    where a,d are spine bonds (traced out → identity by canonical form),
    p,x are physical ket/bra, and g,h are bath bonds (output).

    Args:
        S: Impurity tensor. Interior: (χ_l, d, χ_r, χ_bath).
           Left endpoint: (d, χ_r, χ_bath). Right endpoint: (χ_l, d, χ_bath).
        W_chain_imp: Chain MPO impurity tensor (w_l, d_ket, d_bra, w_r).
                     w_l=1 (left boundary of chain), so W[0,:,:,:] is used.

    Returns:
        (χ_bath, w_chain_r, χ_bath) environment for the first bath site.
    """
    W = W_chain_imp[0, :, :, :]  # (d_ket, d_bra, w_chain_r)

    if S.ndim == 4:
        # Interior: (χ_l, d, χ_r, χ_bath)
        # Trace spine bonds a,d (identity by canonical form)
        return jnp.einsum("apdg,pxw,axdh->gwh", S, W, jnp.conj(S))
    elif S.shape[0] == 2:
        # Left endpoint: (d, χ_r, χ_bath)
        # Trace spine right bond r
        return jnp.einsum("prg,pxw,rxh->gwh", S, W, jnp.conj(S))
    else:
        # Right endpoint: (χ_l, d, χ_bath)
        # Trace spine left bond a
        return jnp.einsum("apg,pxw,axh->gwh", S, W, jnp.conj(S))
```

**Canonical form functions** (also in fork_env.py) — all use `tenax.qr`:

```python
def move_center_to_bath(S: Tensor, alpha: int) -> tuple[Tensor, Tensor]:
    """QR: move center from spine into bath bond.
    Groups all non-bath labels as left, bath label as right."""
    bath_label = f"chain_{alpha}_l0"
    left_labels = [l for l in S.labels() if l != bath_label]
    return tenax.qr(S, left_labels=left_labels, right_labels=[bath_label])

def move_center_to_spine_right(S: Tensor, alpha: int) -> tuple[Tensor, Tensor]:
    """QR: move center from bath/left toward spine right."""
    right_label = f"spine_l{alpha+1}"
    left_labels = [l for l in S.labels() if l != right_label]
    return tenax.qr(S, left_labels=left_labels, right_labels=[right_label])

def move_center_to_spine_left(S: Tensor, alpha: int) -> tuple[Tensor, Tensor]:
    """QR: move center toward spine left (returns R, Q)."""
    left_label = f"spine_l{alpha}"
    right_labels = [l for l in S.labels() if l != left_label]
    return tenax.qr(S, left_labels=[left_label], right_labels=right_labels)
```

These dispatch to block-sparse QR for `SymmetricTensor`. No manual reshape needed.

Note: `compute_spine_chain_env` requires the impurity tensor to be spine-isometric (canonical toward bath). This is guaranteed after calling `move_center_to_bath`. The function is called AFTER optimizing/evolving the impurity and QR-moving the center into the chain, before building chain left environments.

- [ ] **Step 4: Run tests, Step 5: Commit**

```bash
git add ftn/fork_env.py tests/test_fork_env.py
git commit -m "feat: fork environment building with two-pass impurity matvec"
```

---

## Task 4: Fork DMRG

**Files:**
- Create: `ftn/fork_dmrg.py`
- Create: `tests/test_fork_dmrg.py`

1-site DMRG with CBE (`tenax.expand_bond`) on the fork. Full depth-first sweep with proper impurity handling.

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

        # Exact: each spin channel has same single-particle spectrum
        h_sp = np.diag([0.0] + list(epsilons))  # imp at 0, bath at 1..Nb
        for i in range(n_bath):
            h_sp[0, i + 1] = hoppings[i]
            h_sp[i + 1, 0] = hoppings[i]
        eigvals = np.linalg.eigvalsh(h_sp)
        exact_energy = 2.0 * np.sum(eigvals[eigvals < 0])

        np.testing.assert_allclose(result.energy, exact_energy, atol=1e-4)

    def test_energy_decreases(self):
        H = ForkHamiltonian.build(
            n_orbitals=1, n_bath=3,
            epsilon_0=-1.0, U=2.0, J=0.0,
            epsilons=np.array([-0.5, 0.0, 0.5]),
            hoppings=np.array([0.2, 0.2, 0.2]),
        )
        ftps = FTPS.random(n_orbitals=1, n_bath=3, chi_spine=4, chi_bath=8, seed=42)
        config = ForkDMRGConfig(max_bond_dim=16, num_sweeps=5)
        result = fork_dmrg(ftps, H, config)
        for i in range(1, len(result.energies)):
            assert result.energies[i] <= result.energies[i - 1] + 1e-10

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
        assert result.energy < 0  # should be negative for reasonable params
```

- [ ] **Step 2-5: Implement, test, commit**

The full forward sweep algorithm (reverse is the mirror):

```
FORWARD SWEEP (center starts at chain[0] tail, moves toward chain[2M-1])

for α = 0, 1, ..., 2M-1:

  # --- Sweep bath chain α inward (toward impurity) ---
  for j = Nb-1, Nb-2, ..., 0:
    1. Build L_env[j] and R_env[j] for bath site j
    2. [CBE] expand_bond if needed (using 2-site matvec with site j-1)
    3. Lanczos optimize: B[j] ← ground state of bath_site_matvec
    4. QR decompose B[j] to move center to j-1 (or to impurity if j=0):
       - j > 0: standard rank-3 QR, absorb R into B[j-1]
       - j = 0: QR with (χ_in, d) → Q @ R, absorb R into impurity bath bond
    5. Update L_env

  # --- Optimize impurity site α ---
  1. Build spine L_env[α], R_env[α], and R_bath from chain α
  2. [CBE] expand impurity bath bond if needed
  3. Lanczos optimize: S[α] ← ground state of impurity_matvec (two-pass)
  4. QR to move center into spine toward α+1:
     - move_center_bath_to_spine_right(S[α]) if going right
     - Absorb R into spine[α+1] (or into chain[α+1] if last spine site)
  5. Update spine L_env
```

Each QR at a rank-4 impurity costs O(χ³d). The bath sites are standard rank-3 QR at O(χ²d).

Uses `_lanczos_ground` for optimization. Can optionally use `tenax.expand_bond` for CBE at each bond.

```bash
git commit -m "feat: 1-site fork DMRG with CBE"
```

---

## Task 5: Fork TDVP

**Files:**
- Create: `ftn/fork_tdvp.py`
- Create: `tests/test_fork_tdvp.py`

Same sweep structure as fork DMRG but replaces Lanczos optimization with Krylov time evolution. Supports complex-time contour via complex dt.

The 1-site TDVP sweep on the fork (second-order Lie-Trotter):

```
FORWARD HALF-SWEEP (each site evolved by dt/2)

for α = 0, 1, ..., 2M-1:
  # Bath chain α inward
  for j = Nb-1, ..., 0:
    1. Forward-evolve site: B[j] ← exp(-iH_eff dt/2) B[j]   [krylov_expm]
    2. QR decompose B[j] → Q @ C (move center inward)
    3. Back-evolve bond: C ← exp(+iK_eff dt/2) C             [krylov_expm]
    4. Absorb C into next site (j-1 or impurity if j=0)
    5. Update L_env

  # Impurity α
  1. Forward-evolve: S[α] ← exp(-iH_eff dt/2) S[α]  [two-pass matvec]
  2. QR rank-4 tensor: move_center_bath_to_spine_right → Q @ R
  3. Back-evolve bond R on spine
  4. Absorb R into spine[α+1]
  5. Update spine L_env

REVERSE HALF-SWEEP (mirror, each site dt/2, total = dt)
```

At the rank-4 impurity, both the forward evolution (krylov_expm with two-pass matvec) and the QR move explicitly handle the 4-leg structure. The back-evolution uses the bond_matvec between the appropriate pair of environments.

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
    def test_norm_conservation_real_time(self):
        """Real-time TDVP should preserve norm."""
        H = ForkHamiltonian.build(
            n_orbitals=1, n_bath=3,
            epsilon_0=0.0, U=0.0, J=0.0,
            epsilons=np.array([-0.5, 0.0, 0.5]),
            hoppings=np.array([0.2, 0.2, 0.2]),
        )
        ftps0 = FTPS.random(n_orbitals=1, n_bath=3, chi_spine=4, chi_bath=8, seed=42)
        ftps = fork_dmrg(ftps0, H, ForkDMRGConfig(max_bond_dim=16, num_sweeps=10)).ftps

        norm_before = ftps.norm()
        cfg = ForkTDVPConfig(dt=0.05, max_bond_dim=16)
        evolved = ftps
        for _ in range(5):
            evolved = fork_tdvp_step(evolved, H, cfg)
        np.testing.assert_allclose(evolved.norm(), norm_before, atol=1e-4)

    def test_complex_time_runs(self):
        H = ForkHamiltonian.build(
            n_orbitals=1, n_bath=2,
            epsilon_0=0.0, U=2.0, J=0.0,
            epsilons=np.array([-0.5, 0.5]),
            hoppings=np.array([0.3, 0.3]),
        )
        ftps = FTPS.random(n_orbitals=1, n_bath=2, chi_spine=4, chi_bath=4, seed=42)
        ftps = fork_dmrg(ftps, H, ForkDMRGConfig(max_bond_dim=8, num_sweeps=8)).ftps
        evolved = fork_tdvp_step(ftps, H, ForkTDVPConfig(dt=0.1, complex_angle=0.3))
        assert evolved.n_orbitals == ftps.n_orbitals
```

- [ ] **Step 2-5: Implement, test, commit**

```bash
git commit -m "feat: 1-site fork TDVP with complex-time support"
```

---

## Post-Implementation Validation

1. **Single-orbital U=0**: fork DMRG energy matches Phase 1 MPS DMRG energy
2. **Single-orbital U>0**: fork DMRG matches MPS DMRG (cross-validate)
3. **Two-orbital U=0**: fork DMRG energy matches exact single-particle spectrum
4. **Two-orbital U>0**: fork TDVP + ESPRIT spectral function matches ED (small bath)
5. **Three-orbital SrVO₃**: reproduce Bauernfeind et al. multiplet structure (stretch goal)

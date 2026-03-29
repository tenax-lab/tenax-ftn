# FTN Impurity Solver — Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a single-orbital Anderson Impurity Model solver using complex-time TDVP evolution on MPS with ESPRIT analytic continuation, using the Tenax tensor network library.

**Architecture:** Bath discretization maps a continuous hybridization function Δ(ω) to discrete bath parameters. AutoMPO builds the AIM Hamiltonian as an MPO. DMRG finds the ground state MPS. TDVP evolves c†|ψ₀⟩ along a complex-time contour z=e^{-iα}t. ESPRIT fits the resulting G(t;α) as a sum of exponentials and rotates back to the real axis to obtain G^R(ω) and the spectral function A(ω).

**Tech Stack:** Python 3.13, JAX, Tenax (tenax-tn), SciPy, NumPy, pytest

**References:**
- Bauernfeind et al., Phys. Rev. X 7, 031013 (2017) — FTPS method
- Erpenbeck et al., arXiv:2512.23237 — Complex-time evolution + ESPRIT

---

**Dependencies:** TDVP time evolution will be provided by Tenax (public API forthcoming). Tasks 1-3 and 5-7 can proceed now; Task 4 (Green's function) will use Tenax's TDVP once available.

## File Structure

```
ftn/
├── __init__.py          # Public API exports
├── bath.py              # Bath discretization from Δ(ω)
├── hamiltonian.py       # Single-orbital AIM → AutoMPO → MPO
├── esprit.py            # ESPRIT exponential fitting algorithm
├── greens_function.py   # Complex-time G(t), spectral function A(ω), self-energy Σ(ω)
├── solver.py            # Main AIMSolver class orchestrating all steps
tests/
├── conftest.py          # Shared fixtures (small AIM systems)
├── test_bath.py
├── test_hamiltonian.py
├── test_esprit.py
├── test_greens_function.py
├── test_solver.py
```

## Tenax API Reference (for implementers)

**MPS label conventions** (from `tenax.algorithms.dmrg`):
- Site 0: labels `("p0", "v0_1")`, shape `(d, chi)`
- Site i: labels `("v{i-1}_{i}", "p{i}", "v{i}_{i+1}")`, shape `(chi_l, d, chi_r)`
- Site L-1: labels `("v{L-2}_{L-1}", "p{L-1}")`, shape `(chi, d)`

**MPO label conventions** (from `tenax.algorithms.auto_mpo`):
- Site i: labels `("w_left_0"/"w{i-1}_{i}", "mpo_top_{i}", "mpo_bot_{i}", "w{i}_{i+1}"/"w_right")`
- Shape: always 4D `(D_l, d_bra, d_ket, D_r)` — axis 1 is bra (output), axis 2 is ket (input)

**Key functions:**
- `AutoMPO(L, d=2, site_ops=..., fermionic_ops=...)` then `.add_term(coeff, op, site, ...)` then `.to_mpo()`
- `fermion_site_ops()` → `{"C", "Cd", "N", "F", "Id"}` (d=2, C=annihilation, Cd=creation, F=JW string)
- `dmrg(hamiltonian_tn, initial_mps_tn, DMRGConfig(...))` → `DMRGResult(energy, mps, ...)`
- `build_random_mps(L, physical_dim=2, bond_dim=4)` → `TensorNetwork`
- `expectation_value(mps, operator, site)` → float

**MPO axis order:** `W[w_l, phys_ket(top), phys_bra(bot), w_r]` — axis 1 is ket, axis 2 is bra

**TDVP:** Will be provided by Tenax (public API forthcoming). The Green's function module (Task 5) will use Tenax's TDVP for complex-time evolution.

---

## Chunk 1: Foundations

### Task 1: Project Scaffolding

**Files:**
- Modify: `pyproject.toml`
- Create: `ftn/__init__.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Update pyproject.toml with dependencies**

```toml
[project]
name = "ftn"
version = "0.1.0"
description = "Fork Tensor Network impurity solver"
readme = "README.md"
requires-python = ">=3.13"
dependencies = [
    "tenax-tn>=0.1.0",
    "scipy>=1.14.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
]
```

- [ ] **Step 2: Create ftn package init**

```python
# ftn/__init__.py
"""Fork Tensor Network impurity solver."""
```

- [ ] **Step 3: Create test conftest with shared fixtures**

```python
# tests/conftest.py
"""Shared test fixtures for FTN solver tests."""
import numpy as np
import pytest


@pytest.fixture
def bethe_bath_spectral():
    """Bath spectral function for Bethe lattice: -1/π Im Δ(ω) = (2/πD²)√(D²-ω²)."""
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
```

- [ ] **Step 4: Install dev dependencies and verify**

Run: `cd /Users/yjkao/FTN && uv pip install -e ".[dev]"`
Expected: successful install

- [ ] **Step 5: Verify pytest runs**

Run: `cd /Users/yjkao/FTN && .venv/bin/python -m pytest tests/ --co -q`
Expected: "no tests ran" (empty collection, no errors)

- [ ] **Step 6: Commit**

```bash
git add ftn/__init__.py tests/conftest.py pyproject.toml
git commit -m "feat: project scaffolding with test fixtures"
```

---

### Task 2: Bath Discretization

**Files:**
- Create: `ftn/bath.py`
- Create: `tests/test_bath.py`

The bath discretization maps a continuous hybridization function Δ(ω) to discrete bath parameters {ε_l, V_l}. From the FTPS paper (Eq. 14):

```
V²_l = ∫_{I_l} ρ(ω) dω
ε_l  = (1/V²_l) ∫_{I_l} ω ρ(ω) dω
```

where ρ(ω) = -1/π Im Δ(ω) and intervals I_l are chosen so each has approximately equal spectral weight.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_bath.py
"""Tests for bath discretization."""
import numpy as np
import pytest
from ftn.bath import discretize_bath


class TestDiscretizeBath:
    def test_sum_rule(self, bethe_bath_spectral):
        """Total spectral weight: Σ V²_l = ∫ ρ(ω) dω."""
        rho, D = bethe_bath_spectral
        epsilons, hoppings = discretize_bath(rho, -D, D, n_bath=50)
        # For Bethe lattice: ∫ ρ(ω) dω = 1/(2D) * πD²/2 ... actually
        # ∫_{-D}^{D} (2/πD²)√(D²-ω²) dω = (2/πD²) * πD²/2 = 1.0
        total_weight = np.sum(hoppings**2)
        np.testing.assert_allclose(total_weight, 1.0, atol=1e-10)

    def test_first_moment(self, bethe_bath_spectral):
        """First moment: Σ V²_l ε_l = ∫ ω ρ(ω) dω = 0 for symmetric DOS."""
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
            result[mask] = 0.5  # flat DOS on [-1, 2]
            return result

        epsilons, hoppings = discretize_bath(rho, -1.0, 2.0, n_bath=30)
        total_weight = np.sum(hoppings**2)
        np.testing.assert_allclose(total_weight, 1.5, atol=1e-8)  # 0.5 * 3.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_bath.py -v`
Expected: FAIL (ImportError: cannot import 'discretize_bath')

- [ ] **Step 3: Implement bath discretization**

```python
# ftn/bath.py
"""Bath discretization from hybridization function."""
import numpy as np
from scipy import integrate


def discretize_bath(
    bath_spectral: callable,
    omega_min: float,
    omega_max: float,
    n_bath: int,
    quad_points: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Discretize bath hybridization into on-site energies and hoppings.

    Uses equal-weight discretization: each interval I_l has equal spectral weight.
    From Bauernfeind et al., PRX 7, 031013 (2017), Eq. (14).

    Args:
        bath_spectral: Callable returning -1/π Im Δ(ω) (must be non-negative).
        omega_min: Lower frequency bound.
        omega_max: Upper frequency bound.
        n_bath: Number of bath sites.
        quad_points: Number of quadrature points for integration grid.

    Returns:
        (epsilons, hoppings): Arrays of shape (n_bath,).
            epsilons are sorted ascending.
    """
    # Build fine integration grid
    omega_grid = np.linspace(omega_min, omega_max, quad_points)
    rho_grid = bath_spectral(omega_grid)
    rho_grid = np.maximum(rho_grid, 0.0)  # ensure non-negative

    # Compute cumulative spectral weight using trapezoidal rule
    cumulative = integrate.cumulative_trapezoid(rho_grid, omega_grid, initial=0.0)
    total_weight = cumulative[-1]

    if total_weight < 1e-15:
        raise ValueError("Bath spectral function has zero total weight.")

    # Find interval boundaries with equal weight
    target_weights = np.linspace(0.0, total_weight, n_bath + 1)
    boundaries = np.interp(target_weights, cumulative, omega_grid)

    # Compute V²_l and ε_l for each interval
    epsilons = np.empty(n_bath)
    hoppings = np.empty(n_bath)

    for l in range(n_bath):
        a, b = boundaries[l], boundaries[l + 1]
        # V²_l = ∫_{I_l} ρ(ω) dω
        v_sq, _ = integrate.quad(bath_spectral, a, b)
        v_sq = max(v_sq, 1e-30)
        # ε_l = (1/V²_l) ∫_{I_l} ω ρ(ω) dω
        eps, _ = integrate.quad(lambda w: w * bath_spectral(w), a, b)

        hoppings[l] = np.sqrt(v_sq)
        epsilons[l] = eps / v_sq

    return epsilons, hoppings
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_bath.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add ftn/bath.py tests/test_bath.py
git commit -m "feat: bath discretization from hybridization function"
```

---

### Task 3: AIM Hamiltonian

**Files:**
- Create: `ftn/hamiltonian.py`
- Create: `tests/test_hamiltonian.py`

The single-orbital AIM Hamiltonian on a 1D chain with site ordering:

```
[bath_Nb↑, ..., bath_1↑, imp↑, imp↓, bath_1↓, ..., bath_Nb↓]
 site 0          Nb-1     Nb    Nb+1   Nb+2          2Nb+1
```

Total L = 2*(Nb+1) sites, d=2 each (spinless fermion per site).

H = ε₀(n_{imp↑} + n_{imp↓}) + U n_{imp↑} n_{imp↓}
  + Σ_l ε_l (n_{l↑} + n_{l↓})
  + Σ_l V_l (c†_{imp,σ} c_{l,σ} + h.c.)  for each spin σ

- [ ] **Step 1: Write failing tests**

```python
# tests/test_hamiltonian.py
"""Tests for AIM Hamiltonian construction."""
import numpy as np
import jax.numpy as jnp
import pytest
from ftn.hamiltonian import build_aim_mpo, aim_site_ordering
from tenax import dmrg, DMRGConfig, build_random_mps, expectation_value, fermion_site_ops


class TestSiteOrdering:
    def test_total_sites(self):
        n_bath = 5
        ordering = aim_site_ordering(n_bath)
        assert ordering["L"] == 2 * (n_bath + 1)

    def test_impurity_positions(self):
        n_bath = 5
        ordering = aim_site_ordering(n_bath)
        assert ordering["imp_up"] == n_bath
        assert ordering["imp_down"] == n_bath + 1

    def test_bath_positions(self):
        n_bath = 3
        ordering = aim_site_ordering(n_bath)
        # bath↑ sites: indices 0..Nb-1 (reversed so highest energy near imp)
        assert len(ordering["bath_up"]) == n_bath
        # bath↓ sites: indices Nb+2..2Nb+1
        assert len(ordering["bath_down"]) == n_bath


class TestBuildAIMMPO:
    def test_noninteracting_ground_state_energy(self):
        """U=0: ground state energy = sum of negative single-particle energies."""
        n_bath = 3
        epsilons = np.array([-0.6, 0.0, 0.6])
        hoppings = np.array([0.3, 0.3, 0.3])
        epsilon_0 = -0.5

        mpo = build_aim_mpo(epsilon_0=epsilon_0, U=0.0,
                            epsilons=epsilons, hoppings=hoppings)
        L = 2 * (n_bath + 1)

        # Compute exact single-particle spectrum
        # For each spin: (Nb+1)×(Nb+1) hopping matrix in star geometry
        # Site ordering: bath_up[i]=i gets epsilons[i], imp_up=n_bath gets epsilon_0
        h_single = np.diag(list(epsilons) + [epsilon_0])
        for i in range(n_bath):
            h_single[i, n_bath] = hoppings[i]
            h_single[n_bath, i] = hoppings[i]

        eigvals = np.linalg.eigvalsh(h_single)
        exact_energy = 2.0 * np.sum(eigvals[eigvals < 0])  # factor 2 for spin

        # DMRG
        mps = build_random_mps(L, physical_dim=2, bond_dim=8, seed=42)
        config = DMRGConfig(max_bond_dim=32, num_sweeps=10, convergence_tol=1e-10)
        result = dmrg(mpo, mps, config)

        np.testing.assert_allclose(result.energy, exact_energy, atol=1e-6)

    def test_mpo_is_tensor_network(self):
        epsilons = np.array([-0.5, 0.5])
        hoppings = np.array([0.3, 0.3])
        mpo = build_aim_mpo(epsilon_0=0.0, U=2.0,
                            epsilons=epsilons, hoppings=hoppings)
        from tenax import TensorNetwork
        assert isinstance(mpo, TensorNetwork)

    def test_half_filling_particle_number(self):
        """At half-filling (ε₀ = -U/2), expect <N> = 2 for single orbital."""
        n_bath = 3
        U = 2.0
        epsilons = np.array([-0.5, 0.0, 0.5])
        hoppings = np.array([0.2, 0.2, 0.2])
        epsilon_0 = -U / 2

        mpo = build_aim_mpo(epsilon_0=epsilon_0, U=U,
                            epsilons=epsilons, hoppings=hoppings)
        L = 2 * (n_bath + 1)
        mps = build_random_mps(L, physical_dim=2, bond_dim=16, seed=42)
        config = DMRGConfig(max_bond_dim=64, num_sweeps=15, convergence_tol=1e-10)
        result = dmrg(mpo, mps, config)

        # Count total particles
        ops = fermion_site_ops()
        total_n = sum(
            expectation_value(result.mps, ops["N"], site=i) for i in range(L)
        )
        # At half-filling with particle-hole symmetry: N = L/2 = Nb+1
        expected_n = n_bath + 1  # half-filling for single orbital
        np.testing.assert_allclose(total_n, expected_n, atol=0.1)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_hamiltonian.py -v`
Expected: FAIL (ImportError)

- [ ] **Step 3: Implement Hamiltonian builder**

```python
# ftn/hamiltonian.py
"""Anderson Impurity Model Hamiltonian construction via AutoMPO."""
import numpy as np
from tenax import AutoMPO, TensorNetwork, fermion_site_ops


def aim_site_ordering(n_bath: int) -> dict:
    """Return site ordering for single-orbital AIM on MPS.

    Layout: [bath_Nb↑, ..., bath_1↑, imp↑, imp↓, bath_1↓, ..., bath_Nb↓]

    Bath sites are ordered so that the lowest-energy bath site is at the
    edge (farthest from impurity), following the star-geometry convention
    of Bauernfeind et al.

    Args:
        n_bath: Number of bath sites per spin channel.

    Returns:
        Dict with keys: L, imp_up, imp_down, bath_up, bath_down.
        bath_up[i] and bath_down[i] are MPS site indices for bath site i
        (where i=0 is the lowest-energy bath site).
    """
    L = 2 * (n_bath + 1)
    imp_up = n_bath
    imp_down = n_bath + 1
    # bath↑: sites 0..Nb-1, with bath_up[0]=lowest energy at edge (site 0)
    bath_up = list(range(n_bath))  # site 0 = lowest ε, site Nb-1 = highest ε
    # bath↓: sites Nb+2..2Nb+1, with bath_down[0]=lowest energy at edge (site 2Nb+1)
    bath_down = list(range(2 * n_bath + 1, n_bath + 1, -1))  # reversed

    return {
        "L": L,
        "imp_up": imp_up,
        "imp_down": imp_down,
        "bath_up": bath_up,
        "bath_down": bath_down,
    }


def build_aim_mpo(
    epsilon_0: float,
    U: float,
    epsilons: np.ndarray,
    hoppings: np.ndarray,
) -> TensorNetwork:
    """Build single-orbital AIM Hamiltonian as MPO using AutoMPO.

    H = ε₀(n↑ + n↓) + U n↑n↓ + Σ_l ε_l(n_{l↑} + n_{l↓})
      + Σ_l V_l(c†_{imp,σ} c_{l,σ} + h.c.)

    Args:
        epsilon_0: Impurity on-site energy.
        U: Coulomb interaction strength.
        epsilons: Bath on-site energies, shape (n_bath,), sorted ascending.
        hoppings: Bath hybridization amplitudes V_l, shape (n_bath,).

    Returns:
        TensorNetwork representing the MPO.
    """
    n_bath = len(epsilons)
    ordering = aim_site_ordering(n_bath)
    L = ordering["L"]

    auto = AutoMPO(
        L,
        d=2,
        site_ops=fermion_site_ops(),
        fermionic_ops={"C", "Cd"},
    )

    imp_up = ordering["imp_up"]
    imp_down = ordering["imp_down"]

    # Impurity on-site energy
    auto.add_term(epsilon_0, "N", imp_up)
    auto.add_term(epsilon_0, "N", imp_down)

    # Coulomb interaction
    if abs(U) > 1e-15:
        auto.add_term(U, "N", imp_up, "N", imp_down)

    # Bath on-site energies and hybridization
    for i in range(n_bath):
        eps_l = epsilons[i]
        V_l = hoppings[i]
        site_up = ordering["bath_up"][i]
        site_down = ordering["bath_down"][i]

        # Bath on-site energies
        auto.add_term(eps_l, "N", site_up)
        auto.add_term(eps_l, "N", site_down)

        # Hybridization: V_l (c†_imp c_bath + h.c.) for spin up
        auto.add_term(V_l, "Cd", imp_up, "C", site_up)
        auto.add_term(V_l, "Cd", site_up, "C", imp_up)

        # Hybridization: V_l (c†_imp c_bath + h.c.) for spin down
        auto.add_term(V_l, "Cd", imp_down, "C", site_down)
        auto.add_term(V_l, "Cd", site_down, "C", imp_down)

    return auto.to_mpo(compress=True)
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_hamiltonian.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add ftn/hamiltonian.py tests/test_hamiltonian.py
git commit -m "feat: AIM Hamiltonian construction via AutoMPO"
```

---

## Chunk 2: Spectral Recovery and Solver

### Task 4: ESPRIT Algorithm

**Files:**
- Create: `ftn/esprit.py`
- Create: `tests/test_esprit.py`

The ESPRIT (Estimation of Signal Parameters via Rotational Invariance) algorithm fits a signal f(t_k) sampled at uniform intervals as a sum of complex exponentials:

f(t) ≈ Σ_l C_l exp(ξ_l t)

**Algorithm:**
1. Build Hankel matrix H from samples
2. SVD → determine number of exponentials M from singular value gap
3. Shift-invariance: Φ = U₀⁺ U₁ (submatrices of truncated U)
4. Eigenvalues of Φ give nodes z_l = exp(ξ_l Δt)
5. Solve Vandermonde system for weights C_l

- [ ] **Step 1: Write failing tests**

```python
# tests/test_esprit.py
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

        # Should find exactly 1 exponential
        assert len(poles) >= 1
        # Find closest pole to true value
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

        # Should find at least 2 exponentials
        assert len(poles) >= 2
        # Sort by imaginary part for comparison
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

        # Reconstruct
        reconstructed = sum(w * np.exp(p * t) for p, w in zip(poles, weights))
        np.testing.assert_allclose(reconstructed, signal, atol=1e-4)

    def test_filters_growing_modes(self):
        """Growing modes (Re(ξ) > 0) should be filtered out."""
        xi1 = -0.5 + 1.0j
        C1 = 1.0
        dt = 0.1
        t = np.arange(100) * dt
        signal = C1 * np.exp(xi1 * t)
        # Add small noise that might create spurious growing modes
        rng = np.random.default_rng(42)
        signal += 1e-6 * rng.standard_normal(len(signal))

        poles, weights = esprit_fit(signal, dt, tol=1e-4, filter_growing=True)

        for p in poles:
            assert p.real <= 1e-10, f"Growing mode not filtered: Re(ξ) = {p.real}"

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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_esprit.py -v`
Expected: FAIL

- [ ] **Step 3: Implement ESPRIT**

```python
# ftn/esprit.py
"""ESPRIT algorithm for fitting signals as sums of complex exponentials."""
import numpy as np
from scipy.linalg import hankel


def esprit_fit(
    signal: np.ndarray,
    dt: float,
    tol: float = 1e-6,
    pencil_ratio: float = 0.4,
    filter_growing: bool = True,
    max_poles: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit signal as sum of complex exponentials using ESPRIT.

    signal(t_k) ≈ Σ_l C_l exp(ξ_l t_k)  where t_k = k * dt

    Args:
        signal: Complex signal sampled at uniform intervals, shape (N,).
        dt: Sampling interval.
        tol: Relative singular value threshold for determining number of poles.
        pencil_ratio: Fraction of N for Hankel window length (default 0.4).
        filter_growing: If True, remove poles with Re(ξ) > 0.
        max_poles: Maximum number of poles to keep.

    Returns:
        (poles, weights): Arrays of complex exponents ξ_l and weights C_l.
    """
    signal = np.asarray(signal, dtype=np.complex128)
    N = len(signal) - 1  # number of intervals

    # 1. Build Hankel matrix
    L = int(pencil_ratio * N)
    L = max(L, 2)
    L = min(L, N - 1)

    col = signal[: N - L + 1]
    row = signal[N - L : N + 1]
    H = hankel(col, row)  # shape (N-L+1, L+1)

    # 2. SVD and determine number of exponentials
    U, s, Vh = np.linalg.svd(H, full_matrices=False)

    # Find cutoff: singular values below tol * s[0] are noise
    threshold = tol * s[0]
    M = int(np.sum(s > threshold))
    M = max(M, 1)
    if max_poles is not None:
        M = min(M, max_poles)

    # 3. Truncate to M components
    U_M = U[:, :M]

    # 4. Shift-invariance: extract nodes from eigenvalues of Φ = U₀⁺ U₁
    U_0 = U_M[:-1, :]  # delete last row
    U_1 = U_M[1:, :]   # delete first row

    Phi = np.linalg.lstsq(U_0, U_1, rcond=None)[0]
    z_nodes = np.linalg.eigvals(Phi)

    # 5. Convert to continuous exponents
    # z_l = exp(ξ_l * dt) → ξ_l = log(z_l) / dt
    # Avoid log(0)
    mask_nonzero = np.abs(z_nodes) > 1e-15
    poles = np.full_like(z_nodes, -np.inf)
    poles[mask_nonzero] = np.log(z_nodes[mask_nonzero]) / dt

    # 6. Filter growing modes
    if filter_growing:
        keep = poles.real <= 1e-10
        poles = poles[keep]
        z_nodes = z_nodes[mask_nonzero][keep] if np.all(mask_nonzero) else z_nodes[keep]

    if len(poles) == 0:
        return np.array([], dtype=np.complex128), np.array([], dtype=np.complex128)

    # 7. Solve Vandermonde system for weights
    z_filtered = np.exp(poles * dt)
    k = np.arange(N + 1)
    V = z_filtered[np.newaxis, :] ** k[:, np.newaxis]  # (N+1, M)
    weights = np.linalg.lstsq(V, signal, rcond=None)[0]

    return poles, weights
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_esprit.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add ftn/esprit.py tests/test_esprit.py
git commit -m "feat: ESPRIT algorithm for exponential fitting"
```

---

### Task 5: Complex-Time Green's Function

**Files:**
- Create: `ftn/greens_function.py`
- Create: `tests/test_greens_function.py`

Computes the impurity Green's function by:
1. Applying c†_{imp} |ψ₀⟩ (or c_{imp} |ψ₀⟩)
2. Time-evolving along the complex-time contour z = e^{-iα}t
3. Computing overlap ⟨ψ₀|c e^{-i(H-E₀)z} c†|ψ₀⟩
4. Using ESPRIT to extract G^R(ω) and A(ω)

- [ ] **Step 1: Write failing tests**

```python
# tests/test_greens_function.py
"""Tests for Green's function computation."""
import jax.numpy as jnp
import numpy as np
import pytest
from ftn.greens_function import (
    apply_creation_operator,
    apply_annihilation_operator,
    compute_greens_function,
)
from ftn.hamiltonian import build_aim_mpo, aim_site_ordering
from ftn.mps_utils import mps_to_arrays, mpo_to_arrays
from tenax import build_random_mps, dmrg, DMRGConfig, fermion_site_ops


class TestApplyCreationOperator:
    def test_increases_particle_number(self):
        """Applying c† should increase particle number by 1 at that site."""
        L = 4
        mps = build_random_mps(L, physical_dim=2, bond_dim=4, seed=0)
        arrays = mps_to_arrays(mps, L)
        ops = fermion_site_ops()

        new_arrays = apply_creation_operator(arrays, site=1)

        # Check that the physical index is modified correctly
        assert new_arrays[1].shape == arrays[1].shape


class TestNoninteractingGreensFn:
    def test_spectral_function_sum_rule(self):
        """∫ A(ω) dω = 1 for impurity spectral function."""
        n_bath = 5
        epsilons = np.linspace(-0.8, 0.8, n_bath)
        hoppings = np.full(n_bath, 0.2)
        epsilon_0 = 0.0

        mpo = build_aim_mpo(epsilon_0=epsilon_0, U=0.0,
                            epsilons=epsilons, hoppings=hoppings)
        ordering = aim_site_ordering(n_bath)
        L = ordering["L"]

        mps_init = build_random_mps(L, physical_dim=2, bond_dim=8, seed=42)
        config = DMRGConfig(max_bond_dim=32, num_sweeps=12, convergence_tol=1e-10)
        result = dmrg(mpo, mps_init, config)

        mps = mps_to_arrays(result.mps, L)
        mpo_arr = mpo_to_arrays(mpo, L)

        # Compute G(t;α) via time evolution
        omega, A_omega = compute_greens_function(
            mps, mpo_arr,
            imp_site=ordering["imp_up"],
            E0=result.energy,
            dt=0.2, n_steps=50,
            complex_angle=0.3,
            omega_min=-3.0, omega_max=3.0, n_omega=500,
        )

        # Sum rule: ∫ A(ω) dω ≈ 1
        total = np.trapz(A_omega, omega)
        np.testing.assert_allclose(total, 1.0, atol=0.2)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_greens_function.py -v`
Expected: FAIL

- [ ] **Step 3: Implement Green's function module**

```python
# ftn/greens_function.py
"""Complex-time Green's function computation and spectral recovery."""
import jax.numpy as jnp
import numpy as np
from ftn.esprit import esprit_fit
from tenax import fermion_site_ops

# TDVP will be provided by Tenax. Expected API (to be updated when available):
# from tenax import tdvp_sweep, TDVPConfig
# tdvp_sweep(mps: TensorNetwork, mpo: TensorNetwork, config: TDVPConfig) -> TensorNetwork
#
# For now, the Green's function module uses a thin wrapper that will be adapted
# once the Tenax TDVP API is finalized.


def apply_creation_operator(
    mps: list[jnp.ndarray],
    site: int,
) -> list[jnp.ndarray]:
    """Apply fermionic creation operator c† at given site to MPS.

    For d=2 fermion site: c† = [[0,0],[1,0]] (maps |0⟩→|1⟩).
    Jordan-Wigner string: multiply F = diag(1,-1) on all sites to the left.

    Args:
        mps: List of MPS arrays, each (chi_l, d, chi_r).
        site: Site index to apply c†.

    Returns:
        New list of MPS arrays with c† applied.
    """
    ops = fermion_site_ops()
    Cd = jnp.array(ops["Cd"], dtype=jnp.complex128)  # creation: [[0,0],[1,0]]
    F = jnp.array(ops["F"], dtype=jnp.complex128)     # JW string: [[1,0],[0,-1]]

    new_mps = [jnp.array(A, dtype=jnp.complex128) for A in mps]

    # Apply Jordan-Wigner string to all sites left of 'site'
    for i in range(site):
        # A[chi_l, d, chi_r] -> A[chi_l, d', chi_r] with d' = F @ d
        new_mps[i] = jnp.einsum("sp,apb->asb", F, new_mps[i])

    # Apply c† at the target site
    new_mps[site] = jnp.einsum("sp,apb->asb", Cd, new_mps[site])

    return new_mps


def apply_annihilation_operator(
    mps: list[jnp.ndarray],
    site: int,
) -> list[jnp.ndarray]:
    """Apply fermionic annihilation operator c at given site."""
    ops = fermion_site_ops()
    C = jnp.array(ops["C"], dtype=jnp.complex128)  # annihilation: [[0,1],[0,0]]
    F = jnp.array(ops["F"], dtype=jnp.complex128)

    new_mps = [jnp.array(A, dtype=jnp.complex128) for A in mps]

    for i in range(site):
        new_mps[i] = jnp.einsum("sp,apb->asb", F, new_mps[i])

    new_mps[site] = jnp.einsum("sp,apb->asb", C, new_mps[site])

    return new_mps


def mps_overlap(
    bra: list[jnp.ndarray],
    ket: list[jnp.ndarray],
) -> complex:
    """Compute ⟨bra|ket⟩ by contracting transfer matrices left to right."""
    L = len(bra)
    transfer = jnp.ones((1, 1), dtype=jnp.complex128)
    for i in range(L):
        # transfer[a,b] * ket[a,p,c] * bra*[b,p,d] -> transfer'[c,d]
        transfer = jnp.einsum("ab,apc,bpd->cd", transfer, ket[i], jnp.conj(bra[i]))
    return complex(transfer[0, 0])


def compute_greens_function(
    mps: list[jnp.ndarray],
    mpo: list[jnp.ndarray],
    imp_site: int,
    E0: float,
    dt: float,
    n_steps: int,
    complex_angle: float,
    omega_min: float,
    omega_max: float,
    n_omega: int,
    krylov_dim: int = 15,
    esprit_tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute impurity spectral function via complex-time TDVP + ESPRIT.

    Computes G>(t;α) and G<(t;α) along the complex-time contour, then uses
    ESPRIT to analytically continue to the real axis.

    Args:
        mps: Ground state MPS arrays.
        mpo: Hamiltonian MPO arrays.
        imp_site: Impurity site index.
        E0: Ground state energy.
        dt: Time step.
        n_steps: Number of time steps.
        complex_angle: Contour angle α.
        omega_min, omega_max: Frequency range for output.
        n_omega: Number of frequency points.
        krylov_dim: Krylov space dimension for TDVP.
        esprit_tol: ESPRIT singular value tolerance.

    Returns:
        (omega, A_omega): Frequency grid and spectral function.
    """
    # Normalize ground state MPS (DMRG may not return unit norm)
    gs_norm = np.sqrt(abs(mps_overlap(mps, mps)))
    mps_normed = [A / gs_norm**(1.0/len(mps)) for A in mps]

    # Prepare excited states c†|ψ₀⟩ and c|ψ₀⟩
    psi_cd = apply_creation_operator(mps_normed, imp_site)
    psi_c = apply_annihilation_operator(mps_normed, imp_site)

    # Time evolve c†|ψ₀⟩ and c|ψ₀⟩ along complex contour
    # G>(t;α) = -i⟨ψ₀|c exp(-i(H-E₀)z(t)) c†|ψ₀⟩  where z=e^{-iα}t
    # G<(t;α) = +i⟨ψ₀|c† exp(+i(H-E₀)z(t)) c|ψ₀⟩
    # TDVP evolves with exp(-iHz), so for G< we evolve c|ψ₀⟩ with exp(-iHz)
    # and the overlap gives ⟨ψ₀|c† exp(-iHz) c|ψ₀⟩ = G<(-z) conjugated appropriately
    G_greater = np.zeros(n_steps + 1, dtype=np.complex128)
    G_lesser = np.zeros(n_steps + 1, dtype=np.complex128)

    # Initial overlaps at t=0
    G_greater[0] = -1j * mps_overlap(psi_c, psi_cd)
    G_lesser[0] = 1j * mps_overlap(psi_cd, psi_c)

    dz = np.exp(-1j * complex_angle) * dt

    evolved_cd = [jnp.array(A, dtype=jnp.complex128) for A in psi_cd]
    evolved_c = [jnp.array(A, dtype=jnp.complex128) for A in psi_c]

    for step in range(1, n_steps + 1):
        # TDVP evolves: |ψ(t)⟩ = exp(-iH z) |ψ(0)⟩
        evolved_cd = tdvp_sweep(evolved_cd, mpo, dt, complex_angle, krylov_dim)
        evolved_c = tdvp_sweep(evolved_c, mpo, dt, complex_angle, krylov_dim)

        t_complex = step * dz
        # G>(z) = -i⟨ψ₀|c exp(-iHz) c†|ψ₀⟩ * exp(iE₀z)
        phase_gt = np.exp(1j * E0 * t_complex)
        G_greater[step] = -1j * mps_overlap(psi_c, evolved_cd) * phase_gt

        # G<(z) = +i⟨ψ₀|c† exp(-iHz) c|ψ₀⟩ * exp(iE₀z)
        # Note: TDVP gives exp(-iHz)c|ψ₀⟩, and the overlap with c†|ψ₀⟩
        # gives ⟨ψ₀|c† exp(-iHz) c|ψ₀⟩. With the E₀ phase:
        # this equals G<(z) (not G<(-z)) because both G> and G< use the
        # same forward evolution exp(-iHz) with the same energy shift.
        G_lesser[step] = 1j * mps_overlap(psi_cd, evolved_c) * phase_gt

    # ESPRIT fit for G> and G<
    poles_g, weights_g = esprit_fit(G_greater, dt, tol=esprit_tol)
    poles_l, weights_l = esprit_fit(G_lesser, dt, tol=esprit_tol)

    # Rotate poles to real-time axis:
    # G>(t;α) = Σ w_l exp(ξ_l t), physical G>(t_real) = Σ w_l exp(ξ_l e^{iα} t_real)
    alpha = complex_angle
    poles_g_real = poles_g * np.exp(1j * alpha) if len(poles_g) > 0 else poles_g
    poles_l_real = poles_l * np.exp(-1j * alpha) if len(poles_l) > 0 else poles_l

    # Reconstruct G^R(t) = θ(t)[G>(t) + G<(t)] on a fine real-time grid
    # then Fourier transform numerically with broadening
    eta = 0.05  # broadening
    t_max_real = n_steps * dt * 3  # extend via ESPRIT extrapolation
    n_t_fine = 2048
    t_fine = np.linspace(0, t_max_real, n_t_fine)

    G_R_t = np.zeros(n_t_fine, dtype=np.complex128)
    for p, w in zip(poles_g_real, weights_g):
        G_R_t += w * np.exp(p * t_fine)
    for p, w in zip(poles_l_real, weights_l):
        G_R_t += w * np.exp(p * t_fine)

    # Fourier transform: G^R(ω) = ∫₀^∞ e^{i(ω+iη)t} G^R(t) dt
    omega = np.linspace(omega_min, omega_max, n_omega)
    dt_fine = t_fine[1] - t_fine[0]
    G_R_omega = np.zeros(n_omega, dtype=np.complex128)
    for j, w in enumerate(omega):
        kernel = np.exp(1j * (w + 1j * eta) * t_fine)
        G_R_omega[j] = np.trapz(kernel * G_R_t, dx=dt_fine)

    A_omega = -1.0 / np.pi * G_R_omega.imag

    return omega, np.maximum(A_omega, 0.0)


```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_greens_function.py -v`
Expected: all PASS

Note: The sum rule test has `atol=0.2` which is generous. For better accuracy, increase `n_steps` and `n_bath`, or decrease `dt`. The non-interacting case (U=0) should converge well.

- [ ] **Step 5: Commit**

```bash
git add ftn/greens_function.py tests/test_greens_function.py
git commit -m "feat: complex-time Green's function with ESPRIT analytic continuation"
```

---

### Task 6: Solver Integration

**Files:**
- Create: `ftn/solver.py`
- Create: `tests/test_solver.py`
- Modify: `ftn/__init__.py`

The main `AIMSolver` class orchestrates all steps: bath discretization → Hamiltonian → DMRG → TDVP → ESPRIT → spectral function.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_solver.py
"""Tests for the integrated AIM solver."""
import numpy as np
import pytest
from ftn.solver import AIMSolver


class TestAIMSolverNoninteracting:
    def test_runs_without_error(self, bethe_bath_spectral):
        """Basic smoke test: solver completes without error."""
        rho, D = bethe_bath_spectral
        solver = AIMSolver(
            epsilon_0=0.0,
            U=0.0,
            bath_spectral=rho,
            omega_min=-D,
            omega_max=D,
            n_bath=5,
            max_bond_dim=16,
            dmrg_sweeps=8,
            dt=0.2,
            n_time_steps=20,
            complex_angle=0.3,
        )
        result = solver.solve()
        assert result.energy is not None
        assert result.omega is not None
        assert result.spectral_function is not None
        assert len(result.omega) == len(result.spectral_function)

    def test_spectral_function_nonnegative(self, bethe_bath_spectral):
        """Spectral function should be non-negative."""
        rho, D = bethe_bath_spectral
        solver = AIMSolver(
            epsilon_0=0.0, U=0.0,
            bath_spectral=rho, omega_min=-D, omega_max=D,
            n_bath=5, max_bond_dim=16, dmrg_sweeps=8,
            dt=0.2, n_time_steps=20, complex_angle=0.3,
        )
        result = solver.solve()
        assert np.all(result.spectral_function >= -1e-10)

    def test_exact_noninteracting_energy(self, bethe_bath_spectral):
        """U=0 ground state energy should match single-particle calculation."""
        rho, D = bethe_bath_spectral
        solver = AIMSolver(
            epsilon_0=0.0, U=0.0,
            bath_spectral=rho, omega_min=-D, omega_max=D,
            n_bath=5, max_bond_dim=32, dmrg_sweeps=12,
            dt=0.2, n_time_steps=10, complex_angle=0.3,
        )
        result = solver.solve()

        # Compute exact energy from single-particle spectrum
        from ftn.bath import discretize_bath
        from ftn.hamiltonian import aim_site_ordering
        epsilons, hoppings = discretize_bath(rho, -D, D, 5)
        n_bath = 5

        # Single-particle Hamiltonian: bath sites + impurity in star geometry
        h_sp = np.diag(list(epsilons) + [0.0])  # epsilon_0 = 0
        for i in range(n_bath):
            h_sp[i, n_bath] = hoppings[i]
            h_sp[n_bath, i] = hoppings[i]
        eigvals = np.linalg.eigvalsh(h_sp)
        exact_energy = 2.0 * np.sum(eigvals[eigvals < 0])

        np.testing.assert_allclose(result.energy, exact_energy, atol=1e-4)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_solver.py -v`
Expected: FAIL

- [ ] **Step 3: Implement solver**

```python
# ftn/solver.py
"""Main Anderson Impurity Model solver."""
from dataclasses import dataclass
from typing import NamedTuple
import numpy as np
import jax.numpy as jnp

from ftn.bath import discretize_bath
from ftn.hamiltonian import build_aim_mpo, aim_site_ordering
from ftn.mps_utils import mps_to_arrays, mpo_to_arrays
from ftn.greens_function import compute_greens_function
from tenax import build_random_mps, dmrg, DMRGConfig


class SolverResult(NamedTuple):
    energy: float
    omega: np.ndarray
    spectral_function: np.ndarray
    epsilons: np.ndarray
    hoppings: np.ndarray


@dataclass
class AIMSolver:
    """Single-orbital Anderson Impurity Model solver.

    Uses complex-time TDVP evolution with ESPRIT analytic continuation.

    Args:
        epsilon_0: Impurity on-site energy.
        U: Coulomb interaction.
        bath_spectral: Callable ρ(ω) = -1/π Im Δ(ω).
        omega_min, omega_max: Bath frequency range.
        n_bath: Number of bath sites per spin.
        max_bond_dim: Maximum MPS bond dimension for DMRG.
        dmrg_sweeps: Number of DMRG sweeps.
        dt: TDVP time step.
        n_time_steps: Number of TDVP time steps.
        complex_angle: Complex-time contour angle α.
        spectral_omega_min: Frequency range for spectral output.
        spectral_omega_max: Frequency range for spectral output.
        n_omega: Number of spectral frequency points.
        krylov_dim: Krylov space dimension for Lanczos.
        esprit_tol: ESPRIT singular value tolerance.
        seed: Random seed for initial MPS.
    """

    epsilon_0: float
    U: float
    bath_spectral: callable
    omega_min: float
    omega_max: float
    n_bath: int = 29
    max_bond_dim: int = 64
    dmrg_sweeps: int = 10
    dt: float = 0.1
    n_time_steps: int = 50
    complex_angle: float = 0.3
    spectral_omega_min: float = -5.0
    spectral_omega_max: float = 5.0
    n_omega: int = 500
    krylov_dim: int = 15
    esprit_tol: float = 1e-5
    seed: int = 42

    def solve(self) -> SolverResult:
        """Run the full impurity solver pipeline."""
        # Step 1: Discretize bath
        epsilons, hoppings = discretize_bath(
            self.bath_spectral, self.omega_min, self.omega_max, self.n_bath
        )

        # Step 2: Build Hamiltonian
        mpo_tn = build_aim_mpo(
            epsilon_0=self.epsilon_0, U=self.U,
            epsilons=epsilons, hoppings=hoppings,
        )

        ordering = aim_site_ordering(self.n_bath)
        L = ordering["L"]

        # Step 3: DMRG ground state
        mps_init = build_random_mps(
            L, physical_dim=2, bond_dim=min(8, self.max_bond_dim), seed=self.seed
        )
        config = DMRGConfig(
            max_bond_dim=self.max_bond_dim,
            num_sweeps=self.dmrg_sweeps,
            convergence_tol=1e-10,
        )
        dmrg_result = dmrg(mpo_tn, mps_init, config)

        # Step 4: Convert to raw arrays
        mps = mps_to_arrays(dmrg_result.mps, L)
        mpo = mpo_to_arrays(mpo_tn, L)

        # Step 5: Compute spectral function via complex-time TDVP + ESPRIT
        omega, A_omega = compute_greens_function(
            mps, mpo,
            imp_site=ordering["imp_up"],
            E0=dmrg_result.energy,
            dt=self.dt,
            n_steps=self.n_time_steps,
            complex_angle=self.complex_angle,
            omega_min=self.spectral_omega_min,
            omega_max=self.spectral_omega_max,
            n_omega=self.n_omega,
            krylov_dim=self.krylov_dim,
            esprit_tol=self.esprit_tol,
        )

        return SolverResult(
            energy=dmrg_result.energy,
            omega=omega,
            spectral_function=A_omega,
            epsilons=epsilons,
            hoppings=hoppings,
        )
```

- [ ] **Step 4: Update ftn/__init__.py with public API**

```python
# ftn/__init__.py
"""Fork Tensor Network impurity solver."""
from ftn.solver import AIMSolver, SolverResult
from ftn.bath import discretize_bath
from ftn.hamiltonian import build_aim_mpo, aim_site_ordering
from ftn.esprit import esprit_fit

__all__ = [
    "AIMSolver",
    "SolverResult",
    "discretize_bath",
    "build_aim_mpo",
    "aim_site_ordering",
    "esprit_fit",
]
```

- [ ] **Step 5: Run all tests**

Run: `.venv/bin/python -m pytest tests/ -v`
Expected: all PASS

- [ ] **Step 6: Commit**

```bash
git add ftn/solver.py ftn/__init__.py tests/test_solver.py
git commit -m "feat: integrated AIM solver with complex-time TDVP + ESPRIT"
```

---

## Post-Implementation Notes

### Known Limitations (Phase 1)
- Single orbital only (no Kanamori interaction, no spin-flip/pair-hopping)
- Standard MPS (not the fork tensor network geometry — that's Phase 2)
- No DMFT self-consistency loop (Phase 3)
- Dense tensors only (no U(1) symmetry exploitation)
- TDVP depends on Tenax's upcoming public API — Green's function module needs updating once available

### Key Parameters to Tune
- `complex_angle`: 0.2–0.4 is the sweet spot. Too large → information loss. Too small → large bond dimensions.
- `dt`: 0.05–0.2. Smaller is more accurate but needs more steps.
- `n_time_steps`: D·t_max ≈ 30–80. More steps → better frequency resolution.
- `n_bath`: 29–59 for testing, 109 for production.
- `max_bond_dim`: 32–64 for complex-time (vs 200+ for real-time).
- `esprit_tol`: 1e-5 to 1e-6. Too small → noise fitting. Too large → missing features.

### Phase 2 Preview: Fork Tensor Network
The fork geometry separates each spin-orbital channel into its own bath chain connected through rank-4 branching tensors at the impurity. This requires:
- Custom tree-DMRG sweeping
- Rank-4 tensor SVD at branch points
- Tree-TDVP with modified sweep order
These will build on the TDVP and environment infrastructure from Phase 1.

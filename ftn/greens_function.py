"""Complex-time Green's function with ESPRIT analytic continuation.

Computes the retarded Green's function G^R(omega) for an Anderson impurity
model using MPS time evolution (TDVP) along a complex-time contour,
followed by ESPRIT fitting and Fourier transform.
"""
import numpy as np
import jax.numpy as jnp

from tenax import (
    TensorNetwork,
    DenseTensor,
    TensorIndex,
    TDVPConfig,
    fermion_site_ops,
    tdvp_step,
)
from tenax.core.index import FlowDirection
from tenax.core.symmetry import U1Symmetry

from ftn.esprit import esprit_fit


# ------------------------------------------------------------------ #
# apply_operator_to_mps                                               #
# ------------------------------------------------------------------ #


def apply_operator_to_mps(
    mps: TensorNetwork,
    operator_matrix: np.ndarray,
    site: int,
    jw_string: bool = False,
) -> TensorNetwork:
    """Apply a local operator to an MPS at a given site.

    If jw_string=True, a Jordan-Wigner F = diag(1,-1) operator is applied
    to all sites left of the target site (i < site).

    Args:
        mps:             MPS as TensorNetwork.
        operator_matrix: d x d matrix for the operator.
        site:            Site index where the operator acts.
        jw_string:       Whether to apply JW string to sites left of target.

    Returns:
        New TensorNetwork MPS with the operator applied.
    """
    L = mps.n_nodes()
    op = jnp.array(operator_matrix)
    ops = fermion_site_ops()
    F = jnp.array(ops["F"])

    new_tensors = []
    for i in range(L):
        tensor = mps.get_tensor(i)
        dense = tensor.todense()
        labels = tensor.labels()

        # Determine which axis is the physical index
        phys_axis = _find_physical_axis(labels)

        if i == site:
            # Apply the operator on the physical index
            new_dense = _apply_op_on_axis(dense, op, phys_axis)
        elif jw_string and i < site:
            # Apply F operator on the physical index
            new_dense = _apply_op_on_axis(dense, F, phys_axis)
        else:
            new_dense = dense

        # Build new DenseTensor with same indices
        new_tensor = DenseTensor(new_dense, tensor.indices)
        new_tensors.append(new_tensor)

    # Build new TensorNetwork
    result = TensorNetwork()
    for i, t in enumerate(new_tensors):
        result.add_node(i, t)
    for i in range(L - 1):
        result.connect_by_shared_label(i, i + 1)

    return result


def _find_physical_axis(labels: tuple) -> int:
    """Find the axis index corresponding to the physical label (starts with 'p')."""
    for idx, lbl in enumerate(labels):
        if isinstance(lbl, str) and lbl.startswith("p"):
            return idx
    raise ValueError(f"No physical label found in {labels}")


def _apply_op_on_axis(dense: jnp.ndarray, op: jnp.ndarray, axis: int) -> jnp.ndarray:
    """Apply operator matrix on a specific axis of a tensor.

    new_tensor[..., s', ...] = sum_s op[s', s] * tensor[..., s, ...]
    """
    # Move the target axis to the last position, apply op, move back
    dense = jnp.moveaxis(dense, axis, -1)
    # dense has shape (..., d), op has shape (d', d)
    # result = dense @ op^T gives (..., d')
    new_dense = dense @ op.T
    # Move the last axis back to the original position
    new_dense = jnp.moveaxis(new_dense, -1, axis)
    return new_dense


# ------------------------------------------------------------------ #
# mps_overlap                                                         #
# ------------------------------------------------------------------ #


def mps_overlap(bra: TensorNetwork, ket: TensorNetwork) -> complex:
    """Compute <bra|ket> by contracting transfer matrices left to right.

    Args:
        bra: MPS TensorNetwork (will be conjugated).
        ket: MPS TensorNetwork.

    Returns:
        Complex scalar <bra|ket>.
    """
    L = bra.n_nodes()
    assert ket.n_nodes() == L

    tm = None  # Transfer matrix: (chi_ket, chi_bra) or scalar

    for i in range(L):
        A_ket = ket.get_tensor(i).todense()
        A_bra = jnp.conj(bra.get_tensor(i).todense())

        labels_ket = ket.get_tensor(i).labels()
        is_left_boundary = (
            isinstance(labels_ket[0], str) and labels_ket[0].startswith("p")
        )

        if A_ket.ndim == 2:
            if is_left_boundary:
                # Shape (p, chi_r)
                if tm is None:
                    tm = jnp.einsum("pr,ps->rs", A_ket, A_bra)
                else:
                    tm = jnp.einsum("ab,pr,ps->rs", tm, A_ket, A_bra)
            else:
                # Shape (chi_l, p) - right boundary
                if tm is None:
                    tm = jnp.einsum("ap,ap->", A_ket, A_bra)
                else:
                    tm = jnp.einsum("ab,ap,bp->", tm, A_ket, A_bra)
        else:
            # Shape (chi_l, p, chi_r) - bulk site
            if tm is None:
                tm = jnp.einsum("apr,aps->rs", A_ket, A_bra)
            else:
                tm = jnp.einsum("ab,apr,bps->rs", tm, A_ket, A_bra)

    return complex(tm)


# ------------------------------------------------------------------ #
# compute_greens_function                                             #
# ------------------------------------------------------------------ #


def compute_greens_function(
    mps: TensorNetwork,
    mpo: TensorNetwork,
    imp_site: int,
    E0: float,
    dt: float,
    n_steps: int,
    complex_angle: float,
    omega_min: float,
    omega_max: float,
    n_omega: int,
    max_bond_dim: int = 64,
    krylov_dim: int = 20,
    esprit_tol: float = 1e-5,
    method: str = "esprit",
    eta: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the retarded Green's function and spectral function.

    Uses complex-time TDVP evolution along a damped contour.  For G>(t) the
    contour z = exp(-i*alpha)*t damps particle-addition excitations;
    for G<(t) the conjugate contour z* = exp(+i*alpha)*t damps particle-
    removal excitations.  After ESPRIT fitting, the spectral function is
    obtained via a direct Lehmann reconstruction.

    Args:
        mps:           Ground state MPS from DMRG.
        mpo:           Hamiltonian MPO.
        imp_site:      Impurity site index for c/c-dagger operators.
        E0:            Ground state energy.
        dt:            Real time step size.
        n_steps:       Number of TDVP time steps.
        complex_angle: Angle alpha for complex-time contour (radians).
        omega_min:     Minimum frequency for spectral function.
        omega_max:     Maximum frequency for spectral function.
        n_omega:       Number of frequency points.
        max_bond_dim:  Maximum bond dimension for TDVP.
        krylov_dim:    Krylov subspace dimension.
        esprit_tol:    ESPRIT singular value tolerance.

    Returns:
        (omega, A_omega): Frequency grid and spectral function A(omega).
    """
    ops = fermion_site_ops()

    # Normalize MPS
    norm_sq = mps_overlap(mps, mps)
    norm_sq_val = abs(norm_sq)

    # Apply c-dagger and c with JW strings to get excited states
    psi_cd = apply_operator_to_mps(mps, ops["Cd"], site=imp_site, jw_string=True)
    psi_c = apply_operator_to_mps(mps, ops["C"], site=imp_site, jw_string=True)

    # Retarded Green's function in Lehmann representation:
    #   G^R(omega) = sum_n |a_n^>|^2 / (omega - omega_n + i*eta)
    #              + sum_n |a_n^<|^2 / (omega + epsilon_n + i*eta)
    # where omega_n = E_n - E0 > 0 (particle addition energies),
    #   epsilon_n = E0 - E_n > 0 (particle removal energies),
    #   |a_n^>|^2 = |<n|c-dag|psi0>|^2, |a_n^<|^2 = |<n|c|psi0>|^2.
    #
    # Time domain:
    #   G^R(t>0) = -i * sum_n |a_n^>|^2 exp(-i*omega_n*t)
    #             - i * sum_n |a_n^<|^2 exp(+i*epsilon_n*t)
    #
    # We compute G>(t) and G<(t) via TDVP and combine:
    #   G>(t) = -i * <psi_cd | exp(-i*(H-E0)*t) | psi_cd> / norm_sq
    #   G<(t) = -i * <psi_c  | exp(+i*(H-E0)*t) | psi_c>  / norm_sq
    #   G^R(t>0) = G>(t) + G<(t)
    #
    # Note: <psi0|c = <psi_cd| (dual), so
    #   G>(t) = -i * exp(+i*E0*t) * <psi_cd|exp(-iHt)|psi_cd> / norm_sq
    # Similarly:
    #   G<(t) = -i * exp(-i*E0*t) * <psi_c|exp(+iHt)|psi_c> / norm_sq

    # Complex time contours for damping
    complex_dt_gt = np.exp(-1j * complex_angle) * dt   # for G>
    complex_dt_lt = np.exp(+1j * complex_angle) * dt   # for G<

    # Workaround: Tenax 1-site TDVP evolves by dt/2 per step (boundary bug).
    # Pass 2*dt to compensate.
    _tdvp_dt_factor = 2.0

    # --- G>(t): evolve psi_cd with exp(-iHz), z = exp(-i*alpha)*t ---
    tdvp_config_gt = TDVPConfig(
        mode="1site",
        dt=complex_dt_gt * _tdvp_dt_factor,
        time_type="real",
        num_steps=1,
        max_bond_dim=max_bond_dim,
        krylov_dim=krylov_dim,
    )

    G_greater = np.zeros(n_steps + 1, dtype=np.complex128)
    evolved_cd = psi_cd
    for step in range(n_steps + 1):
        z = step * complex_dt_gt
        overlap = mps_overlap(psi_cd, evolved_cd)
        phase = np.exp(1j * E0 * z)
        G_greater[step] = -1j * phase * overlap / norm_sq_val
        if step < n_steps:
            evolved_cd = tdvp_step(evolved_cd, mpo, tdvp_config_gt)

    # --- G<(t): evolve psi_c with exp(+iHz*), z* = exp(+i*alpha)*t ---
    tdvp_config_lt = TDVPConfig(
        mode="1site",
        dt=-complex_dt_lt * _tdvp_dt_factor,
        time_type="real",
        num_steps=1,
        max_bond_dim=max_bond_dim,
        krylov_dim=krylov_dim,
    )

    G_lesser = np.zeros(n_steps + 1, dtype=np.complex128)
    evolved_c = psi_c
    for step in range(n_steps + 1):
        zc = step * complex_dt_lt
        overlap = mps_overlap(psi_c, evolved_c)
        phase = np.exp(-1j * E0 * zc)
        G_lesser[step] = -1j * phase * overlap / norm_sq_val
        if step < n_steps:
            evolved_c = tdvp_step(evolved_c, mpo, tdvp_config_lt)

    omega = np.linspace(omega_min, omega_max, n_omega)

    if method == "direct":
        # Direct numerical Fourier transform of G^R(t) = G>(t) + G<(t)
        # Works best with real-time evolution (complex_angle=0)
        GR_t = G_greater + G_lesser
        t_arr = np.arange(n_steps + 1) * dt
        G_R_omega = np.zeros(n_omega, dtype=np.complex128)
        for iw, w in enumerate(omega):
            G_R_omega[iw] = dt * np.sum(np.exp(1j * (w + 1j * eta) * t_arr) * GR_t)

    elif method == "esprit":
        # ESPRIT fit on contour signals + Lehmann representation
        poles_gt, weights_gt = esprit_fit(
            G_greater, dt, tol=esprit_tol, filter_growing=False
        )
        poles_lt, weights_lt = esprit_fit(
            G_lesser, dt, tol=esprit_tol, filter_growing=False
        )

        # Rotate poles to real axis and use analytic Lehmann representation:
        # G^R(omega) = sum_l i*C_l / (omega + i*eta - i*xi_phys_l)
        G_R_omega = np.zeros(n_omega, dtype=np.complex128)

        for l in range(len(poles_gt)):
            xi_phys = poles_gt[l] * np.exp(1j * complex_angle)
            G_R_omega += 1j * weights_gt[l] / (omega + 1j * eta - 1j * xi_phys)

        for l in range(len(poles_lt)):
            xi_phys = poles_lt[l] * np.exp(-1j * complex_angle)
            G_R_omega += 1j * weights_lt[l] / (omega + 1j * eta - 1j * xi_phys)
    else:
        raise ValueError(f"Unknown method: {method!r}. Use 'direct' or 'esprit'.")

    A_omega = -1.0 / np.pi * G_R_omega.imag
    A_omega = np.maximum(A_omega, 0.0)

    return omega, A_omega

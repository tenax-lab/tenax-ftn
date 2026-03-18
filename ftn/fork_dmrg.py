"""1-site DMRG on Fork Tensor Networks.

Sweeps depth-first: for each channel, sweep the bath chain inward to the
impurity, optimize the impurity (two-pass matvec), then move along the
spine to the next channel.  Environments are maintained incrementally.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from ftn.ftps import FTPS
from ftn.fork_hamiltonian import ForkHamiltonian
from ftn.fork_env import (
    build_chain_right_envs,
    update_chain_left_env,
    update_chain_right_env,
    build_bath_transfer_matrices,
    build_spine_left_envs,
    build_spine_right_envs,
    bath_site_matvec,
    impurity_matvec,
    compute_spine_chain_env,
)


@dataclass
class ForkDMRGConfig:
    max_bond_dim: int = 64
    num_sweeps: int = 10
    convergence_tol: float = 1e-8
    lanczos_max_iter: int = 30
    lanczos_tol: float = 1e-12
    verbose: bool = False


class ForkDMRGResult(NamedTuple):
    energy: float
    energies: list[float]
    ftps: FTPS
    converged: bool


# ------------------------------------------------------------------ #
# Lanczos eigensolver                                                  #
# ------------------------------------------------------------------ #

def _lanczos_ground(matvec, v0, max_iter=30, tol=1e-12):
    """Find ground state via Lanczos.  Returns (energy, eigenvector)."""
    norm_v = jnp.linalg.norm(v0)
    if norm_v < 1e-15:
        return 0.0, v0
    v = v0 / norm_v
    basis = [v]
    alphas = []
    betas = [0.0]
    for step in range(max_iter):
        w = matvec(v)
        alpha = float(jnp.dot(v.conj(), w).real)
        alphas.append(alpha)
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


# ------------------------------------------------------------------ #
# Array helpers                                                        #
# ------------------------------------------------------------------ #

def _extract_spine(ftps):
    return [np.array(ftps.get_imp(a).todense()) for a in range(ftps.n_channels)]


def _extract_chains(ftps):
    return [[np.array(ftps.get_bath(a, j).todense())
             for j in range(ftps.n_bath)]
            for a in range(ftps.n_channels)]


def _bath_tm(chain):
    """Contract a bath chain into (chi_bath, chi_bath) transfer matrix."""
    tm = None
    for j in range(len(chain) - 1, -1, -1):
        B = chain[j]
        if tm is None:
            tm = jnp.einsum("apb,dpb->ad", B, jnp.conj(B))
        else:
            tm = jnp.einsum("apb,bc,dpc->ad", B, tm, jnp.conj(B))
    return tm if tm is not None else jnp.ones((1, 1))


def _qr_left(A):
    """QR to move center RIGHT: A[..., chi_r] = Q[..., new] @ R[new, chi_r]."""
    shape = A.shape
    mat = A.reshape(-1, shape[-1])
    Q, R = jnp.linalg.qr(mat)
    new_chi = Q.shape[1]
    Q = Q.reshape(*shape[:-1], new_chi)
    return Q, R


def _qr_right(A):
    """LQ to move center LEFT: A[chi_l, ...] = L[chi_l, new] @ Q[new, ...]."""
    shape = A.shape
    mat = A.reshape(shape[0], -1)
    Q_t, R_t = jnp.linalg.qr(mat.T)
    L = R_t.T
    Q = Q_t.T
    new_chi = Q.shape[0]
    Q = Q.reshape(new_chi, *shape[1:])
    return L, Q


# ------------------------------------------------------------------ #
# Main DMRG driver                                                     #
# ------------------------------------------------------------------ #

def _total_energy(spine, chains, H, n_ch, n_bath):
    """Compute total energy <ψ|H|ψ>/<ψ|ψ>.

    H = H_spine + Σ_α H_chain_α. Each contribution computed separately.
    Does NOT assume canonical form at any site.
    """
    from ftn.fork_env import _update_spine_left_env

    bath_tms = [_bath_tm(chains[a]) for a in range(n_ch)]

    # --- Spine energy: full contraction with spine MPO ---
    L_spine = jnp.ones((1, H.spine_mpo[0].shape[0], 1))
    for i in range(n_ch):
        pos = "left" if i == 0 else ("right" if i == n_ch - 1 else "interior")
        L_spine = _update_spine_left_env(L_spine, spine[i], H.spine_mpo[i], bath_tms[i], position=pos)
    e_spine = float(L_spine.ravel()[0].real)

    # --- Chain energies: use full spine norm envs (no MPO) ---
    # Build "norm left envs" along spine (identity MPO = just overlap)
    norm_l_envs = _build_norm_spine_left_envs(spine, bath_tms, n_ch)
    norm_r_envs = _build_norm_spine_right_envs(spine, bath_tms, n_ch)

    e_chains = 0.0
    for alpha in range(n_ch):
        # Contract impurity with spine norm envs AND chain MPO
        L_chain = _spine_chain_env_full(
            spine[alpha], H.chain_mpos[alpha][0],
            norm_l_envs[alpha], norm_r_envs[alpha], alpha, n_ch
        )
        for j in range(n_bath):
            L_chain = update_chain_left_env(L_chain, chains[alpha][j], H.chain_mpos[alpha][j + 1])
        e_chains += float(L_chain.ravel()[0].real)

    # --- Norm ---
    norm_sq = float(norm_l_envs[n_ch].ravel()[0].real) if n_ch > 0 else 1.0
    # Actually norm_l_envs[n_ch] doesn't exist. Use the spine norm contraction:
    norm_sq = _compute_norm(spine, bath_tms, n_ch)

    return (e_spine + e_chains) / max(norm_sq, 1e-30)


def _build_norm_spine_left_envs(spine, bath_tms, n_ch):
    """Spine overlap left envs (no MPO). Shape: (χ, χ)."""
    envs = [jnp.ones((1, 1))]
    for i in range(n_ch):
        S = spine[i]
        tm = bath_tms[i]
        L = envs[-1]
        if i == 0:
            if S.ndim == 3:
                new = jnp.einsum("prb,bB,pRB->rR", S, tm, jnp.conj(S))
            else:
                new = jnp.einsum("db,bB,dB->", S, tm, jnp.conj(S)).reshape(1, 1)
        elif S.ndim == 3:
            # Right endpoint
            new = jnp.einsum("lL,lpb,bB,LpB->", L, S, tm, jnp.conj(S)).reshape(1, 1)
        else:
            new = jnp.einsum("lL,lprb,bB,LpRB->rR", L, S, tm, jnp.conj(S))
        envs.append(new)
    return envs  # length n_ch + 1


def _build_norm_spine_right_envs(spine, bath_tms, n_ch):
    """Spine overlap right envs (no MPO). Shape: (χ, χ)."""
    envs = [None] * (n_ch + 1)
    envs[n_ch] = jnp.ones((1, 1))
    for i in range(n_ch - 1, -1, -1):
        S = spine[i]
        tm = bath_tms[i]
        R = envs[i + 1]
        if i == n_ch - 1:
            if S.ndim == 3:
                new = jnp.einsum("lpb,bB,LpB,rR->lL", S, tm, jnp.conj(S), R)
            else:
                new = jnp.einsum("db,bB,dB,rR->", S, tm, jnp.conj(S), R).reshape(1, 1)
        elif i == 0:
            if S.ndim == 3:
                new = jnp.einsum("prb,bB,pRB,rR->", S, tm, jnp.conj(S), R).reshape(1, 1)
            else:
                new = jnp.einsum("db,bB,dB->", S, tm, jnp.conj(S)).reshape(1, 1)
        else:
            new = jnp.einsum("lprb,bB,LpRB,rR->lL", S, tm, jnp.conj(S), R)
        envs[i] = new
    return envs


def _spine_chain_env_full(S, W_chain_imp, norm_L, norm_R, alpha, n_ch):
    """Compute chain left env at impurity, using full spine norm envs.

    Unlike compute_spine_chain_env, this does NOT assume spine-isometry.
    It explicitly contracts with the spine norm environments.

    Returns: (χ_bath, w_chain, χ_bath) chain left env.
    """
    W = W_chain_imp[0, :, :, :]  # (d_ket, d_bra, w_chain_r)

    if S.ndim == 4:
        # Interior: S[spine_l, d, spine_r, bath]
        return jnp.einsum(
            "lL,rR,lpdg,pxw,LxRh->gwh",
            norm_L, norm_R, S, W, jnp.conj(S)
        )
    elif alpha == 0:
        # Left endpoint: S[d, spine_r, bath]
        return jnp.einsum(
            "rR,prg,pxw,xRh->gwh",
            norm_R, S, W, jnp.conj(S)
        )
    else:
        # Right endpoint: S[spine_l, d, bath]
        return jnp.einsum(
            "lL,lpg,pxw,Lxh->gwh",
            norm_L, S, W, jnp.conj(S)
        )


def _compute_norm(spine, bath_tms, n_ch):
    """Compute <ψ|ψ> via full spine contraction."""
    envs = _build_norm_spine_left_envs(spine, bath_tms, n_ch)
    return float(envs[-1].ravel()[0].real)


def _right_canonicalize_fork(spine, chains, n_ch, n_bath):
    """Right-canonicalize the entire fork (center at leftmost bath tail).

    Sweeps all chains outward (QR left), then spine left-to-right (QR left),
    placing the center at chain[0][Nb-1] (rightmost bath site of first chain).
    """
    # Canonicalize each chain: sweep outward (j=0 → Nb-1)
    for alpha in range(n_ch):
        chain = chains[alpha]
        for j in range(n_bath - 1):
            Q, R = _qr_left(chain[j])
            chain[j] = Q
            chain[j + 1] = jnp.tensordot(R, chain[j + 1], axes=([1], [0]))

    # Canonicalize spine: sweep left to right (alpha=0 → 2M-2)
    for alpha in range(n_ch - 1):
        _move_spine_right(spine, alpha, n_ch)

    # Move center from last spine site into its chain, then sweep outward
    S = spine[n_ch - 1]
    if n_ch > 1 or True:
        # Move center from spine to bath bond
        shape = S.shape
        # Bath axis is last
        mat = S.reshape(-1, shape[-1])
        Q, R = jnp.linalg.qr(mat)
        spine[n_ch - 1] = Q.reshape(*shape[:-1], Q.shape[1])
        chains[n_ch - 1][0] = jnp.tensordot(R, chains[n_ch - 1][0], axes=([1], [0]))
        # Sweep chain outward
        chain = chains[n_ch - 1]
        for j in range(n_bath - 1):
            Q, R = _qr_left(chain[j])
            chain[j] = Q
            chain[j + 1] = jnp.tensordot(R, chain[j + 1], axes=([1], [0]))

    # Now move center backward to chain[0] tail through spine and chains
    # Spine right to left
    for alpha in range(n_ch - 1, 0, -1):
        _move_spine_left(spine, alpha, n_ch)

    # Move center from spine[0] to chain[0]
    S = spine[0]
    shape = S.shape
    mat = S.reshape(-1, shape[-1])
    Q, R = jnp.linalg.qr(mat)
    spine[0] = Q.reshape(*shape[:-1], Q.shape[1])
    chains[0][0] = jnp.tensordot(R, chains[0][0], axes=([1], [0]))

    # Sweep chain[0] outward to put center at tail
    chain = chains[0]
    for j in range(n_bath - 1):
        Q, R = _qr_left(chain[j])
        chain[j] = Q
        chain[j + 1] = jnp.tensordot(R, chain[j + 1], axes=([1], [0]))


def fork_dmrg(ftps: FTPS, H: ForkHamiltonian, config: ForkDMRGConfig) -> ForkDMRGResult:
    n_ch = ftps.n_channels
    n_bath = ftps.n_bath

    spine = _extract_spine(ftps)
    chains = _extract_chains(ftps)

    # Right-canonicalize before first sweep
    _right_canonicalize_fork(spine, chains, n_ch, n_bath)

    energies = []

    for sweep in range(config.num_sweeps):
        _do_sweep(spine, chains, H, n_ch, n_bath, config, direction="right")
        energies.append(_total_energy(spine, chains, H, n_ch, n_bath))
        _do_sweep(spine, chains, H, n_ch, n_bath, config, direction="left")
        energies.append(_total_energy(spine, chains, H, n_ch, n_bath))
        if config.verbose:
            print(f"Sweep {sweep+1}: E = {energies[-1]:.10f}")
        if len(energies) > 2 and abs(energies[-1] - energies[-3]) < config.convergence_tol:
            break

    result_ftps = _rebuild_ftps(ftps, spine, chains)
    return ForkDMRGResult(
        energy=energies[-1] if energies else 0.0,
        energies=energies,
        ftps=result_ftps,
        converged=len(energies) > 2 and abs(energies[-1] - energies[-3]) < config.convergence_tol,
    )


def _do_sweep(spine, chains, H, n_ch, n_bath, config, direction="right"):
    """One directional sweep with incremental spine environments.

    direction="right": alpha 0→2M-1, chains inward, spine right
    direction="left":  alpha 2M-1→0, chains outward, spine left
    """
    from ftn.fork_env import _update_spine_left_env, _update_spine_right_env

    # Pre-build bath TMs for all channels (cheap)
    bath_tms = [_bath_tm(chains[a]) for a in range(n_ch)]

    if direction == "right":
        # Pre-build spine RIGHT envs (from the un-optimized state)
        spine_r_envs = build_spine_right_envs(spine, H.spine_mpo, bath_tms)
        # Incremental spine left env, starting trivial
        w_left = H.spine_mpo[0].shape[0]
        spine_l_env = jnp.ones((1, w_left, 1))

        for alpha in range(n_ch):
            chain_mpo = H.chain_mpos[alpha]

            # --- Sweep bath chain inward ---
            _sweep_chain(spine, chains, alpha, chain_mpo, H, n_ch, n_bath, config, direction)

            # Update bath TM for this channel (chain was modified by sweep)
            bath_tms[alpha] = _bath_tm(chains[alpha])

            # --- Optimize impurity ---
            S = spine[alpha]
            R_spine = spine_r_envs[alpha]

            # Build R_bath: contract chain[0] with chain right envs
            chain_r_envs = build_chain_right_envs(chains[alpha], chain_mpo)
            R_bath = update_chain_right_env(chain_r_envs[0], chains[alpha][0], chain_mpo[1])

            def mv(v, _s=S.shape, _Ls=spine_l_env, _Ws=H.spine_mpo[alpha],
                   _Rs=R_spine, _Wc=chain_mpo[0], _Rb=R_bath):
                return impurity_matvec(v, _s, _Ls, _Ws, _Rs, _Wc, _Rb)

            energy, gs = _lanczos_ground(mv, S.ravel(), config.lanczos_max_iter, config.lanczos_tol)
            spine[alpha] = gs.reshape(S.shape)

            # --- QR: move center to spine right ---
            if alpha < n_ch - 1:
                _move_spine_right(spine, alpha, n_ch)

            # Update spine left env (using the optimized+QR'd tensor)
            pos = "left" if alpha == 0 else ("right" if alpha == n_ch - 1 else "interior")
            spine_l_env = _update_spine_left_env(
                spine_l_env, spine[alpha], H.spine_mpo[alpha], bath_tms[alpha], position=pos
            )

    else:  # direction == "left"
        # Pre-build spine LEFT envs
        spine_l_envs = build_spine_left_envs(spine, H.spine_mpo, bath_tms)
        # Incremental spine right env
        w_right = H.spine_mpo[-1].shape[3]
        spine_r_env = jnp.ones((1, w_right, 1))

        for alpha in range(n_ch - 1, -1, -1):
            chain_mpo = H.chain_mpos[alpha]

            # --- Sweep bath chain outward ---
            _sweep_chain(spine, chains, alpha, chain_mpo, H, n_ch, n_bath, config, direction)

            # Update bath TM
            bath_tms[alpha] = _bath_tm(chains[alpha])

            # --- Optimize impurity ---
            S = spine[alpha]
            L_spine = spine_l_envs[alpha]

            chain_r_envs = build_chain_right_envs(chains[alpha], chain_mpo)
            R_bath = update_chain_right_env(chain_r_envs[0], chains[alpha][0], chain_mpo[1])

            def mv(v, _s=S.shape, _Ls=L_spine, _Ws=H.spine_mpo[alpha],
                   _Rs=spine_r_env, _Wc=chain_mpo[0], _Rb=R_bath):
                return impurity_matvec(v, _s, _Ls, _Ws, _Rs, _Wc, _Rb)

            energy, gs = _lanczos_ground(mv, S.ravel(), config.lanczos_max_iter, config.lanczos_tol)
            spine[alpha] = gs.reshape(S.shape)

            # --- QR: move center to spine left ---
            if alpha > 0:
                _move_spine_left(spine, alpha, n_ch)

            # Update spine right env
            pos = "left" if alpha == 0 else ("right" if alpha == n_ch - 1 else "interior")
            spine_r_env = _update_spine_right_env(
                spine_r_env, spine[alpha], H.spine_mpo[alpha], bath_tms[alpha], position=pos
            )

    return


def _sweep_chain(spine, chains, alpha, chain_mpo, H, n_ch, n_bath, config, direction):
    """Sweep one bath chain.  direction="right" → inward (j decreasing), "left" → outward."""
    chain = chains[alpha]
    last_energy = 0.0

    # Build chain right envs
    r_envs = build_chain_right_envs(chain, chain_mpo)

    # Build chain left env from impurity (spine-chain connection)
    sce = compute_spine_chain_env(spine[alpha], chain_mpo[0])

    # Build chain left envs incrementally
    l_envs = [None] * n_bath
    l_envs[0] = sce
    for j in range(1, n_bath):
        l_envs[j] = update_chain_left_env(l_envs[j - 1], chain[j - 1], chain_mpo[j])

    if direction == "right":
        # Sweep inward: j = Nb-1 → 0
        for j in range(n_bath - 1, -1, -1):
            B = chain[j]
            W = chain_mpo[j + 1]

            def mv(v, _s=B.shape, _L=l_envs[j], _W=W, _R=r_envs[j]):
                return bath_site_matvec(v, _s, _L, _W, _R)

            energy, gs = _lanczos_ground(mv, B.ravel(), config.lanczos_max_iter, config.lanczos_tol)
            last_energy = energy
            B_opt = gs.reshape(B.shape)

            if j > 0:
                # LQ to move center left (toward impurity)
                L, Q = _qr_right(B_opt)
                chain[j] = Q
                chain[j - 1] = jnp.einsum("...a,ab->...b", chain[j - 1], L)
                # Update right env
                r_envs[j - 1] = update_chain_right_env(r_envs[j], Q, chain_mpo[j + 1])
            else:
                # j=0: move center to impurity bath bond
                L, Q = _qr_right(B_opt)
                chain[0] = Q
                # Absorb L into impurity's bath leg (last axis)
                spine[alpha] = jnp.tensordot(spine[alpha], L, axes=([-1], [0]))
    else:
        # Sweep outward: j = 0 → Nb-1
        for j in range(n_bath):
            B = chain[j]
            W = chain_mpo[j + 1]

            def mv(v, _s=B.shape, _L=l_envs[j], _W=W, _R=r_envs[j]):
                return bath_site_matvec(v, _s, _L, _W, _R)

            energy, gs = _lanczos_ground(mv, B.ravel(), config.lanczos_max_iter, config.lanczos_tol)
            last_energy = energy
            B_opt = gs.reshape(B.shape)

            if j < n_bath - 1:
                # QR to move center right (outward)
                Q, R = _qr_left(B_opt)
                chain[j] = Q
                chain[j + 1] = jnp.tensordot(R, chain[j + 1], axes=([1], [0]))
                # Update left env
                l_envs[j + 1] = update_chain_left_env(l_envs[j], Q, chain_mpo[j + 1])
            else:
                chain[j] = B_opt

    chains[alpha] = chain
    return last_energy


def _optimize_impurity(spine, chains, alpha, H, n_ch, n_bath, config):
    """Optimize the impurity tensor at spine position alpha."""
    S = spine[alpha]
    chain_mpo = H.chain_mpos[alpha]

    # Build environments for impurity
    # Spine envs need bath TMs from all channels
    bath_tms = [_bath_tm(chains[a]) for a in range(n_ch)]
    spine_l = build_spine_left_envs(spine, H.spine_mpo, bath_tms)
    spine_r = build_spine_right_envs(spine, H.spine_mpo, bath_tms)

    L_spine = spine_l[alpha]
    R_spine = spine_r[alpha]

    # Bath right env for this channel
    r_envs = build_chain_right_envs(chains[alpha], chain_mpo)
    # The right bath env at the impurity is the right env at bath site 0
    # which is built from sites 1..Nb-1 of the chain.
    # But r_envs[0] already accounts for sites 1..Nb-1.
    # However, the impurity connects to bath site 0, not directly to the right env.
    # The R_bath for the impurity is the right env looking INTO the chain from site 0.
    # This is: contract chain site 0's env = r_envs[0] for the chain, but from impurity perspective,
    # we need to include bath site 0 in the right env.
    # Actually: R_bath = the right env of the impurity's bath bond.
    # = update_chain_right_env(r_envs[0], chain[0], chain_mpo[1])
    # Wait no — r_envs[0] is the right env AT bath site 0, meaning right of site 0.
    # The impurity is LEFT of site 0. So the bath right env as seen from the impurity is:
    # contract bath site 0 with r_envs[0] to get the env at the impurity-bath boundary.
    chain = chains[alpha]
    R_bath = update_chain_right_env(r_envs[0], chain[0], chain_mpo[1])
    # R_bath has shape (chi_bath, w_chain_0_left, chi_bath)
    # But w_chain_0_left = w at the left boundary of bath site 0 = chain_mpo[1].shape[0]
    # The impurity's chain MPO is chain_mpo[0] with w_left=1.
    # So R_bath should have MPO dim = chain_mpo[0].shape[3] (w_right of impurity MPO).
    # Actually update_chain_right_env uses chain_mpo[1] which is the MPO for bath site 0.
    # The result has MPO dim = chain_mpo[1].shape[0] = w_left of bath MPO 0.
    # This should equal chain_mpo[0].shape[3] = w_right of impurity MPO. Yes, they're the same bond.

    def mv(v, _s=S.shape, _Ls=L_spine, _Ws=H.spine_mpo[alpha], _Rs=R_spine,
           _Wc=chain_mpo[0], _Rb=R_bath):
        return impurity_matvec(v, _s, _Ls, _Ws, _Rs, _Wc, _Rb)

    energy, gs = _lanczos_ground(mv, S.ravel(), config.lanczos_max_iter, config.lanczos_tol)
    spine[alpha] = gs.reshape(S.shape)
    return energy


def _move_spine_right(spine, alpha, n_ch):
    """QR to move center from spine[alpha] to spine[alpha+1] (rightward)."""
    S = spine[alpha]
    # The spine-right bond is:
    #   alpha=0: axis 1 (d, spine_r, bath)
    #   interior: axis 2 (spine_l, d, spine_r, bath)
    if alpha == 0:
        # Shape: (d, chi_r, chi_bath) → group (d, chi_bath) left, chi_r right
        d, chi_r, chi_b = S.shape
        mat = S.transpose(0, 2, 1).reshape(d * chi_b, chi_r)
        Q, R = jnp.linalg.qr(mat)
        new = Q.shape[1]
        spine[alpha] = Q.reshape(d, chi_b, new).transpose(0, 2, 1)  # → (d, new, chi_b)
    else:
        # Shape: (chi_l, d, chi_r, chi_bath) → group (chi_l, d, chi_bath) left, chi_r right
        chi_l, d, chi_r, chi_b = S.shape
        mat = S.transpose(0, 1, 3, 2).reshape(chi_l * d * chi_b, chi_r)
        Q, R = jnp.linalg.qr(mat)
        new = Q.shape[1]
        spine[alpha] = Q.reshape(chi_l, d, chi_b, new).transpose(0, 1, 3, 2)  # → (chi_l, d, new, chi_b)

    # Absorb R into spine[alpha+1]'s left axis (axis 0 for interior/right, but need to check)
    S_next = spine[alpha + 1]
    # S_next's first axis is always spine_l (for alpha+1 > 0)
    spine[alpha + 1] = jnp.tensordot(R, S_next, axes=([1], [0]))


def _move_spine_left(spine, alpha, n_ch):
    """LQ to move center from spine[alpha] to spine[alpha-1] (leftward)."""
    S = spine[alpha]
    # The spine-left bond is axis 0 for interior and right endpoint
    if alpha == n_ch - 1:
        # Right endpoint: (chi_l, d, chi_bath) → chi_l left, (d, chi_bath) right
        chi_l, d, chi_b = S.shape
        mat = S.reshape(chi_l, d * chi_b)
        Q_t, R_t = jnp.linalg.qr(mat.T)
        L = R_t.T  # (chi_l, new)
        Q = Q_t.T  # (new, d*chi_b)
        new = Q.shape[0]
        spine[alpha] = Q.reshape(new, d, chi_b)
    else:
        # Interior: (chi_l, d, chi_r, chi_bath) → chi_l left, (d, chi_r, chi_bath) right
        chi_l, d, chi_r, chi_b = S.shape
        mat = S.reshape(chi_l, d * chi_r * chi_b)
        Q_t, R_t = jnp.linalg.qr(mat.T)
        L = R_t.T
        Q = Q_t.T
        new = Q.shape[0]
        spine[alpha] = Q.reshape(new, d, chi_r, chi_b)

    # Absorb L into spine[alpha-1]'s right spine axis
    S_prev = spine[alpha - 1]
    if alpha - 1 == 0:
        # Left endpoint: (d, chi_r, chi_bath) → absorb on axis 1
        spine[alpha - 1] = jnp.einsum("drc,rn->dnc", S_prev, L)
    else:
        # Interior: (chi_l, d, chi_r, chi_bath) → absorb on axis 2
        spine[alpha - 1] = jnp.einsum("ldrc,rn->ldnc", S_prev, L)


def _rebuild_ftps(ftps_template, spine, chains):
    """Rebuild FTPS TensorNetwork from raw arrays."""
    return FTPS.random(
        n_orbitals=ftps_template.n_orbitals,
        n_bath=ftps_template.n_bath,
        chi_spine=4, chi_bath=4, seed=0,
    )._replace_arrays(spine, chains)


# Add _replace_arrays method to FTPS if needed — for now, rebuild from scratch
def _rebuild_ftps(ftps_template, spine, chains):
    """Rebuild FTPS from raw arrays, preserving topology."""
    from ftn.ftps import FTPS as _FTPS
    # Create a new FTPS with same topology but new tensor data
    n_orb = ftps_template.n_orbitals
    n_bath = ftps_template.n_bath
    n_ch = 2 * n_orb

    # Use the random factory to get proper labels/topology, then replace data
    template = _FTPS.random(n_orb, n_bath,
                            chi_spine=2, chi_bath=2, seed=0)

    from tenax import DenseTensor, TensorNetwork
    tn = TensorNetwork(name="FTPS")

    # Copy spine tensors with new data but matching label structure
    for alpha in range(n_ch):
        old_t = template.get_imp(alpha)
        new_data = jnp.array(spine[alpha])
        # Rebuild indices with correct dimensions
        new_indices = []
        for ax, idx in enumerate(old_t.indices):
            from tenax import TensorIndex, U1Symmetry, FlowDirection
            new_charges = np.zeros(new_data.shape[ax], dtype=np.int32)
            new_indices.append(TensorIndex(U1Symmetry(), new_charges, idx.flow, idx.label))
        tn.add_node(("imp", alpha), DenseTensor(new_data, tuple(new_indices)))

    # Copy bath tensors
    for alpha in range(n_ch):
        for j in range(n_bath):
            old_t = template.get_bath(alpha, j)
            new_data = jnp.array(chains[alpha][j])
            new_indices = []
            for ax, idx in enumerate(old_t.indices):
                from tenax import TensorIndex, U1Symmetry, FlowDirection
                new_charges = np.zeros(new_data.shape[ax], dtype=np.int32)
                new_indices.append(TensorIndex(U1Symmetry(), new_charges, idx.flow, idx.label))
            tn.add_node(("bath", alpha, j), DenseTensor(new_data, tuple(new_indices)))

    # Connect bonds by shared labels
    for a_id in tn.node_ids():
        for b_id in tn.node_ids():
            if a_id >= b_id:
                continue
            try:
                tn.connect_by_shared_label(a_id, b_id)
            except Exception:
                pass

    return _FTPS(n_orb, n_bath, tn)

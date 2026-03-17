"""Fork environment building and matvecs for DMRG on fork tensor networks.

Provides functions to build left/right environments along bath chains and the
spine, plus local matvec operations for bath sites, bond tensors, and impurity
sites (two-pass: spine MPO + chain MPO contributions).
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from tenax import qr as tenax_qr

from ftn.ftps import FTPS, _chain_label, _spine_label


# ---------------------------------------------------------------------------
# Chain (bath) environment updates
# ---------------------------------------------------------------------------

def update_chain_left_env(L, B, W):
    """Update left environment by absorbing one bath site.

    Parameters
    ----------
    L : array (chi_bra, w_l, chi_ket)
        Left environment.
    B : array (chi_l, d, chi_r)
        Bath MPS tensor at this site.
    W : array (w_l, d_ket, d_bra, w_r)
        MPO tensor at this site.

    Returns
    -------
    L' : array (chi_r_bra, w_r, chi_r_ket)
    """
    # L[i,w,j] B*[i,s',k] W[w,s,s',x] B[j,s,l] -> L'[k,x,l]
    return jnp.einsum("iwj,isk,wsqx,jql->kxl", L, B, W, B)


def update_chain_right_env(R, B, W):
    """Update right environment by absorbing one bath site.

    Parameters
    ----------
    R : array (chi_bra, w_r, chi_ket)
        Right environment.
    B : array (chi_l, d, chi_r)
        Bath MPS tensor at this site.
    W : array (w_l, d_ket, d_bra, w_r)
        MPO tensor at this site.

    Returns
    -------
    R' : array (chi_l_bra, w_l, chi_l_ket)
    """
    # R[k,x,l] B*[i,s',k] W[w,s,s',x] B[j,s,l] -> R'[i,w,j]
    return jnp.einsum("kxl,isk,wsqx,jql->iwj", R, B, W, B)


# ---------------------------------------------------------------------------
# Build chain environments
# ---------------------------------------------------------------------------

def build_chain_right_envs(chain, chain_mpo):
    """Build right environments for all bath sites in a chain.

    Parameters
    ----------
    chain : list of n_bath arrays
        Bath site tensors (raw arrays).
    chain_mpo : list of (n_bath + 1) arrays
        Chain MPO tensors. Index 0 is the impurity site; indices 1..n_bath
        correspond to bath sites 0..n_bath-1.

    Returns
    -------
    r_envs : list of n_bath arrays
        r_envs[j] is the right environment for optimizing bath site j.
    """
    n_bath = len(chain)
    R = jnp.ones((1, 1, 1))  # trivial right boundary
    r_envs = [None] * n_bath
    for j in range(n_bath - 1, -1, -1):
        r_envs[j] = R
        if j > 0:
            R = update_chain_right_env(R, chain[j], chain_mpo[j + 1])
    return r_envs


def build_chain_left_envs(chain, chain_mpo, spine_chain_env):
    """Build left environments for all bath sites in a chain.

    Parameters
    ----------
    chain : list of n_bath arrays
        Bath site tensors.
    chain_mpo : list of (n_bath + 1) arrays
        Chain MPO. Index 0 is the impurity site.
    spine_chain_env : array (chi_bath, w_chain_r, chi_bath)
        Left boundary from the impurity site (output of
        ``compute_spine_chain_env``).

    Returns
    -------
    l_envs : list of n_bath arrays
        l_envs[j] is the left environment for optimizing bath site j.
    """
    n_bath = len(chain)
    L = spine_chain_env
    l_envs = [None] * n_bath
    for j in range(n_bath):
        l_envs[j] = L
        if j < n_bath - 1:
            L = update_chain_left_env(L, chain[j], chain_mpo[j + 1])
    return l_envs


# ---------------------------------------------------------------------------
# Spine-chain interface environment
# ---------------------------------------------------------------------------

def compute_spine_chain_env(S, W_chain_imp):
    """Compute the left boundary for a bath chain from the impurity tensor.

    Contracts the impurity tensor (bra and ket) with the impurity site of
    the chain MPO, summing over all legs except the bath bond.

    Parameters
    ----------
    S : array
        Impurity site raw array. Rank-3 (left or right endpoint) or rank-4
        (interior). The bath bond is always the *last* axis.
    W_chain_imp : array (w_l, d_ket, d_bra, w_r)
        Chain MPO tensor at the impurity site (``chain_mpo[0]``).
        Typically w_l = 1.

    Returns
    -------
    env : array (chi_bath, w_r, chi_bath)
    """
    # Squeeze the trivial left MPO bond (w_l = 1).
    W = W_chain_imp[0]  # shape (d_ket, d_bra, w_r)

    ndim = S.ndim
    if ndim == 2:
        # Degenerate: S[d, bath]
        # env[b, x, c] = sum_{d, d'} S[d', b] * W[d, d', x] * S[d, c]
        return jnp.einsum("qb,pqx,pc->bxc", S, W, S)
    elif ndim == 3:
        # Endpoint: S has shape (a, d, bath) or (d, a, bath).
        # The bath index is the last one.  The other two are either
        # (d, spine_r) for left endpoint or (spine_l, d) for right endpoint.
        # In either case the non-bath, non-physical index gets contracted
        # between bra and ket.
        #
        # We need to figure out which axis is physical (dim matches W's d).
        # Physical dim = W.shape[0] (= d_ket = d_bra).
        d = W.shape[0]
        if S.shape[0] == d and S.shape[1] != d:
            # Left endpoint: S[d, spine_r, bath]
            return jnp.einsum("qrb,pqx,prc->bxc", S, W, S)
        elif S.shape[1] == d and S.shape[0] != d:
            # Right endpoint: S[spine_l, d, bath]
            return jnp.einsum("lqb,pqx,lpc->bxc", S, W, S)
        else:
            # Ambiguous (d == spine_dim). Use position convention:
            # For 3-leg impurity tensors, the ordering from FTPS tells us:
            #   left endpoint (alpha=0):  (d, spine_r, bath)
            #   right endpoint:           (spine_l, d, bath)
            # We'll try left endpoint first (d first).
            # Actually, if both dims equal d, it doesn't matter for the
            # contraction since we sum over the "other" index with identity.
            return jnp.einsum("qrb,pqx,prc->bxc", S, W, S)
    elif ndim == 4:
        # Interior: S[spine_l, d, spine_r, bath]
        return jnp.einsum("lqrb,pqx,lprc->bxc", S, W, S)
    else:
        raise ValueError(f"Unexpected impurity tensor rank {ndim}")


# ---------------------------------------------------------------------------
# Bath transfer matrices (for spine environments)
# ---------------------------------------------------------------------------

def build_bath_transfer_matrices(ftps):
    """Build bath transfer matrices for all channels.

    For each channel alpha, contract the entire bath chain to produce a
    transfer matrix T[i, j] = <chain_bra | chain_ket> connecting the bath
    bond of the impurity site (bra index i, ket index j).

    Parameters
    ----------
    ftps : FTPS
        The fork tensor product state.

    Returns
    -------
    tms : list of n_channels 2-D arrays
        tms[alpha] has shape (chi_bath, chi_bath).
    """
    n_channels = ftps.n_channels
    tms = []
    for alpha in range(n_channels):
        # Start from trivial right boundary (1, 1)
        tm = jnp.ones((1, 1))
        for j in range(ftps.n_bath - 1, -1, -1):
            B = jnp.array(ftps.get_bath(alpha, j).todense())
            # tm[r_bra, r_ket], B[l, d, r]
            # new_tm[l_bra, l_ket] = sum_{d, r_bra, r_ket} B[l_bra, d, r_bra] * B[l_ket, d, r_ket] * tm[r_bra, r_ket]
            tm = jnp.einsum("idr,jdr,rs->ij", B, B, tm)
        tms.append(tm)
    return tms


# ---------------------------------------------------------------------------
# Spine environments
# ---------------------------------------------------------------------------

def _update_spine_left_env(L, S, W, tm):
    """Update spine left environment by absorbing one impurity site.

    L  : (chi_bra, w, chi_ket) or (1, 1, 1) at boundary.
    S  : impurity raw array (rank 2, 3, or 4).
    W  : spine MPO tensor (w_l, d_ket, d_bra, w_r).
    tm : bath transfer matrix (chi_bath, chi_bath) for this channel.

    Returns new left env of shape (chi_spine_r_bra, w_r, chi_spine_r_ket)
    where chi_spine_r is the right spine bond dim (1 if endpoint).
    """
    ndim = S.ndim
    if ndim == 2:
        # Degenerate single-site: S[d, bath]
        # L'[1, w', 1] = sum L[1,w,1] * S[d',b1] * W[w,d,d',w'] * S[d,b2] * tm[b1,b2]
        return jnp.einsum(
            "iwj,qm,wpqx,pn,mn->x", L, S, W, S, tm
        ).reshape(1, -1, 1)
    elif ndim == 3:
        d = W.shape[1]
        # Determine if left endpoint: S[d, spine_r, bath] or right endpoint: S[spine_l, d, bath]
        if S.shape[0] == d and (S.shape[1] != d or L.shape[0] == 1):
            # Left endpoint: S[d, spine_r, bath]
            # L is (1, w, 1).
            # L'[r_bra, w', r_ket] = sum L[1,w,1] * S[d',r_bra,b1] * W[w,d,d',w'] * S[d,r_ket,b2] * tm[b1,b2]
            return jnp.einsum(
                "iwj,qkm,wpqx,pln,mn->kxl", L, S, W, S, tm
            )
        else:
            # Right endpoint: S[spine_l, d, bath]
            # L'[1, w', 1] (no right spine bond)
            # L'[w'] = sum L[l1,w,l2] * S[l1,d',b1] * W[w,d,d',w'] * S[l2,d,b2] * tm[b1,b2]
            return jnp.einsum(
                "iwj,iqm,wpqx,jpn,mn->x", L, S, W, S, tm
            ).reshape(1, -1, 1)
    elif ndim == 4:
        # Interior: S[spine_l, d, spine_r, bath]
        # L'[r_bra, w', r_ket] = sum L[l1,w,l2] * S[l1,d',r1,b1] * W[w,d,d',w'] * S[l2,d,r2,b2] * tm[b1,b2]
        return jnp.einsum(
            "iwj,iqkm,wpqx,jpln,mn->kxl", L, S, W, S, tm
        )
    else:
        raise ValueError(f"Unexpected rank {ndim}")


def _update_spine_right_env(R, S, W, tm):
    """Update spine right environment by absorbing one impurity site.

    R  : (chi_bra, w, chi_ket) or (1, 1, 1) at boundary.
    S  : impurity raw array (rank 2, 3, or 4).
    W  : spine MPO tensor (w_l, d_ket, d_bra, w_r).
    tm : bath transfer matrix (chi_bath, chi_bath) for this channel.

    Returns new right env of shape (chi_spine_l_bra, w_l, chi_spine_l_ket).
    """
    ndim = S.ndim
    if ndim == 2:
        # Degenerate: S[d, bath]
        return jnp.einsum(
            "kxl,qm,wpqx,pn,mn->w", R, S, W, S, tm
        ).reshape(1, -1, 1)
    elif ndim == 3:
        d = W.shape[1]
        # Right endpoint: S[spine_l, d, bath]  or  Left endpoint: S[d, spine_r, bath]
        if S.shape[0] != d or (S.shape[0] == d and R.shape[0] == 1):
            if S.shape[0] != d:
                # Right endpoint: S[spine_l, d, bath]
                # R is (1, w', 1).
                # R'[l_bra, w, l_ket] = sum R[1,x,1] * S[l1,d',b1] * W[w,d,d',x] * S[l2,d,b2] * tm[b1,b2]
                return jnp.einsum(
                    "kxl,iqm,wpqx,jpn,mn->iwj", R, S, W, S, tm
                )
            else:
                # Left endpoint: S[d, spine_r, bath], R has spine_r indices
                # R'[1, w, 1] (no left spine bond)
                return jnp.einsum(
                    "kxl,qkm,wpqx,pln,mn->w", R, S, W, S, tm
                ).reshape(1, -1, 1)
        else:
            # Could be right endpoint if dims match
            # Right endpoint: S[spine_l, d, bath]
            return jnp.einsum(
                "kxl,iqm,wpqx,jpn,mn->iwj", R, S, W, S, tm
            )
    elif ndim == 4:
        # Interior: S[spine_l, d, spine_r, bath]
        # R'[l_bra, w, l_ket] = sum R[r1,x,r2] * S[l1,d',r1,b1] * W[w,d,d',x] * S[l2,d,r2,b2] * tm[b1,b2]
        return jnp.einsum(
            "kxl,iqkm,wpqx,jpln,mn->iwj", R, S, W, S, tm
        )
    else:
        raise ValueError(f"Unexpected rank {ndim}")


def build_spine_left_envs(spine_arrays, spine_mpo, tms):
    """Build left environments for all spine (impurity) sites.

    Parameters
    ----------
    spine_arrays : list of n_channels arrays
        Raw arrays for each impurity site.
    spine_mpo : list of n_channels arrays
        Spine MPO tensors.
    tms : list of n_channels 2-D arrays
        Bath transfer matrices.

    Returns
    -------
    l_envs : list of n_channels 3-D arrays
    """
    n = len(spine_arrays)
    L = jnp.ones((1, 1, 1))
    l_envs = [None] * n
    for alpha in range(n):
        l_envs[alpha] = L
        if alpha < n - 1:
            L = _update_spine_left_env(
                L, spine_arrays[alpha], spine_mpo[alpha], tms[alpha]
            )
    return l_envs


def build_spine_right_envs(spine_arrays, spine_mpo, tms):
    """Build right environments for all spine (impurity) sites.

    Parameters
    ----------
    spine_arrays : list of n_channels arrays
    spine_mpo : list of n_channels arrays
    tms : list of n_channels 2-D arrays

    Returns
    -------
    r_envs : list of n_channels 3-D arrays
    """
    n = len(spine_arrays)
    R = jnp.ones((1, 1, 1))
    r_envs = [None] * n
    for alpha in range(n - 1, -1, -1):
        r_envs[alpha] = R
        if alpha > 0:
            R = _update_spine_right_env(
                R, spine_arrays[alpha], spine_mpo[alpha], tms[alpha]
            )
    return r_envs


# ---------------------------------------------------------------------------
# Local matvec operations
# ---------------------------------------------------------------------------

def bath_site_matvec(v, shape, L, W, R):
    """Effective Hamiltonian matvec for a single bath site.

    Parameters
    ----------
    v : 1-D array
        Flattened bath site tensor.
    shape : tuple
        Original shape (chi_l, d, chi_r).
    L : array (chi_l_bra, w_l, chi_l_ket)
    W : array (w_l, d_ket, d_bra, w_r)
    R : array (chi_r_bra, w_r, chi_r_ket)

    Returns
    -------
    result : 1-D array, same length as v.
    """
    B = v.reshape(shape)
    # H_eff B: result[i, q, k] = sum L[i,w,j] * W[w,p,q,x] * R[k,x,l] * B[j,p,l]
    out = jnp.einsum("iwj,wpqx,kxl,jpl->iqk", L, W, R, B)
    return out.ravel()


def bond_matvec(v, shape, L, R):
    """Effective Hamiltonian matvec for a bond tensor (two-site center).

    Parameters
    ----------
    v : 1-D array
        Flattened bond matrix.
    shape : tuple
        Original shape (chi_l, chi_r).
    L : array (chi_l_bra, w_l, chi_l_ket)
    R : array (chi_r_bra, w_r, chi_r_ket)

    Returns
    -------
    result : 1-D array, same length as v.
    """
    C = v.reshape(shape)
    # result[i, k] = sum_{w, j, l} L[i, w, j] * R[k, w, l] * C[j, l]
    # Note: for bond matvec, the MPO bond connects L and R directly.
    out = jnp.einsum("iwj,kwl,jl->ik", L, R, C)
    return out.ravel()


def impurity_matvec(v, shape, L_spine, W_spine, R_spine, W_chain_imp, R_bath):
    """Two-pass effective Hamiltonian matvec for an impurity site.

    Computes H_eff |v> = H_spine |v> + H_chain |v>, where the spine MPO
    and chain (impurity-site) MPO act on the physical index through
    different bond networks.

    Parameters
    ----------
    v : 1-D array
        Flattened impurity tensor.
    shape : tuple
        Original shape. Rank-3 (endpoint) or rank-4 (interior).
        - Left endpoint:  (d, chi_spine_r, chi_bath)
        - Right endpoint: (chi_spine_l, d, chi_bath)
        - Interior:       (chi_spine_l, d, chi_spine_r, chi_bath)
    L_spine : array (chi_spine_l_bra, w_spine_l, chi_spine_l_ket)
    W_spine : array (w_l, d_ket, d_bra, w_r)
    R_spine : array (chi_spine_r_bra, w_spine_r, chi_spine_r_ket)
    W_chain_imp : array (1, d_ket, d_bra, w_chain_r)
        Chain MPO at impurity site (w_l = 1).
    R_bath : array (chi_bath_bra, w_chain_r, chi_bath_ket)

    Returns
    -------
    result : 1-D array, same length as v.
    """
    S = v.reshape(shape)
    ndim = len(shape)
    Wc = W_chain_imp[0]  # squeeze w_l=1 -> (d_ket, d_bra, w_chain_r)

    if ndim == 3:
        d = W_spine.shape[1]
        # Determine if left or right endpoint
        if L_spine.shape[0] == 1 and R_spine.shape[0] == 1:
            # Both trivial -- could be left endpoint with trivial R_spine too
            # Use shape to disambiguate: left endpoint has d first
            if shape[0] == d:
                # Left endpoint: S[d, spine_r, bath]
                return _impurity_matvec_left_endpoint(S, L_spine, W_spine, R_spine, Wc, R_bath)
            else:
                # Right endpoint: S[spine_l, d, bath]
                return _impurity_matvec_right_endpoint(S, L_spine, W_spine, R_spine, Wc, R_bath)
        elif L_spine.shape[0] == 1:
            # Left endpoint: S[d, spine_r, bath]
            return _impurity_matvec_left_endpoint(S, L_spine, W_spine, R_spine, Wc, R_bath)
        else:
            # Right endpoint: S[spine_l, d, bath]
            return _impurity_matvec_right_endpoint(S, L_spine, W_spine, R_spine, Wc, R_bath)
    elif ndim == 4:
        # Interior: S[spine_l, d, spine_r, bath]
        return _impurity_matvec_interior(S, L_spine, W_spine, R_spine, Wc, R_bath)
    else:
        raise ValueError(f"Unexpected impurity tensor rank {ndim}")


def _impurity_matvec_left_endpoint(S, L_spine, W_spine, R_spine, Wc, R_bath):
    """Matvec for left endpoint impurity: S[d, spine_r, bath]."""
    # Spine pass: physical index and spine bonds
    # result_spine[q, k, m] = sum L[1,w,1] * W[w,p,q,x] * R[k,x,l] * S[p,l,m]
    # Bath index m passes through.
    spine_part = jnp.einsum("awb,wpqx,kxl,plm->qkm", L_spine, W_spine, R_spine, S)

    # Chain pass: physical index and bath bond
    # Wc[d_ket, d_bra, w_chain_r], R_bath[m_bra, w, m_ket]
    # result_chain[q, k, m] = sum Wc[p,q,x] * R_bath[m,x,n] * S[p,k,n]
    # spine_r index k passes through.
    chain_part = jnp.einsum("pqx,mxn,pkn->qkm", Wc, R_bath, S)

    return (spine_part + chain_part).ravel()


def _impurity_matvec_right_endpoint(S, L_spine, W_spine, R_spine, Wc, R_bath):
    """Matvec for right endpoint impurity: S[spine_l, d, bath]."""
    # Spine pass:
    # result_spine[i, q, m] = sum L[i,w,j] * W[w,p,q,x] * R[1,x,1] * S[j,p,m]
    spine_part = jnp.einsum("iwj,wpqx,axb,jpm->iqm", L_spine, W_spine, R_spine, S)

    # Chain pass:
    # result_chain[i, q, m] = sum Wc[p,q,x] * R_bath[m,x,n] * S[i,p,n]
    chain_part = jnp.einsum("pqx,mxn,ipn->iqm", Wc, R_bath, S)

    return (spine_part + chain_part).ravel()


def _impurity_matvec_interior(S, L_spine, W_spine, R_spine, Wc, R_bath):
    """Matvec for interior impurity: S[spine_l, d, spine_r, bath]."""
    # Spine pass:
    # result[i,q,k,m] = sum L[i,w,j] * W[w,p,q,x] * R[k,x,l] * S[j,p,l,m]
    spine_part = jnp.einsum("iwj,wpqx,kxl,jplm->iqkm", L_spine, W_spine, R_spine, S)

    # Chain pass:
    # result[i,q,k,m] = sum Wc[p,q,x] * R_bath[m,x,n] * S[i,p,k,n]
    chain_part = jnp.einsum("pqx,mxn,ipkn->iqkm", Wc, R_bath, S)

    return (spine_part + chain_part).ravel()


# ---------------------------------------------------------------------------
# Canonical moves (QR decompositions)
# ---------------------------------------------------------------------------

def move_center_to_bath(S, alpha):
    """QR-decompose impurity tensor, moving the orthogonality center toward the bath.

    Parameters
    ----------
    S : DenseTensor
        Impurity tensor.
    alpha : int
        Channel index.

    Returns
    -------
    Q : DenseTensor
        Isometric part (does not have the bath bond label).
    R : DenseTensor
        Upper-triangular part carrying the bath bond.
    """
    bath_label = _chain_label(alpha, 0)
    left_labels = [l for l in S.labels() if l != bath_label]
    return tenax_qr(S, left_labels=left_labels, right_labels=[bath_label])


def move_center_to_spine_right(S, alpha):
    """QR-decompose impurity tensor, moving center to the right spine neighbor.

    Parameters
    ----------
    S : DenseTensor
        Impurity tensor.
    alpha : int
        Channel index.

    Returns
    -------
    Q : DenseTensor
        Isometric part (does not have the right spine bond label).
    R : DenseTensor
        Upper-triangular part carrying the right spine bond.
    """
    spine_r_label = _spine_label(alpha + 1)
    left_labels = [l for l in S.labels() if l != spine_r_label]
    return tenax_qr(S, left_labels=left_labels, right_labels=[spine_r_label])


def move_center_to_spine_left(S, alpha):
    """QR-decompose impurity tensor, moving center to the left spine neighbor.

    Parameters
    ----------
    S : DenseTensor
        Impurity tensor.
    alpha : int
        Channel index.

    Returns
    -------
    Q : DenseTensor
        Isometric part (does not have the left spine bond label).
    R : DenseTensor
        Upper-triangular part carrying the left spine bond.
    """
    spine_l_label = _spine_label(alpha)
    left_labels = [l for l in S.labels() if l != spine_l_label]
    return tenax_qr(S, left_labels=left_labels, right_labels=[spine_l_label])

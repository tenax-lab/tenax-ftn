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

    signal(t_k) approx sum_l C_l exp(xi_l t_k) where t_k = k * dt

    Args:
        signal: Complex signal sampled at uniform intervals, shape (N+1,).
        dt: Sampling interval.
        tol: Relative singular value threshold for determining number of poles.
        pencil_ratio: Fraction of N for Hankel window length (default 0.4).
        filter_growing: If True, remove poles with Re(xi) > 0.
        max_poles: Maximum number of poles to keep.

    Returns:
        (poles, weights): Arrays of complex exponents xi_l and weights C_l.
    """
    signal = np.asarray(signal, dtype=np.complex128)
    N = len(signal) - 1

    # 1. Build Hankel matrix
    L = int(pencil_ratio * N)
    L = max(L, 2)
    L = min(L, N - 1)

    col = signal[: N - L + 1]
    row = signal[N - L : N + 1]
    H = hankel(col, row)

    # 2. SVD and determine number of exponentials
    U, s, Vh = np.linalg.svd(H, full_matrices=False)

    threshold = tol * s[0]
    M = int(np.sum(s > threshold))
    M = max(M, 1)
    if max_poles is not None:
        M = min(M, max_poles)

    # 3. Truncate to M components
    U_M = U[:, :M]

    # 4. Shift-invariance: nodes from eigenvalues of Phi = pinv(U_0) @ U_1
    U_0 = U_M[:-1, :]
    U_1 = U_M[1:, :]

    Phi = np.linalg.lstsq(U_0, U_1, rcond=None)[0]
    z_nodes = np.linalg.eigvals(Phi)

    # 5. Convert to continuous exponents
    mask_nonzero = np.abs(z_nodes) > 1e-15
    poles = np.full_like(z_nodes, -np.inf + 0j)
    poles[mask_nonzero] = np.log(z_nodes[mask_nonzero]) / dt

    # 6. Filter growing modes
    if filter_growing:
        keep = poles.real <= 1e-10
        poles = poles[keep]

    if len(poles) == 0:
        return np.array([], dtype=np.complex128), np.array([], dtype=np.complex128)

    # 7. Solve Vandermonde system for weights
    z_filtered = np.exp(poles * dt)
    k = np.arange(N + 1)
    V = z_filtered[np.newaxis, :] ** k[:, np.newaxis]
    weights = np.linalg.lstsq(V, signal, rcond=None)[0]

    return poles, weights

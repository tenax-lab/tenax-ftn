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
        bath_spectral: Callable returning -1/pi Im Delta(omega) (must be non-negative).
        omega_min: Lower frequency bound.
        omega_max: Upper frequency bound.
        n_bath: Number of bath sites.
        quad_points: Number of quadrature points for integration grid.

    Returns:
        (epsilons, hoppings): Arrays of shape (n_bath,). epsilons sorted ascending.
    """
    omega_grid = np.linspace(omega_min, omega_max, quad_points)
    rho_grid = bath_spectral(omega_grid)
    rho_grid = np.maximum(rho_grid, 0.0)

    cumulative = integrate.cumulative_trapezoid(rho_grid, omega_grid, initial=0.0)
    total_weight = cumulative[-1]

    if total_weight < 1e-15:
        raise ValueError("Bath spectral function has zero total weight.")

    target_weights = np.linspace(0.0, total_weight, n_bath + 1)
    boundaries = np.interp(target_weights, cumulative, omega_grid)

    epsilons = np.empty(n_bath)
    hoppings = np.empty(n_bath)

    for l in range(n_bath):
        a, b = boundaries[l], boundaries[l + 1]
        v_sq, _ = integrate.quad(bath_spectral, a, b)
        v_sq = max(v_sq, 1e-30)
        eps, _ = integrate.quad(lambda w: w * bath_spectral(w), a, b)

        hoppings[l] = np.sqrt(v_sq)
        epsilons[l] = eps / v_sq

    return epsilons, hoppings

import numpy as np
from scipy.optimize import least_squares


MIN_POSITIVE = 1e-12
ROBUST_LOSS = "soft_l1"
ROBUST_F_SCALE = 0.02


def saturating_arctangent(
    x: np.ndarray,
    amplitude: float,
    tau: float,
    baseline: float = 0.0,
) -> np.ndarray:
    """
    Saturating arctangent model.

    y = baseline + amplitude * (2/pi) * atan((x - X_MIN) / tau)

    For amplitude >= 0, tau > 0, and x >= X_MIN:
      - y(X_MIN) = baseline
      - y approaches baseline + amplitude
      - the curve is monotonically increasing
      - the curve cannot oscillate
    """
    x = np.asarray(x, dtype=float)

    return baseline + amplitude * (2.0 / np.pi) * np.arctan(
        (x - X_MIN) / tau
    )


def fit_saturating_arctangent(
    x_data: np.ndarray,
    y_data: np.ndarray,
    enforce_zero: bool = False,
    f_scale: float = ROBUST_F_SCALE,
):
    """
    Fit a saturating arctangent using robust nonlinear least squares.

    When enforce_zero=True:
        y = A * (2/pi) * atan((x - X_MIN) / tau)

    Otherwise:
        y = b + A * (2/pi) * atan((x - X_MIN) / tau)
    """
    x_data = np.asarray(x_data, dtype=float)
    y_data = np.asarray(y_data, dtype=float)

    if x_data.shape != y_data.shape:
        raise ValueError("x_data and y_data must have the same shape.")

    if not np.all(np.isfinite(x_data)):
        raise ValueError("x_data contains non-finite values.")

    if not np.all(np.isfinite(y_data)):
        raise ValueError("y_data contains non-finite values.")

    if np.any(x_data < X_MIN):
        raise ValueError(f"All x values must be at least {X_MIN}.")

    if f_scale <= 0:
        raise ValueError("f_scale must be greater than zero.")

    minimum_points = 2 if enforce_zero else 3

    if x_data.size < minimum_points:
        raise ValueError(
            f"At least {minimum_points} points are required."
        )

    positive_distances = x_data[x_data > X_MIN] - X_MIN

    if positive_distances.size:
        initial_tau = float(np.median(positive_distances))
    else:
        initial_tau = 1.0

    initial_tau = max(initial_tau, MIN_POSITIVE)

    if enforce_zero:
        initial_amplitude = max(
            float(np.max(y_data)),
            MIN_POSITIVE,
        )

        def residuals(parameters):
            amplitude, tau = parameters

            predicted = saturating_arctangent(
                x_data,
                amplitude=amplitude,
                tau=tau,
                baseline=0.0,
            )

            return predicted - y_data

        result = least_squares(
            residuals,
            x0=[initial_amplitude, initial_tau],
            bounds=(
                [0.0, MIN_POSITIVE],
                [np.inf, np.inf],
            ),
            loss=ROBUST_LOSS,
            f_scale=f_scale,
            x_scale="jac",
            max_nfev=10_000,
        )

    else:
        smallest_x_index = int(np.argmin(x_data))
        initial_baseline = float(y_data[smallest_x_index])

        initial_amplitude = max(
            float(np.max(y_data) - initial_baseline),
            MIN_POSITIVE,
        )

        def residuals(parameters):
            baseline, amplitude, tau = parameters

            predicted = saturating_arctangent(
                x_data,
                amplitude=amplitude,
                tau=tau,
                baseline=baseline,
            )

            return predicted - y_data

        result = least_squares(
            residuals,
            x0=[
                initial_baseline,
                initial_amplitude,
                initial_tau,
            ],
            bounds=(
                [-np.inf, 0.0, MIN_POSITIVE],
                [np.inf, np.inf, np.inf],
            ),
            loss=ROBUST_LOSS,
            f_scale=f_scale,
            x_scale="jac",
            max_nfev=10_000,
        )

    if not result.success:
        raise RuntimeError(
            f"Arctangent fit failed: {result.message}"
        )

    return result
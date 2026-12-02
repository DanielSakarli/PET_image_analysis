from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit


DATA_DIR = Path(__file__).resolve().parent / "Recovery_Coefficient_Data"

X_MIN = 0.0
X_MAX = 37.0
N_POINTS = 800

# ---------------------------------------------------------------------
# Bi-exponential constraints
# ---------------------------------------------------------------------

# Bounds for the fast characteristic scale.
MIN_FAST_TAU = 0.01 #0.1
MAX_FAST_TAU = 5.0

# The slow component is defined as:
#
#     tau_slow = tau_fast * tau_ratio
#
# Requiring the ratio to be greater than 1 prevents the two exponential
# components from becoming identical.
#
# For example, MIN_TAU_RATIO = 3 means that the slow component must be
# at least three times slower than the fast component.
MIN_TAU_RATIO = 1.01 #3.0
MAX_TAU_RATIO = 20.0

# Prevent either exponential component from receiving negligible weight.
#
# With these settings:
#     fast component contribution: 10%-90%
#     slow component contribution: 10%-90%
MIN_FAST_FRACTION = 0.01 #0.4
MAX_FAST_FRACTION = 0.6


def biexponential_model(
    x: np.ndarray,
    lower_value: float,
    amplitude: float,
    fast_fraction: float,
    tau_fast: float,
    tau_ratio: float,
) -> np.ndarray:
    """
    Increasing constrained bi-exponential recovery model.

    Model:

        y(x) = lower_value + amplitude * (
            1
            - fast_fraction * exp(-x / tau_fast)
            - (1 - fast_fraction) * exp(-x / tau_slow)
        )

    where:

        tau_slow = tau_fast * tau_ratio

    Parameters
    ----------
    x:
        Independent variable.

    lower_value:
        Model value at x = 0.

    amplitude:
        Difference between the final plateau and lower_value.
        The upper asymptote is lower_value + amplitude.

    fast_fraction:
        Fraction of the total recovery associated with the fast
        exponential component.

    tau_fast:
        Characteristic scale of the fast component.

    tau_ratio:
        Ratio tau_slow / tau_fast. This is constrained to be greater
        than one so that the two components remain distinguishable.
    """
    tau_slow = tau_fast * tau_ratio
    slow_fraction = 1.0 - fast_fraction

    fast_component = fast_fraction * np.exp(-x / tau_fast)
    slow_component = slow_fraction * np.exp(-x / tau_slow)

    return lower_value + amplitude * (
        1.0 - fast_component - slow_component
    )


def validate_parameter_bounds() -> None:
    """Validate the user-defined bi-exponential parameter limits."""
    bounds_to_check = np.array(
        [
            MIN_FAST_TAU,
            MAX_FAST_TAU,
            MIN_TAU_RATIO,
            MAX_TAU_RATIO,
            MIN_FAST_FRACTION,
            MAX_FAST_FRACTION,
        ],
        dtype=float,
    )

    if not np.all(np.isfinite(bounds_to_check)):
        raise ValueError(
            "All bi-exponential parameter bounds must be finite."
        )

    if MIN_FAST_TAU <= 0.0:
        raise ValueError("MIN_FAST_TAU must be greater than zero.")

    if MAX_FAST_TAU <= MIN_FAST_TAU:
        raise ValueError(
            "MAX_FAST_TAU must be greater than MIN_FAST_TAU. "
            f"Received MIN_FAST_TAU={MIN_FAST_TAU} and "
            f"MAX_FAST_TAU={MAX_FAST_TAU}."
        )

    if MIN_TAU_RATIO <= 1.0:
        raise ValueError(
            "MIN_TAU_RATIO must be greater than 1 so that the slow "
            "component is slower than the fast component."
        )

    if MAX_TAU_RATIO <= MIN_TAU_RATIO:
        raise ValueError(
            "MAX_TAU_RATIO must be greater than MIN_TAU_RATIO. "
            f"Received MIN_TAU_RATIO={MIN_TAU_RATIO} and "
            f"MAX_TAU_RATIO={MAX_TAU_RATIO}."
        )

    if not (
        0.0
        < MIN_FAST_FRACTION
        < MAX_FAST_FRACTION
        < 1.0
    ):
        raise ValueError(
            "Fraction bounds must satisfy: "
            "0 < MIN_FAST_FRACTION < MAX_FAST_FRACTION < 1."
        )


def estimate_initial_parameters(
    x_data: np.ndarray,
    y_data: np.ndarray,
) -> list[float]:
    """Create initial parameter estimates for the constrained fit."""
    order = np.argsort(x_data)
    x_sorted = x_data[order]
    y_sorted = y_data[order]

    x_span = float(np.ptp(x_sorted))
    y_min = float(np.min(y_sorted))
    y_max = float(np.max(y_sorted))
    y_span = y_max - y_min

    # Since y(0) = lower_value, use the minimum observed value as the
    # initial lower-value estimate.
    lower_guess = y_min

    # The final plateau is lower_value + amplitude.
    amplitude_guess = max(y_span, 1e-6)

    # Start by assigning equal recovery to both components.
    fast_fraction_guess = float(
        np.clip(
            0.5,
            MIN_FAST_FRACTION,
            MAX_FAST_FRACTION,
        )
    )

    # Start with the fast scale equal to roughly one tenth of the
    # observed x-range.
    tau_fast_guess = float(
        np.clip(
            x_span / 10.0,
            MIN_FAST_TAU,
            MAX_FAST_TAU,
        )
    )

    # Use the geometric midpoint of the ratio bounds.
    tau_ratio_guess = float(
        np.sqrt(MIN_TAU_RATIO * MAX_TAU_RATIO)
    )

    return [
        0.01,
        0.01,
        0.01,
        0.01,
        1.01
    ]
    if False:
        return [
            lower_guess,
            amplitude_guess,
            fast_fraction_guess,
            tau_fast_guess,
            tau_ratio_guess,
        ]


def fit_csv_file(
    input_path: Path,
    output_path: Path,
    add_zero_point: bool = False,
) -> None:
    """
    Fit a constrained increasing bi-exponential recovery curve.

    If add_zero_point is True, a synthetic (0, 0) point is appended to
    the regression data. The input CSV and original measured values are
    not modified.

    The synthetic point influences the regression but does not force
    the fitted curve to pass exactly through (0, 0).
    """
    rc_curve = np.loadtxt(
        input_path,
        delimiter=",",
        skiprows=1,
        ndmin=2,
    )

    if rc_curve.shape[1] < 2:
        raise ValueError(
            f"{input_path.name} must contain at least two columns: x and y."
        )

    # Make copies so that the measured data remain unchanged.
    measured_x = np.asarray(rc_curve[:, 0], dtype=float).copy()
    measured_y = np.asarray(rc_curve[:, 1], dtype=float).copy()

    # The model has five fitted parameters.
    if measured_x.size < 6:
        raise ValueError(
            f"{input_path.name} must contain at least six measured points "
            "for this five-parameter bi-exponential model."
        )

    if not (
        np.all(np.isfinite(measured_x))
        and np.all(np.isfinite(measured_y))
    ):
        raise ValueError(f"{input_path.name} contains non-finite values.")

    if np.any(measured_x < 0.0):
        raise ValueError(
            f"{input_path.name} contains negative x-values. "
            "This recovery model is intended for x >= 0."
        )

    fit_x = measured_x.copy()
    fit_y = measured_y.copy()

    if add_zero_point:
        # Add a seventh synthetic fitting point without replacing or
        # modifying any measured point.
        fit_x = np.append(fit_x, 0.0)
        fit_y = np.append(fit_y, 0.0)

    order = np.argsort(fit_x)
    fit_x = fit_x[order]
    fit_y = fit_y[order]

    x_span = float(np.ptp(fit_x))

    if x_span <= 0.0:
        raise ValueError(
            f"Cannot fit {input_path.name}: all x-values are identical."
        )

    initial_parameters = estimate_initial_parameters(fit_x, fit_y)

    lower_bounds = [
        -np.inf,            # lower_value
        0.0,                # amplitude: increasing recovery
        MIN_FAST_FRACTION,  # fast_fraction
        MIN_FAST_TAU,       # tau_fast
        MIN_TAU_RATIO,      # tau_slow / tau_fast
    ]

    upper_bounds = [
        np.inf,             # lower_value
        np.inf,             # amplitude
        MAX_FAST_FRACTION,  # fast_fraction
        MAX_FAST_TAU,       # tau_fast
        MAX_TAU_RATIO,      # tau_slow / tau_fast
    ]

    fitted_parameters, covariance = curve_fit(
        biexponential_model,
        fit_x,
        fit_y,
        p0=initial_parameters,
        bounds=(lower_bounds, upper_bounds),
        method="trf",
        maxfev=200_000,
    )

    (
        lower_value,
        amplitude,
        fast_fraction,
        tau_fast,
        tau_ratio,
    ) = fitted_parameters

    upper_value = lower_value + amplitude
    slow_fraction = 1.0 - fast_fraction
    tau_slow = tau_fast * tau_ratio

    x_out = np.linspace(X_MIN, X_MAX, N_POINTS)
    y_out = biexponential_model(x_out, *fitted_parameters)
    fitted_y = biexponential_model(fit_x, *fitted_parameters)
    rmse = float(np.sqrt(np.mean(np.square(fit_y - fitted_y))))

    np.savetxt(
        output_path,
        np.column_stack(
            (
                x_out,
                y_out,
                np.full_like(x_out, lower_value),
                np.full_like(x_out, amplitude),
                np.full_like(x_out, fast_fraction),
                np.full_like(x_out, tau_fast),
                np.full_like(x_out, tau_ratio),
                np.full_like(x_out, rmse),
            )
        ),
        delimiter=",",
        header=(
            "x,y,lower_value,amplitude,fast_fraction,"
            "tau_fast,tau_ratio,RMSE"
        ),
        comments="",
        fmt=[
            "%.10f",
            "%.15f",
            "%.10f",
            "%.10f",
            "%.10f",
            "%.10f",
            "%.10f",
            "%.15f",
        ],
    )

    print(
        f"  Fit parameters: lower={lower_value:.6g}, "
        f"upper={upper_value:.6g}, "
        f"amplitude={amplitude:.6g}"
    )

    print(
        f"  Fast component: fraction={fast_fraction:.6g}, "
        f"tau={tau_fast:.6g}"
    )

    print(
        f"  Slow component: fraction={slow_fraction:.6g}, "
        f"tau={tau_slow:.6g}"
    )

    print(
        f"  Tau ratio: tau_slow/tau_fast={tau_ratio:.6g}"
    )

    report_fit_warnings(
        fast_fraction=fast_fraction,
        tau_fast=tau_fast,
        tau_ratio=tau_ratio,
    )

    report_standard_errors(covariance)


def is_at_bound(
    value: float,
    bound: float,
    relative_tolerance: float = 1e-5,
) -> bool:
    """Return True when a fitted parameter is close to a bound."""
    tolerance = relative_tolerance * max(
        1.0,
        abs(value),
        abs(bound),
    )
    return abs(value - bound) <= tolerance


def report_fit_warnings(
    fast_fraction: float,
    tau_fast: float,
    tau_ratio: float,
) -> None:
    """Report when user-defined constraints control the fitted result."""
    if is_at_bound(fast_fraction, MIN_FAST_FRACTION):
        print(
            "  Warning: fast_fraction reached MIN_FAST_FRACTION. "
            "The lower fraction constraint is controlling the fit."
        )

    if is_at_bound(fast_fraction, MAX_FAST_FRACTION):
        print(
            "  Warning: fast_fraction reached MAX_FAST_FRACTION. "
            "The upper fraction constraint is controlling the fit."
        )

    if is_at_bound(tau_fast, MIN_FAST_TAU):
        print(
            "  Warning: tau_fast reached MIN_FAST_TAU. "
            "The minimum fast scale is controlling the fit."
        )

    if is_at_bound(tau_fast, MAX_FAST_TAU):
        print(
            "  Warning: tau_fast reached MAX_FAST_TAU. "
            "The maximum fast scale is controlling the fit."
        )

    if is_at_bound(tau_ratio, MIN_TAU_RATIO):
        print(
            "  Warning: tau_ratio reached MIN_TAU_RATIO. "
            "The required minimum separation between the two "
            "components is controlling the fit."
        )

    if is_at_bound(tau_ratio, MAX_TAU_RATIO):
        print(
            "  Warning: tau_ratio reached MAX_TAU_RATIO. "
            "The maximum permitted separation between the two "
            "components is controlling the fit."
        )


def report_standard_errors(covariance: np.ndarray) -> None:
    """Print approximate standard errors when they are available."""
    if covariance.shape != (5, 5):
        print(
            "  Warning: parameter standard errors could not be estimated."
        )
        return

    if not np.all(np.isfinite(covariance)):
        print(
            "  Warning: parameter standard errors could not be estimated."
        )
        return

    diagonal = np.diag(covariance)

    if np.any(diagonal < 0.0):
        print(
            "  Warning: parameter standard errors could not be estimated."
        )
        return

    standard_errors = np.sqrt(diagonal)

    print(
        "  Approximate standard errors: "
        f"lower={standard_errors[0]:.6g}, "
        f"amplitude={standard_errors[1]:.6g}, "
        f"fast_fraction={standard_errors[2]:.6g}, "
        f"tau_fast={standard_errors[3]:.6g}, "
        f"tau_ratio={standard_errors[4]:.6g}"
    )


def main() -> None:
    validate_parameter_bounds()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(
        path
        for path in DATA_DIR.glob("rc_curve*.csv")
        if path.is_file()
    )

    if not csv_files:
        print(
            f"No CSV files matching 'rc_curve*.csv' "
            f"were found in {DATA_DIR}"
        )
        return

    for input_path in csv_files:
        print(f"Processing {input_path.name}")

        # Regression using only the original measured points.
        output_path = (
            DATA_DIR / f"biexponential_{input_path.name}"
        )

        try:
            fit_csv_file(
                input_path=input_path,
                output_path=output_path,
                add_zero_point=False,
            )
            print(f"  Saved {output_path.name}")
        except (ValueError, RuntimeError) as error:
            print(f"  Bi-exponential fit failed: {error}")

        # Regression using the original measurements plus a synthetic
        # seventh data point at (0, 0).
        zero_output_path = (
            DATA_DIR
            / f"biexponential_{input_path.stem}_added_zero.csv"
        )

        try:
            fit_csv_file(
                input_path=input_path,
                output_path=zero_output_path,
                add_zero_point=True,
            )
            print(f"  Saved {zero_output_path.name}")
        except (ValueError, RuntimeError) as error:
            print(
                "  Bi-exponential fit with added (0, 0) failed: "
                f"{error}"
            )


if __name__ == "__main__":
    main()
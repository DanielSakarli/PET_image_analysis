from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit


DATA_DIR = Path(__file__).resolve().parent / "Recovery_Coefficient_Data"

X_MIN = 0.0
X_MAX = 37.0
N_POINTS = 800

# For this arctangent parameterization:
#
#     approximate 10%-90% transition width = 6.155 * scale
#
# MIN_SCALE prevents the transition from becoming too steep:
#     MIN_SCALE = 1.0 -> minimum transition width about 6.2 x-units
#
# MAX_SCALE prevents the transition from becoming too broad:
#     MAX_SCALE = 5.0 -> maximum transition width about 30.8 x-units
#
# Requirements:
#     0 < MIN_SCALE < MAX_SCALE
MIN_SCALE = 0.01
MAX_SCALE = 15.0


def arctangent_model(
    x: np.ndarray,
    lower_value: float,
    amplitude: float,
    midpoint: float,
    scale: float,
) -> np.ndarray:
    """
    Smooth increasing arctangent regression model.

    lower_value:
        Lower asymptotic y-value.

    amplitude:
        Difference between the upper and lower asymptotic y-values.

    midpoint:
        x-value at the center of the transition.

    scale:
        Controls the transition width. Larger values produce smoother,
        broader transitions.
    """
    A=lower_value
    B=amplitude
    C=midpoint
    D=scale
    #ChatUiT: return lower_value + amplitude * (0.5 + np.arctan((x - midpoint) / scale) / np.pi)
    #return A + B * (0.5 + np.arctan((x - C) / D) / np.pi)

    return B * (np.arctan(D*x + C)) + A

    # DOI 10.1007/s10958-020-04970-3:
    #return 1/2 + (1/np.pi) * np.arctan((x - A)/B)

def validate_scale_bounds() -> None:
    """Validate the user-defined scale limits."""
    if not np.isfinite(MIN_SCALE) or not np.isfinite(MAX_SCALE):
        raise ValueError("MIN_SCALE and MAX_SCALE must be finite.")

    if MIN_SCALE <= 0.0:
        raise ValueError("MIN_SCALE must be greater than zero.")

    if MAX_SCALE <= MIN_SCALE:
        raise ValueError(
            "MAX_SCALE must be greater than MIN_SCALE. "
            f"Received MIN_SCALE={MIN_SCALE} and MAX_SCALE={MAX_SCALE}."
        )


def estimate_initial_parameters(
    x_data: np.ndarray,
    y_data: np.ndarray,
) -> list[float]:
    """Create initial parameter estimates from the fitting data."""
    order = np.argsort(x_data)
    x_sorted = x_data[order]
    y_sorted = y_data[order]

    x_span = float(np.ptp(x_sorted))
    y_min = float(np.min(y_sorted))
    y_max = float(np.max(y_sorted))
    y_span = y_max - y_min

    lower_guess = y_min
    amplitude_guess = max(y_span, 1e-6)

    half_height = y_min + 0.5 * y_span
    midpoint_guess = float(
        x_sorted[np.argmin(np.abs(y_sorted - half_height))]
    )

    # Start with scale = x_span / 6, but ensure that the initial
    # estimate is inside the permitted scale interval.
    scale_guess = float(
        np.clip(
            x_span / 6.0,
            MIN_SCALE,
            MAX_SCALE,
        )
    )
    
    return [
        lower_guess,
        amplitude_guess,
        midpoint_guess,
        scale_guess,
    ]
    
    
def fit_csv_file(
    input_path: Path,
    output_path: Path,
    add_zero_point: bool = False,
) -> None:
    """
    Fit a smooth arctangent curve to the measured CSV data.

    When add_zero_point is True, a synthetic (0, 0) point is appended
    to the fitting data. The original measured data and input CSV file
    are not changed.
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

    # Copy the measured data so it remains unchanged.
    measured_x = np.asarray(rc_curve[:, 0], dtype=float).copy()
    measured_y = np.asarray(rc_curve[:, 1], dtype=float).copy()

    if measured_x.size < 4:
        raise ValueError(
            f"{input_path.name} must contain at least four measured points."
        )

    if not (
        np.all(np.isfinite(measured_x))
        and np.all(np.isfinite(measured_y))
    ):
        raise ValueError(f"{input_path.name} contains non-finite values.")

    fit_x = measured_x.copy()
    fit_y = measured_y.copy()

    if add_zero_point:
        # Append the seventh point without modifying or replacing any
        # measured point, including a measured point at x = 0.
        fit_x = np.append(fit_x, 0.0)
        fit_y = np.append(fit_y, 0.0)

    order = np.argsort(fit_x)
    fit_x = fit_x[order]
    fit_y = fit_y[order]

    x_low = float(np.min(fit_x))
    x_high = float(np.max(fit_x))
    x_span = x_high - x_low

    if x_span <= 0.0:
        raise ValueError(
            f"Cannot fit {input_path.name}: all x-values are identical."
        )

    # Restrict the midpoint to a reasonable region around the data.
    midpoint_lower = x_low - 0.5 * x_span
    midpoint_upper = x_high + 0.5 * x_span
    
    initial_parameters = 0.0, 0.0, midpoint_lower, MIN_SCALE

    #estimate_initial_parameters(fit_x, fit_y)


    lower_bounds = [
        -np.inf,          # lower_value
        0.0,              # amplitude: increasing curve
        midpoint_lower,   # midpoint
        MIN_SCALE,        # minimum permitted scale
    ]

    upper_bounds = [
        np.inf,           # lower_value
        np.inf,           # amplitude
        midpoint_upper,   # midpoint
        MAX_SCALE,        # maximum permitted scale
    ]

    fitted_parameters, covariance = curve_fit(
        arctangent_model,
        fit_x,
        fit_y,
        p0=initial_parameters,
        bounds=(lower_bounds, upper_bounds),
        method="trf",
        maxfev=100_000,
    )

    lower_value, amplitude, midpoint, scale = fitted_parameters
    upper_value = lower_value + amplitude

    x_out = np.linspace(X_MIN, X_MAX, N_POINTS)
    y_out = arctangent_model(x_out, *fitted_parameters)
    fitted_y = arctangent_model(fit_x, *fitted_parameters)
    rmse = float(np.sqrt(np.mean(np.square(fit_y - fitted_y))))

    np.savetxt(
        output_path,
        np.column_stack(
            (
                x_out,
                y_out,
                np.full_like(x_out, lower_value),
                np.full_like(x_out, amplitude),
                np.full_like(x_out, midpoint),
                np.full_like(x_out, scale),
                np.full_like(x_out, rmse),
            )
        ),
        delimiter=",",
        header="x,y,lower_value,amplitude,midpoint,scale,RMSE",
        comments="",
        fmt=[
            "%.10f",
            "%.15f",
            "%.10f",
            "%.10f",
            "%.10f",
            "%.10f",
            "%.15f",
        ],
    )

    transition_width = 6.155 * scale

    print(
        f"  Fit parameters: lower={lower_value:.6g}, "
        f"upper={upper_value:.6g}, "
        f"midpoint={midpoint:.6g}, "
        f"scale={scale:.6g}, "
        f"10%-90% width≈{transition_width:.6g}"
    )

    # Report whether a scale bound is controlling the result.
    tolerance = 1e-5 * max(1.0, abs(scale))

    if abs(scale - MIN_SCALE) <= tolerance:
        print(
            "  Warning: fitted scale reached MIN_SCALE. "
            "The minimum scale is controlling the steepness."
        )
    elif abs(scale - MAX_SCALE) <= tolerance:
        print(
            "  Warning: fitted scale reached MAX_SCALE. "
            "The maximum scale is controlling the transition width."
        )
    else:
        print(
            "  The fitted scale is inside the permitted interval; "
            "neither scale bound is active."
        )

    # Print approximate parameter standard errors when they are available.
    if np.all(np.isfinite(covariance)):
        standard_errors = np.sqrt(np.diag(covariance))

        print(
            "  Approximate standard errors: "
            f"lower={standard_errors[0]:.6g}, "
            f"amplitude={standard_errors[1]:.6g}, "
            f"midpoint={standard_errors[2]:.6g}, "
            f"scale={standard_errors[3]:.6g}"
        )
    else:
        print(
            "  Warning: parameter standard errors could not be estimated."
        )


def main() -> None:
    validate_scale_bounds()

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

        # Fit using only the original measured points.
        output_path = DATA_DIR / f"regressed_arctangent_{input_path.name}"

        try:
            fit_csv_file(
                input_path,
                output_path,
                add_zero_point=False,
            )
            print(f"  Saved {output_path.name}")
        except (ValueError, RuntimeError) as error:
            print(f"  Fit failed: {error}")

        # Fit using all original points plus the synthetic (0, 0) point.
        zero_output_path = (
            DATA_DIR
            / f"regressed_arctangent_{input_path.stem}_enforced_zero.csv"
        )

        try:
            fit_csv_file(
                input_path,
                zero_output_path,
                add_zero_point=True,
            )
            print(f"  Saved {zero_output_path.name}")
        except (ValueError, RuntimeError) as error:
            print(f"  Fit with added (0, 0) failed: {error}")


if __name__ == "__main__":
    main()
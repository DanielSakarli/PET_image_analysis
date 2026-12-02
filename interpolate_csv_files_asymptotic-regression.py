from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit


DATA_DIR = Path(__file__).resolve().parent / "Recovery_Coefficient_Data"

X_MIN = 0.0
X_MAX = 37.0
N_POINTS = 800

# ---------------------------------------------------------------------
# Bounds for the base c in:
#
#     Y = a - b * c**x
#
# For an increasing asymptotic curve:
#
#     b >= 0
#     0 < c < 1
#
# Smaller c:
#     Faster approach to the upper asymptote.
#
# Larger c (closer to 1):
#     Slower approach to the upper asymptote.
#
# The equivalent exponential characteristic scale is:
#
#     tau = -1 / ln(c)
#
# Examples:
#
#     c = 0.20 -> tau approximately 0.62
#     c = 0.50 -> tau approximately 1.44
#     c = 0.80 -> tau approximately 4.48
#     c = 0.90 -> tau approximately 9.49
#     c = 0.95 -> tau approximately 19.50
#     c = 0.99 -> tau approximately 99.50
# ---------------------------------------------------------------------

MIN_C = 0.01
MAX_C = 0.999


def asymptotic_model(
    x: np.ndarray,
    a: float,
    b: float,
    c: float,
) -> np.ndarray:
    """
    Increasing asymptotic regression model:

        Y(x) = a - b * c**x

    Parameters
    ----------
    x:
        Independent variable.

    a:
        Upper asymptote. As x approaches infinity, Y approaches a.

    b:
        Recovery magnitude. For an increasing curve, b must be
        nonnegative.

    c:
        Exponential base. For increasing asymptotic recovery,
        0 < c < 1.

    Notes
    -----
    At x = 0:

        Y(0) = a - b

    The equivalent exponential form is:

        Y(x) = a - b * exp(-x / tau)

    where:

        tau = -1 / ln(c)
    """
    
    return a - b * c**x


def validate_parameter_bounds() -> None:
    """Validate the user-defined limits for c."""
    if not np.isfinite(MIN_C) or not np.isfinite(MAX_C):
        raise ValueError("MIN_C and MAX_C must be finite.")

    if MIN_C <= 0.0:
        raise ValueError("MIN_C must be greater than zero.")

    if MAX_C >= 1.0:
        raise ValueError(
            "MAX_C must be smaller than 1 for an increasing "
            "asymptotic recovery curve."
        )

    if MAX_C <= MIN_C:
        raise ValueError(
            "MAX_C must be greater than MIN_C. "
            f"Received MIN_C={MIN_C} and MAX_C={MAX_C}."
        )


def estimate_initial_parameters(
    x_data: np.ndarray,
    y_data: np.ndarray,
) -> list[float]:
    """Estimate starting values for a, b, and c."""
    order = np.argsort(x_data)
    x_sorted = x_data[order]
    y_sorted = y_data[order]

    x_span = float(np.ptp(x_sorted))
    y_min = float(np.min(y_sorted))
    y_max = float(np.max(y_sorted))
    y_span = y_max - y_min

    # Start with an upper asymptote slightly above the largest
    # measured value.
    asymptote_margin = max(0.1 * y_span, 1e-6)
    a_guess = y_max + asymptote_margin

    # Choose an initial characteristic scale relative to the measured
    # x-range and convert it to c.
    tau_guess = max(x_span / 3.0, 1e-6)
    c_guess = float(
        np.clip(
            np.exp(-1.0 / tau_guess),
            MIN_C,
            MAX_C,
        )
    )

    # Estimate b using the smallest-x observation:
    #
    #     y = a - b*c**x
    #     b = (a-y)/c**x
    x_first = float(x_sorted[0])
    y_first = float(y_sorted[0])

    c_power = np.exp(x_first * np.log(c_guess))
    b_guess = (a_guess - y_first) / c_power
    b_guess = max(float(b_guess), 1e-6)

    if False:
        return [
            a_guess,
            b_guess,
            c_guess,
        ]

    return [
        0.01,
        0.01,
        0.01
    ]


def fit_csv_file(
    input_path: Path,
    output_path: Path,
    add_zero_point: bool = False,
) -> None:
    """
    Fit the asymptotic model Y = a - b*c**x to CSV data.

    When add_zero_point is True, a synthetic (0, 0) point is appended
    to the fitting data. The original measured data and source CSV file
    are not modified.

    The synthetic point influences the regression but does not
    mathematically force the fitted curve to pass exactly through
    (0, 0).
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

    # Create copies so the original measured data remain unchanged.
    measured_x = np.asarray(rc_curve[:, 0], dtype=float).copy()
    measured_y = np.asarray(rc_curve[:, 1], dtype=float).copy()

    # The model has three fitted parameters. Four or more observations
    # provide at least one residual degree of freedom.
    if measured_x.size < 4:
        raise ValueError(
            f"{input_path.name} must contain at least four measured points."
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
        # Add a synthetic seventh point without changing, removing, or
        # replacing any measured point.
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

    # Bounds enforce an increasing asymptotic curve:
    #
    #     b >= 0
    #     0 < c < 1
    lower_bounds = [
        -np.inf,  # a: upper asymptote
        0.0,      # b: nonnegative recovery magnitude
        MIN_C,    # c: minimum exponential base
    ]

    upper_bounds = [
        np.inf,   # a: upper asymptote
        np.inf,   # b: recovery magnitude
        MAX_C,    # c must remain below 1
    ]

    fitted_parameters, covariance = curve_fit(
        asymptotic_model,
        fit_x,
        fit_y,
        p0=initial_parameters,
        bounds=(lower_bounds, upper_bounds),
        method="trf",
        maxfev=100_000,
    )

    a, b, c = fitted_parameters

    y_at_zero = a - b
    tau = -1.0 / np.log(c)

    x_out = np.linspace(X_MIN, X_MAX, N_POINTS)
    y_out = asymptotic_model(x_out, *fitted_parameters)
    fitted_y = asymptotic_model(fit_x, *fitted_parameters)
    rmse = float(np.sqrt(np.mean(np.square(fit_y - fitted_y))))

    np.savetxt(
        output_path,
        np.column_stack(
            (
                x_out,
                y_out,
                np.full_like(x_out, a),
                np.full_like(x_out, b),
                np.full_like(x_out, c),
                np.full_like(x_out, rmse),
            )
        ),
        delimiter=",",
        header="x,y,a,b,c,RMSE",
        comments="",
        fmt=[
            "%.10f",
            "%.15f",
            "%.10f",
            "%.10f",
            "%.10f",
            "%.15f",
        ],
    )

    print(
        f"  Fit parameters: a={a:.6g}, b={b:.6g}, c={c:.6g}"
    )
    print(
        f"  Upper asymptote={a:.6g}, "
        f"Y(0)={y_at_zero:.6g}, "
        f"equivalent tau={tau:.6g}"
    )

    report_fit_warnings(
        b=b,
        c=c,
    )

    report_standard_errors(
        covariance=covariance,
        fitted_parameters=fitted_parameters,
    )


def is_at_bound(
    value: float,
    bound: float,
    relative_tolerance: float = 1e-5,
) -> bool:
    """Return True when a fitted value is close to a parameter bound."""
    tolerance = relative_tolerance * max(
        1.0,
        abs(value),
        abs(bound),
    )

    return abs(value - bound) <= tolerance


def report_fit_warnings(
    b: float,
    c: float,
) -> None:
    """Report common asymptotic-regression fitting problems."""
    if is_at_bound(c, MIN_C):
        print(
            "  Warning: c reached MIN_C. The fitted recovery wants to "
            "be faster than the permitted lower bound."
        )

    if is_at_bound(c, MAX_C):
        print(
            "  Warning: c reached MAX_C. The fitted recovery wants to "
            "be slower than the permitted upper bound."
        )

    if b <= 1e-8:
        print(
            "  Warning: b is approximately zero. The fitted curve is "
            "approximately constant."
        )


def report_standard_errors(
    covariance: np.ndarray,
    fitted_parameters: np.ndarray,
) -> None:
    """Print approximate parameter standard errors."""
    if covariance.shape != (3, 3):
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
    a_error, b_error, c_error = standard_errors

    print(
        "  Approximate standard errors: "
        f"a={a_error:.6g}, "
        f"b={b_error:.6g}, "
        f"c={c_error:.6g}"
    )

    # Propagate the uncertainty in c to the equivalent tau:
    #
    #     tau = -1 / ln(c)
    #
    #     d(tau)/dc = 1 / (c * ln(c)^2)
    c = float(fitted_parameters[2])

    tau_error = (
        abs(1.0 / (c * np.log(c) ** 2))
        * c_error
    )

    if np.isfinite(tau_error):
        print(
            f"  Approximate equivalent-tau standard error: "
            f"{tau_error:.6g}"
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

        # Fit using only the original measured points.
        output_path = (
            DATA_DIR / f"asymptotic_{input_path.name}"
        )

        try:
            fit_csv_file(
                input_path=input_path,
                output_path=output_path,
                add_zero_point=False,
            )
            print(f"  Saved {output_path.name}")
        except (ValueError, RuntimeError) as error:
            print(f"  Asymptotic regression failed: {error}")

        # Fit using all original measurements plus a synthetic point
        # at (0, 0).
        zero_output_path = (
            DATA_DIR
            / f"asymptotic_{input_path.stem}_added_zero.csv"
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
                "  Asymptotic regression with added (0, 0) failed: "
                f"{error}"
            )


if __name__ == "__main__":
    main()
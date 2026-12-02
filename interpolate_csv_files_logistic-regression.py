from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit


DATA_DIR = Path(__file__).resolve().parent / "Recovery_Coefficient_Data"

X_MIN = 0.0
X_MAX = 37.0
N_POINTS = 800

# ---------------------------------------------------------------------
# Scale of the y-values stored in the input CSV files.
#
# Use:
#     Y_SCALE = 1.0
# if the recovery values are stored as fractions, for example 0.46.
#
# Use:
#     Y_SCALE = 100.0
# if the recovery values are stored as percentages, for example 46.
#
# The regression itself is performed for normalized R values between
# zero and one. Output values are converted back to the original scale.
# The original CSV files are never modified.
# ---------------------------------------------------------------------
Y_SCALE = 100.0

# ---------------------------------------------------------------------
# Bounds for:
#
#     R(x) = 1 - 1 / (1 + (x/a)**b)
#
# Parameter a:
#     The x-value where R(x) = 0.5.
#
# Parameter b:
#     Controls the transition steepness.
#     Larger b produces a steeper transition.
#     Smaller b produces a broader transition.
# ---------------------------------------------------------------------

# No bounds
MIN_A = 0.01
MAX_A = 400

MIN_B = 0.01
MAX_B = 400


def logistic_regression_model(
    x: np.ndarray,
    a: float,
    b: float,
) -> np.ndarray:
    """
    Hill-type asymptotic regression model:

        R(x) = 1 - 1 / (1 + (x/a)**b)

    This is equivalent to:

        R(x) = (x/a)**b / (1 + (x/a)**b)

    Parameters
    ----------
    x:
        Independent variable. Values must be nonnegative.

    a:
        Half-recovery position. At x = a:

            R(a) = 0.5

    b:
        Hill coefficient or steepness parameter.

        Larger b:
            Steeper transition around x = a.

        Smaller b:
            Broader, more gradual transition.

    Returns
    -------
    np.ndarray
        Normalized recovery values between zero and one.

    Notes
    -----
    For positive a and b:

        R(0) = 0
        R(a) = 0.5
        R(infinity) = 1
    """
    ratio_power = (x / a) ** b

    return 1.0 - 1.0 / (1.0 + ratio_power)


def validate_parameter_bounds() -> None:
    """Validate the user-defined model settings."""
    values = np.array(
        [
            Y_SCALE,
            MIN_A,
            MAX_A,
            MIN_B,
            MAX_B,
        ],
        dtype=float,
    )

    if not np.all(np.isfinite(values)):
        raise ValueError("All model settings must be finite.")

    if Y_SCALE <= 0.0:
        raise ValueError("Y_SCALE must be greater than zero.")

    if MIN_A <= 0.0:
        raise ValueError("MIN_A must be greater than zero.")

    if MAX_A <= MIN_A:
        raise ValueError(
            "MAX_A must be greater than MIN_A. "
            f"Received MIN_A={MIN_A} and MAX_A={MAX_A}."
        )

    if MIN_B <= 0.0:
        raise ValueError("MIN_B must be greater than zero.")

    if MAX_B <= MIN_B:
        raise ValueError(
            "MAX_B must be greater than MIN_B. "
            f"Received MIN_B={MIN_B} and MAX_B={MAX_B}."
        )


def estimate_initial_parameters(
    x_data: np.ndarray,
    normalized_y_data: np.ndarray,
) -> list[float]:
    """
    Estimate initial values for a and b.

    Since R(a) = 0.5, the initial a estimate is based on the measured
    point closest to 50% recovery.
    """
    order = np.argsort(x_data)
    x_sorted = x_data[order]
    y_sorted = normalized_y_data[order]

    positive_x = x_sorted[x_sorted > 0.0]

    if positive_x.size == 0:
        raise ValueError(
            "At least one positive x-value is required for fitting."
        )

    # Estimate a from the measured point closest to 50% recovery.
    closest_half_index = int(np.argmin(np.abs(y_sorted - 0.5)))
    a_guess = float(x_sorted[closest_half_index])

    # If the closest point is at x=0, use the median positive x-value.
    if a_guess <= 0.0:
        a_guess = float(np.median(positive_x))

    a_guess = float(
        np.clip(
            a_guess,
            MIN_A,
            MAX_A,
        )
    )

    # A moderate initial Hill coefficient.
    b_guess = float(
        np.clip(
            2.0,
            MIN_B,
            MAX_B,
        )
    )
    
    return [
        0.01,
        0.01
    ]

    if False:
        return [
            a_guess,
            b_guess,
        ]

def fit_csv_file(
    input_path: Path,
    output_path: Path,
    add_zero_point: bool = False,
) -> None:
    """
    Fit the Hill-type regression model to a CSV file.

    The fitted normalized equation is:

        R(x) = 1 - 1 / (1 + (x/a)**b)

    If add_zero_point is True, a synthetic (0, 0) point is appended to
    the fitting data. The original measurements and source CSV file
    remain unchanged.

    Note that this model already satisfies R(0) = 0 exactly for every
    valid a and b. Therefore, adding (0, 0) will normally not change
    the fitted parameters.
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

    # Copy measured data so that they are never modified.
    measured_x = np.asarray(
        rc_curve[:, 0],
        dtype=float,
    ).copy()

    measured_y = np.asarray(
        rc_curve[:, 1],
        dtype=float,
    ).copy()

    # The model has two fitted parameters. At least three observations
    # provide one residual degree of freedom.
    if measured_x.size < 3:
        raise ValueError(
            f"{input_path.name} must contain at least three measured points."
        )

    if not (
        np.all(np.isfinite(measured_x))
        and np.all(np.isfinite(measured_y))
    ):
        raise ValueError(
            f"{input_path.name} contains non-finite values."
        )

    if np.any(measured_x < 0.0):
        raise ValueError(
            f"{input_path.name} contains negative x-values. "
            "The model requires x >= 0."
        )

    fit_x = measured_x.copy()
    fit_y = measured_y.copy()
    
    if False:
    # Don't add zero before fitting
        if add_zero_point:
            # Add the synthetic point without replacing, deleting, or
            # modifying any measured value.
            fit_x = np.append(fit_x, 0.0)
            fit_y = np.append(fit_y, 0.0)
    
    order = np.argsort(fit_x)
    fit_x = fit_x[order]
    fit_y = fit_y[order]

    print("fit_x:", fit_x)
    print("fit_y:", fit_y)
    
    
    if np.ptp(fit_x) <= 0.0:
        raise ValueError(
            f"Cannot fit {input_path.name}: all x-values are identical."
        )

    # Normalize the y-values for fitting. This does not modify the
    # measured values or source CSV.
    normalized_fit_y = fit_y / Y_SCALE

    normalized_min = float(np.min(normalized_fit_y))
    normalized_max = float(np.max(normalized_fit_y))

    if normalized_min < 0.0 or normalized_max > 1.0:
        print(
            "  Warning: some normalized y-values are outside [0, 1]. "
            f"Observed normalized range: "
            f"{normalized_min:.6g} to {normalized_max:.6g}. "
            "Check whether Y_SCALE is correct."
        )

    initial_parameters = estimate_initial_parameters(
        fit_x,
        normalized_fit_y,
    )

    lower_bounds = [
        MIN_A,  # a: half-recovery x-value
        MIN_B,  # b: transition steepness
    ]

    upper_bounds = [
        MAX_A,  # a: half-recovery x-value
        MAX_B,  # b: transition steepness
    ]

    fitted_parameters, covariance, mesg, infodict, ier = curve_fit(
        logistic_regression_model,
        fit_x,
        normalized_fit_y,
        p0=initial_parameters,
        bounds=(lower_bounds, upper_bounds),
        method="trf",
        maxfev=100_000,
        full_output=True
    )

    print("curve_fit message:", mesg)
    print("curve_fit info dictionary:", infodict)
    print("curve_fit ier:", ier)

    a, b = fitted_parameters

    x_out = np.linspace(
        X_MIN,
        X_MAX,
        N_POINTS,
    )

    # Evaluate normalized R and convert it back to the original y-scale.
    normalized_y_out = logistic_regression_model(
        x_out,
        *fitted_parameters,
    )
    y_out = Y_SCALE * normalized_y_out
    fitted_y = Y_SCALE * logistic_regression_model(
        fit_x,
        *fitted_parameters,
    )
    rmse = float(np.sqrt(np.mean(np.square(fit_y - fitted_y))))

    np.savetxt(
        output_path,
        np.column_stack(
            (
                x_out,
                y_out,
                np.full_like(x_out, a),
                np.full_like(x_out, b),
                np.full_like(x_out, rmse),
            )
        ),
        delimiter=",",
        header="x,y,a,b,RMSE",
        comments="",
        fmt=["%.10f", "%.15f", "%.10f", "%.10f", "%.15f"],
    )

    normalized_y_at_a = logistic_regression_model(
        np.array([a]),
        a,
        b,
    )[0]

    print(
        f"  Fit parameters: a={a:.6g}, b={b:.6g}"
    )
    print(
        f"  Half-recovery position: x=a={a:.6g}"
    )
    print(
        f"  R(a)={normalized_y_at_a:.6g}; "
        f"output-scale y(a)="
        f"{Y_SCALE * normalized_y_at_a:.6g}"
    )
    print(
        f"  Lower asymptote=0, upper asymptote={Y_SCALE:.6g}"
    )

    report_fit_warnings(
        a=a,
        b=b,
    )

    report_standard_errors(
        covariance=covariance,
    )


def is_at_bound(
    value: float,
    bound: float,
    relative_tolerance: float = 1e-5,
) -> bool:
    """Return True if a fitted value is close to a parameter bound."""
    tolerance = relative_tolerance * max(
        1.0,
        abs(value),
        abs(bound),
    )

    return abs(value - bound) <= tolerance


def report_fit_warnings(
    a: float,
    b: float,
) -> None:
    """Report when a fitted parameter reaches a user-defined bound."""
    if is_at_bound(a, MIN_A):
        print(
            "  Warning: a reached MIN_A. The fitted half-recovery "
            "position may be smaller than the permitted minimum."
        )

    if is_at_bound(a, MAX_A):
        print(
            "  Warning: a reached MAX_A. The fitted half-recovery "
            "position may be larger than the permitted maximum."
        )

    if is_at_bound(b, MIN_B):
        print(
            "  Warning: b reached MIN_B. The data prefer a broader "
            "transition than the permitted minimum steepness."
        )

    if is_at_bound(b, MAX_B):
        print(
            "  Warning: b reached MAX_B. The data prefer a steeper "
            "transition than the permitted maximum steepness."
        )


def report_standard_errors(
    covariance: np.ndarray,
) -> None:
    """Print approximate standard errors for a and b."""
    if covariance.shape != (2, 2):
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
        f"a={standard_errors[0]:.6g}, "
        f"b={standard_errors[1]:.6g}"
    )


def main() -> None:
    validate_parameter_bounds()

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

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
            DATA_DIR
            / f"logistic_regression_{input_path.name}"
        )

        try:
            fit_csv_file(
                input_path=input_path,
                output_path=output_path,
                add_zero_point=False,
            )
            print(f"  Saved {output_path.name}")
        except (ValueError, RuntimeError) as error:
            print(
                f"  Logistic regression failed: {error}"
            )

        # Regression using the measured points plus the synthetic
        # seventh point at (0, 0).
        zero_output_path = (
            DATA_DIR
            / f"logistic_regression_{input_path.stem}_enforced_zero.csv"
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
                "  Logistic regression with enforced (0, 0) failed: "
                f"{error}"
            )


if __name__ == "__main__":
    main()

import os
from pathlib import Path

import numpy as np
from scipy.interpolate import UnivariateSpline


DATA_DIR = Path(__file__).resolve().parent / "Recovery_Coefficient_Data"
X_MIN = 0.0
X_MAX = 37.0
N_POINTS = 800

# Smoothing factor:
# s=0: Exact interpolation through all data points
# s>0: Allows deviations from individual data points
SPLINE_S = 50


def interpolate_csv_file(
    input_path: Path,
    output_path: Path,
    enforce_zero: bool = False,
    smoothing: float = SPLINE_S,
) -> None:
    """Fit a smoothing spline to a recovery curve, optionally enforcing (0, 0)."""

    rc_curve = np.loadtxt(input_path, delimiter=",", skiprows=1)
    x_data = rc_curve[:, 0]
    y_data = rc_curve[:, 1]

    if enforce_zero:
        nonzero_x = x_data != X_MIN
        x_data = np.concatenate(([X_MIN], x_data[nonzero_x]))
        y_data = np.concatenate(([0.0], y_data[nonzero_x]))

    order = np.argsort(x_data)
    x_sorted = x_data[order]
    y_sorted = y_data[order]

    # Remove duplicate x-values (required by UnivariateSpline)
    x_sorted, unique_indices = np.unique(x_sorted, return_index=True)
    y_sorted = y_sorted[unique_indices]

    x_out = np.linspace(X_MIN, X_MAX, N_POINTS)

    # Use cubic spline where possible, linear otherwise
    spline_order = min(3, len(x_sorted) - 1)

    spline = UnivariateSpline(
        x_sorted,
        y_sorted,
        k=spline_order,
        s=smoothing,
    )

    y_out = spline(x_out)

    np.savetxt(
        output_path,
        np.column_stack([x_out, y_out]),
        delimiter=",",
        header="x,y",
        comments="",
        fmt=["%.10f", "%.15f"],
    )


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(
        path for path in DATA_DIR.glob("rc_curve*.csv") if path.is_file()
    )

    if not csv_files:
        print(f"No CSV files matching 'rc_curve*.csv' were found in {DATA_DIR}")
        return

    for input_path in csv_files:
        output_path = DATA_DIR / f"interpolated_{input_path.name}"
        interpolate_csv_file(input_path, output_path)
        print(f"Saved {output_path.name}")

        enforced_zero_path = (
            DATA_DIR / f"interpolated_{input_path.stem}_enforced_zero.csv"
        )
        interpolate_csv_file(input_path, enforced_zero_path, enforce_zero=True)
        print(f"Saved {enforced_zero_path.name}")


if __name__ == "__main__":
    main()

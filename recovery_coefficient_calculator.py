##########################################################################################
######################################### README #########################################
#
# Author: Daniel Sakarli
# Date: 2026-07-31
# Last revision: 2026-07-31
#
#   Description:
#   This script calculates recovery coefficients depening on the selected
#   VOI-to-Background activity ratio, quantification method, and VOI
#   diameters. 
#
######################################### README #########################################
##########################################################################################



##########################################################################################
##### Imports
import csv
import os
import numpy as np
from gui_helper_recovery_correction import show_rc_selection_popup
##########################################################################################


##########################################################################################
##### Directories
SCRIPT_DIRECTORY = os.path.dirname(
    os.path.abspath(__file__)
)
RECOVERY_DATA_DIRECTORY = os.path.join(
    SCRIPT_DIRECTORY,
    "Recovery_Coefficient_Data",
)

C_PEAK_VOLUME_FILE_SUFFIXES = {
    "c_peak_250uL": "250uL",
    "c_peak_200uL": "200uL",
    "c_peak_150uL": "150uL",
    "c_peak_100uL": "100uL",
    "c_peak_50uL": "50uL",
    "c_peak_25uL": "25uL",
    "c_peak_12_5uL": "12_5uL",
}

RC_CURVE_PREFIXES = (
    "regressed_",
    "biexponential_",
    "regressed_arctangent_",
    "asymptotic_",
    "logistic_regression_",
)
##########################################################################################


def get_rc_csv_path(
    activity_choice,
    quantification_choice,
    n_value=None,
    background_subtraction_choice="Without background subtraction",
    enforce_zero=False,
    use_2d_initialization=False,
    curve_prefix="regressed_",
):
    """
    Determine the recovery-curve CSV file.

    Returns
    -------
    Path to CSV file
    """

    if background_subtraction_choice == "With background subtraction":
        calculation_method_suffix = "with_subtraction"
    elif background_subtraction_choice == "Without background subtraction":
        calculation_method_suffix = "with"
    else:
        raise ValueError(
            "Unsupported background subtraction method: "
            f"{background_subtraction_choice}"
        )

    # Choose correct activity suffix for the csv path
    if activity_choice == "Cold background scan":
        activity_suffix = "coldBackground"
    elif activity_choice == "1:4 activity concentration ratio":
        activity_suffix = "1to4HotColdRatio"
    else:
        raise ValueError(f"Unsupported activity selection: {activity_choice}")

    if (
        use_2d_initialization
        and quantification_choice not in C_PEAK_VOLUME_FILE_SUFFIXES
    ):
        raise ValueError(
            "2D initialization is only available for the c_peak "
            "volume quantification options."
        )

    if curve_prefix not in RC_CURVE_PREFIXES:
        raise ValueError(f"Unsupported recovery-curve prefix: {curve_prefix}")

    # Choose correct quantification suffix for the csv path
    if quantification_choice in C_PEAK_VOLUME_FILE_SUFFIXES:
        if background_subtraction_choice == "With background subtraction":
            volume_curve_method_suffix = "with_subtraction"
        else:
            volume_curve_method_suffix = "no_subtraction"
        initialization_suffix = "_2D" if use_2d_initialization else ""
        filename = (
            f"{curve_prefix}rc_curve_calculated_"
            f"{volume_curve_method_suffix}{initialization_suffix}_cpeak_"
            f"{C_PEAK_VOLUME_FILE_SUFFIXES[quantification_choice]}_"
            f"4iterations_{activity_suffix}.csv"
        )
    elif quantification_choice == "c_mean":
        filename = (
            f"{curve_prefix}rc_curve_calculated_"
            f"{calculation_method_suffix}_"
            f"cmean_4iterations_{activity_suffix}.csv"
        )
    elif quantification_choice == "c_peak":
        filename = (
            f"{curve_prefix}rc_curve_calculated_"
            f"{calculation_method_suffix}_"
            f"cpeak_4iterations_{activity_suffix}.csv"
        )
    elif quantification_choice == "c_N":
        selected_n = str(n_value or 4)
        filename = (
            f"{curve_prefix}rc_curve_calculated_"
            f"{calculation_method_suffix}_"
            f"cN(N={selected_n})_4iterations_"
            f"{activity_suffix}.csv"
        )
    else:
        raise ValueError(
            "Unsupported quantification method: "
            f"{quantification_choice}"
        )

    if enforce_zero:
        filename_root, filename_extension = os.path.splitext(filename)
        zero_suffix = (
            "_enforced_zero"
        )
        filename = f"{filename_root}{zero_suffix}{filename_extension}"

    # Relative csv path
    preferred_path = os.path.join(
        RECOVERY_DATA_DIRECTORY,
        filename,
    )
    if os.path.isfile(preferred_path):
        return preferred_path

    if enforce_zero:
        added_zero_path = preferred_path.replace(
            "_enforced_zero.csv",
            "_added_zero.csv",
        )
        if os.path.isfile(added_zero_path):
            return added_zero_path

    # Error: no csv file found
    raise FileNotFoundError(
        "No suitable recovery-curve CSV file was found in:\n\n"
        f"{RECOVERY_DATA_DIRECTORY}\n\n"
        "Expected selected file:\n"
        f"{os.path.basename(preferred_path)}\n\n"
    )


def get_original_rc_csv_path(regressed_csv_path, curve_prefix="regressed_"):
    """Return the measured-data CSV corresponding to a fitted curve."""
    regressed_filename = os.path.basename(regressed_csv_path)
    if not regressed_filename.startswith(curve_prefix):
        raise ValueError(
            "Expected a fitted CSV filename beginning with "
            f"{curve_prefix!r}: {regressed_filename}"
        )

    original_filename = regressed_filename[len(curve_prefix):]
    for zero_suffix in ("_enforced_zero.csv", "_added_zero.csv"):
        if original_filename.endswith(zero_suffix):
            original_filename = (
                original_filename[:-len(zero_suffix)] + ".csv"
            )
            break

    return os.path.join(
        os.path.dirname(regressed_csv_path),
        original_filename,
    )


def load_recovery_curve(csv_path):
    """
    Load and validate a recovery-curve CSV file.

    The first column must contain VOI diameters and the second column
    must contain recovery coefficients.
    """

    try:
        recovery_curve = np.loadtxt(csv_path, delimiter=",", skiprows=1)

    ##########################################################################################
    ##### Some small error handling
    except OSError as exc:
        raise OSError(
            f"The CSV file could not be opened:\n\n{csv_path}"
        ) from exc
    except ValueError as exc:
        raise ValueError(
            "The CSV file contains invalid or unexpected data:\n\n"
            f"{csv_path}"
        ) from exc
    if recovery_curve.ndim != 2:
        raise ValueError(
            "The recovery-curve CSV must contain multiple rows "
            "and at least two columns."
        )
    if recovery_curve.shape[1] < 2:
        raise ValueError(
            "The recovery-curve CSV must contain at least two columns."
        )
    if len(recovery_curve[:, 0]) < 2:
        raise ValueError(
            "The recovery-curve CSV must contain at least two data rows."
        )
    if not np.all(np.isfinite(recovery_curve[:, 0])):
        raise ValueError(
            "The diameter column contains non-finite values."
        )
    if not np.all(np.isfinite(recovery_curve[:, 1])):
        raise ValueError(
            "The recovery-coefficient column contains "
            "non-finite values."
        )
    ##########################################################################################
    
    # Separate the x and y data from the CSV file
    x_data = recovery_curve[:, 0]
    y_data = recovery_curve[:, 1]
    
    # np.interp expects ascending x coordinates
    sort_indices = np.argsort(x_data)
    x_data = x_data[sort_indices]
    y_data = y_data[sort_indices]

    return x_data, y_data


def load_curve_fit_metadata(csv_path):
    """Load fit parameters and RMSE stored in a fitted-curve CSV."""
    with open(csv_path, newline="") as csv_file:
        header = next(csv.reader(csv_file), [])

    column_indices = {
        column_name.strip().lower(): index
        for index, column_name in enumerate(header)
    }

    curve_data = np.loadtxt(
        csv_path,
        delimiter=",",
        skiprows=1,
        ndmin=2,
    )

    parameters = {
        column_name.strip(): float(curve_data[0, index])
        for index, column_name in enumerate(header)
        if column_name.strip()
        and column_name.strip().lower() not in {"x", "y", "rmse"}
    }
    rmse = (
        float(curve_data[0, column_indices["rmse"]])
        if "rmse" in column_indices
        else None
    )

    return {
        "parameters": parameters,
        "rmse": rmse,
    }


def calculate_recovery_coefficients(
    activity_choice,
    quantification_choice,
    major_diameter,
    minor_diameter,
    n_value=None,
    background_subtraction_choice="Without background subtraction",
    enforce_zero=False,
    use_2d_initialization=False,
    curve_prefix="regressed_",
    curve_prefixes=None,
):
    """
    Calculate the recovery coefficients for the selected VOI diameters.

    Method receives inputs from user and returns a result dictionary that the GUI can display.
    """

    ##########################################################################################
    ##### Some small error handling
    major_diameter = float(major_diameter)
    minor_diameter = float(minor_diameter)
    if major_diameter <= 0 or minor_diameter <= 0:
        raise ValueError(
            "Both VOI diameters must be greater than zero."
        )
    if major_diameter < minor_diameter:
        raise ValueError(
            "The major VOI diameter cannot be smaller than the "
            "minor VOI diameter."
        )
    ##########################################################################################


    if curve_prefixes is None:
        selected_curve_prefixes = (curve_prefix,)
    elif isinstance(curve_prefixes, str):
        selected_curve_prefixes = (curve_prefixes,)
    else:
        selected_curve_prefixes = tuple(curve_prefixes)

    if not selected_curve_prefixes:
        raise ValueError("Select at least one recovery-curve model.")

    curves = []
    for selected_prefix in selected_curve_prefixes:
        csv_path = get_rc_csv_path(
            activity_choice,
            quantification_choice,
            n_value,
            background_subtraction_choice,
            enforce_zero,
            use_2d_initialization,
            selected_prefix,
        )
        x_data, y_data = load_recovery_curve(csv_path)
        measured_csv_path = get_original_rc_csv_path(
            csv_path,
            selected_prefix,
        )
        measured_x, measured_y = load_recovery_curve(measured_csv_path)
        if measured_x.size != 6:
            raise ValueError(
                "The original recovery-curve CSV must contain exactly "
                "six measured data points:\n\n"
                f"{measured_csv_path}"
            )

        rc_major = float(np.interp(major_diameter, x_data, y_data))
        rc_minor = float(np.interp(minor_diameter, x_data, y_data))
        rc_mean = round(float(np.mean([rc_major, rc_minor])), 2)
        mean_index = int(np.argmin(np.abs(y_data - rc_mean)))
        x_mean = float(x_data[mean_index])
        fit_metadata = load_curve_fit_metadata(
            csv_path,
        )

        curves.append({
            "curve_prefix": selected_prefix,
            "csv_path": csv_path,
            "x_data": x_data,
            "y_data": y_data,
            "rc_major": rc_major,
            "rc_minor": rc_minor,
            "rc_mean": rc_mean,
            "x_mean": x_mean,
            "measured_x": measured_x,
            "measured_y": measured_y,
            **fit_metadata,
        })

    primary_curve = curves[0]

    return {
        "activity_choice": activity_choice,
        "quantification_choice": quantification_choice,
        "background_subtraction_choice": (
            background_subtraction_choice
        ),
        "enforce_zero": enforce_zero,
        "use_2d_initialization": use_2d_initialization,
        "curve_prefix": primary_curve["curve_prefix"],
        "curve_prefixes": selected_curve_prefixes,
        "n_value": n_value,
        "curves": curves,
        "csv_path": primary_curve["csv_path"],
        "x_data": primary_curve["x_data"],
        "y_data": primary_curve["y_data"],
        "major_diameter": major_diameter,
        "minor_diameter": minor_diameter,
        "rc_major": primary_curve["rc_major"],
        "rc_minor": primary_curve["rc_minor"],
        "rc_mean": primary_curve["rc_mean"],
        "x_mean": primary_curve["x_mean"],
        "measured_x": primary_curve["measured_x"],
        "measured_y": primary_curve["measured_y"],
    }


if __name__ == "__main__":
    # Start the recovery-coefficient application
    root = show_rc_selection_popup(calculation_callback=calculate_recovery_coefficients)
    root.mainloop()
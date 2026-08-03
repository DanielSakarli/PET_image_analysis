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
##########################################################################################


def get_rc_csv_path(
    activity_choice,
    quantification_choice,
    n_value=None,
):
    """
    Determine the recovery-curve CSV file.

    Returns
    -------
    Path to CSV file
    """

    # Choose correct activity suffix for the csv path
    if activity_choice == "Cold background scan":
        activity_suffix = "coldBackground"
    elif activity_choice == "1:4 activity concentration ratio":
        activity_suffix = "1to4HotColdRatio"
    else:
        raise ValueError(f"Unsupported activity selection: {activity_choice}")

    # Choose correct quantification suffix for the csv path
    if quantification_choice == "c_mean":
        filename = (
            "interpolated_rc_curve_calculated_with_"
            f"cmean_4iterations_{activity_suffix}.csv"
        )
    elif quantification_choice == "c_peak":
        filename = (
            "interpolated_rc_curve_calculated_with_"
            f"cpeak_4iterations_{activity_suffix}.csv"
        )
    elif quantification_choice == "c_N":
        selected_n = str(n_value or 4)
        filename = (
            "interpolated_rc_curve_calculated_with_"
            f"cN(N={selected_n})_4iterations_"
            f"{activity_suffix}.csv"
        )
    else:
        raise ValueError(
            "Unsupported quantification method: "
            f"{quantification_choice}"
        )

    # Relative csv path
    preferred_path = os.path.join(
        RECOVERY_DATA_DIRECTORY,
        filename,
    )
    # Check if csv file exists
    if os.path.isfile(preferred_path):
        return preferred_path

    # Error: no csv file found
    raise FileNotFoundError(
        "No suitable recovery-curve CSV file was found in:\n\n"
        f"{RECOVERY_DATA_DIRECTORY}\n\n"
        "Expected selected file:\n"
        f"{os.path.basename(preferred_path)}\n\n"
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


def calculate_recovery_coefficients(
    activity_choice,
    quantification_choice,
    major_diameter,
    minor_diameter,
    n_value=None,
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


    # Load data from CSV file
    csv_path = get_rc_csv_path(activity_choice, quantification_choice, n_value)
    x_data, y_data = load_recovery_curve(csv_path)

    # Determine the recovery coefficient and simultaneously check if the diameters are within the range of the recovery curve
    rc_major = float(np.interp(major_diameter, x_data, y_data))
    rc_minor = float(np.interp(minor_diameter, x_data, y_data))

    # Calculate the mean recovery coefficient (y value) and the corresponding two VOI diameters
    rc_mean = round(float(np.mean([rc_major, rc_minor])), 2)

    # Corresponding x index and value for the mean recovery coefficient
    mean_index = int(np.argmin(np.abs(y_data - rc_mean)))
    x_mean = float(x_data[mean_index])

    # Just to depict in the RC curve which points were actually measured and not just extrapolated
    measured_x = np.array([10, 13, 17, 22, 28, 37])
    measured_y = np.interp(measured_x, x_data, y_data)

    return {
        "activity_choice": activity_choice,
        "quantification_choice": quantification_choice,
        "n_value": n_value,
        "csv_path": csv_path,
        "x_data": x_data,
        "y_data": y_data,
        "major_diameter": major_diameter,
        "minor_diameter": minor_diameter,
        "rc_major": rc_major,
        "rc_minor": rc_minor,
        "rc_mean": rc_mean,
        "x_mean": x_mean,
        "measured_x": measured_x,
        "measured_y": measured_y,
    }


if __name__ == "__main__":
    # Start the recovery-coefficient application
    root = show_rc_selection_popup(calculation_callback=calculate_recovery_coefficients)
    root.mainloop()
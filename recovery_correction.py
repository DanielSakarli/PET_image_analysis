##################################################################################################################
###################################################   README   ###################################################
#
# Author: Daniel Sakarli
# Date: 2026-07-31
# Last revision: 2026-07-31
#
#   Description:
#   This script provides a GUI for calculating recovery coefficients.
#   The user can select the quantification method he/she used, the VOI diameters, and the VOI-to-Background-Ratio.
#   The script retrieves the appropriate CSV file with the cubic extrapolated recovery data for the specified user
#   selection, calculates the recovery coefficients, and displays the interpolated recovery curve along with the
#   calculated recovery coefficients for the specified VOI diameters.
#
##################################################################################################################
###################################################   README   ###################################################


import os
import tkinter as tk
from tkinter import messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
import numpy as np
import fitz # PyMuPDF
from PIL import Image, ImageTk

# Change this to the actual filename of your PDF.
MAJOR_MINOR_AXIS_PDF = os.path.join(
    os.path.dirname(__file__),
    "major_minor_axis_help.pdf",
)

# Text displayed to the user -> value used internally by the program
QUANTIFICATION_DISPLAY_TO_VALUE = {
    "cₚₑₐₖ": "c_peak",
    "cₘₑₐₙ": "c_mean",
    "cₙ": "c_N",
}

def choose_screen_fraction(screen_width, screen_height):
    """
    Choose a sensible help-window fraction from the screen dimensions.

    The returned value is applied to both screen width and screen height.
    Higher-resolution screens use a smaller fraction to prevent the help
    window from becoming excessively large.
    """

    # 4K and larger displays
    if screen_width >= 3840 and screen_height >= 2160:
        return 0.55

    # Ultrawide high-resolution displays
    if screen_width >= 3200 and screen_height >= 1400:
        return 0.62

    # 2560 × 1600, 2560 × 1700, etc.
    if screen_width >= 2560 and screen_height >= 1600:
        return 0.68

    # 2560 × 1440
    if screen_width >= 2560 and screen_height >= 1440:
        return 0.72

    # Tall 1920-pixel-wide displays, including 1920 × 1700
    if screen_width >= 1920 and screen_height >= 1600:
        return 0.70

    # 1920 × 1200 and similar displays
    if screen_width >= 1920 and screen_height >= 1200:
        return 0.76

    # Standard Full HD: 1920 × 1080
    if screen_width >= 1920 and screen_height >= 1080:
        return 0.82

    # 1600 × 900 and similar displays
    if screen_width >= 1600 and screen_height >= 900:
        return 0.86

    # 1366 × 768 and similar laptop displays
    if screen_width >= 1366 and screen_height >= 768:
        return 0.90

    # Small displays
    return 0.94

def show_embedded_pdf(
    parent,
    title,
    pdf_path,
    help_text=None,
    text_position="top",
    screen_fraction=None,
):
    """
    Display a PDF inside a responsive Tkinter help window.

    Parameters
    ----------
    parent : tkinter widget
        Parent window.

    title : str
        Title of the help window.

    pdf_path : str
        Full path to the PDF.

    help_text : str or None
        Optional explanatory text displayed in the same window.

    text_position : str
        Position of the optional text:
            "top"   -> text above the PDF
            "left"  -> text to the left of the PDF
            "right" -> text to the right of the PDF

    screen_fraction : float
        Fraction of the screen used for the help-window size.
        For example, 0.85 means 85% of the screen.

    Notes
    -----
    All PDF pages are placed underneath each other and scaled so that
    the complete document fits inside the available PDF display area.
    Consequently, a PDF containing many pages may appear quite small.
    """
    if fitz is None or Image is None or ImageTk is None:
        messagebox.showerror(
            "PDF viewer unavailable",
            "The embedded PDF viewer requires PyMuPDF and Pillow.\n\n"
            "Install them using:\n"
            "pip install pymupdf pillow",
            parent=parent,
        )
        return

    if not os.path.isfile(pdf_path):
        messagebox.showerror(
            "PDF not found",
            f"The help PDF could not be found:\n\n{pdf_path}",
            parent=parent,
        )
        return

    if text_position not in {"top", "left", "right"}:
        raise ValueError(
            "text_position must be 'top', 'left', or 'right'."
        )

    try:
        document = fitz.open(pdf_path)

        if document.page_count == 0:
            document.close()
            messagebox.showerror(
                "PDF error",
                "The selected PDF contains no pages.",
                parent=parent,
            )
            return

        # Render every PDF page to a PIL image.
        rendered_pages = []

        for page_number in range(document.page_count):
            page = document.load_page(page_number)

            # Rendering at this resolution gives a good balance between
            # image quality and memory usage.
            matrix = fitz.Matrix(1.5, 1.5)

            pixmap = page.get_pixmap(
                matrix=matrix,
                colorspace=fitz.csRGB,
                alpha=False,
            )

            page_image = Image.frombytes(
                "RGB",
                (pixmap.width, pixmap.height),
                pixmap.samples,
            )

            rendered_pages.append(page_image)

        document.close()

    except Exception as exc:
        messagebox.showerror(
            "PDF error",
            f"The PDF could not be opened or rendered:\n\n{exc}",
            parent=parent,
        )
        return

    # ------------------------------------------------------------------
    # Combine all PDF pages into one vertically arranged image.
    # ------------------------------------------------------------------
    page_spacing = 15
    document_width = max(image.width for image in rendered_pages)

    document_height = (
        sum(image.height for image in rendered_pages)
        + page_spacing * (len(rendered_pages) - 1)
    )

    combined_pdf_image = Image.new(
        "RGB",
        (document_width, document_height),
        "white",
    )

    current_y = 0

    for page_image in rendered_pages:
        # Horizontally center pages if their widths are different.
        current_x = (document_width - page_image.width) // 2

        combined_pdf_image.paste(
            page_image,
            (current_x, current_y),
        )

        current_y += page_image.height + page_spacing

    # Individual page images are no longer needed.
    rendered_pages.clear()

    # ------------------------------------------------------------------
    # Create the automatically sized help window.
    # ------------------------------------------------------------------
    window = tk.Toplevel(parent)
    window.title(title)
    window.transient(parent)

    window.update_idletasks()

    screen_width = window.winfo_screenwidth()
    screen_height = window.winfo_screenheight()

    # Automatically determine the fraction unless the caller explicitly
    # supplied one.
    if screen_fraction is None:
        screen_fraction = choose_screen_fraction(
            screen_width,
            screen_height,
        )
    else:
        try:
            screen_fraction = float(screen_fraction)
        except (TypeError, ValueError):
            raise ValueError(
                "screen_fraction must be a number between 0.30 and 0.95, "
                "or None for automatic selection."
            )

    # Prevent invalid or impractical values.
    screen_fraction = max(0.30, min(screen_fraction, 0.95))

    window_width = int(screen_width * screen_fraction)
    window_height = int(screen_height * screen_fraction)

    # Center the help window on the screen.
    window_x = max(0, (screen_width - window_width) // 2)
    window_y = max(0, (screen_height - window_height) // 2)

    window.geometry(
        f"{window_width}x{window_height}+{window_x}+{window_y}"
    )

    window.minsize(
        min(500, window_width),
        min(400, window_height),
    )

    main_frame = tk.Frame(window, padx=10, pady=10)
    main_frame.pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------
    # Optional help-text widget.
    # ------------------------------------------------------------------
    text_widget = None
    text_resize_job = None

    if help_text:
        text_widget = tk.Message(
            main_frame,
            text=help_text,
            justify=tk.LEFT,
            anchor=tk.NW,
            foreground="black",
            background="white",
            font=("Arial", 14),
            relief=tk.SOLID,
            borderwidth=1,
            highlightthickness=1,
            highlightbackground="#808080",
            padx=15,
            pady=15,
            aspect=150,
        )

    pdf_canvas = tk.Canvas(
        main_frame,
        background="#606060",
        highlightthickness=0,
    )

    if help_text and text_position == "top":
        text_widget.pack(
            side=tk.TOP,
            fill=tk.X,
            pady=(0, 10),
        )

        pdf_canvas.pack(
            side=tk.TOP,
            fill=tk.BOTH,
            expand=True,
        )

    elif help_text and text_position == "left":
        text_widget.pack(
            side=tk.LEFT,
            fill=tk.Y,
            padx=(0, 10),
        )

        pdf_canvas.pack(
            side=tk.LEFT,
            fill=tk.BOTH,
            expand=True,
        )

    elif help_text and text_position == "right":
        pdf_canvas.pack(
            side=tk.LEFT,
            fill=tk.BOTH,
            expand=True,
        )

        text_widget.pack(
            side=tk.RIGHT,
            fill=tk.Y,
            padx=(10, 0),
        )

    else:
        pdf_canvas.pack(
            fill=tk.BOTH,
            expand=True,
        )


    def update_text_width():
        nonlocal text_resize_job

        text_resize_job = None

        if text_widget is None or not text_widget.winfo_exists():
            return

        available_width = main_frame.winfo_width()

        if available_width <= 1:
            return

        if text_position == "top":
            text_width = max(200, available_width - 30)
        else:
            text_width = int(available_width * 0.28)
            text_width = max(180, min(text_width, 450))

        text_widget.configure(width=text_width)


    def schedule_text_width_update(event=None):
        nonlocal text_resize_job

        if text_resize_job is not None:
            window.after_cancel(text_resize_job)

        text_resize_job = window.after(
            50,
            update_text_width,
        )


    main_frame.bind(
        "<Configure>",
        schedule_text_width_update,
        add="+",
    )

    window.after(100, update_text_width)



    # ------------------------------------------------------------------
    # Scale the PDF whenever the canvas size changes.
    # ------------------------------------------------------------------
    resize_job = None

    def render_pdf_to_canvas():
        """Resize the combined PDF image to fit inside the canvas."""
        nonlocal resize_job

        resize_job = None

        canvas_width = pdf_canvas.winfo_width()
        canvas_height = pdf_canvas.winfo_height()

        if canvas_width <= 1 or canvas_height <= 1:
            return

        # Leave a small border around the PDF.
        available_width = max(1, canvas_width - 20)
        available_height = max(1, canvas_height - 20)

        width_scale = available_width / combined_pdf_image.width
        height_scale = available_height / combined_pdf_image.height

        # Preserve the PDF's aspect ratio and fit the entire document.
        scale = min(width_scale, height_scale)

        new_width = max(
            1,
            int(combined_pdf_image.width * scale),
        )
        new_height = max(
            1,
            int(combined_pdf_image.height * scale),
        )

        resized_image = combined_pdf_image.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS,
        )

        photo_image = ImageTk.PhotoImage(resized_image)

        pdf_canvas.delete("all")

        # Center the scaled PDF in the canvas.
        center_x = canvas_width // 2
        center_y = canvas_height // 2

        pdf_canvas.create_image(
            center_x,
            center_y,
            anchor=tk.CENTER,
            image=photo_image,
        )

        # Keep a reference so Tkinter does not delete the image.
        pdf_canvas.pdf_photo_image = photo_image

    def schedule_pdf_render(event=None):
        """
        Delay rendering slightly so continuous window resizing does not
        cause an excessive number of image-resizing operations.
        """
        nonlocal resize_job

        if resize_job is not None:
            window.after_cancel(resize_job)

        resize_job = window.after(
            100,
            render_pdf_to_canvas,
        )

    pdf_canvas.bind("<Configure>", schedule_pdf_render)

    # ------------------------------------------------------------------
    # Bottom Close button.
    # ------------------------------------------------------------------
    button_frame = tk.Frame(window)
    button_frame.pack(fill=tk.X, padx=10, pady=(0, 10))

    tk.Button(
        button_frame,
        text="Close",
        width=10,
        command=window.destroy,
    ).pack(side=tk.RIGHT)

    window.after(100, render_pdf_to_canvas)





def parse_decimal_input(value):
    """Parse a numeric input string, accepting both '.' and ',' as decimal separators."""
    if value is None:
        raise ValueError("No value provided")

    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if not text:
        raise ValueError("Empty input")

    normalized_text = text.replace(",", ".")
    try:
        return float(normalized_text)
    except ValueError as exc:
        raise ValueError(f"Invalid number: {value}") from exc


def get_rc_csv_path(activity_choice, quantification_choice, n_value=None):
    """Return the recovery-curve CSV path based on the selected activity and quantification method."""
    base_dir = os.path.join(os.path.dirname(__file__), "Recovery_Coefficient_Data")

    if activity_choice == "Cold background scan":
        activity_suffix = "coldBackground"
    else:
        activity_suffix = "1to4HotColdRatio"

    fallback_path = os.path.join(
        base_dir,
        f"interpolated_rc_curve_calculated_with_cmean_4iterations_{activity_suffix}.csv"
    )

    if quantification_choice == "c_mean":
        preferred_path = os.path.join(
            base_dir,
            f"interpolated_rc_curve_calculated_with_cmean_4iterations_{activity_suffix}.csv"
        )
    elif quantification_choice == "c_peak":
        preferred_path = os.path.join(
            base_dir,
            f"interpolated_rc_curve_calculated_with_cpeak_4iterations_{activity_suffix}.csv"
        )
    elif quantification_choice == "c_N":
        n_value = str(n_value or 4)
        preferred_path = os.path.join(
            base_dir,
            f"interpolated_rc_curve_calculated_with_cN(N={n_value})_4iterations_{activity_suffix}.csv"
        )
    else:
        messagebox.showerror("Selection Error", "Unsupported combination of activity and quantification method.")
        return None

    if os.path.exists(preferred_path):
        return preferred_path

    if os.path.exists(fallback_path):
        messagebox.showwarning(
            "CSV file not found",
            f"The selected file was not found. Falling back to:\n{os.path.basename(fallback_path)}"
        )
        return fallback_path

    messagebox.showerror(
        "CSV file not found",
        f"No recovery-curve CSV file could be found in {base_dir}."
    )
    return None

def show_rc_selection_popup(master=None):
    """
    Display a popup with selection fields, help buttons, VOI diameter
    fields, and an embedded recovery-curve plot.
    """
    if master is None:
        popup = tk.Tk()
    else:
        popup = tk.Toplevel(master)
        popup.transient(master)
        popup.grab_set()

    popup.title("Recovery Coefficient Settings")

    activity_var = tk.StringVar(value="Cold background scan")

    # This variable contains the displayed Unicode text.
    quantification_display_var = tk.StringVar(value="cₚₑₐₖ")

    n_var = tk.StringVar(value="4")
    x_prime_var = tk.StringVar()
    y_prime_var = tk.StringVar()

    def show_field_help(title, message):
        messagebox.showinfo(
            title,
            message,
            parent=popup,
        )

    def make_help_button(parent, command):
        return tk.Button(
            parent,
            text="?",
            width=2,
            command=command,
        )

    form_frame = tk.Frame(popup)
    form_frame.pack(fill=tk.X, padx=10, pady=10)

    form_frame.columnconfigure(1, weight=1)

    # ------------------------------------------------------------------
    # Activity
    # ------------------------------------------------------------------
    tk.Label(
        form_frame,
        text="Activity:",
    ).grid(row=0, column=0, sticky="w", pady=4)

    activity_menu = tk.OptionMenu(
        form_frame,
        activity_var,
        "Cold background scan",
        "1:4 activity concentration ratio",
    )
    activity_menu.grid(row=0, column=1, sticky="w", padx=5, pady=4)

    make_help_button(
        form_frame,
        lambda: show_field_help(
            "Activity",
            "Select the activity configuration used for the phantom scan.\n\n"
            "Cold background scan:\n"
            "Uses the recovery-coefficient data acquired with a cold "
            "background.\n\n"
            "1:4 activity concentration ratio:\n"
            "Uses the recovery-coefficient data acquired with a 1:4 "
            "background-to-VOI activity concentration ratio.",
        ),
    ).grid(row=0, column=2, sticky="w", pady=4)

    # ------------------------------------------------------------------
    # Quantification method
    # ------------------------------------------------------------------
    tk.Label(
        form_frame,
        text="Quantification method:",
    ).grid(row=1, column=0, sticky="w", pady=4)

    quantification_menu = tk.OptionMenu(
        form_frame,
        quantification_display_var,
        *QUANTIFICATION_DISPLAY_TO_VALUE.keys(),
    )
    quantification_menu.configure(width=10)
    quantification_menu.grid(
        row=1,
        column=1,
        sticky="w",
        padx=5,
        pady=4,
    )

    make_help_button(
        form_frame,
        lambda: show_field_help(
            "Quantification method",
            "Select the method that was used to quantify activity.\n\n"
            "cₚₑₐₖ: Peak concentration method.\n"
            "cₘₑₐₙ: Mean concentration method.\n"
            "cₙ: Mean concentration of the N hottest voxels.",
        ),
    ).grid(row=1, column=2, sticky="w", pady=4)

    # ------------------------------------------------------------------
    # N
    # ------------------------------------------------------------------
    n_label = tk.Label(form_frame, text="N:")

    n_menu = tk.OptionMenu(
        form_frame,
        n_var,
        *[1, 2, 3, 4, 5, 10, 15, 20, 25, 30, 35, 40],
    )

    n_help_button = make_help_button(
        form_frame,
        lambda: show_field_help(
            "N value",
            "Select the number of hottest voxels used for the cₙ "
            "quantification method.\n\n"
            "For example, N = 4 calculates the mean concentration of "
            "the four hottest voxels.",
        ),
    )

    n_label.grid(row=2, column=0, sticky="w", pady=4)
    n_menu.grid(row=2, column=1, sticky="w", padx=5, pady=4)
    n_help_button.grid(row=2, column=2, sticky="w", pady=4)

    def update_n_visibility(*args):
        internal_value = QUANTIFICATION_DISPLAY_TO_VALUE.get(
            quantification_display_var.get()
        )

        if internal_value == "c_N":
            n_label.grid()
            n_menu.grid()
            n_help_button.grid()
        else:
            n_label.grid_remove()
            n_menu.grid_remove()
            n_help_button.grid_remove()

    quantification_display_var.trace_add(
        "write",
        update_n_visibility,
    )
    update_n_visibility()

    # ------------------------------------------------------------------
    # Major VOI diameter
    # ------------------------------------------------------------------
    tk.Label(
        form_frame,
        text="Major VOI diameter (mm):",
    ).grid(row=3, column=0, sticky="w", pady=4)

    tk.Entry(
        form_frame,
        textvariable=x_prime_var,
        width=12,
    ).grid(row=3, column=1, sticky="w", padx=5, pady=4)

    make_help_button(
        form_frame,
        lambda: show_embedded_pdf(
            parent=popup,
            title="Major VOI Diameter Help",
            pdf_path=MAJOR_MINOR_AXIS_PDF,
            help_text=(
                "Major VOI diameter\n\n"
                "Enter the large diameter of the VOI in millimeters.\n\n"
                "You may use either a dot or a comma as the decimal "
                "separator. For example, both 12.5 and 12,5 are accepted.\n\n"
                "The accompanying illustration shows where the diameter "
                "should be measured."
            ),
            text_position="right",
            screen_fraction=None,
        ),
    ).grid(row=3, column=2, sticky="w", pady=4)

    # ------------------------------------------------------------------
    # Minor VOI diameter
    # ------------------------------------------------------------------
    tk.Label(
        form_frame,
        text="Minor VOI diameter (mm):",
    ).grid(row=4, column=0, sticky="w", pady=4)

    tk.Entry(
        form_frame,
        textvariable=y_prime_var,
        width=12,
    ).grid(row=4, column=1, sticky="w", padx=5, pady=4)

    make_help_button(
        form_frame,
        lambda: show_embedded_pdf(
            parent=popup,
            title="Minor VOI Diameter Help",
            pdf_path=MAJOR_MINOR_AXIS_PDF,
            help_text=(
                "Minor VOI diameter\n\n"
                "Enter the minor diameter of the VOI in millimeters.\n\n"
                "You may use either a dot or a comma as the decimal "
                "separator. For example, both 8.5 and 8,5 are accepted.\n\n"
                "The accompanying illustration shows where the diameter "
                "should be measured."
            ),
            text_position="right",
            screen_fraction=None,
        ),
    ).grid(row=4, column=2, sticky="w", pady=4)

    # ------------------------------------------------------------------
    # Plot area
    # ------------------------------------------------------------------
    plot_frame = tk.Frame(popup)
    plot_frame.pack(
        fill=tk.BOTH,
        expand=True,
        padx=10,
        pady=10,
    )

    def confirm_selection():
        activity_choice = activity_var.get()

        # Convert the displayed Unicode value back to the internal value
        # expected by get_rc_csv_path() and the calculation function.
        quantification_choice = QUANTIFICATION_DISPLAY_TO_VALUE.get(
            quantification_display_var.get()
        )

        n_value = n_var.get()
        x_prime_value = x_prime_var.get().strip()
        y_prime_value = y_prime_var.get().strip()

        if quantification_choice is None:
            messagebox.showerror(
                "Selection Error",
                "Please select a valid quantification method.",
                parent=popup,
            )
            return

        if not x_prime_value or not y_prime_value:
            messagebox.showerror(
                "Input Error",
                "Please enter both VOI diameters.",
                parent=popup,
            )
            return

        try:
            x_prime_number = parse_decimal_input(x_prime_value)
            y_prime_number = parse_decimal_input(y_prime_value)
        except ValueError as exc:
            messagebox.showerror(
                "Input Error",
                str(exc),
                parent=popup,
            )
            return

        if x_prime_number <= 0 or y_prime_number <= 0:
            messagebox.showerror(
                "Input Error",
                "Both VOI diameters must be greater than zero.",
                parent=popup,
            )
            return

        recovery_coefficient_correction_method(
            activity_choice,
            quantification_choice,
            x_prime_number,
            y_prime_number,
            popup=popup,
            plot_frame=plot_frame,
            n_value=n_value,
        )

    button_frame = tk.Frame(popup)
    button_frame.pack(
        fill=tk.X,
        padx=10,
        pady=(0, 10),
    )

    tk.Button(
        button_frame,
        text="OK",
        command=confirm_selection,
    ).pack(side=tk.RIGHT, padx=5)

    tk.Button(
        button_frame,
        text="Cancel",
        command=popup.destroy,
    ).pack(side=tk.RIGHT)

def recovery_coefficient_correction_method(activity_choice=None, quantification_choice=None, x_prime_input=None, y_prime_input=None, popup=None, plot_frame=None, n_value=None):
    """
    Get the interpolated recovery curve from the csv file and check which Recovery Coefficient the VOI diameter would have.
    """
    flag_save_recovery_plot = False  # Set to True if you want to save the recovery plot as a PNG file

    if activity_choice is None:
        activity_choice = "Cold background scan"
    if quantification_choice is None:
        quantification_choice = "c_peak"

    csv_path = get_rc_csv_path(activity_choice, quantification_choice, n_value)
    if csv_path is None:
        return

    if activity_choice == "Cold background scan":
        scan_type = "coldBackground"
    else:
        scan_type = "1to4HotColdRatio"

    if quantification_choice == "c_peak":
        quantification_label = "c_peak"
    elif quantification_choice == "c_mean":
        quantification_label = "c_mean"
    else:
        quantification_label = f"c_{n_value}"

    print(f"Using {scan_type} phantom scan data with {quantification_label} quantification")

    # Load the interpolated recovery curve from the csv file
    rc_curve = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    x_data, y_data = rc_curve[:, 0], rc_curve[:, 1]

    # Get the VOI diameters from the popup input or fallback to defaults
    if x_prime_input is None or y_prime_input is None:
        x_prime = parse_decimal_input(input("\nEnter the major diameter of the VOI in mm: "))
        y_prime = parse_decimal_input(input("\nEnter the minor diameter of the VOI in mm: "))
    else:
        x_prime = parse_decimal_input(x_prime_input)
        y_prime = parse_decimal_input(y_prime_input)

    # Use the already-interpolated CSV data directly
    rc_x_prime = np.interp(x_prime, x_data, y_data)
    rc_y_prime = np.interp(y_prime, x_data, y_data)

    # Calculate the mean RC value
    rc_mean = round(np.mean([rc_x_prime, rc_y_prime]), 2)

    # Find the x-coordinate on the interpolated curve that corresponds to rc_mean
    x_plot = x_data
    y_plot = y_data
    x_interp = x_plot
    y_interp = y_plot
    x_mean = x_interp[np.argmin(np.abs(y_interp - rc_mean))]

    if popup is not None and plot_frame is not None:
        for child in plot_frame.winfo_children():
            child.destroy()

        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.plot(x_plot, y_plot, color="red", linewidth=2, label='Interpolated RC curve')

        measured_x = np.array([10, 13, 17, 22, 28, 37], dtype=float)
        measured_y = np.interp(measured_x, x_data, y_data)
        ax.scatter(measured_x, measured_y, color='black', zorder=5, s=20, label='Measured points')
        ax.scatter([x_prime, y_prime], [rc_x_prime, rc_y_prime], color='red', zorder=5)
        ax.scatter([x_mean], [rc_mean], color='blue', zorder=5, label=f'$rc_{{mean}} = {rc_mean:.2f}$')
        ax.axvline(x=x_prime, color='black', linestyle='--', label=f'x\' = {x_prime} mm')
        ax.axvline(x=y_prime, color='black', linestyle='--', label=f'y\' = {y_prime} mm')
        ax.text(x_prime - 0.5, rc_x_prime + 1.2, f'{rc_x_prime:.2f}', color='red', fontsize=10, ha='right')
        ax.text(y_prime - 0.5, rc_y_prime + 1.2, f'{rc_y_prime:.2f}', color='red', fontsize=10, ha='right')
        ax.text(x_mean - 0.5, rc_mean + 1.2, f'{rc_mean:.2f}', color='blue', fontsize=10, ha='right')
        ax.set_title("Interpolated Recovery Curve", fontsize=14)
        ax.set_xlabel("Spherical VOI size [mm]", fontsize=13)
        ax.set_ylabel("Recovery Coefficient [%]", fontsize=13)
        ax.set_ylim([0, 140])
        ax.set_xlim([0, 37.5])
        ax.legend()

        canvas = FigureCanvasTkAgg(fig, master=plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        popup.update_idletasks()


if __name__ == "__main__":
    show_rc_selection_popup()
    tk.mainloop()
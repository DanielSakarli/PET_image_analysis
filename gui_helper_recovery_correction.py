"""
GUI helper functions for the recovery coefficient calculator.

This module contains:
- Input parsing and validation
- GUI design and widgets
- Field help dialogs
- Embedded PDF viewer
- Responsive help-window sizing
- Recovery-curve plotting

The recovery-coefficient calculation itself remains in the main module.
"""

import os
import tkinter as tk
from tkinter import messagebox

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    import fitz  # PyMuPDF
    from PIL import Image, ImageTk
except ImportError:
    fitz = None
    Image = None
    ImageTk = None


# ----------------------------------------------------------------------
# Paths and GUI constants
# ----------------------------------------------------------------------

MODULE_DIRECTORY = os.path.dirname(os.path.abspath(__file__))

MAJOR_MINOR_AXIS_PDF = os.path.join(
    MODULE_DIRECTORY,
    "major_minor_axis_help.pdf",
)

# Text displayed in the GUI -> internal calculation value.
BASE_QUANTIFICATION_DISPLAY_TO_VALUE = {
    "cₚₑₐₖ": "c_peak",
    "cₘₑₐₙ": "c_mean",
    "cₙ": "c_N",
}

C_PEAK_VOLUME_DISPLAY_TO_VALUE = {
    "cₚₑₐₖ 250 µL (7.816 mm diameter)": "c_peak_250uL",
    "cₚₑₐₖ 200 µL (7.256 mm diameter)": "c_peak_200uL",
    "cₚₑₐₖ 150 µL (6.592 mm diameter)": "c_peak_150uL",
    "cₚₑₐₖ 100 µL (5.760 mm diameter)": "c_peak_100uL",
    "cₚₑₐₖ 50 µL (4.570 mm diameter)": "c_peak_50uL",
    "cₚₑₐₖ 25 µL (3.628 mm diameter)": "c_peak_25uL",
    "cₚₑₐₖ 12.5 µL (2.880 mm diameter)": "c_peak_12_5uL",
}

QUANTIFICATION_DISPLAY_TO_VALUE = {
    **BASE_QUANTIFICATION_DISPLAY_TO_VALUE,
    **C_PEAK_VOLUME_DISPLAY_TO_VALUE,
}

N_VALUES = (
    1, 2, 3, 4, 5, 10, 15, 20,
    25, 30, 35, 40,
)

BACKGROUND_SUBTRACTION_OPTIONS = (
    "With background subtraction",
    "Without background subtraction",
)

RC_CURVE_PREFIX_OPTIONS = (
    "regressed_",
    "biexponential_",
    "regressed_arctangent_",
    "asymptotic_",
    "logistic_regression_",
)

RC_CURVE_PREFIX_LABELS = {
    "regressed_": "Regression",
    "biexponential_": "Bi-exponential",
    "regressed_arctangent_": "Sigmoid arctangent",
    "asymptotic_": "Asymptotic",
    "logistic_regression_": "Logistic",
}


# ----------------------------------------------------------------------
# General input helpers
# ----------------------------------------------------------------------

def parse_decimal_input(value):
    """
    Parse a numeric value while accepting both decimal separators.

    Examples
    --------
    "12.5" -> 12.5
    "12,5" -> 12.5
    12.5   -> 12.5
    """
    if value is None:
        raise ValueError("No value was provided.")

    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()

    if not text:
        raise ValueError("The input field is empty.")

    normalized_text = text.replace(",", ".")

    try:
        return float(normalized_text)
    except ValueError as exc:
        raise ValueError(
            f"Invalid numeric value: {value}"
        ) from exc


def show_field_help(parent, title, message):
    """Display a standard field-help dialog."""
    messagebox.showinfo(
        title,
        message,
        parent=parent,
    )


def make_help_button(parent, command):
    """Create a consistently formatted help button."""
    return tk.Button(
        parent,
        text="?",
        width=2,
        command=command,
        cursor="hand2",
    )


# ----------------------------------------------------------------------
# Screen and window sizing
# ----------------------------------------------------------------------

def choose_screen_fraction(screen_width, screen_height):
    """
    Choose a help-window fraction according to screen dimensions.

    Tkinter may report logical pixels rather than physical pixels when
    operating-system display scaling is enabled.
    """
    if screen_width >= 3840 and screen_height >= 2160:
        return 0.55

    if screen_width >= 3200 and screen_height >= 1400:
        return 0.62

    if screen_width >= 2560 and screen_height >= 1600:
        return 0.68

    if screen_width >= 2560 and screen_height >= 1440:
        return 0.72

    if screen_width >= 1920 and screen_height >= 1600:
        return 0.70

    if screen_width >= 1920 and screen_height >= 1200:
        return 0.76

    if screen_width >= 1920 and screen_height >= 1080:
        return 0.82

    if screen_width >= 1600 and screen_height >= 900:
        return 0.86

    if screen_width >= 1366 and screen_height >= 768:
        return 0.90

    return 0.94


def center_window(window, width, height):
    """Set a window's size and center it on the screen."""
    screen_width = window.winfo_screenwidth()
    screen_height = window.winfo_screenheight()

    x_position = max(0, (screen_width - width) // 2)
    y_position = max(0, (screen_height - height) // 2)

    window.geometry(
        f"{width}x{height}+{x_position}+{y_position}"
    )


# ----------------------------------------------------------------------
# Embedded PDF viewer
# ----------------------------------------------------------------------

def _load_pdf_as_combined_image(pdf_path, render_scale=1.5):
    """
    Render every PDF page and combine the pages vertically.

    Returns
    -------
    PIL.Image.Image
        One image containing all rendered PDF pages.
    """
    document = fitz.open(pdf_path)

    try:
        if document.page_count == 0:
            raise ValueError("The selected PDF contains no pages.")

        rendered_pages = []

        for page_number in range(document.page_count):
            page = document.load_page(page_number)

            matrix = fitz.Matrix(
                render_scale,
                render_scale,
            )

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

    finally:
        document.close()

    page_spacing = 15

    document_width = max(
        page.width for page in rendered_pages
    )

    document_height = (
        sum(page.height for page in rendered_pages)
        + page_spacing * (len(rendered_pages) - 1)
    )

    combined_image = Image.new(
        "RGB",
        (document_width, document_height),
        "white",
    )

    current_y = 0

    for page_image in rendered_pages:
        current_x = (
            document_width - page_image.width
        ) // 2

        combined_image.paste(
            page_image,
            (current_x, current_y),
        )

        current_y += page_image.height + page_spacing

    return combined_image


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

    No navigation buttons or scrollbars are used. The complete PDF is
    scaled to fit the available canvas.

    Parameters
    ----------
    parent : tkinter widget
        Parent window.

    title : str
        Help-window title.

    pdf_path : str
        Path to the PDF file.

    help_text : str or None
        Optional text displayed in the same window.

    text_position : str
        One of:
        - "top"
        - "left"
        - "right"

    screen_fraction : float or None
        Fraction of the screen used for the help window. When None, the
        fraction is selected automatically.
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
        combined_pdf_image = _load_pdf_as_combined_image(
            pdf_path
        )
    except Exception as exc:
        messagebox.showerror(
            "PDF error",
            f"The PDF could not be opened or rendered:\n\n{exc}",
            parent=parent,
        )
        return

    window = tk.Toplevel(parent)
    window.title(title)
    window.transient(parent)
    window.configure(background="white")

    screen_width = window.winfo_screenwidth()
    screen_height = window.winfo_screenheight()

    if screen_fraction is None:
        selected_fraction = choose_screen_fraction(
            screen_width,
            screen_height,
        )
    else:
        try:
            selected_fraction = float(screen_fraction)
        except (TypeError, ValueError) as exc:
            window.destroy()
            raise ValueError(
                "screen_fraction must be a number between 0.30 "
                "and 0.95, or None."
            ) from exc

    selected_fraction = max(
        0.30,
        min(selected_fraction, 0.95),
    )

    window_width = int(
        screen_width * selected_fraction
    )
    window_height = int(
        screen_height * selected_fraction
    )

    center_window(
        window,
        window_width,
        window_height,
    )

    window.minsize(
        min(500, window_width),
        min(400, window_height),
    )

    # The main frame and bottom button frame are kept separate.
    main_frame = tk.Frame(
        window,
        padx=10,
        pady=10,
        background="white",
    )
    main_frame.pack(
        fill=tk.BOTH,
        expand=True,
    )

    button_frame = tk.Frame(
        window,
        background="white",
    )
    button_frame.pack(
        fill=tk.X,
        padx=10,
        pady=(0, 10),
    )

    text_widget = None
    text_resize_job = None
    pdf_resize_job = None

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
        """Update the help-text width for automatic line wrapping."""
        nonlocal text_resize_job

        text_resize_job = None

        if (
            text_widget is None
            or not text_widget.winfo_exists()
        ):
            return

        available_width = main_frame.winfo_width()

        if available_width <= 1:
            return

        if text_position == "top":
            text_width = max(
                200,
                available_width - 30,
            )
        else:
            text_width = int(
                available_width * 0.28
            )
            text_width = max(
                180,
                min(text_width, 450),
            )

        text_widget.configure(
            width=text_width
        )

    def schedule_text_width_update(event=None):
        """Schedule a text wrapping update."""
        nonlocal text_resize_job

        if text_resize_job is not None:
            try:
                window.after_cancel(text_resize_job)
            except tk.TclError:
                pass

        text_resize_job = window.after(
            50,
            update_text_width,
        )

    def render_pdf_to_canvas():
        """Scale and center the PDF inside the canvas."""
        nonlocal pdf_resize_job

        pdf_resize_job = None

        if not pdf_canvas.winfo_exists():
            return

        canvas_width = pdf_canvas.winfo_width()
        canvas_height = pdf_canvas.winfo_height()

        if canvas_width <= 1 or canvas_height <= 1:
            return

        available_width = max(
            1,
            canvas_width - 20,
        )
        available_height = max(
            1,
            canvas_height - 20,
        )

        width_scale = (
            available_width
            / combined_pdf_image.width
        )
        height_scale = (
            available_height
            / combined_pdf_image.height
        )

        scale = min(
            width_scale,
            height_scale,
        )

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

        photo_image = ImageTk.PhotoImage(
            resized_image
        )

        pdf_canvas.delete("all")

        pdf_canvas.create_image(
            canvas_width // 2,
            canvas_height // 2,
            anchor=tk.CENTER,
            image=photo_image,
        )

        # Prevent garbage collection of the Tkinter image.
        pdf_canvas.pdf_photo_image = photo_image

    def schedule_pdf_render(event=None):
        """Schedule PDF resizing after a window-size change."""
        nonlocal pdf_resize_job

        if pdf_resize_job is not None:
            try:
                window.after_cancel(pdf_resize_job)
            except tk.TclError:
                pass

        pdf_resize_job = window.after(
            100,
            render_pdf_to_canvas,
        )

    def close_pdf_window():
        """Cancel pending jobs and close the PDF window."""
        if text_resize_job is not None:
            try:
                window.after_cancel(text_resize_job)
            except tk.TclError:
                pass

        if pdf_resize_job is not None:
            try:
                window.after_cancel(pdf_resize_job)
            except tk.TclError:
                pass

        window.destroy()

    main_frame.bind(
        "<Configure>",
        schedule_text_width_update,
        add="+",
    )

    pdf_canvas.bind(
        "<Configure>",
        schedule_pdf_render,
        add="+",
    )

    tk.Button(
        button_frame,
        text="Close",
        width=10,
        command=close_pdf_window,
    ).pack(side=tk.RIGHT)

    window.protocol(
        "WM_DELETE_WINDOW",
        close_pdf_window,
    )

    window.after(
        100,
        update_text_width,
    )
    window.after(
        100,
        render_pdf_to_canvas,
    )


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------

def display_recovery_curve(plot_frame, result):
    """
    Display recovery-coefficient calculation results.

    The calculation callback must return a dictionary containing a
    ``curves`` list and the selected major and minor diameters.
    """
    for child in plot_frame.winfo_children():
        child.destroy()

    # Close the previous figure associated with this frame, if one exists.
    previous_figure = getattr(
        plot_frame,
        "_matplotlib_figure",
        None,
    )

    if previous_figure is not None:
        plt.close(previous_figure)

    curves = result["curves"]
    major_diameter = result["major_diameter"]
    minor_diameter = result["minor_diameter"]
    measured_x = curves[0]["measured_x"]
    measured_y = curves[0]["measured_y"]

    figure, axis = plt.subplots(
        figsize=(5.5, 4.2)
    )

    curve_colors = []
    for curve_index, curve in enumerate(curves):
        curve_prefix = curve["curve_prefix"]
        model_name = RC_CURVE_PREFIX_LABELS.get(
            curve_prefix,
            curve_prefix.rstrip("_"),
        )
        rmse_label = (
            f"RMSE={curve['rmse']:.3f}"
            if curve["rmse"] is not None
            else "RMSE not stored"
        )
        label = f"{model_name} ({rmse_label})"

        line, = axis.plot(
            curve["x_data"],
            curve["y_data"],
            linewidth=2,
            label=label,
        )
        color = line.get_color()
        curve_colors.append(color)

        axis.scatter(
            [major_diameter, minor_diameter],
            [curve["rc_major"], curve["rc_minor"]],
            color=color,
            zorder=5,
            s=20,
        )
        annotation_offset = 1.2 + curve_index * 0.8
        axis.text(
            major_diameter - 0.5,
            curve["rc_major"] + annotation_offset,
            f"{curve['rc_major']:.2f}",
            color=color,
            fontsize=8,
            ha="right",
        )
        axis.text(
            minor_diameter - 0.5,
            curve["rc_minor"] + annotation_offset,
            f"{curve['rc_minor']:.2f}",
            color=color,
            fontsize=8,
            ha="right",
        )

    for curve, color in zip(curves, curve_colors):
        axis.scatter(
            [curve["x_mean"]],
            [curve["rc_mean"]],
            color=color,
            marker="x",
            zorder=6,
            label=f"Mean RC = {curve['rc_mean']:.2f}",
        )
        axis.text(
            curve["x_mean"] - 0.5,
            curve["rc_mean"] + 1.2,
            f"{curve['rc_mean']:.2f}",
            color=color,
            fontsize=8,
            ha="right",
        )

    axis.scatter(
        measured_x,
        measured_y,
        color="black",
        zorder=5,
        s=20,
        label="Measured points",
    )

    axis.axvline(
        x=major_diameter,
        color="black",
        linestyle="--",
        label=f"x' = {major_diameter:g} mm",
    )

    axis.axvline(
        x=minor_diameter,
        color="black",
        linestyle="--",
        label=f"y' = {minor_diameter:g} mm",
    )

    axis.set_title(
        "Recovery Curves",
        fontsize=14,
    )
    axis.set_xlabel(
        "Spherical VOI size [mm]",
        fontsize=13,
    )
    axis.set_ylabel(
        "Recovery Coefficient [%]",
        fontsize=13,
    )
    y_max = (
        200
        if result["background_subtraction_choice"]
        == "With background subtraction"
        else 140
    )
    axis.set_ylim([0, y_max])
    axis.set_xlim([0, 37.5])
    axis.legend()
    figure.tight_layout()

    canvas = FigureCanvasTkAgg(
        figure,
        master=plot_frame,
    )
    canvas.draw()
    canvas.get_tk_widget().pack(
        fill=tk.BOTH,
        expand=True,
    )

    # Save references to avoid premature cleanup.
    plot_frame._matplotlib_figure = figure
    plot_frame._matplotlib_canvas = canvas


# ----------------------------------------------------------------------
# Main selection window
# ----------------------------------------------------------------------

def show_rc_selection_popup(
    calculation_callback,
    master=None,
):
    """
    Display the recovery-coefficient input window.

    Parameters
    ----------
    calculation_callback : callable
        Function called as:

        calculation_callback(
            activity_choice=...,
            quantification_choice=...,
            background_subtraction_choice=...,
            enforce_zero=...,
            use_2d_initialization=...,
            curve_prefixes=...,
            major_diameter=...,
            minor_diameter=...,
            n_value=...,
        )

        It must return a result dictionary for
        display_recovery_curve().

    master : tkinter widget or None
        Optional parent window.

    Returns
    -------
    tkinter.Tk or tkinter.Toplevel
        The created window.
    """
    if master is None:
        popup = tk.Tk()
    else:
        popup = tk.Toplevel(master)
        popup.transient(master)
        popup.grab_set()

    popup.title(
        "Recovery Coefficient Settings"
    )

    activity_var = tk.StringVar(
        value="Cold background scan"
    )
    background_subtraction_var = tk.StringVar(
        value=BACKGROUND_SUBTRACTION_OPTIONS[0]
    )
    enforce_zero_var = tk.BooleanVar(value=True)
    use_2d_initialization_var = tk.BooleanVar(value=False)
    curve_prefix_vars = {
        prefix: tk.BooleanVar(
            value=prefix == "logistic_regression_"
        )
        for prefix in RC_CURVE_PREFIX_OPTIONS
    }
    quantification_display_var = tk.StringVar(
        value="cₚₑₐₖ 250 µL (7.816 mm diameter)"
    )
    n_var = tk.StringVar(value="4")
    major_diameter_var = tk.StringVar(value="8")
    minor_diameter_var = tk.StringVar(value="8")

    form_frame = tk.Frame(popup)
    form_frame.pack(
        fill=tk.X,
        padx=10,
        pady=10,
    )
    form_frame.columnconfigure(
        1,
        weight=1,
    )

    # ------------------------------------------------------------------
    # Background subtraction method
    # ------------------------------------------------------------------

    tk.Label(
        form_frame,
        text="Background subtraction method:",
    ).grid(
        row=0,
        column=0,
        sticky="w",
        pady=4,
    )

    tk.OptionMenu(
        form_frame,
        background_subtraction_var,
        *BACKGROUND_SUBTRACTION_OPTIONS,
    ).grid(
        row=0,
        column=1,
        sticky="w",
        padx=5,
        pady=4,
    )

    # ------------------------------------------------------------------
    # Activity
    # ------------------------------------------------------------------

    tk.Label(
        form_frame,
        text="Activity:",
    ).grid(
        row=1,
        column=0,
        sticky="w",
        pady=4,
    )

    activity_menu = tk.OptionMenu(
        form_frame,
        activity_var,
        "Cold background scan",
        "1:4 activity concentration ratio",
    )
    activity_menu.grid(
        row=1,
        column=1,
        sticky="w",
        padx=5,
        pady=4,
    )

    make_help_button(
        form_frame,
        lambda: show_field_help(
            popup,
            "Activity",
            "Select the activity configuration used for the phantom "
            "scan.\n\n"
            "Cold background scan:\n"
            "Uses the recovery-coefficient data acquired with a cold "
            "background.\n\n"
            "1:4 activity concentration ratio:\n"
            "Uses the recovery-coefficient data acquired with a 1:4 "
            "background-to-VOI activity concentration ratio.",
        ),
    ).grid(
        row=0,
        column=2,
        sticky="w",
        pady=4,
    )

    # ------------------------------------------------------------------
    # Quantification method
    # ------------------------------------------------------------------

    tk.Label(
        form_frame,
        text="Quantification method:",
    ).grid(
        row=2,
        column=0,
        sticky="w",
        pady=4,
    )

    quantification_menu = tk.OptionMenu(
        form_frame,
        quantification_display_var,
        *BASE_QUANTIFICATION_DISPLAY_TO_VALUE.keys(),
    )
    quantification_menu.configure(width=18)
    quantification_menu.grid(
        row=2,
        column=1,
        sticky="w",
        padx=5,
        pady=4,
    )

    make_help_button(
        form_frame,
        lambda: show_field_help(
            popup,
            "Quantification method",
            "Select the method used to quantify activity.\n\n"
            "cₚₑₐₖ: Peak concentration method.\n"
            "cₘₑₐₙ: Mean concentration method.\n"
            "cₙ: Mean concentration of the N hottest voxels.",
        ),
    ).grid(
        row=1,
        column=2,
        sticky="w",
        pady=4,
    )

    # ------------------------------------------------------------------
    # N value
    # ------------------------------------------------------------------

    n_label = tk.Label(
        form_frame,
        text="N:",
    )

    n_menu = tk.OptionMenu(
        form_frame,
        n_var,
        *N_VALUES,
    )

    n_help_button = make_help_button(
        form_frame,
        lambda: show_field_help(
            popup,
            "N value",
            "Select the number of hottest voxels used for the cₙ "
            "quantification method.\n\n"
            "For example, N = 4 calculates the mean concentration "
            "of the four hottest voxels.",
        ),
    )

    n_label.grid(
        row=3,
        column=0,
        sticky="w",
        pady=4,
    )
    n_menu.grid(
        row=3,
        column=1,
        sticky="w",
        padx=5,
        pady=4,
    )
    n_help_button.grid(
        row=3,
        column=2,
        sticky="w",
        pady=4,
    )

    def update_n_visibility(*args):
        internal_value = (
            QUANTIFICATION_DISPLAY_TO_VALUE.get(
                quantification_display_var.get()
            )
        )

        if internal_value == "c_N":
            n_label.grid()
            n_menu.grid()
            n_help_button.grid()
        else:
            n_label.grid_remove()
            n_menu.grid_remove()
            n_help_button.grid_remove()

    def update_quantification_options(*args):
        options = list(BASE_QUANTIFICATION_DISPLAY_TO_VALUE)
        options.extend(C_PEAK_VOLUME_DISPLAY_TO_VALUE)

        selected_option = quantification_display_var.get()
        menu = quantification_menu["menu"]
        menu.delete(0, "end")
        for option in options:
            menu.add_command(
                label=option,
                command=lambda value=option: (
                    quantification_display_var.set(value)
                ),
            )

        if selected_option not in options:
            quantification_display_var.set("cₚₑₐₖ")

    background_subtraction_var.trace_add(
        "write",
        update_quantification_options,
    )
    activity_var.trace_add(
        "write",
        update_quantification_options,
    )
    update_quantification_options()

    quantification_display_var.trace_add(
        "write",
        update_n_visibility,
    )
    update_n_visibility()

    # ------------------------------------------------------------------
    # Major diameter
    # ------------------------------------------------------------------

    tk.Label(
        form_frame,
        text="Major VOI diameter (mm):",
    ).grid(
        row=4,
        column=0,
        sticky="w",
        pady=4,
    )

    tk.Entry(
        form_frame,
        textvariable=major_diameter_var,
        width=12,
    ).grid(
        row=4,
        column=1,
        sticky="w",
        padx=5,
        pady=4,
    )

    make_help_button(
        form_frame,
        lambda: show_embedded_pdf(
            parent=popup,
            title="Major VOI Diameter Help",
            pdf_path=MAJOR_MINOR_AXIS_PDF,
            help_text=(
                "Major VOI diameter\n\n"
                "Enter the major diameter of the VOI in millimeters.\n\n"
                "The accompanying illustration shows where the "
                "diameter should be measured."
            ),
            text_position="right",
            screen_fraction=None,
        ),
    ).grid(
        row=3,
        column=2,
        sticky="w",
        pady=4,
    )

    # ------------------------------------------------------------------
    # Minor diameter
    # ------------------------------------------------------------------

    tk.Label(
        form_frame,
        text="Minor VOI diameter (mm):",
    ).grid(
        row=5,
        column=0,
        sticky="w",
        pady=4,
    )

    tk.Entry(
        form_frame,
        textvariable=minor_diameter_var,
        width=12,
    ).grid(
        row=5,
        column=1,
        sticky="w",
        padx=5,
        pady=4,
    )

    tk.Checkbutton(
        form_frame,
        text='Enforce recovery curve to pass through (0, 0)',
        variable=enforce_zero_var,
    ).grid(
        row=6,
        column=0,
        columnspan=3,
        sticky="w",
        pady=4,
    )

    tk.Checkbutton(
        form_frame,
        text="c_peak calculated with a 2D initialization",
        variable=use_2d_initialization_var,
    ).grid(
        row=7,
        column=0,
        columnspan=3,
        sticky="w",
        pady=4,
    )

    tk.Label(
        form_frame,
        text="Regression models:",
    ).grid(
        row=8,
        column=0,
        sticky="w",
        pady=4,
    )

    model_checkbox_frame = tk.Frame(form_frame)
    model_checkbox_frame.grid(
        row=8,
        column=1,
        sticky="w",
        padx=5,
        pady=4,
    )
    for model_index, prefix in enumerate(RC_CURVE_PREFIX_OPTIONS):
        tk.Checkbutton(
            model_checkbox_frame,
            text=RC_CURVE_PREFIX_LABELS[prefix],
            variable=curve_prefix_vars[prefix],
        ).grid(
            row=model_index // 2,
            column=model_index % 2,
            sticky="w",
        )

    make_help_button(
        form_frame,
        lambda: show_embedded_pdf(
            parent=popup,
            title="Minor VOI Diameter Help",
            pdf_path=MAJOR_MINOR_AXIS_PDF,
            help_text=(
                "Minor VOI diameter\n\n"
                "Enter the minor diameter of the VOI in millimeters.\n\n"
                "The accompanying illustration shows where the "
                "diameter should be measured."
            ),
            text_position="right",
            screen_fraction=None,
        ),
    ).grid(
        row=4,
        column=2,
        sticky="w",
        pady=4,
    )

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------

    plot_frame = tk.Frame(popup)
    plot_frame.pack(
        fill=tk.BOTH,
        expand=True,
        padx=10,
        pady=10,
    )

    # ------------------------------------------------------------------
    # Confirm selection
    # ------------------------------------------------------------------

    def confirm_selection():
        activity_choice = activity_var.get()
        background_subtraction_choice = (
            background_subtraction_var.get()
        )
        selected_curve_prefixes = [
            prefix
            for prefix in RC_CURVE_PREFIX_OPTIONS
            if curve_prefix_vars[prefix].get()
        ]

        if not selected_curve_prefixes:
            messagebox.showerror(
                "Selection Error",
                "Select at least one regression model.",
                parent=popup,
            )
            return

        quantification_choice = (
            QUANTIFICATION_DISPLAY_TO_VALUE.get(
                quantification_display_var.get()
            )
        )

        if quantification_choice is None:
            messagebox.showerror(
                "Selection Error",
                "Please select a valid quantification method.",
                parent=popup,
            )
            return

        try:
            major_diameter = parse_decimal_input(
                major_diameter_var.get()
            )
            minor_diameter = parse_decimal_input(
                minor_diameter_var.get()
            )
        except ValueError as exc:
            messagebox.showerror(
                "Input Error",
                str(exc),
                parent=popup,
            )
            return

        if major_diameter <= 0 or minor_diameter <= 0:
            messagebox.showerror(
                "Input Error",
                "Both VOI diameters must be greater than zero.",
                parent=popup,
            )
            return

        if major_diameter < minor_diameter:
            messagebox.showerror(
                "Input Error",
                "The major VOI diameter cannot be smaller than the "
                "minor VOI diameter.",
                parent=popup,
            )
            return

        try:
            result = calculation_callback(
                activity_choice=activity_choice,
                quantification_choice=quantification_choice,
                background_subtraction_choice=(
                    background_subtraction_choice
                ),
                enforce_zero=enforce_zero_var.get(),
                use_2d_initialization=(
                    use_2d_initialization_var.get()
                ),
                curve_prefixes=selected_curve_prefixes,
                major_diameter=major_diameter,
                minor_diameter=minor_diameter,
                n_value=n_var.get(),
            )
        except (ValueError, OSError) as exc:
            messagebox.showerror(
                "Calculation Error",
                str(exc),
                parent=popup,
            )
            return
        except Exception as exc:
            messagebox.showerror(
                "Unexpected Error",
                f"An unexpected error occurred:\n\n{exc}",
                parent=popup,
            )
            return

        display_recovery_curve(
            plot_frame,
            result,
        )

        popup.update_idletasks()

    # ------------------------------------------------------------------
    # Buttons
    # ------------------------------------------------------------------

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
    ).pack(
        side=tk.RIGHT,
        padx=5,
    )

    tk.Button(
        button_frame,
        text="Close",
        command=popup.destroy,
    ).pack(
        side=tk.RIGHT,
    )

    return popup
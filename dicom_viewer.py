# README: The usage of the script to plot several recovery coefficients of different reconstructions is as follows
# 1. Run the script 
# 2. Load the DICOM images from the folder containing the DICOM files
# 3. Click on the "Isocontour detection" button to detect the ROIs for the predefined centers
# 4. Repeat step 2 and 3 for different reconstructions
# 5. When all the reconstructed images are loaded, click on the "Draw Plot" button to plot the recovery coefficients. Note: this will only save the plot, but not show it yet
# 6. Click on the "Show Plot" button to display the plot
# Updated plot of recovery coefficients:
# 1. Run the script
# 2. Click on "Draw Recovery Coefficients" (this will take the hard-coded SUV_N=40 values for RC calculation)
# Get Image Roughness within the spheres as follows:
# 1. Run the script
# 2. Load the DICOM images from the folder containing the DICOM files and choose the slice with the biggest sphere sizes
# 3. Click on the "Calculate Noise" button to calculate the image roughness
# 4. Close the initial 2 plots that pop up. Then the code will continue
# 5. The image roughness will be calculated and displayed in a plot
# 6. It will ask you if you want to save the plot, you can either click yes or no
# 7. To calculate the image roughness for another recon, repeat step 2-6. It will automatically add the image roughness of the new recon to the same plot

import pydicom
import os
import tkinter as tk
from tkinter import filedialog, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
#from matplotlib.patches import Circle
import numpy as np
from scipy import ndimage
from matplotlib.colors import Normalize
import pickle
import concurrent.futures
from tqdm import tqdm
from scipy.interpolate import interp1d
import seaborn as sns

# Initialize global variables
rgb_image = None
rois = None
roi_pixels = None
roi_masks = []
# Global variables to maintain state across multiple DICOM folder additions
iteration_count = 0
legend_entries = []
# Initialize an array to store the recovery coefficients
SUV_max_values = []
recovery_coefficients = []
# Initialize global variables
dicom_images = []  # List to store DICOM images
current_index = 0  # Current slice index


# Function to load DICOM images from a directory
def load_dicom_images(directory):
    global dicom_images
    dicom_images = []
    for filename in sorted(os.listdir(directory)):
        filepath = os.path.join(directory, filename)
        try:
            dicom_image = pydicom.dcmread(filepath)
            dicom_images.append(dicom_image)
        except FileNotFoundError:
            print(f"File not found: {filepath}")
        except Exception as e:
            print(f"Error reading {filepath}: {e}")

    #print(f"Pixel array of dicom images in load_dicom_images: {dicom_images[0].pixel_array}")
    #print(f"Five maximal values of the 62nd DICOM image: {np.sort(dicom_images[61].pixel_array.flatten())[-5:]}")
    return dicom_images

def display_dicom_image(dicom_image, canvas, ax, rois=None, roi_pixels=None):
    global rgb_image, roi_masks

    ax.clear()
    # print("Displaying image with ROIs:", roi_pixels)

    # Check if dicom_image is already a NumPy array
    if isinstance(dicom_image, np.ndarray):
        img_array = dicom_image
    else:
        img_array = dicom_image.pixel_array

    # Normalize the image array for display
    norm = Normalize(vmin=img_array.min(), vmax=img_array.max())
    normalized_img = norm(img_array)
    
    # Convert grayscale to RGB
    rgb_image = plt.cm.gray(normalized_img)[:, :, :3]  # Discard alpha channel from grayscale to RGB conversion


    # Display ROIs from isocontour detection
    roi_color = np.array([0, 1, 1])  # Cyan color for VOI
    if roi_masks:
        alpha = 0.5  # Transparency level for the ROI masks
        for mask in roi_masks:
            if mask.shape == (512, 512):
                # Blend the ROI color with the existing color
                rgb_image[mask] = (1 - alpha) * rgb_image[mask] + alpha * roi_color
            elif mask.shape == (127, 512, 512):
                # Extract the relevant slice from the 3D mask
                slice_index = current_index  # Assuming current_index is the relevant slice index
                if 0 <= slice_index < mask.shape[0]:
                    rgb_image[mask[slice_index]] = (1 - alpha) * rgb_image[mask[slice_index]] + alpha * roi_color
                else:
                    print(f"Slice index {slice_index} is out of bounds for mask with shape {mask.shape}")
            else:
                print(f"Mask shape {mask.shape} does not match image shape {img_array.shape}")

    
    if roi_pixels:
        # Ensure roi_pixels is a list of tuples
        if isinstance(roi_pixels, np.ndarray):
            roi_pixels = list(map(tuple, roi_pixels))
        # Set ROI pixels to red
        for (x, y) in roi_pixels:
            if 0 <= x < img_array.shape[1] and 0 <= y < img_array.shape[0]:
                rgb_image[y, x] = [1, 0, 0]  # Red color for ROI pixels
    if False:
        if roi_pixels is not None:
            # Set ROI pixels to red
            for roi in roi_pixels:
                for (x, y) in roi:
                    if 0 <= x < img_array.shape[0] and 0 <= y < img_array.shape[1]:
                        rgb_image[x, y] = [1, 0, 0]  # Red color for ROI pixels

            if False:
                # Set ROI pixels to red
                for (x, y) in roi_pixels:
                    if 0 <= x < img_array.shape[0] and 0 <= y < img_array.shape[1]:
                        rgb_image[x, y] = [1, 0, 0]  # Red color in RGB

    # Define a list of colors for the ROIs
    colors = [
        [1, 0, 0],  # Red
        [0, 1, 0],  # Green
        [0, 0, 1],  # Blue
        [1, 1, 0],  # Yellow
        [1, 0, 1]   # Magenta
    ]
    # If circular ROIs are provided, set their pixels to different colors
    if rois:
        for i, roi_set in enumerate(rois):
            for j, roi in enumerate(reversed(roi_set)): # Reverse the order to start with the largest ROI, so the colour of the larger roi don't cover the smaller ones (otherwise the small rois won't appear in the image)
                if roi is not None:
                    x_center, y_center, radius = roi['x'], roi['y'], roi['radius']
                    color = colors[j % len(colors)]  # Cycle through the colors
                    for x in range(int(x_center - radius), int(x_center + radius)):
                        for y in range(int(y_center - radius), int(y_center + radius)):
                            if (x - x_center) ** 2 + (y - y_center) ** 2 <= radius ** 2:
                                if 0 <= x < img_array.shape[1] and 0 <= y < img_array.shape[0]:
                                    rgb_image[y, x] = color  # Set the color for the ROI


    # Display the RGB image
    ax.imshow(rgb_image)
    
    # This function can be modified to display the maximum pixel value elsewhere or removed if not needed
    max_pixel_value = np.max(img_array)
    max_pixel_label.config(text=f"Max Pixel Value: {max_pixel_value}")

    canvas.draw()

# Function to draw ROIs on the DICOM slice
def draw_rois():
    global current_index, dicom_images, roi_entries, rois
    
    dicom_image = dicom_images[current_index]
    
    # Read in the pixel size of the DICOM image
    pixel_spacing = dicom_image[0x0028, 0x0030].value

    # Initialize a 12x5 matrix to store multiple sets of ROIs
    rois = [[None for _ in range(6)] for _ in range(12)]

    # Get ROI coordinates from the input fields and append to the matrix
    for i in range(12):
        try:
            x = int(roi_entries[i]['x'].get())
            y = int(roi_entries[i]['y'].get())

            # Divide the radius by the pixel spacing to convert from mm to pixels
            rois[i][0] = {'x': x, 'y': y, 'radius': 10/2/pixel_spacing[0]}  # Circular 10 mm diameter ROI
            rois[i][1] = {'x': x, 'y': y, 'radius': 13/2/pixel_spacing[0]}  # Inner ROIs with decreasing diameters
            rois[i][2] = {'x': x, 'y': y, 'radius': 17/2/pixel_spacing[0]}
            rois[i][3] = {'x': x, 'y': y, 'radius': 22/2/pixel_spacing[0]}
            rois[i][4] = {'x': x, 'y': y, 'radius': 28/2/pixel_spacing[0]}
            rois[i][5] = {'x': x, 'y': y, 'radius': 37/2/pixel_spacing[0]}

        except ValueError:
            continue  # If invalid input, skip this ROI
    
    # Display the slice with the updated ROIs
    display_dicom_image(dicom_image, canvas, ax, rois, roi_pixels)

# Function to handle "Next" button click
def next_slice():
    global current_index
    if current_index < len(dicom_images) - 1:
        current_index += 1
        draw_rois()
        slice_slider.set(current_index)

# Function to handle "Previous" button click
def previous_slice():
    global current_index
    if current_index > 0:
        current_index -= 1
        draw_rois()
        slice_slider.set(current_index)

# Calculate background variability according to NEMA NU 2-2007
def background_variability(current_index):
    global roi_pixels, rois, dicom_images

    sphere_sizes = [10, 13, 17, 22, 28, 37]  # Sphere sizes in mm
    # Extract slice_thickness using the DICOM tag's hexadecimal code
    slice_thickness = dicom_images[0][0x0018, 0x0050].value
    #pixel_spacing = dicom_images[0][0x0028, 0x0030].value
    
    # Calculate the number of slices for 10 mm and 20 mm
    slices_in_10mm = round(10.0 / slice_thickness)
    slices_in_20mm = round(20.0 / slice_thickness)
    # Calculate the specific slices based on the distance
    slice_numbers = [
        max(0, current_index - slices_in_20mm), 
        max(0, current_index - slices_in_10mm),
        current_index, 
        min(len(dicom_images) - 1, current_index + slices_in_10mm), 
        min(len(dicom_images) - 1, current_index + slices_in_20mm)
    ]

    # Store mean values for each slice
    # mean_values = []
    
    # Initialize a list to store the mean values for each column
    column_mean_values = [[] for _ in range(6)]
    # Initialize a list to store the mean values for each of the 60 ROIs of the same size
    mean_values = [[[] for _ in range(6)] for _ in range(60)]

    for slice_idx in slice_numbers:
        #pixel_values = []  # Initialize here to reset for each slice

        img_array = dicom_images[slice_idx].pixel_array    

        # Extract pixel values from circular rois
        # There are 5 slices which are being analyzed and in each of these 5 slices we have a rois matrix of 12x6 rois.
        # I want to save for each column of the rois matrix the average pixel value for the 12 rois per slice, i.e. 60 average pixel
        # values of the 12 pixels per slice with 5 slices. So in the end I want a 60x6 matrix with the average pixel values of each ROI.


        if rois:
            for col in range(6):  # Iterate over each column of ROIs
                column_pixel_values = []  # Collect pixel values for the current column
                for row_idx, row in enumerate(rois):  # Iterate over each row of ROIs
                    roi = row[col]
                    if roi is not None:
                        x_center, y_center, radius = roi['x'], roi['y'], roi['radius']
                        for x in range(int(x_center - radius), int(x_center + radius) + 1):
                            for y in range(int(y_center - radius), int(y_center + radius) + 1):
                                if (x - x_center) ** 2 + (y - y_center) ** 2 <= radius ** 2:
                                    if 0 <= x < img_array.shape[0] and 0 <= y < img_array.shape[1]:
                                        column_pixel_values.append(img_array[x, y])
                                        # Calculate the average pixel value for the current column and row and slice

                        if column_pixel_values:
                            average_pixel_value = np.mean(column_pixel_values)
                        else:
                            average_pixel_value = None  

                        # Calculate the index in the 60x6 matrix
                        matrix_row_idx = slice_numbers.index(slice_idx) * 12 + row_idx   
                        mean_values[matrix_row_idx][col].append(average_pixel_value)  
                        #if average_pixel_value is not None:
                        #    print(f"Row {matrix_row_idx}, Column {col}: {average_pixel_value:.2f}")
                        #else:
                        #    print(f"Row {matrix_row_idx}, Column {col}: None")
                        
                          
                                    

                # Calculate the average pixel value for the current column and slice
                if column_pixel_values:
                    average_pixel_value = np.mean(column_pixel_values)
                    column_mean_values[col].append(average_pixel_value)
                else:
                    column_mean_values[col].append(None)


            
    
    # Print the 60x6 matrix with the average pixel values
    for row_idx, row in enumerate(mean_values):
        for col_idx, col in enumerate(row):
            if col:
                print(f"ROI {row_idx}, Sphere Size {sphere_sizes[col_idx]} mm, Mean Value Within ROI: {np.mean(col):.2f}")
            else:
                print(f"ROI {row_idx}, Sphere Size {sphere_sizes[col_idx]} mm: No mean value")

    # Calculate the final average for each column over the 5 slices
    final_mean_values = []
    for col_values in column_mean_values:
        # Filter out None values before averaging
        valid_values = [val for val in col_values if val is not None]
        if valid_values:
            final_mean_values.append(np.mean(valid_values))
        else:
            final_mean_values.append(None)
            #final_mean_values.append(None)

    roi_sizes = [10, 13, 17, 22, 28, 37]  # Sphere sizes in mm
    # Print the average values with the corresponding ROI sizes
    for size, mean_value in zip(roi_sizes, final_mean_values):
        if mean_value is not None:
            print(f"Average value for ROI size {size} mm: {mean_value:.2f}")
        else:
            print(f"Average value for ROI size {size} mm: None")

    # Calculate standard deviation according to NEMA NU 2-2007
    K = 60 # Number of background ROIs
    
   # Calculate the sum of squared differences for each column (so for each sphere size, see NEMA NU 2-2007)
    sum_squared_differences = [0] * 6
    for row_idx, row in enumerate(mean_values):
        for col_idx, col in enumerate(row):
            if col is not None and final_mean_values[col_idx] is not None:
                sum_squared_differences[col_idx] += (np.mean(col) - final_mean_values[col_idx]) ** 2

    # Print the sum of squared differences for each column
    for col in range(6):
        print(f"Sum of squared differences for column {col}: {float(sum_squared_differences[col]):.2f}")
        
    # Divide the sum of squared differences by K - 1 to get the variance
    variances = [ssd / (K - 1) for ssd in sum_squared_differences]
    print("Variances:", variances)

    # Calculate the standard deviation by taking the square root of the variance
    standard_deviations = [np.sqrt(var) for var in variances]
    print("Standard Deviations:", standard_deviations)

    # Initialize an array to store the background variability for each column
    background_variability_array = []

    # Calculate the percent background variability N_j for sphere size j (i.e. for each column which represent the different spheres)
    for col, (standard_deviation, mean_value) in enumerate(zip(standard_deviations, final_mean_values)):
        if standard_deviation is not None and mean_value is not None:
            background_variability = standard_deviation / mean_value * 100
            background_variability_array.append(background_variability)
            print(f"Percent background variability for ROI size {roi_sizes[col]} mm: {background_variability:.2f}%")
        else:
            background_variability_array.append(None)
            print(f"Percent background variability for ROI size {roi_sizes[col]} mm: None")

    return background_variability_array

# Function to handle "Select" button click (saves the current slice)
def select_slice():
    selected_slice = dicom_images[current_index]
    save_selected_slice(selected_slice)
    background_variability(current_index)
    process_rois_for_predefined_centers('roi') # initialize the 2D ROI mask
    suv_peak_with_spherical_voi() # Get the SUV_peak with 2D ROI mask (3D is computationally too expensive)
    

# Function to save the selected DICOM slice
def save_selected_slice(dicom_image):
    save_path = filedialog.asksaveasfilename(defaultextension=".png",
                                             filetypes=[("PNG files", "*.png"), ("All files", "*.*")])
    if save_path:
        plt.imsave(save_path, dicom_image.pixel_array, cmap='gray')
        messagebox.showinfo("Save Successful", f"Slice saved as {save_path}")

# Function to handle scrollbar movement
def on_slider_change(val):
    global current_index
    current_index = int(val)
    draw_rois()

# Function to allow the user to select a folder and load DICOM images
def load_folder():
    global dicom_images, current_index, loaded_folder_path
    directory = filedialog.askdirectory()  # Open folder dialog for the user to select a directory
    if directory:
        dicom_images = load_dicom_images(directory)  # Load DICOM images from the selected folder
        if dicom_images:
            current_index = 0
            loaded_folder_path = directory  # Save the path of the loaded folder
            slice_slider.config(to=len(dicom_images) - 1)  # Update scrollbar range
            draw_rois()  # Display the first slice with ROIs
        else:
            messagebox.showerror("Error", "No DICOM images found in the selected folder.")

# Function to apply threshold and expand ROI pixels using nearest neighbor
def apply_threshold():
    global current_index, dicom_images, threshold_entry, canvas, ax, rois, roi_pixels
    threshold = float(threshold_entry.get())
    image = dicom_images[current_index].pixel_array
    # Binary image where pixels are above the threshold
    binary_image = image > threshold
    # Label connected components
    labeled, num_features = ndimage.label(binary_image)
    roi_pixels = []

    for region_index in range(1, num_features + 1):
        coords = np.column_stack(np.where(labeled == region_index))
        for coord in coords:
            if image[coord[0], coord[1]] >= threshold * 0.95:
                roi_pixels.append((coord[0], coord[1]))

    # Display the updated image with ROI pixels highlighted
    display_dicom_image(dicom_images[current_index], canvas, ax, rois, roi_pixels)


def get_max_value(img_array, center, radius):
    """ Extract the maximum value within a spherical ROI """
    x_center, y_center = center
    max_value = 0
    for y in range(max(0, int(y_center - radius)), min(img_array.shape[0], int(y_center + radius) + 1)):
        for x in range(max(0, int(x_center - radius)), min(img_array.shape[1], int(x_center + radius) + 1)):
            if (x - x_center) ** 2 + (y - y_center) ** 2 <= radius ** 2:
                max_value = max(max_value, img_array[x, y])
    return max_value

def get_mean_value(image_stack, mask):
    """
    Calculate the mean value of the pixel values within the mask.
    image_stack: 3D image stack.
    mask: 3D boolean mask.
    """
    global current_index
    # Extract the z, y, and x coordinates from the mask
    z_coords, y_coords, x_coords = np.where(mask)
    
    # Adjust the z coordinates by adding current_index
    #adjusted_z_coords = z_coords + current_index
    
    # Ensure the adjusted z coordinates are within bounds
    #adjusted_z_coords = np.clip(adjusted_z_coords, 0, image_stack.shape[0] - 1)
    
    # Extract the pixel values using the adjusted z, y, and x coordinates
    pixel_values = image_stack[z_coords, y_coords, x_coords]
    
    # Calculate and return the mean value of the pixel values
    return np.mean(pixel_values)


def calculate_SUV_N():

    flag_cold_background_scan = False # Set this flag to True for cold background scan and False for 1:4 hot cold ratio scan
    flag_calculate_suv_peak = False # Computationally expensive to calculate the SUV_peak, but put on True if you want to calculate it

    if flag_calculate_suv_peak:
        process_rois_for_predefined_centers('roi') # initialize the 2D ROI mask
        suv_peak_values = suv_peak_with_spherical_voi() # Get the SUV_peak with 2D ROI mask (3D is computationally too expensive)

    process_rois_for_predefined_centers('voi') # update the 2D ROI mask to be a 3D VOI mask for SUV_N calculation
    global dicom_images, current_index, roi_masks, iteration_count, loaded_folder_path
    sphere_sizes = [10, 13, 17, 22, 28, 37]  # Example sphere sizes
    results = {size: [] for size in sphere_sizes}  # Dictionary to store results for each sphere size
    
    while True:
        image_stack = build_image_stack()
        roi_masks_array = np.array(roi_masks)
        print(f"Shape of roi_masks_array: {roi_masks_array.shape}")
        # Extract the relevant slice from the image stack
        current_slice = image_stack[current_index]
        # Extract the top N pixel values where roi_masks is True
        # Plot for SUV_N vs N for different spheres
        # Loop over each sphere in roi_masks_array
        for i, sphere_size in enumerate(sphere_sizes):
            masked_values = image_stack[roi_masks_array[i]]
            if masked_values.size == 0:
                print(f"No masked values found for sphere size {sphere_size} mm.")
                continue
            for N in [1, 2, 3, 4, 5, 10, 15, 20, 25, 30, 35, 40]:
                if masked_values.size < N:
                    print(f"Not enough values for N={N} for sphere size {sphere_size} mm.")
                    results[sphere_size].append(np.nan)
                    continue
                top_N_values = np.partition(masked_values, -N)[-N:]
                mean_top_N = np.mean(top_N_values)
                results[sphere_size].append(mean_top_N)
                print(f"SUV_{N} for sphere size {sphere_size} mm: {mean_top_N:.2f} Bq/mL")
                if flag_cold_background_scan:
                    true_activity_concentration = 28136.08 #Calculated the theoretical activity at scan start (Daniel, 10. Oct. 2024 12:22 pm). Cold Background Scan
                else:
                    true_activity_concentration = 26166.28 #Calculated the theoretical activity at scan start (Daniel, 05. Nov. 2024 11:36 am). 1:4 Hot Cold Ratio Scan
                print(f"RC calcluated with SUV_{N} for sphere size {sphere_size} mm: {(mean_top_N/true_activity_concentration)*100}%") #:.2f

        # Update plot
        if flag_calculate_suv_peak:
            load_more_data = plot_SUV_N(sphere_sizes, results, suv_peak_values)
        else:
            load_more_data = False

        if not load_more_data:
            break
        # More data to plot
        iteration_count += 1        
        

def plot_SUV_N(sphere_sizes, results, suv_peak_values=None):
    global SUV_max_values, loaded_folder_path

    # Takes the first 6 values (i.e. the SUV_peak of the 6 spheres)
    if suv_peak_values is not None:
        suv_peak_values = [details['max_mean'] for details in suv_peak_values.values()][:6] 

    # Add SUV_max_values to the beginning of the results for each sphere size
    for i, sphere_size in enumerate(sphere_sizes):
        results[sphere_size].insert(0, SUV_max_values[i])

    if suv_peak_values is not None:
        # Add suv_peak_values to the results for each sphere size
        for i, sphere_size in enumerate(sphere_sizes):
            results[sphere_size].append(suv_peak_values[i])
    
    # Normalize the SUV_max/SUV_N/SUV_peak values with formula (1) provided in https://doi.org/10.1007/s11604-021-01112-w
    phantom_weight =  12.6 # measured the water-filled NEMQ IQ phantom in kg (+-0.1 kg) (NEMA NU 2-2007)
    injected_activity = 2729200 # measured the injected activity in Bq
    activty_at_scan_start = 28136.08 # calculated the activity with the measured injected_activity and the decay constant of F-18 (in Bq)
    # measured activity concentration in Bq/mL / (injected activity in Bq / phantom weight in kg)    
    for sphere_size in sphere_sizes:
        results[sphere_size] = [value / (injected_activity * phantom_weight) for value in results[sphere_size]]
    
    # Normalize the SUV_max/SUV_N/SUV_peak values with formula (1) and (2) provided in https://doi.org/10.1007/s11604-021-01112-w
    SUV_ref = activty_at_scan_start / (injected_activity * phantom_weight) # true activity concentration in Bq/mL / (injected activity in Bq / phantom weight in kg)
    for sphere_size in sphere_sizes:
        results[sphere_size] = [((value - SUV_ref) / SUV_ref) * 100 for value in results[sphere_size]]

    # Define x-axis labels
    x_labels = [r'SUV$_{max}$'] + [f'SUV$_{{{N}}}$' for N in range(5, 45, 5)] + [r'SUV$_{peak}$']
   
    # Plot the SUV_peak against the sphere size
    plt.figure('SUV$_{N}$ Plot')
    for sphere_size in sphere_sizes:
        plt.plot(range(0, 50, 5), results[sphere_size], marker='o', label=f'Sphere size: {sphere_size} mm')
    plt.xlabel('Mode of SUV')
    plt.ylabel(r'$\Delta$SUV [%]')
    plt.title('Different Modes of SUV')
    plt.xticks(range(0, 50, 5), x_labels)  # Set x-ticks to the defined labels
    plt.legend()
    plt.grid(True)
    plt.show()
    # Calculate and print the absolute sum of the results for each sphere size
    for sphere_size in sphere_sizes:
        abs_sum = sum(abs(value) for value in results[sphere_size])
        print(f"Absolute sum of results for sphere size {sphere_size} mm: {abs_sum:.2f}")
    
    # Calculate and print the absolute sum of the results for each index across all sphere sizes
    num_values = len(results[sphere_sizes[0]])  # Assuming all sphere sizes have the same number of values
    abs_sums = []
    for idx in range(num_values):
        abs_sum = sum(abs(results[sphere_size][idx]) for sphere_size in sphere_sizes)
        abs_sums.append(abs_sum)
        print(f"Absolute sum of results for index {idx + 1}: {abs_sum:.2f}")

    # Ask user to load more data or not
    answer = messagebox.askyesno("Load More Data", "Do you want to load more data?")
    if not answer:        
        # Plot the abs_sum values against the x_labels
        plt.figure('Summed Absolute Error Plot')
        plt.plot(range(num_values), abs_sums, marker='o')
        plt.xlabel('Mode of SUV')
        plt.ylabel(r'Summed Absolute $\Delta$SUV [%]')
        plt.title('SUV Mode Dependent Error')
        plt.xticks(range(num_values), x_labels)  # Set x-ticks to the defined labels
        plt.grid(True)
        
        return False
    else:
        return True
            
def process_suv_peak(args, radius_pixels, image_stack):
    global current_index
    z, y, x = args
    # Leave the z-coord. to be the sphere index because the logic from suv_peak_with_spherical_voi() 
    # but pass on to can_place_sphere() the current_index, i.e. the slice index to place the sphere
    # in the correct slice
    result = {'z': z, 'mean_value': 0, 'position': None}
    index = (current_index, y, x)
    if can_place_sphere(index, radius_pixels):
        mask = create_3d_spherical_mask(index, radius_pixels, image_stack.shape)
        mean_value = get_mean_value(image_stack, mask)
        result['mean_value'] = mean_value
        result['position'] = (y, x)
    return result

def suv_peak_with_spherical_voi():
    global current_index, dicom_images, roi_masks, loaded_folder_path

    flag_cold_background_scan = False # Set this flag to True for cold background scan and False for 1:4 hot cold ratio scan

    if flag_cold_background_scan:
        true_activity_concentration = 28136.08 #Calculated the theoretical activity at scan start (Daniel, 10. Oct. 2024 12:22 pm). Cold Background Scan
    else:
        true_activity_concentration = 26166.28 #Calculated the theoretical activity at scan start (Daniel, 05. Nov. 2024 11:36 am). 1:4 Hot Cold Ratio Scan

    radius_mm = 6.204  # Sphere radius in mm for a 1 mL 3D sphere
    dicom_image = dicom_images[current_index]
    
    # Read in the pixel size of the DICOM image
    pixel_spacing = dicom_image[0x0028, 0x0030].value
    # Extract slice_thickness using the DICOM tag's hexadecimal code
    slice_thickness = dicom_image[0x0018, 0x0050].value
    # Calculate the radius in pixels (assuming isotropic pixels)
    radius_pixels = radius_mm / pixel_spacing[0]   
    # Determine the number of slices the sphere covers
    num_slices = int(np.ceil(2 * radius_mm / slice_thickness))
    
    print(f"Number of pixels equalling radius of 6.204 mm sphere: {radius_pixels:.2f}, Number of slices the sphere covers: {num_slices}")

    image_stack = build_image_stack()
    
    # Convert roi_masks to a NumPy array
    roi_masks_array = np.array(roi_masks)

    print(f"Shape of image stack: {image_stack.shape}")
    print(f"roi_masks shape: {roi_masks_array.shape}")
    #print(f"roi_masks content: {roi_masks_array}")
    # Assume roi_mask is a boolean 3D array

    # Initialize `max_values_per_slice` as a dictionary
    max_values_per_slice = {z: {'max_mean': 0, 'details': []} for z in range(image_stack.shape[0])}

    # the z values are equal to the sphere 0, sphere 1, ..., sphere 5
    valid_indices = [(z, y, x) for z, y, x in np.argwhere(roi_masks_array) if 0 <= z <= 5]
    # valid_indices contains then all y and x values wehe roi_masks was true for z=sphere 0, sphere 1, ..., sphere 5
    
    # Convert valid_indices to a NumPy array to get the shape
    valid_indices_array = np.array(valid_indices)
    print(f"Shape of valid_indices: {valid_indices_array.shape}")

    try:
        with concurrent.futures.ThreadPoolExecutor() as executor:
            # Create all futures and monitor them with tqdm
            futures = {executor.submit(process_suv_peak, (z, y, x), radius_pixels, image_stack): (z, y, x) 
                    for z, y, x in valid_indices}
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Processing SUV_peak"):
                result = future.result()
                z = result['z']
                mean_value = result['mean_value']
                position = result['position']
                if mean_value > max_values_per_slice[z]['max_mean']:
                    max_values_per_slice[z]['max_mean'] = mean_value
                # From here on z stands for the slice index and not the sphere index
                #if z == current_index:
                #    print(f"SUV_peak calculation in sphere {z}:")
                #    max_values_per_slice[z].append({'mean_value': mean_value, 'position': position})
                
            # Print the current number of elements in the list for this slice
            print(f"Shape of max_values_per_slice[{z}]: {len(max_values_per_slice[z])}")
    except Exception as e:
        print(f"Error processing task: {e}")

    suv_peak_values = [details['max_mean'] for details in max_values_per_slice.values()][:6] # takes the first 6 values (i.e. the SUV_peak of the 6 spheres)
    # Convert suv_peak_values to a NumPy array
    suv_peak_values_array = np.array(suv_peak_values)
    print(f"SUV_peak values: {suv_peak_values_array}")

    # Calculate the recovery coefficients
    recovery_coefficients_suv_peak = 100 * suv_peak_values_array / true_activity_concentration
    print(f"Recovery coefficients calclulated with SUV_peak: {recovery_coefficients_suv_peak}")

    # Plot the SUV_peak against the sphere size
    plot_suv_peak_against_sphere_size(recovery_coefficients_suv_peak)

    return max_values_per_slice

def plot_suv_peak_against_sphere_size(recovery_coefficients_suv_peak):
    global current_index, loaded_folder_path, iteration_count

    #legend_entries = ['Absolute Scattering, 2i', 'Relative Scattering, 2i', 'Absolute Scattering, 3i', 'Relative Scattering, 3i', 'Absolute Scattering, 4i', 'Relative Scattering, 4i']
    #legend_entries = ['4i, Gauss 3x3', '4i, Gauss 5x5', '4i, Gauss 7x7']
    legend_entries = ['1 iteration', '2 iterations', '3 iterations', '4 iterations', '5 iterations', '6 iterations', '7 iterations', '8 iterations']
    # Define line styles
    #line_styles = ['-', '--', '-.', '-', '--', '-.', '-', '--', '-.']
    #line_styles = ['-', '--', '-', '--', '-', '--']
    # Define colors
    #colors = ['orange', 'orange', 'orange', 'green', 'green', 'green', 'red', 'red', 'red']
    #colors = ['orange', 'orange', 'green', 'green', 'red', 'red']
    #colors = ['red', 'red', 'red']
    # Increment the iteration counter for the legend of the plot
    iteration_count += 1

    
    sphere_sizes = [10, 13, 17, 22, 28, 37] # From the NEMA IQ phantom, in [mm]
    plt.figure(f'Recovery Coefficients vs Sphere Size')
    plt.plot(sphere_sizes, recovery_coefficients_suv_peak, marker='o') #, linestyle=line_styles[iteration_count - 1], color=colors[iteration_count - 1])
    plt.xlabel('Sphere Sizes [mm]')
    plt.ylabel('Recovery Coefficient [%]')
    plt.title('Recovery Coefficients Calculated with SUV$_{peak}$')
    plt.legend(legend_entries[0:iteration_count])#, title=f'Number of iterations i: ')
    plt.ylim(20, 110)
    plt.grid(True)
    plt.xticks(sphere_sizes)
    #plt.legend(recon_names, title=f'Number of iterations: ')
    plt.draw()

    # Show the plot to the user
    plt.show(block=False)

    save_path = "C://Users//DANIE//OneDrive//FAU//Master Thesis//Project//Data//Recovery Coefficients"
    png_path = os.path.join(save_path, 'NEMA_IQ_01_08_rc_calculated_with_SUV_peak_vs_sphere_size.png')
    pdf_path = os.path.join(save_path, 'NEMA_IQ_01_08_rc_calculated_with_SUV_peak_vs_sphere_size.pdf')
    pickle_path = os.path.join(save_path, 'NEMA_IQ_01_08_rc_calculated_with_SUV_peak_vs_sphere_size.pickle')
    
    answer = messagebox.askyesno("Plot Saving", f"Do you want to save the plot here:\n{save_path}\nas\n{png_path}?")
    if answer:
        # Save the plot as PNG, PDF, and pickle files
        plt.savefig(png_path)
        plt.savefig(pdf_path)
        with open(pickle_path, 'wb') as f:
            pickle.dump(plt.gcf(), f)

    # Show the plot again to ensure it remains visible
    plt.show() 
 
    if False:
        for index in np.argwhere(roi_masks):
            print("I am here")
            if can_place_sphere(index, radius_pixels):
                print(f"Valid sphere center: {index}")
                mask = create_3d_spherical_mask(index, radius_pixels, image_stack.shape)
                #print(f"Mask created by create_3d_spherical_mask: {mask}")
                mean_value = get_mean_value(image_stack, mask)
                print(f"SUV_peak: Mean value: {mean_value} at position {index}")
                mean_values.append(mean_value)
                positions.append(index)
            
        # Identify the maximum mean value
        max_index = np.argmax(mean_values)
        max_mean_value = mean_values[max_index]
        max_position = positions[max_index]
            
        print(f"SUV_peak: Max mean value: {max_mean_value} at position {max_position}")
        return max_mean_value, max_position    

def can_place_sphere(center, radius_pixels):
    """
    Check if a sphere with given radius can be placed within the 2D ROI.
    center: (x_center, y_center) - Center of the sphere in the 2D image.
    radius_pixels: Radius of the sphere in pixels.
    roi_mask: 2D boolean array where True values indicate the ROI.
    """
    global roi_masks

    z_center, y_center, x_center = center
    
    # Convert roi_masks to a NumPy array
    roi_masks_array = np.array(roi_masks)
    depth, height, width = roi_masks_array.shape
    if False:
        # Check if all points within the sphere's radius are within the ROI and image boundaries
        for y in range(max(0, int(y_center - radius_pixels)), min(height, int(y_center + radius_pixels) + 1)):
            for x in range(max(0, int(x_center - radius_pixels)), min(width, int(x_center + radius_pixels) + 1)):
                if (x - x_center)**2 + (y - y_center)**2 <= radius_pixels**2:
                    if not roi_masks[y, x]:  # Check if the point is outside the ROI
                        return False
    #print(f"depth: {depth}, height: {height}, width: {width} z_center: {z_center}, y_center: {y_center}, x_center: {x_center}, radius_pixels: {radius_pixels}")
    # Check if the sphere fits within the bounds of the 3D ROI
    if (x_center - radius_pixels >= 0 and x_center + radius_pixels < height and
        y_center - radius_pixels >= 0 and y_center + radius_pixels < width):
        return True
    else:
        return False

def noise_vs_sphere_size():
    global dicom_images, roi_masks
    # Shape of the 3D image stack
    image_stack = build_image_stack()
    shape = image_stack.shape
    
    # If this flag is true we use the same center for all spheres and increase the
    # sphere size continuously (1 to 38 mm)
    flag_continuous_sphere_sizes = True
    flag_spherical_RC_mean_in_background_close_to_hot_sphere = False
    flag_cylindrical_RC_mean_in_background_close_to_hot_sphere = False
    # Flag that turns the spherical VOIs to cylindrical VOIs (centerline approach for iliac artery)
    flag_cylindrical_VOI = False
    flag_calculate_ir_std_values = False
    # Center of smallest 3D sphere with a 512x512 image size
    #center = (0, 209, 270) # for the z value, the method create_3d_spherical_mask is adjusted to add the current_index (i.e. the slice number)
    #center = (0, 242, 298) # biggest sphere center position
    # Centers of 6 3D spheres with a 512x512 image size, increasing sphere sizes. For the first NEMA IQ scan from the 10.10.2024
    #centers = [(0, 212, 272), (0, 217, 228), (0, 257, 214), (0, 287, 242), (0, 280, 282), (0, 242, 298)]
    
    # Centers of 6 3D spheres with a 512x512 image size, increasing sphere sizes. For the second NEMA IQ scan from the 05.11.2024
    if flag_continuous_sphere_sizes or flag_cylindrical_VOI:
        #centers = [(current_index, 280, 180)] # center in background
        #centers = [(current_index, 212, 273)] # center of smallest sphere for second NEMA scan November 2024
        #centers = [(current_index, 210, 271)] # center of smallest sphere with first NEMA scan 10.10.2024
        centers = [(current_index, 210, 271), (current_index, 217, 228), (current_index, 256, 214), (current_index, 290, 240), (current_index, 284, 281), (current_index, 245, 298)]

    elif flag_spherical_RC_mean_in_background_close_to_hot_sphere or flag_cylindrical_RC_mean_in_background_close_to_hot_sphere:
        centers = [(current_index, 212, 265)]
    else:
        # NEMA IQ phantom centers for second scan from the 05.11.2024
        #centers = [(current_index, 212, 273), (current_index, 218, 230), (current_index, 257, 214), (current_index, 290, 240), (current_index, 284, 281), (current_index, 245, 298)]
        
        # NEMA IQ phantom centers for first scan from the 10.10.2024
        centers = [(current_index, 210, 271), (current_index, 218, 228), (current_index, 257, 214), (current_index, 289, 241), (current_index, 282, 282), (current_index, 242, 297)]            
    
        # Centers of 6 3D spheres with a 344x344 image size, increasing sphere sizes
        # centers = [(0, 142, 183), (0, 146, 154), (0, 172, 144), (0, 194, 161), (0, 190, 189), (0, 165, 200)] 
    
    #get_line_profiles(image_stack, centers)

    if flag_continuous_sphere_sizes or flag_cylindrical_VOI or flag_spherical_RC_mean_in_background_close_to_hot_sphere or flag_cylindrical_RC_mean_in_background_close_to_hot_sphere:
        #sphere_sizes = np.arange(1, 38, 0.1) # in mm
        # Extract voxel size from DICOM image
        pixel_spacing = dicom_images[0][0x0028, 0x0030].value
        # Define sphere sizes in mm but in steps of voxels
        sphere_sizes = np.arange(0, 25, pixel_spacing[0])

    else:
        sphere_sizes = [10, 13, 17, 22, 28, 37]  # in mm
    
    masks_10mm_centers = []
    masks_13mm_centers = []
    masks_17mm_centers = []
    masks_22mm_centers = []
    ir_values = [] # image roughness values (i.e. the noise)
    
    for i, sphere_size  in enumerate(sphere_sizes):
    #for center, sphere_radius in zip(centers, sphere_sizes):
        if flag_continuous_sphere_sizes or flag_cylindrical_VOI or flag_spherical_RC_mean_in_background_close_to_hot_sphere or flag_cylindrical_RC_mean_in_background_close_to_hot_sphere:
            center_10mm = centers[0] # Center of the smallest sphere (10 mm)
            center_13mm = centers[1] # Center of the 13 mm sphere
            center_17mm = centers[2]
            center_22mm = centers[3]
        else:
            center = centers[i]
        print(f"Sphere size: {sphere_size} mm")
        radius_mm = sphere_size / 2
        # Read in the pixel size of the DICOM image
        pixel_spacing = dicom_images[0][0x0028, 0x0030].value
        radius_pixels = radius_mm / pixel_spacing[0]
        
        if flag_cylindrical_VOI or flag_cylindrical_RC_mean_in_background_close_to_hot_sphere:
            height_pixels = 5 # 5 slices in z-direction, approx. equalling 10 mm
            mask = create_cylindrical_mask(center, radius_pixels, height_pixels, shape)
        else:
            mask_10mm_center = create_3d_spherical_mask(center_10mm, radius_pixels, shape)
            mask_13mm_center = create_3d_spherical_mask(center_13mm, radius_pixels, shape)
            mask_17mm_center = create_3d_spherical_mask(center_17mm, radius_pixels, shape)
            mask_22mm_center = create_3d_spherical_mask(center_22mm, radius_pixels, shape)
        masks_10mm_centers.append(mask_10mm_center)
        masks_13mm_centers.append(mask_13mm_center)
        masks_17mm_centers.append(mask_17mm_center)
        masks_22mm_centers.append(mask_22mm_center)

    masks = [masks_10mm_centers, masks_13mm_centers, masks_17mm_centers, masks_22mm_centers]
    #roi_masks = masks # Save the 3D masks in global roi_masks to display them later on
    
    # Handle RC correction with spherical VOIs
    handle_recovery_coefficient_correction_coordinate_shift_spherical_VOI(masks)
    #handle_recovery_coefficient_correction_full_spherical_VOI(masks)

    if flag_calculate_ir_std_values:
        ir_values = get_ir_value(masks, sphere_sizes) 
        std_values = get_std_values(image_stack, masks, sphere_sizes) #If get_ir_value is commented out: include iteration_count += 1 in get_std_values
        print(f"IR values: {ir_values}")
    
    #true_activity_concentration = 28136.08 # calculated the activity with the measured injected_activity and the decay constant of F-18 (in Bq)
    #true_activity_concentration = 26166.28 # [Bq/mL]. Scan from the 05.11.2024, scan start: 11:36:57 am

    # take the true activtiy concentration as the average of the activity concentration at the start and end of the scan
    # reason: can't decay-correct as usual since it is a static image and not a dynamic one
    #true_activity_conc = ((activity_conc_at_scan_start - activity_conc_at_scan_end) / 2) + activity_conc_at_scan_end
    #print(f"True activity concentration: {true_activity_concentration:.2f} Bq/mL")
    plt.show()


def get_std_values(image_stack, masks, sphere_sizes):
    """
    Calculate the standard deviation of the pixel values within the mask.
    image_stack: 3D image stack.
    mask: 3D boolean mask.
    """
    #global current_index
    std_values = []
    for mask in masks:
        std_value = np.std(image_stack[mask])
        std_values.append(std_value)
    # Convert std_values to a NumPy array
    std_values = np.array(std_values)

    # Convert all stds == 0 to nan to prevent these values from being plotted
    std_values = np.where(std_values == 0, np.nan, std_values)

    # Format the standard deviation values to 2 decimal places
    formatted_std_values = [f"{value:.2f}" for value in std_values]

    print(f"Standard deviation values: {formatted_std_values}")
    plot_std_values(std_values, sphere_sizes)
    return std_values

def plot_std_values(std_values, sphere_sizes):
    global current_index, loaded_folder_path, iteration_count

    legend_entries = ['1 iteration', '2 iterations', '3 iterations', '4 iterations', '5 iterations', '6 iterations', '7 iterations', '8 iterations']
    #legend_entries = ['2i, Absolute Scattering', '2i, Relative Scattering', '3i, Absolute Scattering', '3i, Relative Scattering', '4i, Absolute Scattering', '4i, Relative Scattering']
    #legend_entries = ['2i, Gauss 3x3', '2i, Gauss 5x5', '2i, Gauss 7x7', '3i, Gauss 3x3', '3i, Gauss 5x5', '3i, Gauss 7x7', '4i, Gauss 3x3', '4i, Gauss 5x5', '4i, Gauss 7x7']
    #sphere_sizes = [10, 13, 17, 22, 28, 37]
    # Define line styles
    #line_styles = ['-', '--', '-.', '-', '--', '-.', '-', '--', '-.']
    line_styles = ['-', '--', '-', '--', '-', '--']
    # Define colors
    #colors = ['orange', 'orange', 'orange', 'green', 'green', 'green', 'red', 'red', 'red']
    colors = ['orange', 'orange', 'green', 'green', 'red', 'red']

    plt.figure(f'Standard Deviation vs Sphere Size')
    plt.plot(sphere_sizes, std_values, marker='o')#, linestyle=line_styles[iteration_count - 1], color=colors[iteration_count - 1])
    plt.xlabel('Spherical VOI Diameter [mm]')
    plt.ylabel('Standard Deviation [Bq/mL]')
    plt.title('Standard Deviation in Hot Background close to a 10 mm Hot Sphere vs VOI Size')
    plt.ylim(0, 7000)
    # iteration_count += 1 Do not increment here, because we do calculation of ir before std calculation and there iteration_count is incremented
    plt.legend(legend_entries[0:iteration_count])#, title=f'Number of iterations i: ')
    plt.grid(True)
    plt.xticks(sphere_sizes)   
    plt.draw()

    # Show the plot to the user
    plt.show(block=False)

    save_path = "C://Users//DANIE//OneDrive//FAU//Master Thesis//Project//Data//Standard Deviation"
    png_path = os.path.join(save_path,    'NEMA_IQ_01_08_Std_with_spherical_VOI_in_background_close_to_10mm_sphere_vs_sphere_size.png')
    pdf_path = os.path.join(save_path,    'NEMA_IQ_01_08_Std_with_spherical_VOI_in_background_close_to_10mm_sphere_vs_sphere_size.pdf')
    pickle_path = os.path.join(save_path, 'NEMA_IQ_01_08_Std_with_spherical_VOI_in_background_close_to_10mm_sphere_vs_sphere_size.pickle')
    answer = messagebox.askyesno("Plot Saving", f"Do you want to save the plot here:\n{save_path}\nas:\n{png_path}?")
    if answer: 
        # Save the plot as PNG, PDF, and pickle files        
        plt.savefig(png_path)
        plt.savefig(pdf_path)
        with open(pickle_path, 'wb') as f:
            pickle.dump(plt.gcf(), f)

    plt.show()

def get_ir_value(masks, sphere_sizes):
    """
    Calculate the image roughness within the mask (i.e. one sphere) for all recons
    Followed fromula (3) of http://dx.doi.org/10.1088/0031-9155/55/5/013
    Adapted it to not just take the mean value of the sphere but to take the
    SUV_N with N=40 and average it. This reduced the amount of over- and
    undercompenstation of the signal.
    image_stack: 3D image stack.
    mask: 3D boolean mask.
    sphere_index: Index of the sphere to access the correct SUV_N values.
    """
    global current_index, iteration_count
    image_stack = build_image_stack()
    
    # Do not delete or change these SUV_N values. If you want to update the values, comment the old values out.
    
    # SUV_N values for N = 40 for NEMA IQ scan with background activity from the 05.11.2024
    '''
    SUV_N = [
    
            [13341.70, 23084.22, 29678.75, 30543.72, 31378.25, 31764.33], # NEMA_IQ_02
            [12482.75, 21252.53, 28507.85, 31075.72, 31578.72, 32145.90], # NEMA_IQ_02_a
            [11556.73, 18945.58, 26116.03, 30529.75, 31494.72, 32348.22], # NEMA_IQ_02_b
            [15063.55, 25432.20, 31010.53, 30502.62, 31531.20, 31496.33], # NEMA_IQ_03
            [13918.33, 23452.40, 30370.70, 31493.33, 31815.47, 32053.58], # NEMA_IQ_03_a
            [12649.10, 20726.67, 27998.78, 31479.95, 31848.30, 32322.97], # NEMA_IQ_03_b
            [16082.25, 26268.30, 30999.67, 30034.17, 31217.08, 31088.40], # NEMA_IQ_04
            [14750.90, 24351.83, 30816.50, 31237.28, 31641.05, 31745.53], # NEMA_IQ_04_a
            [13325.77, 21627.67, 28845.83, 31810.90, 32000.35, 32332.00]  # NEMA_IQ_04_b
    ]
    '''
   
    # SUV_N values for N = 40 for NEMA IQ scan with background activity from the 05.11.2024
    SUV_N = [
        [13341.70, 23084.22, 29678.75, 30543.72, 31378.25, 31764.33], # NEMA_IQ_02
        [13207.15, 22949.40, 29626.25, 30591.67, 31388.78, 31683.80], # NEMA_IQ_02_c
        [15063.55, 25432.20, 31010.53, 30502.62, 31531.20, 31496.33], # NEMA_IQ_03
        [14951.60, 25349.90, 31000.88, 30566.65, 31563.42, 31438.22], # NEMA_IQ_03_c
        [16082.25, 26268.30, 30999.67, 30034.17, 31217.08, 31088.40], # NEMA_IQ_04
        [15977.73, 26192.25, 30982.05, 30077.90, 31234.95, 31012.97], # NEMA_IQ_04_c
    ]
   
    '''
    # Earlier calculated SUV_N values for N = 40 for the different sphere sizes at recon NEMA_IQ_01/_02/_03/_......
    SUV_N = [
        # These are the SUV_N values for my NEMA IQ scan with background activity (ratio 1:4) from the 05.11.2024
        # Used a spherical VOI of the true size of the spheres, no isocontour detection becuase it was delineating pixels that were not part of the spheres
        [11217.52, 18049.38, 24637.45, 27948.10, 29819.10, 32157.55], #NEMA_IQ_01
        [13341.70, 23084.22, 29678.75, 30543.72, 31378.25, 31764.33], #NEMA_IQ_02
        [15063.55, 25432.20, 31010.53, 30502.62, 31531.20, 31496.33], #NEMA_IQ_03
        [16082.25, 26268.30, 30999.67, 30034.17, 31217.08, 31088.40], #NEMA_IQ_04
        [16950.70, 26895.42, 31082.22, 30094.42, 31345.62, 31257.05], #NEMA_IQ_05
        [17579.17, 27225.28, 31013.72, 30144.60, 31482.20, 31500.88], #NEMA_IQ_06
        [17914.97, 27191.67, 30674.42, 29999.25, 31397.58, 31506.95], #NEMA_IQ_07
        [17977.90, 26831.17, 30076.20, 29603.53, 31029.97, 31203.60]  #NEMA_IQ_08
    ]
    '''
    '''
    These are the SUV_N values for N = 15 and my first NEMA IQ scan without background activity from the 10.10.2024
    SUV_N = [
        [24112.53, 27057.20, 28927.80, 31733.00, 31394.60, 31100.07], #SUV_N_01
        [23197.80, 26127.93, 28382.27, 31224.20, 31661.93, 31961.00], #SUV_N_02
        [22330.27, 25897.73, 27985.33, 30909.07, 31821.67, 32160.80], #SUV_N_03
        [21833.73, 25974.00, 27838.13, 30907.33, 31895.27, 32314.60], #SUV_N_04
        [21341.13, 25854.53, 27627.93, 30744.87, 31737.33, 32199.73], #SUV_N_05
        [20835.33, 25594.93, 27327.27, 30440.73, 31461.13, 31928.67], #SUV_N_06
        [20438.00, 25366.53, 27110.00, 30185.53, 31237.40, 31706.07], #SUV_N_07
        [20131.80, 25170.27, 26933.20, 26933.20, 29963.80, 31056.60] #SUV_N_08
    ]
    '''
    # Decide if SUV_N or SUV_mean should be used for IR calculation
    flag_use_suv_n = False

    ir_values_per_recon = []
    # Iterate through each mask (each corresponding to a different sphere size)
    for mask_index, mask in enumerate(masks):
        ir_values = []
        
        # Extract pixel values from the image stack where mask is True
        z_coords, y_coords, x_coords = np.where(mask)
        pixel_values = image_stack[z_coords, y_coords, x_coords]

        # Calculate image roughness in this specific reconstruction (iteration_count)
        #for suv_n_value in SUV_N[iteration_count]:
        if flag_use_suv_n:
            temp_value = np.sum((pixel_values - SUV_N[iteration_count][mask_index]) ** 2)
            ir = (np.sqrt(temp_value / (np.sum(mask) - 1)) / SUV_N[iteration_count][mask_index])
        else:
            # Calculate the mean of the pixel values within the mask
            mean_value = np.mean(pixel_values)
            temp_value = np.sum((pixel_values - mean_value) ** 2)
            ir = (np.sqrt(temp_value / (np.sum(mask) - 1)) / mean_value)
        ir_values.append(ir)
        
        ir_values_per_recon.append(ir_values)
        print(f"IR values for sphere size {mask_index + 1}: {ir_values}")
    if False:
        # Loop through each mask and calculate IR values
        for mask_index, mask in enumerate(masks):
            z_coords, y_coords, x_coords = np.where(mask)
            pixel_values = image_stack[z_coords, y_coords, x_coords]
            number_of_pixels = np.sum(mask)
            ir_values = []

            # Get the mean SUV values for the current sphere across all recons
            mean_of_sphere_recons = [suv[sphere_index] for suv in SUV_N]

            # Calculate image roughness for each recon
            for mean_value in mean_of_sphere_recons:
                temp_value = np.sum((pixel_values - mean_value) ** 2)
                ir = (np.sqrt((1 / (number_of_pixels - 1)) * temp_value)) / mean_value
                ir_values.append(ir)

        ir_values_per_sphere.append(ir_values)
    print(f"IR values shape: {np.array(ir_values_per_recon).shape}")
    plot_ir_values(ir_values_per_recon, sphere_sizes)

def plot_ir_values(ir_values, sphere_sizes):
    global iteration_count
    
    #legend_entries = ['2i, Absolute Scattering', '2i, Relative Scattering', '3i, Absolute Scattering', '3i, Relative Scattering', '4i, Absolute Scattering', '4i, Relative Scattering']
    legend_entries = ['1 iteration', '2 iterations', '3 iterations', '4 iterations', '5 iterations', '6 iterations', '7 iterations', '8 iterations']
    #legend_entries = ['2i, Gauss 3x3', '2i, Gauss 5x5', '2i, Gauss 7x7', '3i, Gauss 3x3', '3i, Gauss 5x5', '3i, Gauss 7x7', '4i, Gauss 3x3', '4i, Gauss 5x5', '4i, Gauss 7x7']
    # Define line styles
    #line_styles = ['-', '--', '-.', '-', '--', '-.', '-', '--', '-.']
    line_styles = ['-', '--', '-', '--', '-', '--']

    # Define colors
    #colors = ['orange', 'orange', 'orange', 'green', 'green', 'green', 'red', 'red', 'red']
    colors = ['orange', 'orange', 'green', 'green', 'red', 'red']
    
    # Increment the iteration counter for the legend of the plot
    iteration_count += 1
    
    #sphere_sizes = [10, 13, 17, 22, 28, 37]
    
    plt.figure(f'Image Roughness in Background vs VOI Size')
    plt.plot(sphere_sizes, ir_values, marker='o')#, linestyle=line_styles[iteration_count - 1], color=colors[iteration_count - 1])
    plt.xlabel('Spherical VOI Diameter [mm]')
    plt.ylabel('Image Roughness [%]')
    plt.title('Image Roughness in Hot Background close to a 10 mm Hot Sphere vs VOI Size')
    plt.legend(legend_entries[0:iteration_count])#, title=f'Number of iterations i: ')
    plt.ylim(0, 1)
    plt.grid(True)
    plt.xticks(sphere_sizes)
    #plt.legend(recon_names, title=f'Number of iterations: ')
    #plt.draw()

    # Show the plot to the user
    plt.show(block=False)

    save_path = "C://Users//DANIE//OneDrive//FAU//Master Thesis//Project//Data//Image Roughness"
    png_path = os.path.join(save_path, 'NEMA_IQ_01_08_Image_Roughness_with_spherical_VOI_in_background_close_to_10mm_sphere_vs_sphere_size.png')
    pdf_path = os.path.join(save_path, 'NEMA_IQ_01_08_Image_Roughness_with_spherical_VOI_in_background_close_to_10mm_sphere_vs_sphere_size.pdf')
    pickle_path = os.path.join(save_path, 'NEMA_IQ_01_08_Image_Roughness_with_spherical_VOI_in_background_close_to_10mm_sphere_vs_sphere_size.pickle')
        
    answer = messagebox.askyesno("Plot Saving", f"Do you want to save the plot here:\n{save_path}\nas\n{png_path}?")
    if answer: 
        # Save the plot as PNG, PDF, and pickle files
        
        plt.savefig(png_path)
        plt.savefig(pdf_path)
        with open(pickle_path, 'wb') as f:
            pickle.dump(plt.gcf(), f)

    # Show the plot again to ensure it remains visible
    plt.show(block=False)
    

def plot_mean_vs_sphere_size(voi_sizes, mean_values):
    global dicom_images, iteration_count
    # Extract pixel spacing from the DICOM images
    pixel_spacing = dicom_images[0][0x0028, 0x0030].value
    print(f"Pixel spacing: {pixel_spacing}")
    voi_sizes_mm = [voi_size * pixel_spacing[0] * 2 for voi_size in voi_sizes]
    sphere_sizes = [10, 13, 17, 22, 28, 37]
    plt.figure(f'Mean vs VOI Size {iteration_count + 1}')
    plt.plot(voi_sizes_mm, mean_values, marker='o')
    plt.xlabel('VOI Size [mm]')
    plt.ylabel('Mean Value [Bq/mL]')
    plt.title(f'Sphere Size {sphere_sizes[iteration_count]} mm: Mean Value vs VOI Size within the sphere')
    plt.grid(True)
    iteration_count += 1


def get_line_profiles(image_stack, centers):
    """
    Extracts the line profiles through the centers of spheres in z, y, and x directions.

    Args:
    image_stack (np.array): The 3D DICOM image stack.
    centers (list): List of tuples containing the centers of spheres.
    pixel_spacing (float): Pixel spacing to convert indices to mm.
    """
    global dicom_images, loaded_folder_path
    #fig, axs = plt.subplots(3, len(centers), figsize=(15, 10))
    pixel_spacing = dicom_images[0][0x0028, 0x0030].value
    slice_thickness = dicom_images[0][0x0018, 0x0050].value
    sphere_sizes = [10, 13, 17, 22, 28, 37]
    mm_limit = 25 # plot ±25 mm around the center
    profiles = []
    # User enters two x and y values to get the line profile
    # The line profiles of the respective sphere(s) are then chosen
    # and sent to the method recovery_coefficient_correction()

    for center in centers:
        z_center, y_center, x_center = center

        # Calculate index offsets for ±mm_limit
        offset_z = int(mm_limit / slice_thickness)
        offset_y = int(mm_limit / pixel_spacing[1])
        offset_x = int(mm_limit / pixel_spacing[0])

        # Ensure boundaries are within the image dimensions
        z_indices = np.arange(max(0, z_center - offset_z), min(image_stack.shape[0], z_center + offset_z + 1))
        y_indices = np.arange(max(0, y_center - offset_y), min(image_stack.shape[1], y_center + offset_y + 1))
        x_indices = np.arange(max(0, x_center - offset_x), min(image_stack.shape[2], x_center + offset_x + 1))

        # Extract z-profile
        profile_z = image_stack[z_indices, y_center, x_center]

        # Extract y-profile by looking which line profile around the center has the highest sum
        # Take the eight surrounding voxels as well as the center voxel and draw a line profile through each of these voxels
        neighboring_profiles_y = [
            image_stack[
                np.clip(z_center + dz, 0, image_stack.shape[0] - 1),
                y_indices,
                np.clip(x_center + dx, 0, image_stack.shape[2] - 1)
            ]
            for dz in [-1, 0, 1] for dx in [-1, 0, 1]
        ]
        profile_y = neighboring_profiles_y[np.argmax([np.sum(profile) for profile in neighboring_profiles_y])]

        # Extract x-profile by looking which line profile around the center has the highest sum
        # Take the eight surrounding voxels as well as the center voxel and draw a line profile through each of these voxels
        neighboring_profiles_x = [
            image_stack[
                np.clip(z_center + dz, 0, image_stack.shape[0] - 1),
                np.clip(y_center + dy, 0, image_stack.shape[1] - 1),
                x_indices
            ]
            for dz in [-1, 0, 1] for dy in [-1, 0, 1]
        ]
        profile_x = neighboring_profiles_x[np.argmax([np.sum(profile) for profile in neighboring_profiles_x])]

        # Calculate distances in mm
        z_distances = (z_indices - z_center) * slice_thickness
        y_distances = (y_indices - y_center) * pixel_spacing[1]
        x_distances = (x_indices - x_center) * pixel_spacing[0]

        profiles.append({
            "profile_x": profile_x,
            "profile_y": profile_y,
            "profile_z": profile_z,
            "x_distances": x_distances,
            "y_distances": y_distances,
            "z_distances": z_distances
        })

    plot_line_profiles(profiles, sphere_sizes)

    handle_recovery_coefficient_correction_coordinate_shift(profiles)
    handle_recovery_coefficient_correction_full(profiles)
    
    return profiles

def plot_line_profiles(profiles, sphere_sizes):
    """
    Plots the x, y, and z profiles for all centers.

    Args:
    profiles (list): List of dictionaries containing x, y, and z profiles for each center.
    sphere_sizes (list): List of sphere sizes corresponding to each center.
    """
    num_centers = len(profiles)
    fig, axs = plt.subplots(3, num_centers, figsize=(15, 10))

    for i, profile_data in enumerate(profiles):
        # Plot X Profile
        axs[0, i].plot(profile_data["x_distances"], profile_data["profile_x"])
        axs[0, i].set_title(f'X Profile - {sphere_sizes[i]} mm Sphere')
        axs[0, i].set_xlabel('Distance [mm]')
        axs[0, i].set_ylabel('Signal Intensity [Bq/mL]')
        axs[0, i].set_ylim(0, 35000)

        # Plot Y Profile
        axs[1, i].plot(profile_data["y_distances"], profile_data["profile_y"])
        axs[1, i].set_title(f'Y Profile - {sphere_sizes[i]} mm Sphere')
        axs[1, i].set_xlabel('Distance [mm]')
        axs[1, i].set_ylabel('Signal Intensity [Bq/mL]')
        axs[1, i].set_ylim(0, 35000)

        # Plot Z Profile
        axs[2, i].plot(profile_data["z_distances"], profile_data["profile_z"])
        axs[2, i].set_title(f'Z Profile - {sphere_sizes[i]} mm Sphere')
        axs[2, i].set_xlabel('Distance [mm]')
        axs[2, i].set_ylabel('Signal Intensity [Bq/mL]')
        axs[2, i].set_ylim(0, 35000)

    plt.tight_layout()
    
    #plt.draw()

    # Show the plot to the user
    plt.show(block=False)

    save_path = "C://Users//DANIE//OneDrive//FAU//Master Thesis//Project//Data//Line Profiles"
    png_path = os.path.join(save_path,    'NEMA_IQ_08_cold_background.png')
    pdf_path = os.path.join(save_path,    'NEMA_IQ_08_cold_background.pdf')
    pickle_path = os.path.join(save_path, 'NEMA_IQ_08_cold_background.pickle')
    answer = messagebox.askyesno("Plot Saving", f"Do you want to save the plot here:\n{save_path}\nas:\n{png_path}?")
    if answer: 
        # Save the plot as PNG, PDF, and pickle files        
        plt.savefig(png_path)
        plt.savefig(pdf_path)
        with open(pickle_path, 'wb') as f:
            pickle.dump(plt.gcf(), f)

    plt.show(block=False)

def handle_recovery_coefficient_correction_coordinate_shift(profiles):
    # Named the method coordinate_shift, because I take the x and y values of the two vectors v_1 = (x_1, y_1, z_1) and v_2 = (x_2, y_2, z_2)
    # and add x' = x_1 + x_2 and y' = y_1 + y_2 as a basis to choose the corresponding line profile (from the different sphere sizes)
    global dicom_images
    slice_thickness = dicom_images[0][0x0018, 0x0050].value

    # Get the artery dimensioms in x, y, and z direction for the two vectors v_1 and v_2
    x_artery_1 = float(input("\nEnter the artery dimension in the x direction for v_1: "))
    y_artery_1 = float(input("Enter the artery dimension in the y direction for v_1: "))
    z_artery_1 = slice_thickness # Assume z to be equal to the slice thickness
    x_artery_2 = float(input("Enter the artery dimension in the x direction for v_2: "))
    y_artery_2 = float(input("Enter the artery dimension in the y direction for v_2: "))
    z_artery_2 = slice_thickness # Assume z to be equal to the slice thickness

    # Get x' and y'
    x_prime = x_artery_1 + x_artery_2
    y_prime = y_artery_1 + y_artery_2
    print(f"Calculated x' = {x_prime}, and y' = {y_prime}")
    # Choose the corresponding line profile depending on artery size
    if x_prime < 12:
        profile_x = profiles[0]["profile_x"]    # Choose the line profile of the smallest sphere (10 mm diameter)
    elif x_prime < 15:
        profile_x = profiles[1]["profile_x"]    # Choose the line profile of the second smallest sphere (13 mm diameter)
    elif x_prime < 19:
        profile_x = profiles[2]["profile_x"]    # Choose the line profile of the third smallest sphere (17 mm diameter)
    # The x value will not be bigger than 19 mm

    if y_prime < 12:
        profile_y = profiles[0]["profile_y"]    # Choose the line profile of the smallest sphere (10 mm diameter)
    elif y_prime < 15:
        profile_y = profiles[1]["profile_y"]    # Choose the line profile of the second smallest sphere (13 mm diameter)
    elif y_prime < 19:
        profile_y = profiles[2]["profile_y"]    # Choose the line profile of the third smallest sphere (17 mm diameter)
    elif y_prime < 24:
        profile_y = profiles[3]["profile_y"]    # Choose the line profile of the fourth smallest sphere (22 mm diameter)
    # The y value will not be bigger than 24 mm
    
    # The z value corresponds to the slice thickness, because the surrounding in z direction of the artery is always of the same hottnes
    # Therefore, we choose the biggest sphere size and pretend that we only have the artery z-size == 2 mm (slice thickness), because
    # then we get the best approximation of the artery profile
    profile_z = profiles[3]["profile_z"]    # Choose the line profile of the 22 mm sphere

    # Calculate the recovery coefficient for this specific artery shape
    #recovery_coefficient_correction_method_1(profile_x, profile_y, profile_z, x_artery, y_artery, z_artery)
    recovery_coefficient_correction_method_2(profile_x, profile_y, profile_z, x_artery_1, y_artery_1, z_artery_1, x_artery_2, y_artery_2, z_artery_2)

def handle_recovery_coefficient_correction_coordinate_shift_spherical_VOI(masks):
    # Named the method coordinate_shift, because I take the x and y values of the two vectors v_1 = (x_1, y_1, z_1) and v_2 = (x_2, y_2, z_2)
    # and add x' = x_1 + x_2 and y' = y_1 + y_2 as a basis to choose the corresponding line profile (from the different sphere sizes)
    global dicom_images
    slice_thickness = dicom_images[0][0x0018, 0x0050].value

    if False:
        # Get the artery dimensioms in x, y, and z direction for the two vectors v_1 and v_2
        x_artery_1 = float(input("\nEnter the artery dimension in the x direction for v_1: "))
        y_artery_1 = float(input("Enter the artery dimension in the y direction for v_1: "))
        z_artery_1 = slice_thickness # Assume z to be equal to the slice thickness
        x_artery_2 = float(input("Enter the artery dimension in the x direction for v_2: "))
        y_artery_2 = float(input("Enter the artery dimension in the y direction for v_2: "))
        z_artery_2 = slice_thickness # Assume z to be equal to the slice thickness

        # Get x' and y'
        x_prime = x_artery_1 + x_artery_2
        y_prime = y_artery_1 + y_artery_2
        print(f"Calculated x' = {x_prime}, and y' = {y_prime}")
    x_prime = float(input("\nEnter the big diameter of the artery: "))
    y_prime = float(input("\nEnter the small diameter of the artery: "))

    # Choose the corresponding sphere depending on the artery size for x' and y'
    if x_prime < 12:
        mask_x_prime = masks[0]     # Choose the mask of the smallest sphere (10 mm diameter)
    elif x_prime < 15:
        mask_x_prime = masks[1]     # 13 mm diameter
    elif x_prime < 19:
        mask_x_prime = masks[2]     # 17 mm diameter
    elif x_prime < 24:
        mask_x_prime = masks[3]     # 22 mm diameter
    # The x value will not be bigger than 24 mm

    if y_prime < 12:
        mask_y_prime = masks[0]     # Choose the mask of the smallest sphere (10 mm diameter)
    elif y_prime < 15:
        mask_y_prime = masks[1]     # 13 mm diameter
    elif y_prime < 19:
        mask_y_prime = masks[2]     # 17 mm diameter
    elif y_prime < 24:
        mask_y_prime = masks[3]     # 22 mm diameter
    # The y value will not be bigger than 24 mm

    if False:# Choose the corresponding line profile depending on artery size
        if x_prime < 12:
            profile_x = profiles[0]["profile_x"]    # Choose the line profile of the smallest sphere (10 mm diameter)
        elif x_prime < 15:
            profile_x = profiles[1]["profile_x"]    # Choose the line profile of the second smallest sphere (13 mm diameter)
        elif x_prime < 19:
            profile_x = profiles[2]["profile_x"]    # Choose the line profile of the third smallest sphere (17 mm diameter)
        # The x value will not be bigger than 19 mm

        if y_prime < 12:
            profile_y = profiles[0]["profile_y"]    # Choose the line profile of the smallest sphere (10 mm diameter)
        elif y_prime < 15:
            profile_y = profiles[1]["profile_y"]    # Choose the line profile of the second smallest sphere (13 mm diameter)
        elif y_prime < 19:
            profile_y = profiles[2]["profile_y"]    # Choose the line profile of the third smallest sphere (17 mm diameter)
        elif y_prime < 24:
            profile_y = profiles[3]["profile_y"]    # Choose the line profile of the fourth smallest sphere (22 mm diameter)
        # The y value will not be bigger than 24 mm
    
    # The z value corresponds to the slice thickness, because the surrounding in z direction of the artery is always of the same hottnes
    # Therefore, we choose the biggest sphere size and pretend that we only have the artery z-size == 2 mm (slice thickness), because
    # then we get the best approximation of the artery profile
    #profile_z = profiles[3]["profile_z"]    # Choose the line profile of the 22 mm sphere
    mask_z_prime = masks[3]     # 22 mm diameter
    z_prime = slice_thickness # Assume z to be equal to the slice thickness

    #print(f"Chosen masks for x': {mask_x_prime}")
    # Calculate the recovery coefficient for this specific artery shape
    #recovery_coefficient_correction_method_1(profile_x, profile_y, profile_z, x_artery, y_artery, z_artery)
    #recovery_coefficient_correction_method_2(profile_x, profile_y, profile_z, x_artery_1, y_artery_1, z_artery_1, x_artery_2, y_artery_2, z_artery_2) 
    #recovery_coefficient_correction_method_3(mask_x_prime, mask_y_prime, mask_z_prime, x_artery_1, y_artery_1, z_artery_1, x_artery_2, y_artery_2, z_artery_2)
    recovery_coefficient_correction_method_4(mask_x_prime, mask_y_prime, mask_z_prime, x_prime, y_prime, z_prime)

def handle_recovery_coefficient_correction_full(profiles):
    # Named the method full, because I take the full expansion of the artery in x, and y direction
    # as the basis to choose the corresponding line profile

    global dicom_images
    slice_thickness = dicom_images[0][0x0018, 0x0050].value

    # Get the artery dimensioms in x, y, and z direction for the two vectors v_1 and v_2
    x_artery_1 = float(input("\nEnter the artery dimension in the x direction for v_1: "))
    y_artery_1 = float(input("Enter the artery dimension in the y direction for v_1: "))
    z_artery_1 = slice_thickness # Assume z to be equal to the slice thickness
    x_artery_2 = float(input("Enter the artery dimension in the x direction for v_2: "))
    y_artery_2 = float(input("Enter the artery dimension in the y direction for v_2: "))
    z_artery_2 = slice_thickness # Assume z to be equal to the slice thickness

    # Get the full expansion of the artery in x, and y direction
    x_full_expansion = float(input("Enter the full artery expansion in the x direction: "))
    y_full_expansion = float(input("Enter the full artery expansion in the y direction: "))

    # Choose the corresponding line profile depending on artery size
    if x_full_expansion < 12:
        profile_x = profiles[0]["profile_x"]    # Choose the line profile of the smallest sphere (10 mm diameter)
    elif x_full_expansion < 15:
        profile_x = profiles[1]["profile_x"]    # Choose the line profile of the second smallest sphere (13 mm diameter)
    elif x_full_expansion < 19:
        profile_x = profiles[2]["profile_x"]    # Choose the line profile of the third smallest sphere (17 mm diameter)
    # The x value will not be bigger than 19 mm

    if y_full_expansion < 12:
        profile_y = profiles[0]["profile_y"]    # Choose the line profile of the smallest sphere (10 mm diameter)
    elif y_full_expansion < 15:
        profile_y = profiles[1]["profile_y"]    # Choose the line profile of the second smallest sphere (13 mm diameter)
    elif y_full_expansion < 19:
        profile_y = profiles[2]["profile_y"]    # Choose the line profile of the third smallest sphere (17 mm diameter)
    elif y_full_expansion < 24:
        profile_y = profiles[3]["profile_y"]    # Choose the line profile of the fourth smallest sphere (22 mm diameter)
    # The y value will not be bigger than 24 mm
    
    # The z value corresponds to the slice thickness, because the surrounding in z direction of the artery is always of the same hottnes
    # Therefore, we choose the biggest sphere size and pretend that we only have the artery z-size == 2 mm (slice thickness), because
    # then we get the best approximation of the artery profile
    profile_z = profiles[3]["profile_z"]    # Choose the line profile of the 22 mm sphere

    # Calculate the recovery coefficient for this specific artery shape
    #recovery_coefficient_correction_method_1(profile_x, profile_y, profile_z, x_artery, y_artery, z_artery)
    recovery_coefficient_correction_method_2(profile_x, profile_y, profile_z, x_artery_1, y_artery_1, z_artery_1, x_artery_2, y_artery_2, z_artery_2)

def handle_recovery_coefficient_correction_full_spherical_VOI(masks):
    # Named the method full, because I take the full expansion of the artery in x, and y direction
    # as the basis to choose the corresponding line profile

    global dicom_images
    slice_thickness = dicom_images[0][0x0018, 0x0050].value

    # Get the artery dimensioms in x, y, and z direction for the two vectors v_1 and v_2
    x_artery_1 = float(input("\nEnter the artery dimension in the x direction for v_1: "))
    y_artery_1 = float(input("Enter the artery dimension in the y direction for v_1: "))
    z_artery_1 = slice_thickness # Assume z to be equal to the slice thickness
    x_artery_2 = float(input("Enter the artery dimension in the x direction for v_2: "))
    y_artery_2 = float(input("Enter the artery dimension in the y direction for v_2: "))
    z_artery_2 = slice_thickness # Assume z to be equal to the slice thickness

    # Get the full expansion of the artery in x, and y direction
    x_full_expansion = float(input("Enter the full artery expansion in the x direction: "))
    y_full_expansion = float(input("Enter the full artery expansion in the y direction: "))

    # Choose the corresponding line profile depending on artery size
    if x_full_expansion < 12:
        masks_x_prime = masks[0]    # Choose the line profile of the smallest sphere (10 mm diameter)
    elif x_full_expansion < 15:
        masks_x_prime = masks[1]    # Choose the line profile of the second smallest sphere (13 mm diameter)
    elif x_full_expansion < 19:
        masks_x_prime = masks[2]    # Choose the line profile of the third smallest sphere (17 mm diameter)
    elif x_full_expansion < 24:
        masks_x_prime = masks[3]
    # The x value will not be bigger than 19 mm

    if y_full_expansion < 12:
        masks_y_prime = masks[0]    # Choose the line profile of the smallest sphere (10 mm diameter)
    elif y_full_expansion < 15:
        masks_y_prime = masks[1]
    elif y_full_expansion < 19:
        masks_y_prime = masks[2]
    elif y_full_expansion < 24:
        masks_y_prime = masks[3]

    # The y value will not be bigger than 24 mm
    
    # The z value corresponds to the slice thickness, because the surrounding in z direction of the artery is always of the same hottnes
    # Therefore, we choose the biggest sphere size and pretend that we only have the artery z-size == 2 mm (slice thickness), because
    # then we get the best approximation of the artery profile
    masks_z_prime = masks [3]   # Choose the line profile of the 22 mm sphere

    # Calculate the recovery coefficient for this specific artery shape
    #recovery_coefficient_correction_method_1(profile_x, profile_y, profile_z, x_artery, y_artery, z_artery)
    recovery_coefficient_correction_method_3(masks_x_prime, masks_y_prime, masks_z_prime, x_artery_1, y_artery_1, z_artery_1, x_artery_2, y_artery_2, z_artery_2)

def recovery_coefficient_correction_method_1(profile_x, profile_y, profile_z, x_artery, y_artery, z_artery):
    """
    Apply the recovery coefficient correction to the line profiles.
    profile_x: Line profile in the x-direction.
    profile_y: Line profile in the y-direction.
    profile_z: Line profile in the z-direction.
    x_artery: mm size of the artery in x-direction.
    y_artery: mm size of the artery in y-direction.
    z_artery: mm size of the artery in z-direction.
    """
    
    # Combine the 1D profiles into 2D and 3D profiles
    profile_2d = combine_2d_profile(profile_x, profile_y)
    profile_3d = combine_3d_profile(profile_x, profile_y, profile_z)

    # Plot the 2D profile
    plt.figure("2D Profile")
    plt.imshow(profile_2d, cmap='hot', aspect='auto')
    plt.title("2D Profile")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.colorbar()
    plt.show()

    print(f"Shape of the 2d profile: {profile_2d.shape}")
    print(f"Shape of the 3d profile: {profile_3d.shape}")

    # Create a ROI/VOI mask with the x, y, and z values of the artery
    artery_mask_2d = create_2d_oval_mask((y_artery, x_artery), profile_2d.shape)
    artery_mask_3d = create_3d_oval_mask((z_artery, y_artery, x_artery), profile_3d.shape)
    
    # Apply the artery mask to the 2D and 3D profiles
    profile_2d_artery = profile_2d[artery_mask_2d]
    profile_3d_artery = profile_3d[artery_mask_3d]

    # Get the mean value of the artery profiles
    mean_2d_artery = np.mean(profile_2d_artery)
    mean_3d_artery = np.mean(profile_3d_artery)

    # Define the true_activity_concentration
    true_activity_concentration = 28136.08  # Activity concentration at scan start for the first NEMA IQ scan from the 10.10.2024 [Bq/mL]

    # Calculate the recovery coefficients
    recovery_coefficient_2d = mean_2d_artery / true_activity_concentration
    recovery_coefficient_3d = mean_3d_artery / true_activity_concentration

    print(f"Recovery coefficient 2D: {recovery_coefficient_2d:.2f}")
    print(f"Recovery coefficient 3D: {recovery_coefficient_3d:.2f}")

def recovery_coefficient_correction_method_2(profile_x, profile_y, profile_z, x_artery_1, y_artery_1, z_artery_1, x_artery_2, y_artery_2, z_artery_2):
    """
    Apply the recovery coefficient correction to the line profiles.
    profile_x: Line profile in the x-direction.
    profile_y: Line profile in the y-direction.
    profile_z: Line profile in the z-direction.
    x_artery_1: mm size of the artery in x-direction for vector v_1.
    y_artery_1: mm size of the artery in y-direction for vector v_1.
    z_artery_1: mm size of the artery in z-direction for vector v_1.
    x_artery_2: mm size of the artery in x-direction for vector v_2.
    y_artery_2: mm size of the artery in y-direction for vector v_2.
    z_artery_2: mm size of the artery in z-direction for vector v_2.
    """
    global dicom_images
    slice_thickness = dicom_images[0][0x0018, 0x0050].value

    # Interpolate the x, y, and z profiles to have better rc curve resolution.
    # Before interpolation we only have 35 data points (amount of voxels in the line profile)
    profile_x = interpolate_lineprofile_cubic(profile_x, num_points=400)
    profile_y = interpolate_lineprofile_cubic(profile_y, num_points=400)
    profile_z = interpolate_lineprofile_cubic(profile_z, num_points=400)

    # Create a 1D masks for the artery
    artery_mask_x_1 = create_1d_mask(x_artery_1, profile_x.shape)
    artery_mask_y_1 = create_1d_mask(y_artery_1, profile_y.shape)
    artery_mask_z_1 = create_1d_mask(z_artery_1, profile_z.shape)
    artery_mask_x_2 = create_1d_mask(x_artery_2, profile_x.shape)
    artery_mask_y_2 = create_1d_mask(y_artery_2, profile_y.shape)
    artery_mask_z_2 = create_1d_mask(z_artery_2, profile_z.shape)
                                   
    # Apply the artery mask to the 1D line profiles
    profile_x_artery_1 = profile_x[artery_mask_x_1]
    profile_y_artery_1 = profile_y[artery_mask_y_1]
    profile_z_artery_1 = profile_z[artery_mask_z_1]
    profile_x_artery_2 = profile_x[artery_mask_x_2]
    profile_y_artery_2 = profile_y[artery_mask_y_2]
    profile_z_artery_2 = profile_z[artery_mask_z_2]

    # Get the mean value of the artery profiles
    mean_x_artery_1 = np.mean(profile_x_artery_1)
    mean_y_artery_1 = np.mean(profile_y_artery_1)
    mean_z_artery_1 = np.mean(profile_z_artery_1)
    mean_x_artery_2 = np.mean(profile_x_artery_2)
    mean_y_artery_2 = np.mean(profile_y_artery_2)
    mean_z_artery_2 = np.mean(profile_z_artery_2)

    # Define the true_activity_concentration
    true_activity_concentration = 28136.08  # Activity concentration at scan start for the first NEMA IQ scan from the 10.10.2024 [Bq/mL]

    # Calculate the recovery coefficients
    recovery_coefficient_x_1 = mean_x_artery_1 / true_activity_concentration
    recovery_coefficient_y_1 = mean_y_artery_1 / true_activity_concentration
    recovery_coefficient_z_1 = mean_z_artery_1 / true_activity_concentration
    recovery_coefficient_x_2 = mean_x_artery_2 / true_activity_concentration
    recovery_coefficient_y_2 = mean_y_artery_2 / true_activity_concentration
    recovery_coefficient_z_2 = mean_z_artery_2 / true_activity_concentration

    print(f"Recovery coefficient x_1: {recovery_coefficient_x_1:.2f}")
    print(f"Recovery coefficient y_1: {recovery_coefficient_y_1:.2f}")  
    print(f"Recovery coefficient z_1: {recovery_coefficient_z_1:.2f}")
    print(f"Recovery coefficient x_2: {recovery_coefficient_x_2:.2f}")
    print(f"Recovery coefficient y_2: {recovery_coefficient_y_2:.2f}")
    print(f"Recovery coefficient z_2: {recovery_coefficient_z_2:.2f}")

    # Mean value of all RCs
    mean_rc = np.mean([recovery_coefficient_x_1, recovery_coefficient_y_1, recovery_coefficient_z_1, recovery_coefficient_x_2, recovery_coefficient_y_2, recovery_coefficient_z_2])
    print(f"Mean Recovery Coefficient: {mean_rc:.4f}")

def recovery_coefficient_correction_method_3(mask_x, mask_y, mask_z, x_artery_1, y_artery_1, z_artery_1, x_artery_2, y_artery_2, z_artery_2):
    """
    Use for the recovery coefficient correction not the line profiles, but the interpolated RC curves.
    mask_x: Spherical VOI for the sphere which had the same sphere diameter as x'.
    mask_y: Spherical VOI for the sphere which had the same sphere diameter as y'.
    mask_z: Spherical VOI for the sphere which had the same sphere diameter as z'.
    x_artery_1: mm size of the artery in x-direction for vector v_1 (float).
    y_artery_1: mm size of the artery in y-direction for vector v_1 (float).
    z_artery_1: mm size of the artery in z-direction for vector v_1 (float).
    x_artery_2: mm size of the artery in x-direction for vector v_2 (float).
    y_artery_2: mm size of the artery in y-direction for vector v_2 (float).
    z_artery_2: mm size of the artery in z-direction for vector v_2 (float).
    """
    global dicom_images
    slice_thickness = dicom_images[0][0x0018, 0x0050].value
    pixel_spacing = dicom_images[0][0x0028, 0x0030].value[0]  # Assuming square pixels
    # Interpolate the x, y, and z profiles to have better rc curve resolution.
    # Before interpolation we only have 35 data points (amount of voxels in the line profile)
    #profile_x = interpolate_lineprofile_cubic(profile_x, num_points=400)
    #profile_y = interpolate_lineprofile_cubic(profile_y, num_points=400)
    #profile_z = interpolate_lineprofile_cubic(profile_z, num_points=400)
    # Get dicom images as a numpy array
    image_stack = build_image_stack()
    # Define the true_activity_concentration
    true_activity_concentration = 28136.08  # Activity concentration at scan start for the first NEMA IQ scan from the 10.10.2024 [Bq/mL]
    
    rc_x = []
    rc_y = []
    rc_z = []
    # Get the different spherical VOI masks and their corresponding RC values
    for mask in mask_x:
        # Ensure that mask is a boolean array
        mask = mask.astype(bool)
        #print(f"Mask: {mask}")
        # Extract pixel values using the boolean mask
        pixel_values = image_stack[mask]
        rc_x_value = np.mean(pixel_values) / true_activity_concentration
        rc_x.append(rc_x_value)
    for mask in mask_y:
        # Ensure that mask is a boolean array
        mask = mask.astype(bool)
        # Extract pixel values using the boolean mask
        pixel_values = image_stack[mask]
        rc_y_value = np.mean(pixel_values) / true_activity_concentration
        rc_y.append(rc_y_value)
    for mask in mask_z:
        # Ensure that mask is a boolean array
        mask = mask.astype(bool)
        # Extract pixel values using the boolean mask
        pixel_values = image_stack[mask]
        rc_z_value = np.mean(pixel_values) / true_activity_concentration
        rc_z.append(rc_z_value)

    # Store original x-tick positions and labels
    original_x_ticks = list(range(len(rc_x)))
    original_x_labels = [f"{i}" for i in original_x_ticks]

    # Interpolate the RC curves
    number_of_points_interpolation = 400
    rc_x = interpolate_lineprofile_cubic(rc_x, num_points=number_of_points_interpolation)
    rc_y = interpolate_lineprofile_cubic(rc_y, num_points=number_of_points_interpolation)
    rc_z = interpolate_lineprofile_cubic(rc_z, num_points=number_of_points_interpolation)    
    # Convert voxel indices to mm
    x_mm = np.linspace(0, 17 * pixel_spacing, number_of_points_interpolation)
    

    # Plot the RC curve 
    plt.figure("RC Curves")
    plt.plot(x_mm, rc_x, label='RC Curve x')
    plt.plot(x_mm, rc_y, label='RC Curve y')
    plt.plot(x_mm, rc_z, label='RC Curve z')
    plt.title("RC Curves")
    plt.xlabel("Spherical VOI size [mm]")
    # Set the original x-ticks and labels before we interpolated the RC curves
    #plt.xticks(ticks=np.linspace(0, 399, len(original_x_ticks)), labels=original_x_labels)
    plt.ylabel("Recovery Coefficient")
    plt.legend()
    plt.show()

    # Get the RC values of the 
    # rc_x was in voxel size before we interpolated the RC curve
    # x_artery_1 and so on are in mm size (float number)
    # Therefore, we have to convert the interpolated curve to mm size
    # Interpolate to find the RC values at the given artery sizes in mm
    interpolate_rc_x = interp1d(x_mm, rc_x, kind='cubic')
    interpolate_rc_y = interp1d(x_mm, rc_y, kind='cubic')
    interpolate_rc_z = interp1d(x_mm, rc_z, kind='cubic')
    rc_x_artery_1 = interpolate_rc_x(x_artery_1)
    rc_x_artery_2 = interpolate_rc_x(x_artery_2)
    rc_y_artery_1 = interpolate_rc_y(y_artery_1)
    rc_y_artery_2 = interpolate_rc_y(y_artery_2)
    rc_z_artery_1 = interpolate_rc_z(z_artery_1)
    rc_z_artery_2 = interpolate_rc_z(z_artery_2)
    print(f"RC value for x_artery_1 and _2: {rc_x_artery_1}, {rc_x_artery_2}")
    print(f"RC value for y_artery_1 and _2: {rc_y_artery_1}, {rc_y_artery_2}")
    print(f"RC value for z_artery_1 and _2: {rc_z_artery_1}, {rc_z_artery_2}")

    # Mean value of all RCs
    mean_rc = np.mean([rc_x_artery_1, rc_y_artery_1, rc_z_artery_1, rc_x_artery_2, rc_y_artery_2, rc_z_artery_2])
    print(f"Mean Recovery Coefficient: {mean_rc:.4f}")

def recovery_coefficient_correction_method_4(mask_x, mask_y, mask_z, x_prime, y_prime, z_prime):
    """
    Use for the recovery coefficient correction not the line profiles, but the interpolated RC curves. 
    Don't use the separate x_1, and x_2 values, but x_prime.
    mask_x: Spherical VOI for the sphere which had the same sphere diameter as x'.
    mask_y: Spherical VOI for the sphere which had the same sphere diameter as y'.
    mask_z: Spherical VOI for the sphere which had the same sphere diameter as z'.
    x_prime: biggest diamater of the artery in mm, equals to length of v_1 (float).
    y_prime: smallest diameter of the artery in mm, equals to length of v_2 (float).
    """
    global dicom_images
    slice_thickness = dicom_images[0][0x0018, 0x0050].value
    pixel_spacing = dicom_images[0][0x0028, 0x0030].value[0]  # Assuming square pixels
    # Interpolate the x, y, and z profiles to have better rc curve resolution.
    # Before interpolation we only have 35 data points (amount of voxels in the line profile)
    #profile_x = interpolate_lineprofile_cubic(profile_x, num_points=400)
    #profile_y = interpolate_lineprofile_cubic(profile_y, num_points=400)
    #profile_z = interpolate_lineprofile_cubic(profile_z, num_points=400)
    # Get dicom images as a numpy array
    image_stack = build_image_stack()
    # Define the true_activity_concentration
    true_activity_concentration = 28136.08  # Activity concentration at scan start for the first NEMA IQ scan from the 10.10.2024 [Bq/mL]
    # Divide the prime values through 2, because they are in diameter while the RC curves start in the center of the spheres and go out (therefore in radius)
    x_prime /= 2
    y_prime /= 2
    z_prime /= 2
    
    rc_x = []
    rc_x_4_hottest = []
    rc_y = []
    rc_y_4_hottest = []
    rc_z = []
    rc_z_4_hottest = []

    # Get the different spherical VOI masks and their corresponding RC values
    for mask in mask_x:
        # Ensure that mask is a boolean array
        mask = mask.astype(bool)
        #print(f"Mask: {mask}")
        # Extract pixel values using the boolean mask
        pixel_values = image_stack[mask]
        rc_x_value = np.mean(pixel_values) / true_activity_concentration
        rc_x_4_hottest_value = np.mean(np.sort(pixel_values)[-4:]) / true_activity_concentration
        rc_x.append(rc_x_value)
        rc_x_4_hottest.append(rc_x_4_hottest_value)

    for mask in mask_y:
        # Ensure that mask is a boolean array
        mask = mask.astype(bool)
        # Extract pixel values using the boolean mask
        pixel_values = image_stack[mask]
        rc_y_value = np.mean(pixel_values) / true_activity_concentration
        rc_y_4_hottest_value = np.mean(np.sort(pixel_values)[-4:]) / true_activity_concentration
        rc_y.append(rc_y_value)
        rc_y_4_hottest.append(rc_y_4_hottest_value)

    for mask in mask_z:
        # Ensure that mask is a boolean array
        mask = mask.astype(bool)
        # Extract pixel values using the boolean mask
        pixel_values = image_stack[mask]
        rc_z_value = np.mean(pixel_values) / true_activity_concentration
        rc_z_4_hottest_value = np.mean(np.sort(pixel_values)[-4:]) / true_activity_concentration
        rc_z.append(rc_z_value)
        rc_z_4_hottest.append(rc_z_4_hottest_value)

    # Store original x-tick positions and labels
    original_x_ticks = list(range(len(rc_x)))
    original_x_labels = [f"{i}" for i in original_x_ticks]

    # Interpolate the RC curves
    number_of_points_interpolation = 400
    rc_x = interpolate_lineprofile_cubic(rc_x, num_points=number_of_points_interpolation)
    rc_x_4_hottest = interpolate_lineprofile_cubic(rc_x_4_hottest, num_points=number_of_points_interpolation)
    rc_y = interpolate_lineprofile_cubic(rc_y, num_points=number_of_points_interpolation)
    rc_y_4_hottest = interpolate_lineprofile_cubic(rc_y_4_hottest, num_points=number_of_points_interpolation)
    rc_z = interpolate_lineprofile_cubic(rc_z, num_points=number_of_points_interpolation)
    rc_z_4_hottest = interpolate_lineprofile_cubic(rc_z_4_hottest, num_points=number_of_points_interpolation)

    # Convert voxel indices to mm
    x_mm = np.linspace(0, 17 * pixel_spacing, number_of_points_interpolation)
    
    # Plot the RC curve 
    plt.figure("RC Curves")
    plt.plot(x_mm, rc_x, label='RC Curve x')
    plt.plot(x_mm, rc_y, label='RC Curve y')
    plt.plot(x_mm, rc_z, label='RC Curve z')
    plt.title("RC Curves")
    plt.xlabel("Spherical VOI size [mm]")
    # Set the original x-ticks and labels before we interpolated the RC curves
    #plt.xticks(ticks=np.linspace(0, 399, len(original_x_ticks)), labels=original_x_labels)
    plt.ylabel("Recovery Coefficient")
    plt.legend()
    plt.show()

    # Get the RC values of the 
    # rc_x was in voxel size before we interpolated the RC curve
    # x_artery_1 and so on are in mm size (float number)
    # Therefore, we have to convert the interpolated curve to mm size
    # Interpolate to find the RC values at the given artery sizes in mm
    interpolate_rc_x = interp1d(x_mm, rc_x, kind='cubic')
    interpolate_rc_x_4_hottest = interp1d(x_mm, rc_x_4_hottest, kind='cubic')
    interpolate_rc_y = interp1d(x_mm, rc_y, kind='cubic')
    interpolate_rc_y_4_hottest = interp1d(x_mm, rc_y_4_hottest, kind='cubic')
    interpolate_rc_z = interp1d(x_mm, rc_z, kind='cubic')
    interpolate_rc_z_4_hottest = interp1d(x_mm, rc_z_4_hottest, kind='cubic')
    rc_x_artery = interpolate_rc_x(x_prime)
    rc_x_artery_4_hottest = interpolate_rc_x_4_hottest(x_prime)
    rc_y_artery = interpolate_rc_y(y_prime)
    rc_y_artery_4_hottest = interpolate_rc_y_4_hottest(y_prime)
    rc_z_artery = interpolate_rc_z(z_prime)
    rc_z_artery_4_hottest = interpolate_rc_z_4_hottest(z_prime)
    
    print(f"RC value for x_artery: {rc_x_artery}")
    print(f"RC value for x_artery_4_hottest: {rc_x_artery_4_hottest}")
    print(f"RC value for y_artery: {rc_y_artery}")
    print(f"RC value for y_artery_4_hottest: {rc_y_artery_4_hottest}")
    print(f"RC value for z_artery: {rc_z_artery}")
    print(f"RC value for z_artery_4_hottest: {rc_z_artery_4_hottest}")

    # Mean value of all RCs
    mean_rc = np.mean([rc_x_artery, rc_y_artery, rc_z_artery])
    mean_rc_4_hottest = np.mean([rc_x_artery_4_hottest, rc_y_artery_4_hottest, rc_z_artery_4_hottest])
    print(f"Mean Recovery Coefficient: {mean_rc:.4f}")
    print(f"Mean Recovery Coefficient 4 hottest: {mean_rc_4_hottest:.4f}")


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
        f"rc_curve_calculated_with_cmean_4iterations_{activity_suffix}.csv"
    )

    if quantification_choice == "c_mean":
        preferred_path = os.path.join(
            base_dir,
            f"rc_curve_calculated_with_cmean_4iterations_{activity_suffix}.csv"
        )
    elif quantification_choice == "c_peak":
        preferred_path = os.path.join(
            base_dir,
            f"rc_curve_calculated_with_cpeak_4iterations_{activity_suffix}.csv"
        )
    elif quantification_choice == "c_N":
        n_value = str(n_value or 4)
        preferred_path = os.path.join(
            base_dir,
            f"rc_curve_calculated_with_cN(N={n_value})_4iterations_{activity_suffix}.csv"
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


def show_rc_selection_popup():
    """Display a popup window with the selection dropdowns, artery diameter fields, and embedded plot."""
    global root

    popup = tk.Toplevel(root)
    popup.title("Recovery Coefficient Settings")
    popup.transient(root)
    popup.grab_set()

    activity_var = tk.StringVar(value="Cold background scan")
    quantification_var = tk.StringVar(value="c_peak")
    n_var = tk.StringVar(value="4")
    x_prime_var = tk.StringVar()
    y_prime_var = tk.StringVar()

    tk.Label(popup, text="Activity:").pack(anchor=tk.W, padx=10, pady=(10, 2))
    tk.OptionMenu(popup, activity_var, "Cold background scan", "1:4 activity concentration ratio").pack(anchor=tk.W, padx=10, pady=2)

    tk.Label(popup, text="Quantification method:").pack(anchor=tk.W, padx=10, pady=(10, 2))
    quantification_menu = tk.OptionMenu(popup, quantification_var, "c_peak", "c_mean", "c_N")
    quantification_menu.pack(anchor=tk.W, padx=10, pady=2)

    n_frame = tk.Frame(popup)
    tk.Label(n_frame, text="N:").pack(side=tk.LEFT, padx=(0, 5))
    tk.OptionMenu(n_frame, n_var, *[1, 2, 3, 4, 5, 10, 15, 20, 25, 30, 35, 40]).pack(side=tk.LEFT)

    def update_n_visibility(*args):
        if quantification_var.get() == "c_N":
            n_frame.pack(after=quantification_menu, anchor=tk.W, padx=10, pady=(10, 2))
        else:
            n_frame.pack_forget()

    quantification_var.trace_add("write", update_n_visibility)
    update_n_visibility()

    def show_field_help(title, message):
        messagebox.showinfo(title, message)

    big_diameter_frame = tk.Frame(popup)
    big_diameter_frame.pack(anchor=tk.W, padx=10, pady=(10, 2))
    tk.Label(big_diameter_frame, text="Big artery diameter (mm):").pack(side=tk.LEFT)
    tk.Entry(big_diameter_frame, textvariable=x_prime_var, width=12).pack(side=tk.LEFT, padx=(5, 5))
    tk.Button(
        big_diameter_frame,
        text="?",
        width=2,
        command=lambda: show_field_help(
            "Big artery diameter",
            "Enter the large artery diameter in millimeters. You may use either a dot or a comma as decimal separator."
        ),
    ).pack(side=tk.LEFT)

    small_diameter_frame = tk.Frame(popup)
    small_diameter_frame.pack(anchor=tk.W, padx=10, pady=(10, 2))
    tk.Label(small_diameter_frame, text="Small artery diameter (mm):").pack(side=tk.LEFT)
    tk.Entry(small_diameter_frame, textvariable=y_prime_var, width=12).pack(side=tk.LEFT, padx=(5, 5))
    tk.Button(
        small_diameter_frame,
        text="?",
        width=2,
        command=lambda: show_field_help(
            "Small artery diameter",
            "Enter the small artery diameter in millimeters. You may use either a dot or a comma as decimal separator."
        ),
    ).pack(side=tk.LEFT)

    plot_frame = tk.Frame(popup)
    plot_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def confirm_selection():
        activity_choice = activity_var.get()
        quantification_choice = quantification_var.get()
        n_value = n_var.get()
        x_prime_value = x_prime_var.get().strip()
        y_prime_value = y_prime_var.get().strip()

        if not x_prime_value or not y_prime_value:
            messagebox.showerror("Input Error", "Please enter both artery diameters.")
            return

        try:
            x_prime_number = parse_decimal_input(x_prime_value)
            y_prime_number = parse_decimal_input(y_prime_value)
        except ValueError as exc:
            messagebox.showerror("Input Error", str(exc))
            return

        recovery_coefficient_correction_method_5(
            activity_choice,
            quantification_choice,
            x_prime_number,
            y_prime_number,
            popup=popup,
            plot_frame=plot_frame,
            n_value=n_value,
        )

    button_frame = tk.Frame(popup)
    button_frame.pack(fill=tk.X, padx=10, pady=(0, 10))
    tk.Button(button_frame, text="OK", command=confirm_selection).pack(side=tk.RIGHT, padx=5)
    tk.Button(button_frame, text="Cancel", command=popup.destroy).pack(side=tk.RIGHT)


def recovery_coefficient_correction_method_5(activity_choice=None, quantification_choice=None, x_prime_input=None, y_prime_input=None, popup=None, plot_frame=None, n_value=None):
    """
    Get the interpolated recovery curve from the csv file and check which Recovery Coefficient the iliac artery
    diameter would have.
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

    # Get the iliac artery diameters from the popup input or fallback to defaults
    if x_prime_input is None or y_prime_input is None:
        x_prime = parse_decimal_input(input("\nEnter the big diameter of the artery in mm: "))
        y_prime = parse_decimal_input(input("\nEnter the small diameter of the artery in mm: "))
    else:
        x_prime = parse_decimal_input(x_prime_input)
        y_prime = parse_decimal_input(y_prime_input)

    # Interpolate the RC curve
    interp_func = interp1d(x_data, y_data, kind='cubic', fill_value="extrapolate")

    # Get the RC value for x_prime, y_prime
    rc_x_prime = interp_func(x_prime)
    rc_y_prime = interp_func(y_prime)

    # Calculate the mean RC value
    rc_mean = round(np.mean([rc_x_prime, rc_y_prime]), 2)

    # Find the x-coordinate on the interpolated curve that corresponds to rc_mean
    # Restrict the plotted curve to the physically measured diameter range.
    x_plot = np.linspace(0, 37, 500)
    y_plot = interp_func(x_plot)
    x_interp = x_plot
    y_interp = y_plot
    x_mean = x_interp[np.argmin(np.abs(y_interp - rc_mean))]

    if popup is not None and plot_frame is not None:
        for child in plot_frame.winfo_children():
            child.destroy()

        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.plot(x_plot, y_plot, color="red", linewidth=2, label='Interpolated RC curve')
        ax.scatter(x_data, y_data, color='black', zorder=5, s=20, label='Measured points')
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
        ax.set_xlim([0, 37])
        ax.legend()

        canvas = FigureCanvasTkAgg(fig, master=plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        popup.update_idletasks()
    else:
        plt.figure("RC Curve")
        plt.plot(x_plot, y_plot, color="red", linewidth=2, label='Interpolated RC curve')
        plt.scatter(x_data, y_data, color='black', zorder=5, s=20, label='Measured points')
        plt.scatter([x_prime, y_prime], [rc_x_prime, rc_y_prime], color='red', zorder=5)
        plt.scatter([x_mean], [rc_mean], color='blue', zorder=5, label=f'$rc_{{mean}} = {rc_mean:.2f}$')
        plt.axvline(x=x_prime, color='black', linestyle='--', label=f'x\' = {x_prime} mm')
        plt.axvline(x=y_prime, color='black', linestyle='--', label=f'y\' = {y_prime} mm')
        plt.text(x_prime - 0.5, rc_x_prime + 1.2, f'{rc_x_prime:.2f}', color='red', fontsize=10, ha='right')
        plt.text(y_prime - 0.5, rc_y_prime + 1.2, f'{rc_y_prime:.2f}', color='red', fontsize=10, ha='right')
        plt.text(x_mean - 0.5, rc_mean + 1.2, f'{rc_mean:.2f}', color='blue', fontsize=10, ha='right')
        plt.title("Interpolated Recovery Curve", fontsize=14)
        plt.xlabel("Spherical VOI size [mm]", fontsize=13)
        plt.ylabel("Recovery Coefficient [%]", fontsize=13)
        plt.ylim([0, 140])
        plt.xlim([0, 37])
        plt.legend()

        print(f"RC value for x_prime ({x_prime} mm): {rc_x_prime}")
        print(f"RC value for y_prime ({y_prime} mm): {rc_y_prime}")
        print(f"Mean RC value: {rc_mean}")

        # Show the plot to the user
        plt.show(block=False)


    # Saving the plot
    if flag_save_recovery_plot:
        save_path = './Recovery_Coefficient_Data'
        png_path = os.path.join(save_path, 'PSMA001_without_background_method_5_c_4hottest_RC.png')
        pdf_path = os.path.join(save_path, 'PSMA001_without_background_method_5_c_4hottest_RC.pdf')
        pickle_path = os.path.join(save_path, 'PSMA001_without_background_method_5_c_4hottest_RC.pickle')

        answer = messagebox.askyesno("Plot Saving", f"Do you want to save the plot here:\n{save_path}\nas\n{png_path}?")
        if answer:
            # Save the plot as PNG, PDF, and pickle files
            plt.savefig(png_path)
            plt.savefig(pdf_path)
            with open(pickle_path, 'wb') as f:
                pickle.dump(plt.gcf(), f)

        # Show the plot again to ensure it remains visible
        plt.show()




def interpolate_lineprofile_cubic(profile, num_points=200):
    """
    Interpolates a 1D line profile to have a specified number of points using cubic spline.

    Args:
    profile (np.array): Original line profile (e.g., 35 entries).
    num_points (int): Desired number of points after interpolation.

    Returns:
    np.array: Interpolated line profile with the specified number of points.
    """
    # Original x values (indices)
    x_original = np.linspace(0, len(profile) - 1, len(profile))

    # New x values (interpolated)
    x_new = np.linspace(0, len(profile) - 1, num_points)

    # Cubic interpolation
    cubic_interpolator = interp1d(x_original, profile, kind='cubic')
    profile_interpolated = cubic_interpolator(x_new)
    if False:
        # Plot original and interpolated profiles
        plt.plot(np.linspace(0, 34, len(profile)), profile, 'o', label='Original Profile')
        #plt.plot(np.linspace(0, 34, 200), x_profile_interpolated, '-', label='Linear Interpolation (200 points)')
        plt.plot(np.linspace(0, 34, num_points), profile_interpolated, '--', label='Cubic Interpolation')
        plt.legend()
        plt.title("Original vs Interpolated Profiles")
        plt.xlabel("Index")
        plt.ylabel("Value")
        plt.show()
    return profile_interpolated

def combine_2d_profile(profile_x, profile_y):
    """
    Combines one-dimensional profiles along x and y into a two-dimensional profile.

    Args:
    profile_x (np.array): The 1D profile along the x-axis.
    profile_y (np.array): The 1D profile along the y-axis.

    Returns:
    np.array: A 2D profile array where f(x, y) = f_x(x) * f_y(y).
    """
    # Reshape profiles to broadcast correctly
    profile_x = np.array(profile_x).reshape(1, -1)  # Make it a row vector
    profile_y = np.array(profile_y).reshape(-1, 1)  # Make it a column vector

    # Compute the 2D profile
    profile_2d = profile_y * profile_x  # Broadcasting: each (y, x) is f_y(y) * f_x(x)

    return profile_2d

def combine_3d_profile(profile_x, profile_y, profile_z):
    """
    Combines one-dimensional profiles along x, y, and z into a three-dimensional profile.

    Args:
    profile_x (np.array): The 1D profile along the x-axis.
    profile_y (np.array): The 1D profile along the y-axis.
    profile_z (np.array): The 1D profile along the z-axis.

    Returns:
    np.array: A 3D profile array where f(x, y, z) = f_x(x) * f_y(y) * f_z(z).
    """
    # Reshape profiles to broadcast correctly
    profile_x = np.array(profile_x).reshape(1, 1, -1)  # Make it a row vector
    profile_y = np.array(profile_y).reshape(1, -1, 1)  # Make it a column vector
    profile_z = np.array(profile_z).reshape(-1, 1, 1)  # Make it a column vector

    # Compute the 3D profile
    profile_3d = profile_z * profile_y * profile_x  # Broadcasting: each (z, y, x) is f_z(z) * f_y(y) * f_x(x)

    return profile_3d

def create_cylindrical_mask(center, radius_pixels, height_pixels, shape):
    """
    Create a 3D cylindrical mask.
    
    Parameters:
    center: tuple (z_center, y_center, x_center) 
        - Center of the cylinder in the 3D image (z, y, x coordinates).
    radius_pixels: int
        - Radius of the cylinder in pixels.
    height_pixels: int
        - Number of slices the cylinder covers in the z direction.
    shape: tuple (depth, height, width)
        - Shape of the 3D image stack (z, y, x dimensions).
    
    Returns:
    mask: numpy.ndarray
        - A 3D binary mask with the cylindrical region set to True.
    """
    z_center, y_center, x_center = center
    depth, height, width = shape

    # Create a 3D mask array initialized to False
    mask = np.zeros(shape, dtype=bool)

    # Calculate the range of z slices for the cylinder
    z_start = max(0, int(z_center - height_pixels // 2))
    z_end = min(depth, int(z_center + height_pixels // 2) + 1)

    # Generate a grid for the y and x dimensions
    y, x = np.ogrid[:height, :width]

    # Compute the distance from the center in the yx-plane
    distance = np.sqrt((y - y_center) ** 2 + (x - x_center) ** 2)
    circle_mask = distance <= radius_pixels

    # Apply the circle mask to the appropriate z slices
    for z in range(z_start, z_end):
        mask[z, :, :] = circle_mask

    return mask

def create_2d_spherical_mask(center, radius_pixels, shape):
    """
    Create a 3D spherical mask.
    center: (z_center, y_center, x_center) - Center of the sphere in the 3D image.
    radius_pixels: Radius of the sphere in pixels.
    num_slices: Number of slices the sphere covers.
    shape: Shape of the 3D image stack.
    """
    global current_index
    if len(center) == 2:
        y_center, x_center = center
    elif len(center) == 3:
        z_center, y_center, x_center = center
    else:
        raise ValueError("Center should be a 2D or 3D coordinate")
    
    #z_center += current_index  # Add current_index to z_center
    depth, height, width = shape
    #print(f"Shape of the spherical mask: {shape}")
    #print(f"Center of the sphere: z: {current_index}, y: {y_center}, x: {x_center}")
    #print(f"Radius of the sphere: {radius_pixels}")
    
    y, x = np.ogrid[:height, :width]
    distance = np.sqrt((y - y_center)**2 + (x - x_center)**2)
    #print(f"Distance of the sphere: {distance}")
    mask = distance <= radius_pixels
    return mask

def create_1d_mask(mask_size, profile_shape):
    """
    Creates a 1D mask centered around zero.

    Args:
    mask_size (int): Size of the mask in mm.
    profile_shape (tuple): Size of the 1d profile in mm in which we draw the mask.

    Returns:
    np.array: A 1D boolean array representing the mask.
    """
    mask_size = int(round(mask_size))  # Convert mask_size to an integer by rounding (might sometimes be a float, depending on what the user enters)
    profile_length = profile_shape[0]  # Extract the integer value from the tuple
    mask = np.zeros(profile_length, dtype=bool)
    mask_center = profile_length // 2
    mask_start = max(0, mask_center - mask_size // 2)
    mask_end = min(profile_length, mask_center + mask_size // 2)
    mask[mask_start:mask_end] = True
    return mask
    
def create_2d_oval_mask(mask_shape, profile_shape):
    """
    Creates a 2D oval mask centered around zero.

    Args:
    mask_shape (tuple): Shape of the mask (y_size, x_size) in mm size.
    profile_shape (tuple): Shape of the 2d profile (y_size, x_size) in mm size in which we draw the mask.

    Returns:
    np.array: A 2D boolean array representing the oval mask.
    """
    mask_height, mask_width = mask_shape
    profile_height, profile_width = profile_shape

    # Create coordinate grids for the profile shape
    y = np.linspace(-profile_height / 2, profile_height / 2, profile_height)
    x = np.linspace(-profile_width / 2, profile_width / 2, profile_width)
    y_grid, x_grid = np.meshgrid(y, x, indexing='ij')

    # Calculate the oval equation parameters
    a = mask_width / 2  # Semi-major axis
    b = mask_height / 2  # Semi-minor axis

    # Generate the boolean mask based on the oval equation
    mask = (x_grid / a) ** 2 + (y_grid / b) ** 2 <= 1
    #print(f"Shape of the mask: {mask.shape}")
    return mask

def create_3d_spherical_mask(center, radius_pixels, shape):
    """
    Create a 3D spherical mask.
    center: (z_center, y_center, x_center) - Center of the sphere in the 3D image.
    radius_pixels: Radius of the sphere in pixels.
    num_slices: Number of slices the sphere covers.
    shape: Shape of the 3D image stack.
    """
    global current_index
    z_center, y_center, x_center = center
    #z_center += current_index  # Add current_index (i.e. the current slice) to z_center
    depth, height, width = shape
    #print(f"Shape of the spherical mask: {shape}")
    #print(f"Center of the sphere: z: {z_center}, y: {y_center}, x: {x_center}")
    #print(f"Radius of the sphere: {radius_pixels}")
    
    z, y, x = np.ogrid[:depth, :height, :width]
    distance = np.sqrt((z - z_center)**2 + (y - y_center)**2 + (x - x_center)**2)
    #print(f"Distance of the sphere: {distance}")
    mask = distance <= radius_pixels
    #print(f"Shape of the mask: {mask.shape}")
    return mask

def create_3d_oval_mask(mask_shape, profile_shape):
    """
    Creates a 3D oval mask centered within the boundaries of a given 3D profile shape.

    Args:
    mask_shape (tuple): Dimensions of the oval (z_size, y_size, x_size) in mm size.
    profile_shape (tuple): Dimensions of the 3D profile (z_size, y_size, x_size) in which to draw the mask.

    Returns:
    np.array: A 3D boolean array representing the oval mask with the same shape as the profile.
    """
    mask_depth, mask_height, mask_width = mask_shape
    profile_depth, profile_height, profile_width = profile_shape

    # Create coordinate grids for the profile shape
    z = np.linspace(-profile_depth / 2, profile_depth / 2, profile_depth)
    y = np.linspace(-profile_height / 2, profile_height / 2, profile_height)
    x = np.linspace(-profile_width / 2, profile_width / 2, profile_width)
    z_grid, y_grid, x_grid = np.meshgrid(z, y, x, indexing='ij')

    # Calculate the oval equation parameters
    a = mask_width / 2   # Semi-major axis along x
    b = mask_height / 2  # Semi-minor axis along y
    c = mask_depth / 2   # Semi-axis along z

    # Generate the boolean mask based on the 3D oval equation
    mask = (x_grid / a) ** 2 + (y_grid / b) ** 2 + (z_grid / c) ** 2 <= 1

    return mask

def build_image_stack():
    global dicom_images
    #print(f"Content of dicom_images: {dicom_images}")
    #print(f"Pixel array of the first DICOM image: {dicom_images[0].pixel_array}")
    #print(f"Pixel array of the 50th DICOM image: {dicom_images[49].pixel_array}")
    # Ensure dicom_images is not None and contains elements
    if dicom_images is None or len(dicom_images) == 0:
        raise ValueError("dicom_images is not initialized or empty")

    # Sort DICOM files by their acquisition number or another relevant attribute for correct sequence
    try:
        temp_data = sorted(dicom_images, key=lambda x: int(x.InstanceNumber))
    except AttributeError as e:
        raise ValueError("DICOM images do not have the expected attributes") from e

    # Create a 3D numpy array from the DICOM pixel arrays
    try:
        image_stack = np.stack([ds.pixel_array for ds in temp_data])
    except AttributeError as e:
        raise ValueError("DICOM objects do not have pixel_array attribute") from e

    return image_stack

def create_isocontour_roi(img_array, center, radius, threshold):
    """ Creates a binary mask for the isocontour ROI based on the threshold. """
    if len(center) == 2:
        y_center, x_center = center
    elif len(center) == 3:
        z_center, y_center, x_center = center
    else:
        raise ValueError("Center should be a 2D or 3D coordinate")
    
    mask = np.zeros_like(img_array, dtype=bool)
    # Rows (y coord.)
    for y in range(max(0, int(y_center - radius)), min(img_array.shape[0], int(y_center + radius) + 1)):
        # Columns (x coord.)
        for x in range(max(0, int(x_center - radius)), min(img_array.shape[1], int(x_center + radius) + 1)):
            if (x - x_center) ** 2 + (y - y_center) ** 2 <= radius ** 2:
                if img_array[y, x] >= threshold:
                    mask[y, x] = True
    return mask

def create_isocontour_voi_3d(img_array, center, radius, threshold):
    """ Creates a binary mask for the isocontour ROI based on the threshold in a 3D array. """
    z_center, y_center, x_center = center
    mask = np.zeros_like(img_array, dtype=bool)
    # Slices (z coord.)
    for z in range(max(0, int(z_center - radius)), min(img_array.shape[0], int(z_center + radius) + 1)):
        # Rows (y coord.)
        for y in range(max(0, int(y_center - radius)), min(img_array.shape[1], int(y_center + radius) + 1)):
            # Columns (x coord.)
            for x in range(max(0, int(x_center - radius)), min(img_array.shape[2], int(x_center + radius) + 1)):
                if (z - z_center) ** 2 + (y - y_center) ** 2 + (x - x_center) ** 2 <= radius ** 2:
                    if img_array[z, y, x] >= threshold:
                        mask[z, y, x] = True
    return mask


def process_rois_for_predefined_centers(roi_or_voi = 'voi'):
    global roi_masks, current_index, SUV_max_values
    image_stack = build_image_stack()
    shape = image_stack.shape
    selected_slice = image_stack[current_index]
    recovery_coefficients = []
    sphere_sizes = []
    centers = []

    #print(f"Selected slice: {selected_slice}")
    #print(f"Maximum of selected slice: {np.max(selected_slice)}")
    #print(f"Shape of selected slice: {selected_slice.shape}")

    # This flag is used to decide wether to use the isocontour thresholding or just define the voi size
    # to be the same as the actual sphere size. True: isocontour thresholding, False: define voi size as sphere size
    flag_thresholding = False
    # flag for the spherical RC_mean in all spheres (10 - 37 mm)
    flag_spherical_RC_mean_all_spheres = True
    # flag for the spherical RC_mean in the smallest sphere (10 mm)
    flag_spherical_RC_mean_in_small_sphere = False # To test VOI sizes for the lesion in the prostate (within the smallest sphere, surrounded by hot background)
    # flag for the cylindrical RC_mean in the smallest sphere (10 mm)
    flag_cylindrical_RC_mean_in_small_sphere = False # To test center line VOI for iliac artery
    # flag for the spherical RC_mean in the background
    flag_spherical_RC_mean_in_background = False # To test VOI sizes for the muscle gluteus maximus (background in a PET scan)
    # flag for the cylindrical RC_mean in background but close to hot sphere
    flag_cylindrical_RC_mean_in_background_close_to_hot_sphere = False # To test center line VOI for the muscle gluteus maximus (background in a PET scan)
    # flag for the spherical RC_mean in the background but close to hot sphere
    flag_spherical_RC_mean_in_background_close_to_hot_sphere = False # To test VOI sizes for the muscle gluteus maximus (background in a PET scan)
    # flag to choose which scan, cold background or 1:4 hot cold ratio scan, to use for the recovery coefficient calculation
    flag_cold_background_scan = False # True: cold background scan, False: 1:4 hot cold ratio scan


    # Centers of 6 2D spheres with a 344x344 image size, increasing sphere sizes
    # centers = [(200, 165), (189, 190), (160, 194), (144, 171), (154, 146), (183, 142)]

    if flag_cold_background_scan:
        # Centers for first scan in October. 512x512 image size, increasing sphere sizes.
        centers = [(current_index, 210, 271), (current_index, 218, 229), (current_index, 257, 214), (current_index, 290, 241), (current_index, 283, 282), (current_index, 243, 298)]            
        true_activity_concentration = 28136.08 #Calculated the theoretical activity at scan start (Daniel, 10. Oct. 2024 12:22 pm). Cold Background Scan

    else:
        # Centers for second scan in November. 512x512 image size, increasing sphere sizes.
        centers = [(current_index, 212, 273), (current_index, 218, 230), (current_index, 257, 214), (current_index, 290, 240), (current_index, 284, 281), (current_index, 246, 298)]
        true_activity_concentration = 26166.28 #Calculated the theoretical activity at scan start (Daniel, 05. Nov. 2024 11:36 am). 1:4 Hot Cold Ratio Scan
    
    if flag_cylindrical_RC_mean_in_background_close_to_hot_sphere or flag_spherical_RC_mean_in_background_close_to_hot_sphere:
        centers = [(current_index, 212, 265)]


    if flag_spherical_RC_mean_all_spheres:
        sphere_sizes = [10, 13, 17, 22, 28, 37]  # Diameter in mm
    else:
        sphere_sizes = np.arange(1, 38, 1) # Diameter in mm

    roi_masks = []
    # roi_pixels = []  # Initialize roi_pixels as an empty list
    

    for i, sphere_size  in enumerate(sphere_sizes):
        # Assuming a threshold of 40% of the max value within each sphere's bounding box
        #local_max = np.max(selected_slice[
        #    max(0, center[0] - radius):min(selected_slice.shape[0], center[0] + radius),
        #    max(0, center[1] - radius):min(selected_slice.shape[1], center[1] + radius)
        #])
        #threshold = 0.4 * true_activity_concentration #local_max
        if flag_spherical_RC_mean_all_spheres:
            center = centers[i] # take the center of all spheres
        elif flag_spherical_RC_mean_in_small_sphere or flag_cylindrical_RC_mean_in_small_sphere or flag_cylindrical_RC_mean_in_background_close_to_hot_sphere or flag_spherical_RC_mean_in_background_close_to_hot_sphere:
            center = centers[0] # always take the center of a specifc sphere
        elif flag_spherical_RC_mean_in_background:
            center = (current_index, 280, 180) # center of the background

        if flag_thresholding:
            # Create ROI/VOI by isocontouring
            # Get the threshold to be used as the max value within a 3D spherical mask
            # For this, first calculate the 3D spherical mask
            radius_mm = sphere_size / 2
            # Read in the pixel size of the DICOM image
            pixel_spacing = dicom_images[0][0x0028, 0x0030].value
            radius_pixels = radius_mm / pixel_spacing[0]
            roi_mask_temp = create_3d_spherical_mask(center, radius_pixels, shape)
            threshold = np.max(image_stack[roi_mask_temp]) * 0.41 # to be used for isocontouring
            
            radius = 15  # For isocontouring. Covers even the biggest sphere with a diameter of 18.5 pixels (times approx. 2 mm pixel_spacing = 37 mm sphere)
            # Create masks with already calculated threshold
            if roi_or_voi == 'roi':
                roi_mask_temp = create_isocontour_roi(selected_slice, center, radius, threshold)
            else:
                roi_mask_temp = create_isocontour_voi_3d(image_stack, center, radius, threshold)
            #print(f"VOI {len(roi_masks) + 1} - Threshold: {threshold:.2f}, Max Value: {true_activity_concentration:.2f}, Number of Pixels: {np.sum(roi_mask_temp)}")
        else:
            if flag_cylindrical_RC_mean_in_small_sphere == True or flag_cylindrical_RC_mean_in_background_close_to_hot_sphere == True:
                # Create a cylindrical VOI by defining the size to be the same as the sphere size
                radius_mm = sphere_size / 2
                # Read in the pixel size of the DICOM image
                pixel_spacing = dicom_images[0][0x0028, 0x0030].value
                pixel_spacing_z = dicom_images[0][0x0018, 0x0050].value
                radius_pixels = radius_mm / pixel_spacing[0]
                height_pixels = 5 # 10 slices in z direction # diameter_mm / pixel_spacing_z  # height of the cylinder in pixels
                roi_mask_temp = create_cylindrical_mask(center, radius_pixels, height_pixels, shape)
                print("Created cylindrical VOI")
            else:
                # No cylindrical VOI, spherical VOIs are used here
                # Create ROI/VOI by defining the size to be the same as the sphere size
                if roi_or_voi == 'roi':
                    radius_mm = sphere_size / 2
                    
                    # Read in the pixel size of the DICOM image
                    pixel_spacing = dicom_images[0][0x0028, 0x0030].value
                    radius_pixels = radius_mm / pixel_spacing[0]
                    roi_mask_temp = create_2d_spherical_mask(center, radius_pixels, shape)
                else:
                    radius_mm = sphere_size / 2
                    
                    # Read in the pixel size of the DICOM image
                    pixel_spacing = dicom_images[0][0x0028, 0x0030].value
                    radius_pixels = radius_mm / pixel_spacing[0]
                    roi_mask_temp = create_3d_spherical_mask(center, radius_pixels, shape)
                #print(f"VOI {len(roi_masks) + 1}, Max Value: {true_activity_concentration:.2f}, Number of Pixels: {np.sum(roi_mask_temp)}")
                print("Created spherical VOI")
            print(f"Number of voxels in VOI: {np.sum(roi_mask_temp)}")
        roi_masks.append(roi_mask_temp)
        #print(f"Radius in pixels: ", radius_pixels, " Radius in mm:", radius_mm)
    #print(f"roi_masks: {roi_masks}")
    

    # Initialize an array to store the mean values of the different VOIs
    mean_values = []
    if roi_or_voi == 'voi':
        SUV_max_values = [] # Reset the global SUV_max_values array if called by the VOI function (to avoid appending the SUV_max to the ones from the ROIs)
    # Calculate the mean and max values of the different ROIs/VOIs
    for i, roi_in_roi_masks in enumerate(roi_masks):
        if roi_in_roi_masks.ndim == 3:
            roi_values = np.asarray(image_stack[roi_in_roi_masks], dtype=np.float64)
        else:
            roi_values = np.asarray(selected_slice[roi_in_roi_masks], dtype=np.float64)

        if roi_values.size == 0:
            mean_value = np.nan
            max_value = np.nan
        else:
            mean_value = float(np.mean(roi_values))
            max_value = float(np.max(roi_values))

        num_pixels = np.sum(roi_in_roi_masks)
        mean_values.append(mean_value)
        SUV_max_values.append(max_value)
        print(f"Mean value for VOI {i + 1}: {mean_value:.2f}")
        print(f"SUV_max value for VOI {i + 1}: {max_value:.2f}")
        print(f"Number of pixels in VOI {i + 1}: {num_pixels}")

    # Calculate the recovery coefficient of the different ROIs using the stored mean values
    for i, mean_value in enumerate(mean_values):
        recovery_coefficient = 100.0 * mean_value / true_activity_concentration if np.isfinite(mean_value) else np.nan
        recovery_coefficients.append(recovery_coefficient)
        print(f"Recovery coefficient calculated with mean value for VOI {i + 1}: {recovery_coefficient}%") #:.2f

    recovery_coefficients = []
    for i, max_value in enumerate(SUV_max_values):
        recovery_coefficient = 100.0 * max_value / true_activity_concentration if np.isfinite(max_value) else np.nan
        recovery_coefficients.append(recovery_coefficient)
        print(f"Recovery coefficient calculated with max value for VOI {i + 1}: {recovery_coefficient}%") #:.2f

    #plot_recovery_coefficients(recovery_coefficients, sphere_sizes)

    display_dicom_image(selected_slice, canvas, ax, rois, roi_pixels)

    return roi_masks


def plot_recovery_coefficients(recovery_coefficients=None, sphere_sizes=None):
    global iteration_count
    
    '''
    # Earlier calculated SUV_N values for N = 15 for the different sphere sizes at recon Phantom-01/-02/-03/-......
    # Do not delete or change these values. If you want to update the values, comment the old values out.
    SUV_N_01 = [24112.53, 27057.20, 28927.80, 31733.00, 31394.60, 31100.07]
    SUV_N_02 = [23197.80, 26127.93, 28382.27, 31224.20, 31661.93, 31961.00]
    SUV_N_03 = [22330.27, 25897.73, 27985.33, 30909.07, 31821.67, 32160.80]
    SUV_N_04 = [21833.73, 25974.00, 27838.13, 30907.33, 31895.27, 32314.60]
    SUV_N_05 = [21341.13, 25854.53, 27627.93, 30744.87, 31737.33, 32199.73]
    SUV_N_06 = [20835.33, 25594.93, 27327.27, 30440.73, 31461.13, 31928.67]
    SUV_N_07 = [20438.00, 25366.53, 27110.00, 30185.53, 31237.40, 31706.07]
    SUV_N_08 = [20131.80, 25170.27, 26933.20, 26933.20, 29963.80, 31056.60]
    '''
    '''
    SUV_N = [
        # These are the SUV_N values for my NEMA IQ scan with background activity (ratio 1:4) from the 05.11.2024
        # Used a spherical VOI of the true size of the spheres, no isocontour detection becuase it was delineating pixels that were not part of the spheres
        [11217.52, 18049.38, 24637.45, 27948.10, 29819.10, 32157.55], #NEMA_IQ_01
        [13341.70, 23084.22, 29678.75, 30543.72, 31378.25, 31764.33], #NEMA_IQ_02
        [15063.55, 25432.20, 31010.53, 30502.62, 31531.20, 31496.33], #NEMA_IQ_03
        [16082.25, 26268.30, 30999.67, 30034.17, 31217.08, 31088.40], #NEMA_IQ_04
        [16950.70, 26895.42, 31082.22, 30094.42, 31345.62, 31257.05], #NEMA_IQ_05
        [17579.17, 27225.28, 31013.72, 30144.60, 31482.20, 31500.88], #NEMA_IQ_06
        [17914.97, 27191.67, 30674.42, 29999.25, 31397.58, 31506.95], #NEMA_IQ_07
        [17977.90, 26831.17, 30076.20, 29603.53, 31029.97, 31203.60]  #NEMA_IQ_08
    ]
    '''
    '''
    # SUV_N values for N = 40 for NEMA IQ scan with background activity from the 05.11.2024
    SUV_N = [
        [13341.70, 23084.22, 29678.75, 30543.72, 31378.25, 31764.33], # NEMA_IQ_02
        [13207.15, 22949.40, 29626.25, 30591.67, 31388.78, 31683.80], # NEMA_IQ_02_c
        [15063.55, 25432.20, 31010.53, 30502.62, 31531.20, 31496.33], # NEMA_IQ_03
        [14951.60, 25349.90, 31000.88, 30566.65, 31563.42, 31438.22], # NEMA_IQ_03_c
        [16082.25, 26268.30, 30999.67, 30034.17, 31217.08, 31088.40], # NEMA_IQ_04
        [15977.73, 26192.25, 30982.05, 30077.90, 31234.95, 31012.97], # NEMA_IQ_04_c
    ]
    '''
    #true_activity_concentration = 28136.08 # calculated the activity with the measured injected_activity and the decay constant of F-18 (in Bq) at scan start
    true_activity_concentration = 26166.28 # Calculated the theoretical activity at scan start (Daniel, 05. Nov. 2024 11:36 am) 
    # activity_conc_at_scan_end = 25593.21
    # take the true activtiy concentration as the average of the activity concentration at the start and end of the scan
    # reason: can't decay-correct as usual since it is a static image and not a dynamic one
    # true_activity_conc = ((activity_conc_at_scan_start - activity_conc_at_scan_end) / 2) + activity_conc_at_scan_end
    if recovery_coefficients is None:
        # If no recovery coefficients are provided, calculate them from the SUV_N values
        # Divide all the values of the 8 arrays by true_activity_concentration
        SUV_N = [
                [13341.70, 23084.22, 29678.75, 30543.72, 31378.25, 31764.33], # NEMA_IQ_02
                [12482.75, 21252.53, 28507.85, 31075.72, 31578.72, 32145.90], # NEMA_IQ_02_a
                [11556.73, 18945.58, 26116.03, 30529.75, 31494.72, 32348.22], # NEMA_IQ_02_b
                [15063.55, 25432.20, 31010.53, 30502.62, 31531.20, 31496.33], # NEMA_IQ_03
                [13918.33, 23452.40, 30370.70, 31493.33, 31815.47, 32053.58], # NEMA_IQ_03_a
                [12649.10, 20726.67, 27998.78, 31479.95, 31848.30, 32322.97], # NEMA_IQ_03_b
        ]
        recovery_coefficients = [[100 * value / true_activity_concentration for value in row] for row in SUV_N]
    #legend_entries = ['4i, Gauss 3x3', '4i, Gauss 5x5', '4i, Gauss 7x7']
    legend_entries = ['1 iteration', '2 iterations', '3 iterations', '4 iterations', '5 iterations', '6 iterations', '7 iterations', '8 iterations']
    # Define line styles
    #line_styles = ['-', '--', '-.', '-', '--', '-.', '-', '--', '-.']
    #line_styles = ['-', '--', '-', '--', '-', '--']
    # Define colors
    #colors = ['orange', 'orange', 'orange', 'green', 'green', 'green', 'red', 'red', 'red']
    #colors = ['orange', 'orange', 'green', 'green', 'red', 'red']
    #colors = ['red', 'red', 'red']
    # Increment the iteration counter for the legend of the plot
    
    # No sphere sizes if method is called to plot the RCs with SUV_N values
    if sphere_sizes is None:
        sphere_sizes = [10, 13, 17, 22, 28, 37] # From the NEMA IQ phantom, in [mm]

    # Plot each SUV array against the voi_sizes
    plt.figure('Recovery Coefficients')
    #for recovery_coefficient in recovery_coefficients:
    plt.plot(sphere_sizes, recovery_coefficients, marker='o', label=legend_entries[iteration_count]) # , linestyle=line_styles[i], color=colors[i], 

    # Add labels and legend
    plt.xlabel('Spherical VOI Diameter [mm]')
    plt.ylabel('Recovery Coefficient [%]')
    plt.title('Recovery Coefficients in background close to 10 mm Hot Sphere calculated with c$_{mean}$') #SUV$_{40}$
    plt.legend()
    plt.grid(True)
    plt.xticks(sphere_sizes)  # Set x-ticks to the exact sphere sizes
    plt.ylim(0, 100)

    # Show the plot to the user
    plt.show(block=False)
    iteration_count += 1
    save_path = "C://Users//DANIE//OneDrive//FAU//Master Thesis//Project//Data//Recovery Coefficients"
    png_path = os.path.join(save_path, 'NEMA_IQ_01_08_rc_calculated_with_SUV_mean_and_spherical_VOI_in_hot_background_close_to_10mm_sphere_vs_VOI_sizes.png')
    pdf_path = os.path.join(save_path, 'NEMA_IQ_01_08_rc_calculated_with_SUV_mean_and_spherical_VOI_in_hot_background_close_to_10mm_sphere_vs_VOI_sizes.pdf')
    pickle_path = os.path.join(save_path, 'NEMA_IQ_01_08_rc_calculated_with_SUV_mean_and_spherical_VOI_in_hot_background_close_to_10mm_sphere_vs_VOI_sizes.pickle')
    
    answer = messagebox.askyesno("Plot Saving", f"Do you want to save the plot here:\n{save_path}\nas\n{png_path}?")
    if answer:
        # Save the plot as PNG, PDF, and pickle files
        plt.savefig(png_path)
        plt.savefig(pdf_path)
        with open(pickle_path, 'wb') as f:
            pickle.dump(plt.gcf(), f)

    # Show the plot again to ensure it remains visible
    plt.show() 

    #plt.show()  # Show the plot and block interaction until closed
    #plt.close(fig)  # Ensure the figure is closed after displaying
    
    #plt.draw()  # Update the plot without blocking

def show_plot():
    global loaded_folder_path
    # Path to the pickle file
    parent_directory = os.path.dirname(loaded_folder_path)
    png_path = os.path.join(parent_directory, 'plot.png')
    pickle_path = os.path.join(parent_directory, 'plot.pickle')
    plt.savefig(png_path)
    with open(pickle_path, 'wb') as f:
        pickle.dump(plt.gcf(), f)
    plt.show()

def update_coords(event):
    global coords_label
    if event.inaxes:
        x, y = int(event.xdata), int(event.ydata)
        coords_label.config(text=f"X: {x}, Y: {y}")
    else:
        coords_label.config(text="")

def zoom_in():
    global ax
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    ax.set_xlim([xlim[0]*0.9, xlim[1]*0.9])  # Reducing limits by 10%
    ax.set_ylim([ylim[0]*0.9, ylim[1]*0.9])
    canvas.draw()

def zoom_out():
    global ax
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    ax.set_xlim([xlim[0]*1.1, xlim[1]*1.1])  # Increasing limits by 10%
    ax.set_ylim([ylim[0]*1.1, ylim[1]*1.1])
    canvas.draw()

def on_click(event):
    # Check if the click was on the canvas and the left button was used
    if event.inaxes is not None and event.button == 1:
        # Calculate the new limits around the click point
        ax = event.inaxes
        xdata, ydata = event.xdata, event.ydata
        cur_xlim = ax.get_xlim()
        cur_ylim = ax.get_ylim()
        cur_xrange = (cur_xlim[1] - cur_xlim[0]) * 0.5
        cur_yrange = (cur_ylim[1] - cur_ylim[0]) * 0.5
        new_xlim = [xdata - cur_xrange * 0.5, xdata + cur_xrange * 0.5]
        new_ylim = [ydata - cur_yrange * 0.5, ydata + cur_yrange * 0.5]
        
        ax.set_xlim(new_xlim)
        ax.set_ylim(new_ylim)
        canvas.draw()

def create_gui():
    global root, canvas, ax, slice_slider, roi_entries, threshold_entry, max_pixel_label, coords_label

    # Create main window
    root = tk.Tk()
    root.title("DICOM Viewer with Adjustable ROIs and Threshold")

    # Create a figure and axis for displaying DICOM images
    fig, ax = plt.subplots(figsize=(6, 6))
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)
    canvas.mpl_connect('button_press_event', on_click)  # Connect the click event

    # Add a button to load the DICOM folder
    load_button = tk.Button(root, text="Load Folder", command=load_folder)
    load_button.pack(side=tk.TOP, padx=10, pady=10)
    
    zoom_in_button = tk.Button(root, text="Zoom In", command=zoom_in)
    zoom_in_button.pack(side=tk.LEFT, padx=5, pady=10)

    zoom_out_button = tk.Button(root, text="Zoom Out", command=zoom_out)
    zoom_out_button.pack(side=tk.LEFT, padx=5, pady=10)

    # VOI Processing Button
    process_voi_button = tk.Button(root, text="Isocontour detection", command=process_rois_for_predefined_centers)
    process_voi_button.pack(side=tk.LEFT, padx=20, pady=10)
    
    # Get Image Roughness Plot
    get_image_roughness_button = tk.Button(root, text="Get Image Roughness", command=get_ir_value)
    get_image_roughness_button.pack(side=tk.LEFT, padx=20, pady=10)
    
    # Draw RC Button
    draw_recovery_coefficients_button = tk.Button(root, text="Draw Recovery Coefficients", command=plot_recovery_coefficients)
    draw_recovery_coefficients_button.pack(side=tk.LEFT, padx=25, pady=10)

    # Calculate RC Correction Button
    calculate_rc_correction_button = tk.Button(root, text="Calculate RC Correction", command=show_rc_selection_popup)
    calculate_rc_correction_button.pack(side=tk.TOP, padx=25, pady=10)

    # Show Plot Button
    show_plot_button = tk.Button(root, text="Show Plot", command=show_plot)
    show_plot_button.pack(side=tk.LEFT, padx=25, pady=10)

    # Calculate Noise for different VOI sizes Button
    noise_vs_sphere_size_button = tk.Button(root, text="Calculate Noise", command=noise_vs_sphere_size)
    noise_vs_sphere_size_button.pack(side=tk.LEFT, padx=30, pady=10)

    # Label for displaying the maximum pixel value
    max_pixel_label = tk.Label(root, text="Max Pixel Value: N/A")
    max_pixel_label.pack(side=tk.TOP, pady=10)

    # Add a horizontal scrollbar (slider) to scroll through the slices
    slice_slider = tk.Scale(root, from_=0, to=0, orient=tk.HORIZONTAL,
                            label="Slice", length=400, command=on_slider_change)
    slice_slider.pack(side=tk.TOP, padx=10, pady=10)

    # Add "Previous" and "Next" buttons to scroll through slices
    prev_button = tk.Button(root, text="Previous", command=previous_slice)
    prev_button.pack(side=tk.LEFT, padx=10, pady=10)

    next_button = tk.Button(root, text="Next", command=next_slice)
    next_button.pack(side=tk.LEFT, padx=10, pady=10)

    # Add "Select" button to save the current slice
    select_button = tk.Button(root, text="Select Slice", command=select_slice)
    select_button.pack(side=tk.LEFT, padx=10, pady=10)

    # Add "Calculate SUV_N" button
    suv_n_button = tk.Button(root, text="Calculate SUV_N", command=lambda: calculate_SUV_N())
    suv_n_button.pack(side=tk.TOP, padx=10, pady=10)
 
    # ROI Input panel for 12 ROIs arranged in a 3x4 grid
    roi_panel = tk.Frame(root)
    roi_panel.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=10)
    
    # Initialize the list to store the ROI entries
    roi_entries = []

    # Define default values for the ROI coordinates
    '''
    # For 344x344 image size
    default_values = [
        {'x': 145, 'y': 137}, {'x': 161, 'y': 127}, {'x': 179, 'y': 127}, {'x': 197, 'y': 129},
        {'x': 205, 'y': 145}, {'x': 207, 'y': 176}, {'x': 205, 'y': 204}, {'x': 194, 'y': 219},
        {'x': 177, 'y': 222}, {'x': 141, 'y': 202}, {'x': 160, 'y': 222}, {'x': 132, 'y': 169}
    ]
    '''
    # Default values for 512x512 image size
    default_values = [
        {'x': 258, 'y': 191}, {'x': 285, 'y': 194}, {'x': 308, 'y': 210}, {'x': 338, 'y': 255},
        {'x': 336, 'y': 285}, {'x': 315, 'y': 302}, {'x': 265, 'y': 313}, {'x': 205, 'y': 308},
        {'x': 195, 'y': 228}, {'x': 187, 'y': 282}, {'x': 178, 'y': 255}, {'x': 209, 'y': 205}
    ]
    coords_label = tk.Label(root, text="Move cursor over image")
    coords_label.pack(side=tk.BOTTOM)

    canvas.mpl_connect('motion_notify_event', update_coords)

    # Create the ROI entry fields with default values
    for row in range(3):  # 3 rows
        for col in range(4):  # 4 columns
            roi_frame = tk.Frame(roi_panel)
            roi_frame.grid(row=row, column=col, padx=5, pady=5)
            
            tk.Label(roi_frame, text=f"ROI {row * 4 + col + 1} - X:").pack(side=tk.LEFT)
            x_entry = tk.Entry(roi_frame, width=5)
            x_entry.pack(side=tk.LEFT, padx=5)
            x_entry.insert(0, default_values[row * 4 + col]['x'])  # Insert default x value
            
            tk.Label(roi_frame, text="Y:").pack(side=tk.LEFT)
            y_entry = tk.Entry(roi_frame, width=5)
            y_entry.pack(side=tk.LEFT, padx=5)
            y_entry.insert(0, default_values[row * 4 + col]['y'])  # Insert default y value
            
            roi_entries.append({'x': x_entry, 'y': y_entry})

    # Threshold input field and button
    threshold_label = tk.Label(root, text="Threshold Value:")
    threshold_label.pack(side=tk.TOP, pady=5)
    threshold_entry = tk.Entry(root, width=10)
    threshold_entry.pack(side=tk.TOP, pady=5)
    
    threshold_button = tk.Button(root, text="Apply Threshold", command=apply_threshold)
    threshold_button.pack(side=tk.TOP, padx=10, pady=10)

    # Button to update the ROIs based on input values
    update_rois_button = tk.Button(root, text="Update ROIs", command=draw_rois)
    update_rois_button.pack(side=tk.BOTTOM, padx=10, pady=10)

    # Start the GUI main loop
    root.mainloop()

if __name__ == "__main__":

    # Create and launch the GUI
    create_gui()

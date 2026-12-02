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
import numpy as np
from scipy import ndimage, interpolate
from matplotlib.colors import Normalize
import pickle
import concurrent.futures
from tqdm import tqdm


# Print version numbers
print(f"pydicom version: {pydicom.__version__}")
print(f"tkinter version: {tk.TkVersion}")
#print(f"matplotlib version: {matplotlib.__version__}")
print(f"numpy version: {np.__version__}")
#print(f"scipy version: {scipy.__version__}")
print(f"pickle version: {pickle.format_version}")
#print(f"tqdm version: {tqdm.__version__}")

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
background_mean_values = [] # List to store the background activity conc. according to NEMA standard
fig = None # For line-profile plotting to plot the new line-profile in the same figure
axs = None # For line-profile plotting to plot the new line-profile in the same figure
# Function to load DICOM images from a directory
def load_dicom_images(directory):
    global dicom_images
    dicom_images = []
    for filename in os.listdir(directory):
        filepath = os.path.join(directory, filename)
        try:
            dicom_image = pydicom.dcmread(filepath)
            dicom_images.append(dicom_image)
        except FileNotFoundError:
            print(f"File not found: {filepath}")
        except Exception as e:
            print(f"Error reading {filepath}: {e}")

    dicom_images.sort(key=lambda image: int(image.InstanceNumber))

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
                included_voxels = mask > 0
                # Blend the ROI color with the existing color
                rgb_image[included_voxels] = (
                    (1 - alpha) * rgb_image[included_voxels] + alpha * roi_color
                )
            elif mask.shape == (127, 512, 512):
                # Extract the relevant slice from the 3D mask
                slice_index = current_index  # Assuming current_index is the relevant slice index
                if 0 <= slice_index < mask.shape[0]:
                    included_voxels = mask[slice_index] > 0
                    rgb_image[included_voxels] = (
                        (1 - alpha) * rgb_image[included_voxels] + alpha * roi_color
                    )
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
    global roi_pixels, rois, dicom_images, background_mean_values

    sphere_sizes = [10, 13, 17, 22, 28, 37]  # Sphere sizes in mm
    # Extract slice_thickness using the DICOM tag's hexadecimal code
    slice_thickness = dicom_images[0][0x0018, 0x0050].value
    pixel_spacing = dicom_images[0][0x0028, 0x0030].value
    print(f"Slice thickness: {slice_thickness} mm")
    print(f"Pixel spacing: {pixel_spacing} mm")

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
        # values of the 12 rois per slice with 5 slices. So in the end I want a 60x6 matrix with the average pixel values of each ROI.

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


            
    
    # Print the 60x6 matrix with the average pixel values of the background ROIs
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

    # Save the final average background values in global variable, for later access in the recovery calculation
    background_mean_values = final_mean_values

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
    #save_selected_slice(selected_slice)
    background_variability(current_index)
    process_rois_for_predefined_centers('voi') # initialize the 3D VOI mask
    #process_rois_for_predefined_centers('roi') # initialize the 2D ROI mask
    #suv_peak_with_spherical_voi() # Get the SUV_peak with 2D ROI mask (3D is computationally too expensive)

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

def get_mean_value_fractional_voxels(image_stack, mask):
    """
    Calculate the voxel-weighted mean value within a fractional mask.

    Each mask value represents the fraction of that voxel inside the VOI.
    """
    included_voxels = mask > 0
    if not np.any(included_voxels):
        raise ValueError("The mask does not include any voxels.")

    pixel_values = image_stack[included_voxels]
    voxel_weights = np.asarray(mask[included_voxels], dtype=float)
    return np.average(pixel_values, weights=voxel_weights)

def calculate_SUV_N():
    #process_rois_for_predefined_centers('roi') # initialize the 2D ROI mask
    #suv_peak_values = suv_peak_with_spherical_voi() # Get the SUV_peak with 2D ROI mask (3D is computationally too expensive)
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
            masked_values = image_stack[roi_masks_array[i] > 0]
            if masked_values.size == 0:
                print(f"No masked values found for sphere size {sphere_size} mm.")
                continue
            for N in range(5, 45, 5):  # Loop over N values from 5 to 40 in increments of 5
                if masked_values.size < N:
                    print(f"Not enough values for N={N} for sphere size {sphere_size} mm.")
                    results[sphere_size].append(np.nan)
                    continue
                top_N_values = np.partition(masked_values, -N)[-N:]
                mean_top_N = np.mean(top_N_values)
                results[sphere_size].append(mean_top_N)
                print(f"SUV_{N} for sphere size {sphere_size} mm: {mean_top_N:.2f} Bq/mL")

        # Update plot
        load_more_data = plot_SUV_N(sphere_sizes, results) #, suv_peak_values)
        if not load_more_data:
            break
        # More data to plot
        iteration_count += 1
        
        if False:
            # Plot for RC vs sphere size for different recons
            # Extract the top N pixel values where roi_masks is True
            masked_values = image_stack[roi_masks_array]
            top_N_values = np.partition(masked_values, -N)[-N:]
            mean_top_N = np.mean(top_N_values)
            results.append(mean_top_N)
        
            # Update plot
            plt.figure('SUV${_N}$ Plot')
            plt.plot(sphere_sizes[:len(results)], results, marker='o', label=f'Iteration: {iteration_count + 1}')
            plt.xlabel('Sphere Size [mm]')
            plt.ylabel('SUV${_N}$ [Bq/mL]')
            plt.title('SUV${_N}$ vs Sphere Size')
            plt.legend()
            plt.grid(True)
        
        # Ask user to load more data or not
        if False:
            answer = messagebox.askyesno("Load More Data", "Do you want to load more data?")
            if not answer:
                parent_directory = os.path.dirname(loaded_folder_path)
                png_path = os.path.join(parent_directory, 'SUV_N_plot.png')
                pickle_path = os.path.join(parent_directory, 'SUV_N_plot.pickle')
                plt.savefig(png_path)
                with open(pickle_path, 'wb') as f:
                    pickle.dump(plt.gcf(), f)
                plt.show()
                break
        
        

def plot_SUV_N(sphere_sizes, results, suv_peak_values):
    global SUV_max_values, loaded_folder_path

    # Takes the first 6 values (i.e. the SUV_peak of the 6 spheres)
    suv_peak_values = [details['max_mean'] for details in suv_peak_values.values()][:6] 
    
    # Add SUV_max_values to the beginning of the results for each sphere size
    for i, sphere_size in enumerate(sphere_sizes):
        results[sphere_size].insert(0, SUV_max_values[i])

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
    result = {'sphere_index': z, 'mean_value': 0, 'position': None}
    index = (current_index, y, x)
    if can_place_sphere(index, radius_pixels, image_stack.shape):
        mask = create_3d_spherical_mask_partial_voxels(index, radius_pixels, image_stack.shape)
        mean_value = get_mean_value_fractional_voxels(image_stack, mask)
        result['mean_value'] = mean_value
        result['position'] = (y, x)
    return result

def process_suv_peak_3D(args, radius_pixels, image_stack):
    sphere_index, z, y, x = args
    result = {'sphere_index': sphere_index, 'mean_value': 0, 'position': None}
    index = (z, y, x)
    if can_place_sphere(index, radius_pixels, image_stack.shape):
        mask = create_3d_spherical_mask_partial_voxels(index, radius_pixels, image_stack.shape)
        mean_value = get_mean_value_fractional_voxels(image_stack, mask)
        result['mean_value'] = mean_value
        result['position'] = (z, y, x)
    return result

def suv_peak_with_spherical_voi():
    global current_index, dicom_images, roi_masks, loaded_folder_path

    flag_cold_background = True  # Set to True if the background is cold (10.10. scan), False if the background is warm (05.11. scan)
    
    radius_mm = 3.908  # Sphere radius in mm for a 0.25 mL 3D sphere
    
    if False:
        radius_mm = 6.204  # Sphere radius in mm for a 1 mL 3D sphere
        radius_mm = 5.636  # Sphere radius in mm for a 0.75 mL 3D sphere
        radius_mm = 4.924  # Sphere radius in mm for a 0.5 mL 3D sphere
        radius_mm = 3.628  # Sphere radius in mm for a 0.2 mL 3D sphere
        radius_mm = 3.296  # Sphere radius in mm for a 0.15 mL 3D sphere
        radius_mm = 2.880  # Sphere radius in mm for a 0.1 mL 3D sphere
        radius_mm = 2.285  # Sphere radius in mm for a 0.05 mL 3D sphere
        radius_mm = 1.814  # Sphere radius in mm for a 0.025 mL 3D sphere
        radius_mm = 1.440  # Sphere radius in mm for a 0.0125 mL 3D sphere

    dicom_image = dicom_images[current_index]
    
    # Read in the pixel size of the DICOM image
    pixel_spacing = dicom_image[0x0028, 0x0030].value
    # Extract slice_thickness using the DICOM tag's hexadecimal code
    slice_thickness = dicom_image[0x0018, 0x0050].value
    # Calculate the radius in pixels (assuming isotropic pixels)
    radius_pixels = radius_mm / pixel_spacing[0]   
    # Determine the number of slices the sphere covers
    num_slices = int(np.ceil(2 * radius_mm / slice_thickness))
    
    print(f"Number of pixels equalling radius of {radius_mm} mm sphere: {radius_pixels:.2f}, Number of slices the sphere covers: {num_slices}")

    image_stack = build_image_stack()
    
    # Convert roi_masks to a NumPy array
    roi_masks_array = np.array(roi_masks)

    if roi_masks_array.ndim == 4:
        # This means that the peak value is determined over the whole physical 3D spheres, not just in the center 2D plane of the physical spheres 
        # The first dimension of roi_masks_array corresponds to the sphere index (0 to 5), and the next three dimensions correspond to the 3D image stack.
        if roi_masks_array.shape[1:] != image_stack.shape:
            raise ValueError(
                "The spatial dimensions of roi_masks must match image_stack."
            )
        valid_indices = [
            (sphere_index, z, y, x)
            for sphere_index, z, y, x in np.argwhere(roi_masks_array)
            if 0 <= sphere_index < 6
        ]
    elif roi_masks_array.ndim == 3:
        # This means that the peak value is determined in the center 2D plane of the physical spheres
        # The first dimension of roi_masks_array corresponds to the sphere index (0 to 5), and the next two dimensions correspond to the 2D image slice (in x and y).
        # the z values are equal to the sphere 0, sphere 1, ..., sphere 5
        # valid_indices contains then all y and x values where roi_masks was true for z=sphere 0, sphere 1, ..., sphere 5
        if roi_masks_array.shape[1:] != image_stack.shape[1:]:
            raise ValueError(
                "The spatial dimensions of roi_masks must match image_stack."
            )
        valid_indices = [
            (sphere_index, y, x)
            for sphere_index, y, x in np.argwhere(roi_masks_array)
            if 0 <= sphere_index < 6
        ]
    else:
        raise ValueError(
            f"Expected roi_masks to have 3 or 4 dimensions; got {roi_masks_array.ndim}."
        )

    print(f"Shape of image stack: {image_stack.shape}")
    print(f"roi_masks shape: {roi_masks_array.shape}")
    #print(f"roi_masks content: {roi_masks_array}")

    # Initialize `max_values_per_slice` as a dictionary
    max_values_per_slice = {sphere_index: {'max_mean': 0, 'details': []} for sphere_index in range(6)}
    
    print("roi_masks_array shape:", roi_masks_array.shape)

    # Convert valid_indices to a NumPy array to get the shape
    valid_indices_array = np.array(valid_indices)
    print(f"Shape of valid_indices: {valid_indices_array.shape}")

    with concurrent.futures.ThreadPoolExecutor() as executor:
        if roi_masks_array.ndim == 4:
            futures = {
                executor.submit(
                    process_suv_peak_3D, indices, radius_pixels, image_stack
                ): indices
                for indices in valid_indices
            }
        else:
            futures = {
                executor.submit(
                    process_suv_peak, indices, radius_pixels, image_stack
                ): indices
                for indices in valid_indices
            }

        for future in tqdm(
            concurrent.futures.as_completed(futures),
            total=len(futures),
            desc="Processing SUV_peak",
        ):
            result = future.result()
            sphere_result = result['sphere_index']
            mean_value = result['mean_value']
            if mean_value > max_values_per_slice[sphere_result]['max_mean']:
                max_values_per_slice[sphere_result]['max_mean'] = mean_value

    if False:
        # Print results for each slice
        for z, details in max_values_per_slice.items():
            print(f"SUV_peak in sphere {z}:")
            for detail in details:
                print(f"  Mean value: {detail['mean_value']} at position {detail['position']}")

    # Extract the 6 max_mean values for z=63
    if False:
        if 63 in max_values_per_slice:
            suv_peak_values = np.array([detail['mean_value'] for detail in max_values_per_slice[63]])
            print(f"SUV_peak values for z=63: {suv_peak_values}")
        else:
            suv_peak_values = np.array([])
            print("No results for z=63")

    # Plot the SUV_peak against the sphere size
    suv_peak_values = [details['max_mean'] for details in max_values_per_slice.values()][:6] # takes the first 6 values (i.e. the SUV_peak of the 6 spheres)
    #sphere_sizes = [10, 13, 17, 22, 28, 37]
    
    if flag_cold_background:
        true_activity_concentration = 28136.08 # calculated the activity with the measured injected_activity and the decay constant of F-18 (in Bq)
        background_activity_concentration = 0.00 #Bq/mL, scan on the 10.10.2024
        measured_background = [8.562613, 9.825362, 10.876696, 11.470985, 12.027814, 14.971007] #Bq/mL, scan on the 10.10.2024
    else:
        #true_activity_concentration = 26166.28 # Calculated the theoretical activity at scan start [Bq/mL] (Daniel, 05. Nov. 2024 11:36 am)
        background_activity_concentration = 6300.00 #Bq/mL, scan on the 05.11.2024
        measured_background = [4957.60, 4987.05, 5025.63, 5077.98, 5120.96, 5151.46] #Bq/mL, scan on the 05.11.2024. Measured with c_mean as quantification method as stated in NEMA NU 2-2007

    # Convert suv_peak_values to a NumPy array
    suv_peak_values_array = np.array(suv_peak_values)
    print(f"SUV_peak values: {suv_peak_values_array}")
    
    # Calculate the recovery coefficients, with background correction:
    recovery_coefficients_subtracted = (100 * suv_peak_values_array - measured_background) / (true_activity_concentration - background_activity_concentration)
    
    # Without background correction:
    recovery_coefficients_not_subtracted = 100 * suv_peak_values_array / true_activity_concentration
    print(f"Recovery coefficients calculated without background correction: {recovery_coefficients_not_subtracted}")
    print(f"Recovery coefficients calculated with background correction: {recovery_coefficients_subtracted}")

    plot_suv_peak_against_sphere_size(recovery_coefficients_not_subtracted)
    return max_values_per_slice

def plot_suv_peak_against_sphere_size(recovery_coefficients):
    global current_index, loaded_folder_path, iteration_count

    FLAG_SAVE_PLOT = False
    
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
    plt.plot(sphere_sizes, recovery_coefficients, marker='o') #, linestyle=line_styles[iteration_count - 1], color=colors[iteration_count - 1])
    plt.xlabel('Sphere Sizes [mm]')
    plt.ylabel('Recovery Coefficient [%]')
    plt.title('Recovery Coefficients Calculated with SUV$_{peak}$')
    plt.legend(legend_entries[0:iteration_count])#, title=f'Number of iterations i: ')
    plt.ylim(30, 110)
    plt.grid(True)
    plt.xticks(sphere_sizes)
    #plt.legend(recon_names, title=f'Number of iterations: ')
    plt.draw()

    # Show the plot to the user
    plt.show(block=False)

    if FLAG_SAVE_PLOT:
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
            if can_place_sphere(index, radius_pixels, image_stack.shape):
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

def can_place_sphere(center, radius_pixels, image_shape):
    """
    Check whether a sphere's center and XY extent fit within the image.
    center: (z_center, y_center, x_center) - Center in the 3D image.
    radius_pixels: Radius of the sphere in pixels.
    image_shape: Shape of the 3D image stack.
    """
    if len(center) != 3 or len(image_shape) != 3:
        raise ValueError("center and image_shape must both have three dimensions.")

    _, height, width = image_shape
    _, y_center, x_center = center
    return (
        y_center - radius_pixels >= 0
        and y_center + radius_pixels < height
        and x_center - radius_pixels >= 0
        and x_center + radius_pixels < width
    )

def noise_vs_sphere_size():
    global dicom_images, roi_masks, fig, axs
    # Shape of the 3D image stack
    image_stack = build_image_stack()
    shape = image_stack.shape

    # If this flag is true we use the same center for all spheres and increase the
    # sphere size continuously (1 to 38 mm)
    flag_continuous_sphere_sizes = False
    flag_spherical_RC_mean_in_background_close_to_hot_sphere = False
    flag_cylindrical_RC_mean_in_background_close_to_hot_sphere = False
    # Flag that turns the spherical VOIs to cylindrical VOIs (centerline approach for iliac artery)
    flag_cylindrical_VOI = False
    # Center of smallest 3D sphere with a 512x512 image size
    #center = (0, 209, 270) # for the z value, the method create_3d_spherical_mask is adjusted to add the current_index (i.e. the slice number)
    #center = (0, 242, 298) # biggest sphere center position
    # Centers of 6 3D spheres with a 512x512 image size, increasing sphere sizes. For the first NEMA IQ scan from the 10.10.2024
    #centers = [(0, 212, 272), (0, 217, 228), (0, 257, 214), (0, 287, 242), (0, 280, 282), (0, 242, 298)]
    
    # Centers of 6 3D spheres with a 512x512 image size, increasing sphere sizes. For the second NEMA IQ scan from the 05.11.2024
    if flag_continuous_sphere_sizes or flag_cylindrical_VOI:
        #centers = [(current_index, 280, 180)] # center in background
        #centers = [(current_index, 212, 273)] # center of smallest sphere for second NEMA scan November 2024
        centers = [(current_index, 210, 271)] # center of smallest sphere with first NEMA scan 10.10.2024
    elif flag_spherical_RC_mean_in_background_close_to_hot_sphere or flag_cylindrical_RC_mean_in_background_close_to_hot_sphere:
        centers = [(current_index, 212, 265)]
    else:
        # NEMA IQ phantom centers for second scan from the 05.11.2024
        centers = [(current_index, 212, 273), (current_index, 218, 230), (current_index, 257, 214), (current_index, 290, 240), (current_index, 284, 281), (current_index, 245, 298)]
        
        # NEMA IQ phantom centers for first scan from the 10.10.2024
        #centers = [(current_index, 210, 271), (current_index, 218, 228), (current_index, 257, 214), (current_index, 289, 241), (current_index, 282, 282), (current_index, 242, 297)]            
    
    # Centers of 6 3D spheres with a 344x344 image size, increasing sphere sizes
    # centers = [(0, 142, 183), (0, 146, 154), (0, 172, 144), (0, 194, 161), (0, 190, 189), (0, 165, 200)] 
    
    ###################### Line-Profiles ######################
    # Check if figure for line profiles already exists
    #if fig is None:
    #    fig, axs = plot_line_profiles(image_stack, centers)
    #else:
        #if figure already exists, plot the new line-profiles over the existing ones
    #    fig, axs = plot_line_profiles(image_stack, centers, fig, axs)
    
    
    # VOI radius in pixels for plot_mean_vs_sphere_size()
    #voi_sizes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13] # intentionally goes over the borders of the actual sphere size to see how the noise and mean behave over the sphere size border
    
    if flag_continuous_sphere_sizes or flag_cylindrical_VOI or flag_spherical_RC_mean_in_background_close_to_hot_sphere or flag_cylindrical_RC_mean_in_background_close_to_hot_sphere:
        sphere_sizes = np.arange(1, 38, 1) # in mm
    else:
        sphere_sizes = [10, 13, 17, 22, 28, 37]  # in mm
    
    masks = []
    ir_values = [] # image roughness values (i.e. the noise)
    
    for i, sphere_size  in enumerate(sphere_sizes):
    #for center, sphere_radius in zip(centers, sphere_sizes):
        if flag_continuous_sphere_sizes or flag_cylindrical_VOI or flag_spherical_RC_mean_in_background_close_to_hot_sphere or flag_cylindrical_RC_mean_in_background_close_to_hot_sphere:
            center = centers[0] # Center of the smallest sphere (10 mm)
        else:
            center = centers[i]
        radius_mm = sphere_size / 2
        # Read in the pixel size of the DICOM image
        pixel_spacing = dicom_images[0][0x0028, 0x0030].value
        radius_pixels = radius_mm / pixel_spacing[0]
        
        if flag_cylindrical_VOI or flag_cylindrical_RC_mean_in_background_close_to_hot_sphere:
            height_pixels = 5 # 5 slices in z-direction, approx. equalling 10 mm
            mask = create_cylindrical_mask(center, radius_pixels, height_pixels, shape)
        else:
            mask = create_3d_spherical_mask(center, radius_pixels, shape)
        masks.append(mask)
    
    roi_masks = masks # Save the 3D masks in global roi_masks to display them later on
    
    ir_values = get_ir_value(masks, sphere_sizes) 
    #std_values = get_std_values(image_stack, masks, sphere_sizes) #If get_ir_value is commented out: include iteration_count += 1 in get_std_values
    
    #print(f"IR values: {ir_values}")
    
    #true_activity_concentration = 28136.08 # calculated the activity with the measured injected_activity and the decay constant of F-18 (in Bq)
    true_activity_concentration = 26166.28 # [Bq/mL]. Scan from the 05.11.2024, scan start: 11:36:57 am

    # take the true activtiy concentration as the average of the activity concentration at the start and end of the scan
    # reason: can't decay-correct as usual since it is a static image and not a dynamic one
    #true_activity_conc = ((activity_conc_at_scan_start - activity_conc_at_scan_end) / 2) + activity_conc_at_scan_end
    print(f"True activity concentration: {true_activity_concentration:.2f} Bq/mL")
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
    legend_entries = ['1i', '2i', '3i', '4i', '5i', '6i', '7i', '8i']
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
    plt.title('Image Roughness vs Sphere Size')
    plt.legend(legend_entries[0:iteration_count], title="Number of\niterations i:")#, title=f'Number of iterations i: ')
    plt.ylim(0, 1)
    plt.grid(True)
    plt.xticks(sphere_sizes)
    #plt.legend(recon_names, title=f'Number of iterations: ')
    #plt.draw()

    # Show the plot to the user
    plt.show(block=False)

    save_path = "C://Users//DANIE//OneDrive//FAU//Master Thesis//Project//Data//Image Roughness"
    png_path = os.path.join(save_path, 'NEMA_IQ_01_08_1_to_4_activity_ratio_Image_Roughness_with_c_mean_vs_sphere_size.png')
    pdf_path = os.path.join(save_path, 'NEMA_IQ_01_08_1_to_4_activity_ratio_Image_Roughness_with_c_mean_vs_sphere_size.pdf')
    pickle_path = os.path.join(save_path, 'NEMA_IQ_01_08_1_to_4_activity_ratio_Image_Roughness_with_c_mean_vs_sphere_size.pickle')
        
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


def plot_line_profiles(image_stack, centers, fig=None, axs=None):
    """
    Extracts and plots line profiles through the centers of spheres in z, y, and x directions.

    Args:
    image_stack (np.array): The 3D DICOM image stack.
    centers (list): List of tuples containing the centers of spheres.
    pixel_spacing (float): Pixel spacing to convert indices to mm.
    """
    global dicom_images, loaded_folder_path, iteration_count
    iteration_count += 1
    colors = ['tab:blue', 'tab:red', 'tab:gray']

    # If no figure/axes are passed in, create a new one
    if fig is None or axs is None:
        # 3 rows (X, Y, Z) and len(centers) columns
        fig, axs = plt.subplots(3, len(centers), figsize=(15, 10))

    pixel_spacing = dicom_images[0][0x0028, 0x0030].value
    slice_thickness = dicom_images[0][0x0018, 0x0050].value
    sphere_sizes = [10, 13, 17, 22, 28, 37]
    mm_limit = 25 # plot ±25 mm around the center

    # User enters two x and y values to get the line profile
    # The line profiles of the respective sphere(s) are then chosen
    # and sent to the method recovery_coefficient_correction()
    #plt.figure(f'Line-profiles over Sphere Sizes')
    for i, center in enumerate(centers):
        z_center, y_center, x_center = center

        # Add current_index (i.e. currently selected slice) to z_center
        #z_center += current_index

        # Calculate index offsets for ±25 mm
        offset_z = int(mm_limit / slice_thickness)
        offset_y = int(mm_limit / pixel_spacing[1])
        offset_x = int(mm_limit / pixel_spacing[0])

        # Ensure boundaries are within the image dimensions
        z_indices = np.arange(max(0, z_center - offset_z), min(image_stack.shape[0], z_center + offset_z + 1))
        y_indices = np.arange(max(0, y_center - offset_y), min(image_stack.shape[1], y_center + offset_y + 1))
        x_indices = np.arange(max(0, x_center - offset_x), min(image_stack.shape[2], x_center + offset_x + 1))

        # Extract profiles in z, y, and x directions
        profile_z = image_stack[z_indices, y_center, x_center]

        if False:
            profile_y = image_stack[z_center, y_indices, x_center]
            profile_x = image_stack[z_center, y_center, x_indices]
        
        # Extract 9 profiles around the center for y-direction
        neighboring_profiles_y = []
        for dz in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                neighbor_z = np.clip(z_center + dz, 0, image_stack.shape[0] - 1)
                neighbor_x = np.clip(x_center + dx, 0, image_stack.shape[2] - 1)
                profile = image_stack[neighbor_z, y_indices, neighbor_x]
                neighboring_profiles_y.append(profile)

        # Select the y-profile with the highest summed value
        summed_values_y = [np.sum(profile) for profile in neighboring_profiles_y]
        print(f"Selected y-profile: {np.argmax(summed_values_y)}")
        profile_y = neighboring_profiles_y[np.argmax(summed_values_y)]

        # Extract 9 profiles around the center for x-direction
        neighboring_profiles_x = []
        for dz in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                neighbor_z = np.clip(z_center + dz, 0, image_stack.shape[0] - 1)
                neighbor_y = np.clip(y_center + dy, 0, image_stack.shape[2] - 1)
                profile = image_stack[neighbor_z, neighbor_y, x_indices]
                neighboring_profiles_x.append(profile)

        # Select the x-profile with the highest summed value
        summed_values_x = [np.sum(profile) for profile in neighboring_profiles_x]
        print(f"Selected x-profile: {np.argmax(summed_values_x)}")
        profile_x = neighboring_profiles_x[np.argmax(summed_values_x)]

        # Calculate distances in mm
        z_distances = (z_indices - z_center) * slice_thickness
        y_distances = (y_indices - y_center) * pixel_spacing[1]
        x_distances = (x_indices - x_center) * pixel_spacing[0]

        #recovery_coefficient_correction(profile_x, profile_y, profile_z, x_distances, y_distances, z_distances)

        # Plotting
        axs[0, i].plot(x_distances, profile_x, color=colors[iteration_count - 1])
        axs[0, i].set_title(f'X Profile - {sphere_sizes[i]} mm Sphere')
        axs[0, i].set_xlabel('Distance [mm]')
        axs[0, i].set_ylabel('Signal Intensity [Bq/mL]')
        axs[0, i].set_ylim(0, 34000)  # Limit y-axis

        axs[1, i].plot(y_distances, profile_y, color=colors[iteration_count - 1])
        axs[1, i].set_title(f'Y Profile - {sphere_sizes[i]} mm Sphere')
        axs[1, i].set_xlabel('Distance [mm]')
        axs[1, i].set_ylabel('Signal Intensity [Bq/mL]')
        axs[1, i].set_ylim(0, 34000)

        axs[2, i].plot(z_distances, profile_z, color=colors[iteration_count - 1])
        axs[2, i].set_title(f'Z Profile - {sphere_sizes[i]} mm Sphere')
        axs[2, i].set_xlabel('Distance [mm]')
        axs[2, i].set_ylabel('Signal Intensity [Bq/mL]')
        axs[2, i].set_ylim(0, 34000)
        
    plt.tight_layout()
    # Toggle full screen mode
    #manager = plt.get_current_fig_manager()
    #manager.full_screen_toggle()
    if False:
        # Save the plot as PDF, PNG, and pickle file in the parent directory of loaded_folder_path
        parent_directory = os.path.dirname(loaded_folder_path)
        pdf_path = os.path.join(parent_directory, 'signal_intensity_line_profiles.pdf')
        png_path = os.path.join(parent_directory, 'signal_intensity_line_profiles.png')
        pickle_path = os.path.join(parent_directory, 'signal_intensity_line_profiles.pickle')

        plt.savefig(pdf_path)
        plt.savefig(png_path)
        with open(pickle_path, 'wb') as f:
            pickle.dump(fig, f)

    #plt.draw()

    # Show the plot to the user
    plt.show(block=False)

    save_path = "C://Users//DANIE//OneDrive//FAU//Master Thesis//Project//Data//Line Profiles"
    png_path = os.path.join(save_path,    'Lineprofile_NEMA_IQ_01_04_08_cold_background.png')
    pdf_path = os.path.join(save_path,    'Lineprofile_NEMA_IQ_01_04_08_cold_background.pdf')
    pickle_path = os.path.join(save_path, 'Lineprofile_NEMA_IQ_01_04_08_cold_background.pickle')
    answer = messagebox.askyesno("Plot Saving", f"Do you want to save the plot here:\n{save_path}\nas:\n{png_path}?")
    if answer: 
        # Save the plot as PNG, PDF, and pickle files        
        plt.savefig(png_path)
        plt.savefig(pdf_path)
        with open(pickle_path, 'wb') as f:
            pickle.dump(plt.gcf(), f)

    # Return the figure and axes so we can re-use them
    return fig, axs

def recovery_coefficient_correction(profile_x, profile_y, profile_z, x_artery, y_artery, z_artery):
    """
    Apply the recovery coefficient correction to the line profiles.
    profile_x: Line profile in the x-direction.
    profile_y: Line profile in the y-direction.
    profile_z: Line profile in the z-direction.
    x_distances: Distances in the x-direction.
    y_distances: Distances in the y-direction.
    z_distances: Distances in the z-direction.
    """
    
    # Combine the 1D profiles into 2D and 3D profiles
    profile_2d = combine_2d_profile(profile_x, profile_y)
    profile_3d = combine_3d_profile(profile_x, profile_y, profile_z)

    # Create a ROI/VOI mask with the x, y, and z values of the artery
    artery_mask_2d = create_2d_spherical_mask((y_artery, x_artery), 2, profile_2d.shape)
    artery_mask_3d = create_3d_spherical_mask((z_artery, y_artery, x_artery), 2, profile_3d.shape)
    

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
    # Control dimensions of the image stack shape
    print(shape)

    depth, height, width = shape
    #print(f"Shape of the spherical mask: {shape}")
    #print(f"Center of the sphere: z: {current_index}, y: {y_center}, x: {x_center}")
    #print(f"Radius of the sphere: {radius_pixels}")
    
    y, x = np.ogrid[:height, :width]
    distance = np.sqrt((y - y_center)**2 + (x - x_center)**2)
    #print(f"Distance of the sphere: {distance}")
    mask = distance <= radius_pixels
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


def create_3d_spherical_mask_partial_voxels(
    center, radius_pixels, shape, samples_per_axis=8
):
    """
    Create a 3D sphere mask with fractional voxel weights.

    Each voxel's value estimates the fraction of its volume inside the sphere
    by sampling subvoxel centers. This assumes isotropic voxels, as does
    create_3d_spherical_mask.
    """
    if len(center) != 3:
        raise ValueError("Center should be a 3D coordinate")
    if len(shape) != 3:
        raise ValueError("Shape should have three dimensions")
    if not np.all(np.isfinite(center)):
        raise ValueError("Center coordinates should be finite")
    if not isinstance(samples_per_axis, (int, np.integer)) or isinstance(
        samples_per_axis, (bool, np.bool_)
    ) or samples_per_axis < 1:
        raise ValueError("samples_per_axis should be a positive integer")
    if not np.isfinite(radius_pixels) or radius_pixels < 0:
        raise ValueError("radius_pixels should be a finite, non-negative number")

    z_center, y_center, x_center = center
    depth, height, width = shape
    mask = np.zeros(shape, dtype=float)

    bounds = []
    for coordinate, size in zip(
        (z_center, y_center, x_center), (depth, height, width)
    ):
        start = max(0, int(np.floor(coordinate - radius_pixels - 0.5)))
        stop = min(size, int(np.ceil(coordinate + radius_pixels + 0.5)) + 1)
        bounds.append((start, stop))

    (z_start, z_stop), (y_start, y_stop), (x_start, x_stop) = bounds
    if z_start >= z_stop or y_start >= y_stop or x_start >= x_stop:
        return mask

    z = np.arange(z_start, z_stop) - z_center
    y = np.arange(y_start, y_stop) - y_center
    x = np.arange(x_start, x_stop) - x_center
    voxel_fractions = np.zeros((len(z), len(y), len(x)), dtype=float)
    offsets = (np.arange(samples_per_axis) + 0.5) / samples_per_axis - 0.5
    radius_squared = radius_pixels ** 2

    for z_offset in offsets:
        z_distance_squared = (z + z_offset)[:, None, None] ** 2
        for y_offset in offsets:
            yz_distance_squared = z_distance_squared + (
                y + y_offset
            )[None, :, None] ** 2
            for x_offset in offsets:
                distance_squared = yz_distance_squared + (
                    x + x_offset
                )[None, None, :] ** 2
                voxel_fractions += distance_squared <= radius_squared

    voxel_fractions /= samples_per_axis ** 3
    mask[z_start:z_stop, y_start:y_stop, x_start:x_stop] = voxel_fractions
    partial_voxel_count = np.count_nonzero((mask > 0) & (mask < 1))
    #print(f"Number of partially included voxels in the mask: {partial_voxel_count}")
    #print(f"Total voxel-equivalent volume of the mask: {np.sum(mask):.3f}")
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
    global roi_masks, current_index, SUV_max_values, background_mean_values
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
    # flag for choosing between hot and cold background scan
    flag_cold_background = True # True: cold background scan from 10.10.2024, False: 1:4 ratio scan from 05.11.2024,


    # Centers of 6 2D spheres with a 344x344 image size, increasing sphere sizes
    # centers = [(200, 165), (189, 190), (160, 194), (144, 171), (154, 146), (183, 142)] 
    if flag_cold_background:
        # Centers for first scan in October
        centers = [(current_index, 210, 271), (current_index, 218, 229), (current_index, 257, 214), (current_index, 290, 241), (current_index, 282, 283), (current_index, 243, 298)]            
        #@Samuel: Enter your sphere centers here:
        # centers = [(current_index, y, x), (current_index, y, x), (current_index, y, x), (current_index, y, x), (current_index, y, x), (current_index, y, x)]            
    else:
        # Centers for second scan in November
        centers = [(current_index, 212, 273), (current_index, 218, 230), (current_index, 257, 214), (current_index, 290, 240), (current_index, 284, 281), (current_index, 245, 298)]
    
    if flag_cylindrical_RC_mean_in_background_close_to_hot_sphere or flag_spherical_RC_mean_in_background_close_to_hot_sphere:
        centers = [(current_index, 212, 265)]

    if flag_spherical_RC_mean_all_spheres:
        sphere_sizes = [10, 13, 17, 22, 28, 37]  # Diameter in mm
        if False:
            if roi_or_voi == 'roi':
                # Centers of 6 2D spheres with a 512x512 image size, increasing sphere sizes
                centers = [(current_index, 212, 273), (current_index, 218, 230), (current_index, 257, 214), (current_index, 290, 240), (current_index, 284, 281), (current_index, 245, 298)]
                sphere_sizes = [10, 13, 17, 22, 28, 37]  # in mm
            else:
                # Centers of 6 3D spheres with a 512x512 image size, increasing sphere sizes
                #centers form first scan from 10.10.24 centers = [(current_index, 209, 270), (current_index, 217, 228), (current_index, 257, 214), (current_index, 287, 242), (current_index, 280, 282), (current_index, 242, 298)]
                # Centers of 6 3D spheres with a 512x512 image size, increasing sphere sizes, adds the current_index to the z value later on
                centers = [(current_index, 212, 273), (current_index, 218, 230), (current_index, 257, 214), (current_index, 290, 240), (current_index, 284, 281), (current_index, 245, 298)]
                sphere_sizes = [10, 13, 17, 22, 28, 37]  # in mm
    else:
        sphere_sizes = np.arange(1, 38, 1) # Diameter in mm
    radius = 15  # For isocontouring. Covers even the biggest sphere with a diameter of 18.5 pixels (times approx. 2 mm pixel_spacing = 37 mm sphere)
    roi_masks = []
    # roi_pixels = []  # Initialize roi_pixels as an empty list
    

    for i, sphere_size  in enumerate(sphere_sizes):
        # Assuming a threshold of 40% of the max value within each sphere's bounding box
        #local_max = np.max(selected_slice[
        #    max(0, center[0] - radius):min(selected_slice.shape[0], center[0] + radius),
        #    max(0, center[1] - radius):min(selected_slice.shape[1], center[1] + radius)
        #])
        true_activity_concentration = 28136.08 #Calculated the theoretical activity at scan start (Daniel, 10. Oct. 2024 12:22 pm)
        #true_activity_concentration = 26166.28 #Calculated the theoretical activity at scan start (Daniel, 05. Nov. 2024 11:36 am)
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
            roi_mask_temp = create_3d_spherical_mask_partial_voxels(center, radius_pixels, shape)
            threshold = np.max(image_stack[roi_mask_temp > 0]) * 0.41 # to be used for isocontouring
            
            #print(f"Threshold:", threshold)
            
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
                    roi_mask_temp = create_3d_spherical_mask_partial_voxels(center, radius_pixels, shape)
                #print(f"VOI {len(roi_masks) + 1}, Max Value: {true_activity_concentration:.2f}, Number of Pixels: {np.sum(roi_mask_temp)}")
                print("Created spherical VOI")
            print(f"Number of voxels in VOI: {np.sum(roi_mask_temp)}")
        roi_masks.append(roi_mask_temp)
        #print(f"Radius in pixels: ", radius_pixels, " Radius in mm:", radius_mm)
    #print(f"roi_masks: {roi_masks}")
    
    display_dicom_image(selected_slice, canvas, ax)

    # Initialize an array to store the mean values of the different VOIs
    mean_values = []
    mean_of_four_highest_values = []
    if roi_or_voi == 'voi':
        SUV_max_values = [] # Reset the global SUV_max_values array if called by the VOI function (to avoid appending the SUV_max to the ones from the ROIs)
    # Calculate the mean values of the different ROIs/VOIs
    for i, roi_in_roi_masks in enumerate(roi_masks):
        if roi_in_roi_masks.ndim == 3:
            included_voxels = roi_in_roi_masks > 0
            voxel_values = image_stack[included_voxels]
            mean_value = get_mean_value_fractional_voxels(
                image_stack, roi_in_roi_masks
            )
            max_value = np.max(voxel_values)
            # Calculate the mean of the four highest values
            four_highest_values = np.partition(voxel_values, -4)[-4:]
            mean_four_highest = np.mean(four_highest_values)
        else:
            included_voxels = roi_in_roi_masks > 0
            voxel_values = selected_slice[included_voxels]
            mean_value = get_mean_value_fractional_voxels(
                selected_slice, roi_in_roi_masks
            )
            max_value = np.max(voxel_values)
            # Calculate the mean of the four highest values
            four_highest_values = np.partition(voxel_values, -4)[-4:]
            mean_four_highest = np.mean(four_highest_values)
        num_pixels = np.sum(roi_in_roi_masks)
        mean_values.append(mean_value)
        mean_of_four_highest_values.append(mean_four_highest)
        SUV_max_values.append(max_value)
        #print(f"Mean value for VOI {i + 1}: {mean_value:.2f}")
        #print(f"SUV_max value for VOI {i + 1}: {max_value:.2f}")
        #print(f"Number of pixels in VOI {i + 1}: {num_pixels}")
 
    for i, mean_value in enumerate(mean_values):
        print(f"Mean value for the {sphere_sizes[i]} mm sphere: {mean_value:.4f}")
    
    # Calculate the recovery coefficient of the different ROIs using the stored mean values
    #print(f"True activity: {true_activity_concentration:.2f}")
    #print("Background mean values: ", background_mean_values)
    for i, mean_value in enumerate(mean_of_four_highest_values):
        print(f"Mean value in background for the {sphere_sizes[i]} mm sphere: {background_mean_values[i]:.4f}")
        recovery_coefficient = ((100 * mean_value - background_mean_values[i]) / true_activity_concentration) + background_mean_values[i]
        recovery_coefficients.append(recovery_coefficient)
        #print(f"Recovery coefficient for {sphere_sizes[i]} mm sphere: {recovery_coefficient:.2f}")
    #print(f"Length of recovery coefficients: {len(recovery_coefficients)}")
    #print("RC: ", recovery_coefficients)
    # Ensure the length of voi_sizes matches the length of recovery_coefficients
    #if len(voi_sizes) != len(recovery_coefficients):
    #    raise ValueError("The length of VOI numbers does not match the length of recovery coefficients.")
    

    # Convert roi_masks to a NumPy array
    roi_masks_array = np.array(roi_masks)
    #print(f"Roi masks shape: {roi_masks_array.shape}")

    #plot_recovery_coefficients(recovery_coefficients, sphere_sizes)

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
    true_activity_concentration = 28136.08 # calculated the activity with the measured injected_activity and the decay constant of F-18 (in Bq) at scan start
    #true_activity_concentration = 26166.28 # Calculated the theoretical activity at scan start (Daniel, 05. Nov. 2024 11:36 am) 
    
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
    legend_entries = ['4 iterations', '2 iterations', '3 iterations', '4 iterations', '5 iterations', '6 iterations', '7 iterations', '8 iterations']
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
    plt.plot(sphere_sizes, recovery_coefficients, marker='o', color='red', label=legend_entries[iteration_count]) # , linestyle=line_styles[i], color=colors[i], 

    # Add labels and legend
    plt.xlabel('Spherical VOI Diameter [mm]')
    plt.ylabel('Recovery Coefficient [%]')
    plt.title('Recovery Coefficients Calculated with c$_{4hottest}$, and c$_{bkground}$ = 0') #SUV$_{40}$
    plt.legend()
    plt.grid(True)
    plt.xticks(sphere_sizes)  # Set x-ticks to the exact sphere sizes
    plt.ylim(0, 140)

    # Show the plot to the user
    plt.show(block=False)
    iteration_count += 1
    save_path = "C://Users//DANIE//OneDrive//FAU//Master Thesis//Project//Data//Recovery Coefficients"
    png_path = os.path.join(save_path, 'NEMA_IQ_04_rc_calculated_with_c_mean_of_4_hottest_voxels_VOI_vs_sphere_size_without_background.png')
    pdf_path = os.path.join(save_path, 'NEMA_IQ_04_rc_calculated_with_c_mean_of_4_hottest_voxels_VOI_vs_sphere_size_without_background.pdf')
    pickle_path = os.path.join(save_path, 'NEMA_IQ_04_rc_calculated_with_c_mean_of_4_hottest_voxels_VOI_vs_sphere_size_without_background.pickle')
    
    answer = messagebox.askyesno("Plot Saving", f"Do you want to save the plot here:\n{save_path}\nas\n{png_path}?")
    if answer:
        # Save the plot as PNG, PDF, and pickle files
        plt.savefig(png_path)
        plt.savefig(pdf_path)
        with open(pickle_path, 'wb') as f:
            pickle.dump(plt.gcf(), f)

    # Show the plot again to ensure it remains visible
    plt.show() 
    # Interpolate the recovery curve
    interpolated_curve = interpolate.interp1d(sphere_sizes, recovery_coefficients, kind='cubic')
    # Plot the interpolated recovery curve
    plt.figure('Interpolated Recovery Curve')
    plt.plot(interpolated_curve)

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

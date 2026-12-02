import pandas as pd

df = pd.read_csv('Recovery_Coefficient_Data/rc_curve_calculated_with_cmean_4iterations_1to4HotColdRatio.csv', skipinitialspace=True)
x = df['x']
y = df['y']

# Multiply by c_true to get from RC the c_measured values
c_true = 26166.28 #Bq/mL, scan on the 05.11.2024
c_background_true = 6300.00 #Bq/mL, scan on the 05.11.2024
c_measured = y * c_true #Extract measured concentrations from previously calculated recovery coefficients and multiply by c_true to get the measured concentrations
c_background_measured = [4957.60, 4987.05, 5025.63, 5077.98, 5120.96, 5151.46] #Bq/mL, scan on the 05.11.2024

# Calculate the recovery coefficients for the selected VOI diameters
c_measured_subtracted = c_measured - c_background_measured  # Subtract the measured background value from the measured concentration
c_true_subtracted = c_true - c_background_true  # Subtract the true background value from the true concentration

# RC calculation
RC = c_measured_subtracted / c_true_subtracted  # Calculate the recovery coefficient


df = pd.read_csv('Recovery_Coefficient_Data/rc_curve_calculated_with_cmean_4iterations_1to4HotColdRatio.csv', skipinitialspace=True)
x = df['x']
y = df['y']

# Multiply by c_true to get from RC the c_measured values
c_true = 26166.28 #Bq/mL, scan on the 05.11.2024
c_background_true = 6300.00 #Bq/mL, scan on the 05.11.2024
c_measured = y * c_true #Extract measured concentrations from previously calculated recovery coefficients and multiply by c_true to get the measured concentrations
c_background_measured = [4957.60, 4987.05, 5025.63, 5077.98, 5120.96, 5151.46] #Bq/mL, scan on the 05.11.2024

# Calculate the recovery coefficients for the selected VOI diameters
c_measured_subtracted = c_measured - c_background_measured  # Subtract the measured background value from the measured concentration
c_true_subtracted = c_true - c_background_true  # Subtract the true background value from the true concentration

# RC calculation
RC = c_measured_subtracted / c_true_subtracted  # Calculate the recovery coefficient

sphere_sizes = [10, 13, 17, 22, 28, 37]
print("\nRecovery Coefficient by sphere size:")
for sphere_size, recovery_coefficient in zip(sphere_sizes, RC):
	print(f"{sphere_size} mm: {recovery_coefficient:.4f}")

RC_background = [value * 100 / c_background_true for value in c_background_measured]  # Calculate the recovery coefficient for the background
print("\nBackground Recovery Coefficient by sphere size:")
for sphere_size, recovery_coefficient in zip(sphere_sizes, RC_background):
	print(f"{sphere_size} mm: {recovery_coefficient:.4f}")

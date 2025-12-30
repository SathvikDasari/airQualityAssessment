import pandas as pd
import numpy as np

# Load the dataset
data = pd.read_csv("AirQualityUCI.csv", sep=";", decimal=",")

# Select relevant columns and rename them
data = data[["CO(GT)", "NO2(GT)", "T", "RH"]]
data.columns = ["CO", "NO2", "Temperature", "Humidity"]

# Simulate NH3 data (since it's not in the dataset)
data["NH3"] = np.random.uniform(0.1, 2.0, size=len(data))

# Simulate AirQualityLabel based on thresholds
def assign_air_quality_label(co, no2, nh3):
    if co > 2.0 or no2 > 1.5 or nh3 > 1.2:
        return "Unhealthy"
    elif co > 1.0 or no2 > 1.0 or nh3 > 0.8:
        return "Moderate"
    else:
        return "Good"

data["AirQualityLabel"] = data.apply(
    lambda row: assign_air_quality_label(row["CO"], row["NO2"], row["NH3"]), axis=1
)

# Save the preprocessed dataset to a CSV file
data.to_csv("air_quality_dataset.csv", index=False)

print("Preprocessed dataset saved to 'air_quality_dataset.csv'")
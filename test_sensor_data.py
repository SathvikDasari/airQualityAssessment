import joblib
import pandas as pd
import time

# Load the trained model
model = joblib.load("air_quality_model.pkl")  # Ensure this file exists

# Function to predict air quality
def predict_air_quality(co, no2, nh3, temperature, humidity):
    # Create a DataFrame with the same column names as the training data
    sensor_data = pd.DataFrame([[co, no2, nh3, temperature, humidity]],
                               columns=["CO", "NO2", "NH3", "Temperature", "Humidity"])
    prediction = model.predict(sensor_data)
    return prediction[0]

# Define a rigorous set of test cases
test_cases = [
    # Unhealthy Air Quality
    {"CO": 2.5, "NO2": 1.6, "NH3": 1.3, "Temperature": 35.0, "Humidity": 80.0, "Expected": "Unhealthy"},
    {"CO": 3.0, "NO2": 2.0, "NH3": 1.5, "Temperature": 40.0, "Humidity": 90.0, "Expected": "Unhealthy"},
    {"CO": 1.1, "NO2": 1.1, "NH3": 0.9, "Temperature": 25.0, "Humidity": 60.0, "Expected": "Unhealthy"},

    # Moderate Air Quality (edge cases)
    {"CO": 1.0, "NO2": 1.0, "NH3": 0.8, "Temperature": 25.0, "Humidity": 60.0, "Expected": "Moderate"},
    {"CO": 0.9, "NO2": 0.9, "NH3": 0.7, "Temperature": 25.0, "Humidity": 60.0, "Expected": "Moderate"},

    # Good Air Quality (edge cases)
    {"CO": 0.5, "NO2": 0.8, "NH3": 0.3, "Temperature": 25.0, "Humidity": 60.0, "Expected": "Good"},
    {"CO": 0.2, "NO2": 0.5, "NH3": 0.1, "Temperature": 20.0, "Humidity": 50.0, "Expected": "Good"},

    # Invalid Values
    {"CO": -0.5, "NO2": 0.8, "NH3": 0.3, "Temperature": 25.0, "Humidity": 60.0, "Expected": "Invalid"},  # Negative CO
    {"CO": 0.5, "NO2": 100.0, "NH3": 0.3, "Temperature": 25.0, "Humidity": 60.0, "Expected": "Invalid"},  # Extremely high NO2
]

# Test the model with the test cases
print("Running Test Cases...")
for i, test_case in enumerate(test_cases):
    co = test_case["CO"]
    no2 = test_case["NO2"]
    nh3 = test_case["NH3"]
    temperature = test_case["Temperature"]
    humidity = test_case["Humidity"]
    expected = test_case["Expected"]

    # Skip invalid test cases
    if expected == "Invalid":
        print(f"Test Case {i + 1}: Invalid Input (Skipped)")
        continue

    # Predict air quality
    try:
        predicted = predict_air_quality(co, no2, nh3, temperature, humidity)
        print(f"Test Case {i + 1}:")
        print(f"Input Data: CO={co}, NO2={no2}, NH3={nh3}, Temperature={temperature}, Humidity={humidity}")
        print(f"Expected: {expected}, Predicted: {predicted}")
        if predicted == expected:
            print("Result: ✅ Correct")
        else:
            print("Result: ❌ Incorrect")
    except Exception as e:
        print(f"Test Case {i + 1}: Error - {e}")
    print("-" * 40)

# Simulate real-time sensor data analysis
print("\nSimulating Real-Time Sensor Data Analysis...")
try:
    while True:
        # Simulate sensor data (replace with actual sensor readings)
        co = 0.8  # Simulated CO value
        no2 = 1.2  # Simulated NO2 value
        nh3 = 0.5  # Simulated NH3 value
        temperature = 25.0  # Simulated temperature
        humidity = 60.0  # Simulated humidity

        # Predict air quality
        air_quality = predict_air_quality(co, no2, nh3, temperature, humidity)
        print(f"Simulated Sensor Data: CO={co}, NO2={no2}, NH3={nh3}, Temperature={temperature}, Humidity={humidity}")
        print(f"Predicted Air Quality: {air_quality}")

        # Delay between readings
        time.sleep(5)

except KeyboardInterrupt:
    print("Program terminated.")
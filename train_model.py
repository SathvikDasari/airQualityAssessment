import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load the dataset
data = pd.read_csv("air_quality_dataset.csv")

# Features and target
X = data[["CO", "NO2", "NH3", "Temperature", "Humidity"]]
y = data["AirQualityLabel"]

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save the model to a file
joblib.dump(model, "air_quality_model.pkl")
print("Model saved to 'air_quality_model.pkl'")
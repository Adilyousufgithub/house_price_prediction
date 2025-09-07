import pandas as pd
import joblib

# Load trained model
model = joblib.load("../models/house_price_model.pkl")

# Example input (8 features in California dataset)
# Order: MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude
new_data = pd.DataFrame([[8.3252, 41, 6.9841, 1.0238, 322, 2.5556, 37.88, -122.23]],
                        columns=["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", 
                                 "AveOccup", "Latitude", "Longitude"])

# Predict
prediction = model.predict(new_data)
print("🏠 Predicted house price:", prediction[0])

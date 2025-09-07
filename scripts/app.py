import streamlit as st
import pandas as pd
import joblib

# Load the trained model
#model = joblib.load("models/house_price_model.pkl")
model = joblib.load("../models/house_price_model.pkl")

st.title("🏠 House Price Prediction App")
st.write("Enter the details below to predict the house price (California dataset).")

# Create input fields
MedInc = st.slider("Median Income (10k USD)", 0.0, 15.0, 5.0)
HouseAge = st.slider("House Age (years)", 1, 52, 20)
AveRooms = st.slider("Average Rooms", 1.0, 15.0, 5.0)
AveBedrms = st.slider("Average Bedrooms", 0.5, 5.0, 1.0)
Population = st.number_input("Population", min_value=1, max_value=50000, value=1000)
AveOccup = st.slider("Average Occupancy", 0.5, 10.0, 3.0)
Latitude = st.slider("Latitude", 32.0, 42.0, 37.0)
Longitude = st.slider("Longitude", -125.0, -114.0, -120.0)

# Convert to dataframe
input_data = pd.DataFrame([[MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude]],
                          columns=["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", 
                                   "AveOccup", "Latitude", "Longitude"])

# Prediction
if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    st.success(f"🏡 Estimated House Price: ${prediction*100000:,.2f}")

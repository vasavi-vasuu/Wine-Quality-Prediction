import streamlit as st
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor

# ----------------------------------
# Page config
# ----------------------------------
st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="centered"
)

st.title("🍷 Wine Quality Prediction")
st.write("Enter the wine chemical properties to predict quality.")

# ----------------------------------
# Load model and scaler - 11 features tho train chesthunna
# ----------------------------------
@st.cache_resource
def load_artifacts():
    # 1. Data load
    df = pd.read_csv('https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv', sep=';')

    # 2. 11 features select chey
    feature_names = ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
                     'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
                     'pH', 'sulphates', 'alcohol']

    X = df[feature_names]
    y = df['quality']

    # 3. 11 features tho scaler train
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # 4. 11 features tho model train
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)

    return model, scaler

model, scaler = load_artifacts()

# ----------------------------------
# Feature inputs - 11
# ----------------------------------
feature_inputs = {
    'fixed acidity': st.number_input('Fixed Acidity', min_value=0.0, value=7.4, key="fa"),
    'volatile acidity': st.number_input('Volatile Acidity', min_value=0.0, value=0.7, key="va"),
    'citric acid': st.number_input('Citric Acid', min_value=0.0, value=0.0, key="ca"),
    'residual sugar': st.number_input('Residual Sugar', min_value=0.0, value=1.9, key="rs"),
    'chlorides': st.number_input('Chlorides', min_value=0.0, value=0.076, key="ch"),
    'free sulfur dioxide': st.number_input('Free Sulfur Dioxide', min_value=0.0, value=11.0, key="fso2"),
    'total sulfur dioxide': st.number_input('Total Sulfur Dioxide', min_value=0.0, value=34.0, key="tso2"),
    'density': st.number_input('Density', min_value=0.0, value=0.9978, key="den"),
    'pH': st.number_input('pH', min_value=0.0, value=3.51, key="ph"),
    'sulphates': st.number_input('Sulphates', min_value=0.0, value=0.56, key="sul"),
    'alcohol': st.number_input('Alcohol', min_value=0.0, value=9.4, key="alc"),
}

# Maintain correct feature order
input_values = list(feature_inputs.values())

# ----------------------------------
# Prediction
# ----------------------------------
if st.button("Predict Wine Quality"):
    input_array = np.array(input_values).reshape(1, -1)

    # Scale input - ippudu 11 ki 11 match avthundi
    scaled_input = scaler.transform(input_array)

    # Predict
    prediction = model.predict(scaled_input)

    st.success(f"🍷 Predicted Wine Quality: **{round(prediction[0], 2)}** / 10")

    if prediction[0] >= 6:
        st.balloons()
        st.info("Good Quality Wine 🍾")
    else:
        st.warning("Average Quality Wine")
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import warnings
import re
warnings.filterwarnings('ignore')

# Load data
df = pd.read_csv('test_data_cleaned.csv')

# Convert New_Price to numeric (handle both Lakh and Crore)
def convert_price(price_str):
    if pd.isna(price_str):
        return np.nan
    price_str = str(price_str).strip()
    if 'Cr' in price_str:
        return float(price_str.replace(' Cr', '')) * 100  # Convert Crore to Lakh
    elif 'Lakh' in price_str:
        return float(price_str.replace(' Lakh', ''))
    else:
        return float(price_str)

df['New_Price'] = df['New_Price'].apply(convert_price)

# Drop unnecessary columns
df = df.drop(['Unnamed: 0'], axis=1)

# Clean numerical columns - extract numeric values only
def extract_number(val):
    if pd.isna(val):
        return np.nan
    match = re.search(r'[\d.]+', str(val))
    return float(match.group()) if match else np.nan

df['Mileage'] = df['Mileage'].apply(extract_number)
df['Engine'] = df['Engine'].apply(extract_number)
df['Power'] = df['Power'].apply(extract_number)

print(f"Rows before dropna: {len(df)}")
df = df.dropna()
print(f"Rows after dropna: {len(df)}")

# Prepare features - Include Year and Name for one-hot encoding
X = df.drop('New_Price', axis=1).copy()
y = df['New_Price'].copy()

print(f"X shape before encoding: {X.shape}")
print(f"X columns before encoding: {X.columns.tolist()}")

# One-hot encode categorical variables (Location, Fuel_Type, Transmission, Owner_Type, Name)
X_encoded = pd.get_dummies(X, columns=['Name', 'Location', 'Fuel_Type', 'Transmission', 'Owner_Type'], drop_first=False)

print(f"X shape after encoding: {X_encoded.shape}")
print(f"Total features after encoding: {len(X_encoded.columns)}")

# Get feature names
feature_names = X_encoded.columns.tolist()
print("Feature names count:", len(feature_names))

# Scale numerical features
scaler = StandardScaler()
numerical_features = ['Year', 'Kilometers_Driven', 'Mileage', 'Engine', 'Power', 'Seats']
X_encoded_scaled = X_encoded.copy()
X_encoded_scaled[numerical_features] = scaler.fit_transform(X_encoded[numerical_features])

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_encoded_scaled, y, test_size=0.2, random_state=42)

# Train Random Forest model
print("\nTraining Random Forest model...")
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
rf_score = rf_model.score(X_test, y_test)
print(f"Random Forest R² Score: {rf_score:.4f}")

# Save models
joblib.dump(rf_model, 'random_forest_model.pkl')
joblib.dump(feature_names, 'feature_names.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("\nModels saved successfully!")
print("- random_forest_model.pkl")
print("- feature_names.pkl")
print("- scaler.pkl")


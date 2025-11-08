import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import joblib

if not os.path.exists('model'):
    os.makedirs('model')

df = pd.read_csv('housing.csv')
df['Garage'] = df['Garage'].map({'Yes': 1, 'No': 0})
feature_columns = ['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'Garage']
df = df.dropna(subset=feature_columns + ['Price'])
X = df[feature_columns]
y = df['Price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
model = LinearRegression()
model.fit(X_train_scaled, y_train)
joblib.dump(model, 'model/house_price_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')
print("Model and scaler saved successfully.")

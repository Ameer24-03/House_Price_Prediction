from flask import Flask, render_template, request
import numpy as np
import joblib
app = Flask(__name__)
model = joblib.load('model/house_price_model.pkl')
scaler = joblib.load('model/scaler.pkl')
@app.route('/', methods=['GET', 'POST'])
def index():
    predicted_price = None
    if request.method == 'POST':
        area = float(request.form['area'])
        bedrooms = float(request.form['bedrooms'])
        bathrooms = float(request.form['bathrooms'])
        floors = float(request.form['floors'])
        garage = float(request.form['garage'])
        features = np.array([[area, bedrooms, bathrooms, floors, garage]])
        features_scaled = scaler.transform(features)
        predicted_price = model.predict(features_scaled)[0]
    return render_template('index.html', predicted_price=predicted_price)
if __name__ == '__main__':
    app.run(debug=True)

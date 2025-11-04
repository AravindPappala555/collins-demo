import pandas as pd
from flask import Flask, jsonify, request
from sklearn.ensemble import RandomForestClassifier
import joblib
app = Flask(__name__)
model = joblib.load('model.pkl')
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    df = pd.DataFrame([data])
    prediction = model.predict(df)
    return jsonify({'prediction': prediction[0]})  
if __name__ == '__main__':
    app.run(debug=True)
    
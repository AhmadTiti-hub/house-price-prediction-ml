from flask import Flask, request, jsonify
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)

data = {
    "size": [50, 60, 80, 100, 120, 150, 200, 220, 250, 300],
    "rooms": [1, 2, 2, 3, 3, 4, 5, 5, 6, 7],
    "location": [1, 2, 2, 3, 3, 4, 4, 5, 5, 6],
    "price": [150000, 180000, 240000, 300000, 360000, 450000, 600000, 650000, 700000, 850000]
}

df = pd.DataFrame(data)
X = df[["size", "rooms", "location"]]
y = df["price"]

model = RandomForestRegressor()
model.fit(X, y)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    prediction = model.predict([[data["size"], data["rooms"], data["location"]]])
    return jsonify({"predicted_price": float(prediction[0])})

if __name__ == "__main__":
    app.run(debug=True)

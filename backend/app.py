from copy import deepcopy
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

SEEDED_USERS = {
    "1": {"id": "1", "first_name": "Ava", "user_group": 11},
    "2": {"id": "2", "first_name": "Ben", "user_group": 22},
    "3": {"id": "3", "first_name": "Chloe", "user_group": 33},
    "4": {"id": "4", "first_name": "Diego", "user_group": 44},
    "5": {"id": "5", "first_name": "Ella", "user_group": 55},
}

MODEL_PATH = Path(__file__).resolve().parent / "src" / "random_forest_model.pkl"
PREDICTION_COLUMNS = [
    "city",
    "province",
    "latitude",
    "longitude",
    "lease_term",
    "type",
    "beds",
    "baths",
    "sq_feet",
    "furnishing",
    "smoking",
    "cats",
    "dogs",
]

app = Flask(__name__)
# For this lab, allow cross-origin requests from the React dev server.
# This broad setup keeps local development simple and is not standard
# production practice.
CORS(app)
users = deepcopy(SEEDED_USERS)


# @app.route('/users', methods=['GET'])
# def getUsers():
#     return jsonify(list(SEEDED_USERS),), 200

@app.route("/users", methods=["GET"])
def get_users():
    return jsonify(list(users.values())), 200

# - POST /users
#   Return 201 for a successful create, 400 for invalid input,
#   and 409 if the id already exists. Since users is a dict keyed by
#   id, use the id as the lookup key when checking for duplicates.
@app.route("/users", methods=["POST"])
def create_user():
    data = request.json

    if data is None:
        return jsonify({"message": "Missing id, first_name, or user_group."}), 400

    user_id = str(data.get("id", "")).strip()
    first_name = str(data.get("first_name", "")).strip()
    user_group = data.get("user_group")

    if not user_id or not first_name or user_group is None:
        return jsonify({"message": "Missing id, first_name, or user_group."}), 400

    if user_id in users:
        return jsonify({"message": f"User {user_id} already exists."}), 409

    users[user_id] = {
        "id": user_id,
        "first_name": first_name,
        "user_group": user_group,
    }

    return jsonify({
        "id": user_id,
        "first_name": first_name,
        "user_group": user_group,
        "message": f"Created user {user_id}.",
    }), 201

# - PUT /users/<user_id>
#   Return 200 for a successful update, 400 for invalid input,
#   and 404 if the user does not exist. Update the matching record
#   with users[user_id] = {...} after confirming the key exists.
@app.route("/users/<user_id>", methods=["PUT"])
def update_user(user_id):
    if user_id not in users:
        return jsonify({"message": f"User {user_id} was not found."}), 404

    data = request.json

    if data is None:
        return jsonify({"message": "Missing first_name or user_group."}), 400

    first_name = str(data.get("first_name", "")).strip()
    user_group = data.get("user_group")

    if not first_name or user_group is None:
        return jsonify({"message": "Missing first_name or user_group."}), 400

    users[user_id] = {
        "id": user_id,
        "first_name": first_name,
        "user_group": user_group,
    }

    return jsonify({
        "id": user_id,
        "first_name": first_name,
        "user_group": user_group,
        "message": f"Updated user {user_id}.",
    }), 200


# - DELETE /users/<user_id>
#   Return 200 for a successful delete and 404 if the user does not
#   exist. Delete with del users[user_id] after confirming the key
#   exists.

@app.route("/users/<user_id>", methods=["DELETE"])
def delete_user(user_id):
    if user_id not in users:
        return jsonify({"message": f"User {user_id} was not found."}), 404

    del users[user_id]
    return jsonify({"message": f"Deleted user {user_id}."}), 200

#   Exercise2
# - POST /predict_house_price
@app.route('/predict_house_price', methods=['POST'])
def predict_house_price():
    model = joblib.load(MODEL_PATH)

    data = request.json

    cats = False
    dogs = False
    if bool(data['pets']) == True:
        cats = True
        dogs = True

    sample_data = [
        data['city'],
        data['province'],
        float(data['latitude']),
        float(data['longitude']),
        data['lease_term'],
        data['type'],
        float(data['beds']),
        float(data['baths']),
        float(data['sq_feet']),
        data['furnishing'],
        data['smoking'],
        cats,
        dogs,
    ]

    sample_df = pd.DataFrame([sample_data], columns=[
    'city', 'province', 'latitude', 'longitude', 'lease_term',
    'type', 'beds', 'baths', 'sq_feet', 'furnishing',
    'smoking', 'cats', 'dogs'
    ])

    try:
        predicted_price = float(model.predict(sample_df))
    except Exception as error:
        return jsonify({"message": f"Invalid input: {error}"}), 400

    return jsonify({"predicted_price": predicted_price}), 200


if __name__ == "__main__":
    app.run(debug=True, port=5050)
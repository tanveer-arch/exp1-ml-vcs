import yaml, joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

with open("params.yaml") as f:
    params = yaml.safe_load(f)

X, y = load_iris(return_X_y=True)
model = RandomForestClassifier(**params).fit(X, y)
joblib.dump(model, "models/model.pkl")
print("Trained with:", params)

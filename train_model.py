import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# -------------------------
# Load Dataset
# -------------------------

df = pd.read_csv("Dataset/processed_foods.csv")

# -------------------------
# Split Features & Target
# -------------------------

X = df.drop("health_score", axis=1)
y = df["health_score"]

# -------------------------
# Train Test Split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=47
)

# -------------------------
# KNN Imputer
# -------------------------

num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns

knn = KNNImputer(n_neighbors=5)

X_train[num_cols] = knn.fit_transform(X_train[num_cols])

X_test[num_cols] = knn.transform(X_test[num_cols])

# -------------------------
# One Hot Encoding
# -------------------------

ohe = OneHotEncoder(
    sparse_output=False,
    handle_unknown="ignore"
)

train_encoded = ohe.fit_transform(X_train[["food_type"]])

test_encoded = ohe.transform(X_test[["food_type"]])

train_encoded = pd.DataFrame(
    train_encoded,
    columns=ohe.get_feature_names_out(["food_type"]),
    index=X_train.index
)

test_encoded = pd.DataFrame(
    test_encoded,
    columns=ohe.get_feature_names_out(["food_type"]),
    index=X_test.index
)

X_train = X_train.drop("food_type", axis=1)
X_test = X_test.drop("food_type", axis=1)

X_train = pd.concat([X_train, train_encoded], axis=1)
X_test = pd.concat([X_test, test_encoded], axis=1)

# -------------------------
# Train Model
# -------------------------

rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

# -------------------------
# Prediction
# -------------------------

y_pred = rf.predict(X_test)

print()

print("R2 Score")

print(r2_score(y_test, y_pred))

# -------------------------
# Save Model
# -------------------------

with open("Models/random_forest.pkl", "wb") as file:
    pickle.dump(rf, file)

with open("Models/onehot_encoder.pkl", "wb") as file:
    pickle.dump(ohe, file)

with open("Models/knn_imputer.pkl", "wb") as file:
    pickle.dump(knn, file)

print()

print("Everything Saved Successfully")
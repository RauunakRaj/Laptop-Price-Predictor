import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load Dataset
df = pd.read_csv("dataset/laptops_cleaned.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# 2. Remove columns having more than 50% missing values
df = df.dropna(axis=1, thresh=int(len(df) * 0.5))

# 3. Remove rows where price is missing
df = df.dropna(subset=["price"])

# 4. Separate Features and Target
X = df.drop("price", axis=1)
y = df["price"]

# 5. Identify Numerical and Categorical Columns
numerical_cols = X.select_dtypes(include=["number"]).columns
categorical_cols = X.select_dtypes(exclude=["number"]).columns

# 6. Handle Missing Values
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 7. Combine Preprocessing
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical_cols),
    ("cat", categorical_pipeline, categorical_cols)
])

# 8. Create Random Forest Model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

# 9. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 10. Train Model
print("\nTraining Model...")

model.fit(X_train, y_train)

# 11. Make Predictions
predictions = model.predict(X_test)

# 12. Evaluate Model
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nMODEL PERFORMANCE")
print("----------------------")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2 * 100, 2), "%")

# 13. Save Model
joblib.dump(model, "laptop_model.pkl")

print("\nModel Saved Successfully!")

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("leads.csv")

# Step 2: Separate input and output
X = df.drop("lead_priority", axis=1)
y = df["lead_priority"]

# Step 3: Select column types
categorical_features = [
    "budget_tier",
    "service_category",
    "company_size",
    "inquiry_source"
]

numeric_features = ["message_length"]

# Step 4: Preprocess the data
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features),
        ("num", StandardScaler(), numeric_features)
    ]
)

# Step 5: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Step 6: Create two ML models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        max_depth=4
    )
}

best_model = None
best_accuracy = -1
best_name = ""

# Step 7: Train and compare models
for name, algorithm in models.items():

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", algorithm)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\nModel:", name)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_name = name

# Step 8: Save the best model
joblib.dump(best_model, "models/lead_classifier.pkl")

print("\nBest Model:", best_name)
print("Best Accuracy:", round(best_accuracy * 100, 2), "%")
print("Model saved successfully!")

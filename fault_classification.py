import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.multiclass import OneVsRestClassifier

from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

train_df.drop(columns=["id"], inplace=True)
test_ids = test_df["id"]
test_df.drop(columns=["id"], inplace=True)

TARGET_COLUMNS = [
    "Pastry", "Z_Scratch", "K_Scatch",
    "Stains", "Dirtiness", "Bumps", "Other_Faults"
]

X = train_df.drop(columns=TARGET_COLUMNS)
y = train_df[TARGET_COLUMNS]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.3, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(test_df)

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Naive Bayes": GaussianNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier()
}

results = {}
trained_models = {}

for name, model in models.items():

    clf = OneVsRestClassifier(model)
    clf.fit(X_train_scaled, y_train)

    val_preds = clf.predict(X_val_scaled)

    results[name] = {
        "Accuracy": accuracy_score(y_val, val_preds),
        "Precision": precision_score(y_val, val_preds, average="macro", zero_division=0),
        "Recall": recall_score(y_val, val_preds, average="macro", zero_division=0),
        "F1-Score": f1_score(y_val, val_preds, average="macro", zero_division=0)
    }

    trained_models[name] = clf

results_df = pd.DataFrame(results).T
print("\nModel Performance Summary:\n")
print(results_df)

best_model_name = results_df["F1-Score"].idxmax()
best_model = trained_models[best_model_name]

print(f"\nBest Model Selected: {best_model_name}")

test_predictions = best_model.predict(X_test_scaled)

test_results = pd.DataFrame(
    test_predictions,
    columns=TARGET_COLUMNS
)

test_results.insert(0, "id", test_ids)
test_results.to_csv("fault_predictions.csv", index=False)
print("\nTest predictions saved as 'fault_predictions.csv'")


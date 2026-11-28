import os
import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


class HotspotModelBenchmark:
    """Class untuk melakukan benchmarking lintas algoritma Machine Learning."""

    def __init__(self):
        self.models = {
            "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(random_state=42),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        }
        self.results_df = None
        self.best_model_name = None
        self.best_model = None

    def evaluate_all(self, X_train, X_test, y_train, y_test) -> pd.DataFrame:
        records = []

        for name, model in self.models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            records.append({
                "Algoritma": name,
                "Akurasi (%)": round(accuracy_score(y_test, y_pred) * 100, 2),
                "Precision (%)": round(precision_score(y_test, y_pred) * 100, 2),
                "Recall (%)": round(recall_score(y_test, y_pred) * 100, 2),
                "F1-Score": round(f1_score(y_test, y_pred), 4),
            })

        self.results_df = (
            pd.DataFrame(records)
            .sort_values(by=["F1-Score", "Akurasi (%)"], ascending=False)
            .reset_index(drop=True)
        )

        self.best_model_name = self.results_df.loc[0, "Algoritma"]
        self.best_model = self.models[self.best_model_name]
        return self.results_df

    def save_best_model(self, processor, output_path: str = "models/best_hotspot_model.joblib"):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        artifact = {
            "model_name": self.best_model_name,
            "model": self.best_model,
            "scaler": processor.scaler,
            "feature_columns": processor.feature_columns,
            "bulan_map": processor.bulan_map,
        }
        joblib.dump(artifact, output_path)
        print(f"\n[INFO] Model terbaik '{self.best_model_name}' disimpan ke: {output_path}")
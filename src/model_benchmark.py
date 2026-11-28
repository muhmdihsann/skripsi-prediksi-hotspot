import os
import time
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


class HotspotModelBenchmark:
    """Class untuk benchmarking 5 algoritma ML dalam Pipeline bebas data leakage."""

    def __init__(self, random_state: int = 42, cv_splits: int = 5):
        self.random_state = random_state
        self.cv_splits = cv_splits

        # 5 algoritma dengan parameter default Scikit-learn sesuai Bab III
        self.models = {
            "Random Forest": RandomForestClassifier(random_state=random_state, n_jobs=-1),
            "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=random_state),
            "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
            "K-Nearest Neighbors": KNeighborsClassifier(n_jobs=-1),
            "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        }

        self.trained_pipelines = {}
        self.confusion_matrices = {}
        self.results_df = None
        self.best_model_name = None
        self.best_pipeline = None
        self.feature_importance_df = None

    def _compute_metrics(self, pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
        """Menghitung metrik evaluasi biner pada kelas 1 (Rawan Tinggi)."""
        y_pred = pipeline.predict(X)
        y_prob = pipeline.predict_proba(X)[:, 1]

        return {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, zero_division=0),
            "recall": recall_score(y, y_pred, zero_division=0),
            "f1": f1_score(y, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y, y_prob),
            "pr_auc": average_precision_score(y, y_prob),
            "y_pred": y_pred,
        }

    def evaluate_all(self, preprocessor, X_train, X_test, y_train, y_test) -> pd.DataFrame:
        """
        Membungkus preprocessor + setiap algoritma ke dalam Pipeline, lalu menjalankan:
        1. Stratified 5-Fold Cross-Validation pada 80% data latih
        2. Pelatihan akhir pada 80% data latih (sekaligus catat skor Train untuk cek overfitting)
        3. Evaluasi akhir pada 20% data uji (termasuk Confusion Matrix)
        """
        cv = StratifiedKFold(
            n_splits=self.cv_splits,
            shuffle=True,
            random_state=self.random_state,
        )
        cv_scoring = {
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
            "pr_auc": "average_precision",
        }

        records = []
        self.trained_pipelines = {}
        self.confusion_matrices = {}

        for name, estimator in self.models.items():
            # Buat Pipeline baru yang terpisah untuk setiap algoritma agar tidak saling menimpa
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", clone(preprocessor)),
                    ("model", clone(estimator)),
                ]
            )

            # 1. Stratified 5-Fold Cross-Validation (preprocessor di-fit terpisah di tiap fold)
            t0 = time.perf_counter()
            cv_res = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring=cv_scoring,
                n_jobs=1,  # Hindari oversubscription karena RF & KNN sudah pakai n_jobs=-1
            )
            waktu_cv = time.perf_counter() - t0

            # 2. Latih ulang pada seluruh 80% data latih & evaluasi pada Train dan Test
            t1 = time.perf_counter()
            pipeline.fit(X_train, y_train)
            waktu_latih = time.perf_counter() - t1

            train_m = self._compute_metrics(pipeline, X_train, y_train)
            test_m = self._compute_metrics(pipeline, X_test, y_test)

            # Simpan pipeline terlatih dan Confusion Matrix data uji
            self.trained_pipelines[name] = pipeline
            cm = confusion_matrix(y_test, test_m["y_pred"])
            self.confusion_matrices[name] = cm
            tn, fp, fn, tp = cm.ravel()

            records.append(
                {
                    "Algoritma": name,
                    # Skor Train (untuk memantau indikasi overfitting)
                    "Train_Acc": round(train_m["accuracy"], 4),
                    "Train_F1": round(train_m["f1"], 4),
                    "Train_Recall": round(train_m["recall"], 4),
                    # Skor Stratified 5-Fold CV (mean dan std)
                    "CV_Acc_Mean": round(cv_res["test_accuracy"].mean(), 4),
                    "CV_Acc_Std": round(cv_res["test_accuracy"].std(), 4),
                    "CV_Prec_Mean": round(cv_res["test_precision"].mean(), 4),
                    "CV_Prec_Std": round(cv_res["test_precision"].std(), 4),
                    "CV_Rec_Mean": round(cv_res["test_recall"].mean(), 4),
                    "CV_Rec_Std": round(cv_res["test_recall"].std(), 4),
                    "CV_F1_Mean": round(cv_res["test_f1"].mean(), 4),
                    "CV_F1_Std": round(cv_res["test_f1"].std(), 4),
                    "CV_ROC_Mean": round(cv_res["test_roc_auc"].mean(), 4),
                    "CV_ROC_Std": round(cv_res["test_roc_auc"].std(), 4),
                    "CV_PR_Mean": round(cv_res["test_pr_auc"].mean(), 4),
                    "CV_PR_Std": round(cv_res["test_pr_auc"].std(), 4),
                    # Skor Data Uji 20%
                    "Test_Acc": round(test_m["accuracy"], 4),
                    "Test_Prec": round(test_m["precision"], 4),
                    "Test_Recall": round(test_m["recall"], 4),
                    "Test_F1": round(test_m["f1"], 4),
                    "Test_ROC_AUC": round(test_m["roc_auc"], 4),
                    "Test_PR_AUC": round(test_m["pr_auc"], 4),
                    # Rincian Confusion Matrix (Test)
                    "TN": int(tn),
                    "FP": int(fp),
                    "FN": int(fn),
                    "TP": int(tp),
                    # Waktu komputasi (detik)
                    "Waktu_CV (dtk)": round(waktu_cv, 2),
                    "Waktu_Latih (dtk)": round(waktu_latih, 2),
                }
            )

        # Pilih model terbaik: prioritas Test F1-Score tertinggi, lalu Recall kelas 1, lalu CV F1
        self.results_df = (
            pd.DataFrame(records)
            .sort_values(by=["Test_F1", "Test_Recall", "CV_F1_Mean"], ascending=False)
            .reset_index(drop=True)
        )

        self.best_model_name = self.results_df.loc[0, "Algoritma"]
        self.best_pipeline = self.trained_pipelines[self.best_model_name]
        return self.results_df

    def get_summary_table(self) -> pd.DataFrame:
        """Menghasilkan tabel ringkas (Train vs CV mean±std vs Test) yang mudah dibaca."""
        if self.results_df is None:
            raise RuntimeError("Jalankan evaluate_all() terlebih dahulu.")

        df = self.results_df
        return pd.DataFrame(
            {
                "Algoritma": df["Algoritma"],
                "Train F1": df["Train_F1"],
                "CV F1 (mean±std)": df.apply(
                    lambda r: f"{r['CV_F1_Mean']:.4f} ± {r['CV_F1_Std']:.4f}", axis=1
                ),
                "Test Acc": df["Test_Acc"],
                "Test Prec": df["Test_Prec"],
                "Test Recall": df["Test_Recall"],
                "Test F1": df["Test_F1"],
                "Test ROC-AUC": df["Test_ROC_AUC"],
                "Test PR-AUC": df["Test_PR_AUC"],
                "FN (Test)": df["FN"],
                "Waktu (dtk)": (df["Waktu_CV (dtk)"] + df["Waktu_Latih (dtk)"]).round(2),
            }
        )

    def compute_permutation_importance(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        n_repeats: int = 30,
        scoring: str = "f1",
        random_state: int = None,
    ) -> pd.DataFrame:
        """
        Menghitung Permutation Feature Importance pada Pipeline model terbaik di X_test.
        Karena dihitung pada X_test sebelum One-Hot Encoding, skor tetap ringkas per variabel asli.
        """
        if self.best_pipeline is None:
            raise RuntimeError("Jalankan evaluate_all() terlebih dahulu sebelum menghitung feature importance.")

        rs = self.random_state if random_state is None else random_state
        perm = permutation_importance(
            self.best_pipeline,
            X_test,
            y_test,
            n_repeats=n_repeats,
            scoring=scoring,
            random_state=rs,
            n_jobs=-1,
        )

        self.feature_importance_df = (
            pd.DataFrame(
                {
                    "Fitur": X_test.columns,
                    "Importance_Mean": perm.importances_mean.round(4),
                    "Importance_Std": perm.importances_std.round(4),
                }
            )
            .sort_values(by="Importance_Mean", ascending=False)
            .reset_index(drop=True)
        )
        return self.feature_importance_df

    def save_best_model(
        self,
        processor=None,
        output_path: str = "models/best_hotspot_model.joblib",
        hotspot_threshold: float = 100.0,
    ):
        """Menyimpan Pipeline model terbaik (preprocessor + model) beserta metadata ke joblib."""
        if self.best_pipeline is None:
            raise RuntimeError("Belum ada model terbaik yang dapat disimpan. Jalankan evaluate_all() dulu.")

        folder = os.path.dirname(output_path)
        if folder:
            os.makedirs(folder, exist_ok=True)

        artifact = {
            "model_name": self.best_model_name,
            "pipeline": self.best_pipeline,
            "hotspot_threshold": hotspot_threshold,
            "valid_provinces": getattr(processor, "valid_provinces", []),
            "bulan_map": getattr(processor, "BULAN_MAP", {}),
            "numeric_features": getattr(processor, "NUMERIC_FEATURES", []),
            "categorical_features": getattr(processor, "CATEGORICAL_FEATURES", []),
            "cyclic_features": getattr(processor, "CYCLIC_FEATURES", []),
        }
        joblib.dump(artifact, output_path)
        print(f"\n[INFO] Pipeline model terbaik '{self.best_model_name}' disimpan ke: {output_path}")

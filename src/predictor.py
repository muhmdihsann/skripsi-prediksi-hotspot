import joblib
import numpy as np
import pandas as pd


class HotspotPredictor:
    """Class untuk melakukan inferensi/prediksi menggunakan model terbaik yang tersimpan."""

    def __init__(self, model_path: str = "models/best_hotspot_model.joblib"):
        artifact = joblib.load(model_path)
        self.model_name = artifact["model_name"]
        self.model = artifact["model"]
        self.scaler = artifact["scaler"]
        self.feature_columns = artifact["feature_columns"]
        self.bulan_map = artifact["bulan_map"]

    def predict_single(self, input_data: dict) -> dict:
        df_input = pd.DataFrame([input_data])
        df_input["Kelembaban"] = df_input["Kelembaban"].clip(upper=100.0)

        bulan_num = df_input["Bulan"].map(self.bulan_map)
        df_input["Bulan_Sin"] = np.sin(2 * np.pi * bulan_num / 12)
        df_input["Bulan_Cos"] = np.cos(2 * np.pi * bulan_num / 12)

        raw_features = [
            "Provinsi", "Bulan_Sin", "Bulan_Cos", "Curah Hujan",
            "Suhu Min", "Suhu Max", "Suhu Harian", "Kelembaban",
            "Penyinaran", "Angin Maks", "Rata-rata Angin",
        ]
        X = pd.get_dummies(df_input[raw_features], columns=["Provinsi"], drop_first=True)
        X = X.reindex(columns=self.feature_columns, fill_value=0)
        X_scaled = self.scaler.transform(X)

        pred_class = int(self.model.predict(X_scaled)[0])
        prob_rawan = float(self.model.predict_proba(X_scaled)[0][1]) * 100

        return {
            "Algoritma": self.model_name,
            "Status_Prediksi": "RAWAN TINGGI (>= 100 Titik Panas)" if pred_class == 1 else "NORMAL (< 100 Titik Panas)",
            "Probabilitas_Rawan (%)": round(prob_rawan, 2),
        }
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


class HotspotDataProcessor:
    """Class untuk memuat, membersihkan anomali fisik, dan menyiapkan fitur."""

    def __init__(self, filepath: str, sheet_name: str = "Dataset_Clean"):
        self.filepath = filepath
        self.sheet_name = sheet_name
        self.scaler = RobustScaler()
        self.feature_columns = None
        self.bulan_map = {
            "Januari": 1, "Februari": 2, "Maret": 3, "April": 4,
            "Mei": 5, "Juni": 6, "Juli": 7, "Agustus": 8,
            "September": 9, "Oktober": 10, "November": 11, "Desember": 12,
        }

    def transform_features(self, df: pd.DataFrame, is_training: bool = True):
        data = df.copy()
        data["Kelembaban"] = data["Kelembaban"].clip(upper=100.0)

        bulan_num = data["Bulan"].map(self.bulan_map)
        data["Bulan_Sin"] = np.sin(2 * np.pi * bulan_num / 12)
        data["Bulan_Cos"] = np.cos(2 * np.pi * bulan_num / 12)

        raw_features = [
            "Provinsi", "Bulan_Sin", "Bulan_Cos", "Curah Hujan",
            "Suhu Min", "Suhu Max", "Suhu Harian", "Kelembaban",
            "Penyinaran", "Angin Maks", "Rata-rata Angin",
        ]
        X = pd.get_dummies(data[raw_features], columns=["Provinsi"], drop_first=True)

        if is_training:
            self.feature_columns = X.columns.tolist()
        else:
            X = X.reindex(columns=self.feature_columns, fill_value=0)

        return X

    def prepare_train_test(self, hotspot_threshold: float = 100.0, test_size: float = 0.2):
        df = pd.read_excel(self.filepath, sheet_name=self.sheet_name)
        y = (df["Hotspot"] >= hotspot_threshold).astype(int)
        X = self.transform_features(df, is_training=True)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        return X_train_scaled, X_test_scaled, y_train, y_test
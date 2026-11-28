import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


class HotspotDataProcessor:
    """Class untuk memuat, memvalidasi, membagi data, dan membangun preprocessor bebas data leakage."""

    # 8 fitur numerik meteorologi sesuai Bab III
    NUMERIC_FEATURES = [
        "Curah Hujan",
        "Suhu Min",
        "Suhu Max",
        "Suhu Harian",
        "Kelembaban",
        "Penyinaran",
        "Angin Maks",
        "Rata-rata Angin",
    ]
    CATEGORICAL_FEATURES = ["Provinsi"]
    CYCLIC_FEATURES = ["Bulan_Sin", "Bulan_Cos"]

    # Nilai kode anomali/sentinel umum data cuaca BMKG
    SENTINEL_VALUES = [8888, 9999]

    # Pemetaan nama bulan Indonesia ke angka 1-12
    BULAN_MAP = {
        "Januari": 1, "Februari": 2, "Maret": 3, "April": 4,
        "Mei": 5, "Juni": 6, "Juli": 7, "Agustus": 8,
        "September": 9, "Oktober": 10, "November": 11, "Desember": 12,
    }

    def __init__(self, filepath: str, sheet_name: str = "Dataset_Clean"):
        self.filepath = filepath
        self.sheet_name = sheet_name
        self.valid_provinces = []
        self.validation_summary = {}

    def load_data(self) -> pd.DataFrame:
        """Memuat dataset dari file Excel sesuai nama sheet."""
        return pd.read_excel(self.filepath, sheet_name=self.sheet_name)

    def validate_and_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Melakukan validasi fisik dan pembersihan deterministik per baris:
        - Hapus duplikat (Provinsi, Tahun, Bulan)
        - Ubah nilai sentinel (8888/9999) menjadi NaN agar diimputasi di dalam Pipeline
        - Pastikan 0 <= Kelembaban <= 100
        - Hapus baris jika label target (Hotspot) kosong
        """
        data = df.copy()
        summary = {"jumlah_baris_awal": len(data)}

        # 1. Cek dan hapus duplikat berdasarkan (Provinsi, Tahun, Bulan)
        kunci_duplikat = [k for k in ["Provinsi", "Tahun", "Bulan"] if k in data.columns]
        if len(kunci_duplikat) == 3:
            jumlah_duplikat = int(data.duplicated(subset=kunci_duplikat).sum())
            if jumlah_duplikat > 0:
                data = data.drop_duplicates(subset=kunci_duplikat, keep="first").reset_index(drop=True)
        else:
            jumlah_duplikat = 0
        summary["duplikat_dihapus"] = jumlah_duplikat

        # 2. Cek dan ubah nilai sentinel (8888/9999) menjadi NaN
        # Imputasi TIDAK dilakukan di sini, melainkan di dalam Pipeline agar bebas data leakage
        jumlah_sentinel = int(data[self.NUMERIC_FEATURES].isin(self.SENTINEL_VALUES).sum().sum())
        if jumlah_sentinel > 0:
            data[self.NUMERIC_FEATURES] = data[self.NUMERIC_FEATURES].replace(self.SENTINEL_VALUES, np.nan)
        summary["nilai_sentinel_diubah_nan"] = jumlah_sentinel

        # 3. Catat missing values pada fitur (akan ditangani SimpleImputer di Pipeline jika ada)
        kolom_fitur = self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES
        summary["missing_fitur_sebelum_pipeline"] = int(data[kolom_fitur].isna().sum().sum())

        # 4. Hapus baris jika kolom target 'Hotspot' kosong (target tidak boleh diimputasi)
        missing_target = int(data["Hotspot"].isna().sum())
        if missing_target > 0:
            data = data.dropna(subset=["Hotspot"]).reset_index(drop=True)
        summary["missing_target_dihapus"] = missing_target

        # 5. Validasi batas fisik Kelembaban: wajib berada pada rentang 0 - 100%
        rh_bawah = int((data["Kelembaban"] < 0.0).sum())
        rh_atas = int((data["Kelembaban"] > 100.0).sum())
        data["Kelembaban"] = data["Kelembaban"].clip(lower=0.0, upper=100.0)
        summary["kelembaban_di_bawah_0"] = rh_bawah
        summary["kelembaban_di_atas_100_diclip"] = rh_atas

        summary["jumlah_baris_akhir"] = len(data)
        self.validation_summary = summary
        return data

    def encode_cyclic_month(self, df: pd.DataFrame) -> pd.DataFrame:
        """Mengubah fitur Bulan menjadi representasi siklikal sin dan cos."""
        data = df.copy()

        # Mendukung input berupa nama bulan (misal "Agustus") maupun angka (1-12)
        if pd.api.types.is_numeric_dtype(data["Bulan"]):
            bulan_num = data["Bulan"].astype(float)
        else:
            bulan_bersih = data["Bulan"].astype(str).str.strip().str.title()
            bulan_num = bulan_bersih.map(self.BULAN_MAP)

        if bulan_num.isna().any() or not bulan_num.between(1, 12).all():
            raise ValueError(
                "Terdapat nilai kolom 'Bulan' yang tidak valid. "
                "Gunakan nama bulan Indonesia (Januari-Desember) atau angka 1-12."
            )

        data["Bulan_Sin"] = np.sin(2 * np.pi * bulan_num / 12.0)
        data["Bulan_Cos"] = np.cos(2 * np.pi * bulan_num / 12.0)
        return data

    def build_preprocessor(self) -> ColumnTransformer:
        """
        Membangun ColumnTransformer untuk dibungkus ke dalam sklearn.pipeline.Pipeline:
        - 8 fitur numerik -> SimpleImputer(median) + RobustScaler
        - 1 fitur kategorikal (Provinsi) -> SimpleImputer(modus) + OneHotEncoder(sparse_output=False)
        - 2 fitur siklikal (Bulan_Sin, Bulan_Cos) -> passthrough (tanpa scaling)
        """
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, self.NUMERIC_FEATURES),
                ("cat", categorical_pipeline, self.CATEGORICAL_FEATURES),
                ("cyc", "passthrough", self.CYCLIC_FEATURES),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        return preprocessor

    def prepare_train_test(
        self,
        hotspot_threshold: float = 100.0,
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        """
        Menyiapkan data latih dan data uji (Stratified Split 80:20).
        Catatan: X_train dan X_test dikembalikan dalam bentuk DataFrame sebelum scaling/encoding
        agar proses fit hanya terjadi di dalam Pipeline (bebas data leakage).
        """
        df_raw = self.load_data()
        df_clean = self.validate_and_clean(df_raw)
        df_encoded = self.encode_cyclic_month(df_clean)

        # Simpan daftar provinsi valid untuk kebutuhan validasi inferensi nanti
        self.valid_provinces = sorted(df_encoded["Provinsi"].dropna().unique().tolist())

        # Bentuk variabel target biner: 0 = Normal (< 100), 1 = Rawan Tinggi (>= 100)
        y = (df_encoded["Hotspot"] >= hotspot_threshold).astype(int)

        # Ambil kolom fitur sesuai urutan spesifikasi Bab III
        feature_cols = self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES + self.CYCLIC_FEATURES
        X = df_encoded[feature_cols].copy()

        # Stratified Train-Test Split 80:20 agar rasio kelas 0 dan 1 tetap seimbang
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )

        # Tambahkan informasi rasio kelas ke ringkasan validasi
        self.validation_summary["jumlah_provinsi"] = len(self.valid_provinces)
        self.validation_summary["distribusi_kelas_total"] = y.value_counts().sort_index().to_dict()
        self.validation_summary["distribusi_kelas_train"] = y_train.value_counts().sort_index().to_dict()
        self.validation_summary["distribusi_kelas_test"] = y_test.value_counts().sort_index().to_dict()

        return X_train, X_test, y_train, y_test

    def print_validation_summary(self):
        """Mencetak ringkasan hasil validasi fisik dan pembagian data."""
        print("=== RINGKASAN VALIDASI DATA ===")
        for kunci, nilai in self.validation_summary.items():
            print(f"- {kunci}: {nilai}")

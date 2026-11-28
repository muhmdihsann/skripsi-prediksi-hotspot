import math
import joblib
import numpy as np
import pandas as pd


class HotspotPredictor:
    """Class untuk inferensi/prediksi luring menggunakan Pipeline terbaik yang tersimpan."""

    # Fallback daftar kolom dan peta bulan jika tidak ada di metadata artefak
    DEFAULT_NUMERIC_FEATURES = [
        "Curah Hujan",
        "Suhu Min",
        "Suhu Max",
        "Suhu Harian",
        "Kelembaban",
        "Penyinaran",
        "Angin Maks",
        "Rata-rata Angin",
    ]
    DEFAULT_BULAN_MAP = {
        "Januari": 1, "Februari": 2, "Maret": 3, "April": 4,
        "Mei": 5, "Juni": 6, "Juli": 7, "Agustus": 8,
        "September": 9, "Oktober": 10, "November": 11, "Desember": 12,
    }

    def __init__(self, model_path: str = "models/best_hotspot_model.joblib"):
        artifact = joblib.load(model_path)

        if "pipeline" not in artifact:
            raise ValueError(
                "Format artefak model tidak sesuai (tidak ditemukan objek 'pipeline'). "
                "Jalankan ulang proses pelatihan/benchmarking terlebih dahulu."
            )

        self.model_name = artifact["model_name"]
        self.pipeline = artifact["pipeline"]
        self.hotspot_threshold = artifact.get("hotspot_threshold", 100.0)
        self.valid_provinces = artifact.get("valid_provinces", [])
        self.bulan_map = artifact.get("bulan_map") or self.DEFAULT_BULAN_MAP
        self.numeric_features = artifact.get("numeric_features") or self.DEFAULT_NUMERIC_FEATURES
        self.categorical_features = artifact.get("categorical_features") or ["Provinsi"]
        self.cyclic_features = artifact.get("cyclic_features") or ["Bulan_Sin", "Bulan_Cos"]

        # Peta bantu agar pencocokan nama provinsi/bulan tidak sensitif huruf besar-kecil
        self._province_lookup = {p.lower(): p for p in self.valid_provinces}
        self._bulan_lookup = {nama.lower(): angka for nama, angka in self.bulan_map.items()}

    def _parse_bulan(self, nilai_bulan) -> int:
        """Memvalidasi input Bulan (nama bulan Indonesia atau angka bulat 1-12)."""
        if isinstance(nilai_bulan, bool) or nilai_bulan is None:
            raise ValueError("Input 'Bulan' harus berupa angka 1-12 atau nama bulan Indonesia (Januari-Desember).")

        if isinstance(nilai_bulan, (int, np.integer)):
            bulan_num = int(nilai_bulan)
        elif isinstance(nilai_bulan, (float, np.floating)):
            if not math.isfinite(nilai_bulan) or not float(nilai_bulan).is_integer():
                raise ValueError("Input 'Bulan' harus berupa bilangan bulat antara 1 sampai 12.")
            bulan_num = int(nilai_bulan)
        elif isinstance(nilai_bulan, str):
            teks = nilai_bulan.strip()
            if teks.isdigit():
                bulan_num = int(teks)
            elif teks.lower() in self._bulan_lookup:
                bulan_num = self._bulan_lookup[teks.lower()]
            else:
                raise ValueError(
                    f"Nama bulan '{nilai_bulan}' tidak dikenali. "
                    "Gunakan nama bulan Indonesia (Januari-Desember) atau angka 1-12."
                )
        else:
            raise ValueError("Format input 'Bulan' tidak valid.")

        if not (1 <= bulan_num <= 12):
            raise ValueError(f"Nilai 'Bulan' ({bulan_num}) di luar rentang valid (1 sampai 12).")

        return bulan_num

    def _validate_and_prepare(self, input_data: dict) -> pd.DataFrame:
        """Memvalidasi seluruh input meteorologi dan menyiapkan DataFrame siap masuk Pipeline."""
        if not isinstance(input_data, dict):
            raise ValueError("Data input harus berupa dictionary Python (dict).")

        # 1. Cek kelengkapan kolom wajib
        kolom_wajib = ["Provinsi", "Bulan"] + self.numeric_features
        kolom_kurang = [k for k in kolom_wajib if k not in input_data]
        if kolom_kurang:
            raise ValueError(f"Kolom wajib berikut tidak ditemukan pada input: {kolom_kurang}")

        # 2. Validasi Provinsi
        provinsi_raw = input_data["Provinsi"]
        if not isinstance(provinsi_raw, str) or not provinsi_raw.strip():
            raise ValueError("Input 'Provinsi' harus berupa teks nama provinsi yang tidak kosong.")
        provinsi_clean = provinsi_raw.strip()

        if self._province_lookup:
            kunci_prov = provinsi_clean.lower()
            if kunci_prov not in self._province_lookup:
                raise ValueError(
                    f"Provinsi '{provinsi_clean}' tidak ditemukan dalam daftar 34 provinsi pelatihan."
                )
            provinsi_clean = self._province_lookup[kunci_prov]

        # 3. Validasi Bulan & ubah ke Cyclic Encoding (sin dan cos)
        bulan_num = self._parse_bulan(input_data["Bulan"])
        bulan_sin = float(np.sin(2 * np.pi * bulan_num / 12.0))
        bulan_cos = float(np.cos(2 * np.pi * bulan_num / 12.0))

        # 4. Validasi tipe numerik pada 8 fitur meteorologi
        nilai_numerik = {}
        for kolom in self.numeric_features:
            val = input_data[kolom]
            if isinstance(val, bool) or val is None:
                raise ValueError(f"Nilai '{kolom}' harus berupa angka (numerik), bukan kosong/boolean.")
            try:
                num = float(val)
            except (TypeError, ValueError):
                raise ValueError(f"Nilai '{kolom}' ('{val}') harus berupa angka (numerik).")
            if not math.isfinite(num):
                raise ValueError(f"Nilai '{kolom}' tidak boleh NaN atau tak terhingga (inf).")
            nilai_numerik[kolom] = num

        # 5. Validasi batas fisik meteorologi
        if not (0.0 <= nilai_numerik["Kelembaban"] <= 100.0):
            raise ValueError(
                f"Nilai 'Kelembaban' ({nilai_numerik['Kelembaban']}) harus berada pada rentang 0 hingga 100%."
            )

        if nilai_numerik["Curah Hujan"] < 0.0:
            raise ValueError(
                f"Nilai 'Curah Hujan' ({nilai_numerik['Curah Hujan']}) tidak boleh negatif (>= 0)."
            )

        for kolom_non_negatif in ["Penyinaran", "Angin Maks", "Rata-rata Angin"]:
            if nilai_numerik[kolom_non_negatif] < 0.0:
                raise ValueError(
                    f"Nilai '{kolom_non_negatif}' ({nilai_numerik[kolom_non_negatif]}) tidak boleh negatif (>= 0)."
                )

        t_min = nilai_numerik["Suhu Min"]
        t_avg = nilai_numerik["Suhu Harian"]
        t_max = nilai_numerik["Suhu Max"]
        if not (t_min <= t_avg <= t_max):
            raise ValueError(
                f"Urutan suhu tidak valid: Suhu Min ({t_min}) <= Suhu Harian ({t_avg}) <= Suhu Max ({t_max}) tidak terpenuhi."
            )

        # 6. Susun 1 baris DataFrame dengan urutan kolom persis seperti saat pelatihan
        baris = {
            **nilai_numerik,
            "Provinsi": provinsi_clean,
            "Bulan_Sin": bulan_sin,
            "Bulan_Cos": bulan_cos,
        }
        urutan_kolom = self.numeric_features + self.categorical_features + self.cyclic_features
        return pd.DataFrame([baris], columns=urutan_kolom)

    def predict_single(self, input_data: dict) -> dict:
        """Memprediksi status kerawanan titik panas (Normal / Rawan Tinggi) beserta probabilitasnya."""
        X_input = self._validate_and_prepare(input_data)

        # Pipeline otomatis menjalankan SimpleImputer + RobustScaler + OneHotEncoder + Model
        pred_class = int(self.pipeline.predict(X_input)[0])
        proba = self.pipeline.predict_proba(X_input)[0]
        prob_normal = float(proba[0]) * 100.0
        prob_rawan = float(proba[1]) * 100.0

        ambang = int(self.hotspot_threshold)
        status = (
            f"RAWAN TINGGI (>= {ambang} Titik Panas)"
            if pred_class == 1
            else f"NORMAL (< {ambang} Titik Panas)"
        )

        return {
            "Algoritma": self.model_name,
            "Provinsi": X_input.loc[0, "Provinsi"],
            "Bulan": input_data["Bulan"],
            "Kelas_Prediksi": pred_class,
            "Status_Prediksi": status,
            "Probabilitas_Normal (%)": round(prob_normal, 2),
            "Probabilitas_Rawan (%)": round(prob_rawan, 2),
        }

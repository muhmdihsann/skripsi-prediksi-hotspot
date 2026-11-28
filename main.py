import os
from src.data_processor import HotspotDataProcessor
from src.model_benchmark import HotspotModelBenchmark
from src.predictor import HotspotPredictor


def main():
    data_path = "data/Dataset_Final_Clean_Rapi.xlsx"
    model_path = "models/best_hotspot_model.joblib"
    reports_dir = "reports"

    # 1. Proses & Validasi Data (Stratified Split 80:20, bebas data leakage)
    processor = HotspotDataProcessor(filepath=data_path)
    X_train, X_test, y_train, y_test = processor.prepare_train_test(
        hotspot_threshold=100.0,
        test_size=0.2,
        random_state=42,
    )
    processor.print_validation_summary()
    preprocessor = processor.build_preprocessor()

    # 2. Benchmarking 5 Algoritma (Stratified 5-Fold CV + Evaluasi Data Uji)
    benchmark = HotspotModelBenchmark(random_state=42, cv_splits=5)
    hasil_lengkap = benchmark.evaluate_all(preprocessor, X_train, X_test, y_train, y_test)

    print("\n=== RINGKASAN HASIL BENCHMARKING 5 ALGORITMA (TRAIN vs CV vs TEST) ===")
    print(benchmark.get_summary_table().to_string(index=False))

    print("\n=== CONFUSION MATRIX DATA UJI (TN, FP, FN, TP) ===")
    cm_cols = ["Algoritma", "TN", "FP", "FN", "TP", "Test_Recall", "Test_F1"]
    print(hasil_lengkap[cm_cols].to_string(index=False))

    print(f"\n[INFO] Model terbaik terpilih: {benchmark.best_model_name}")

    # 3. Interpretabilitas: Permutation Feature Importance pada Data Uji
    fi_df = benchmark.compute_permutation_importance(
        X_test,
        y_test,
        n_repeats=30,
        scoring="f1",
        random_state=42,
    )
    print("\n=== PERMUTATION FEATURE IMPORTANCE (MODEL TERBAIK, DATA UJI) ===")
    print(fi_df.to_string(index=False))

    # 4. Simpan Tabel Hasil ke Folder reports/ (CSV siap pakai untuk Bab IV & Notebook)
    os.makedirs(reports_dir, exist_ok=True)
    benchmark_csv = os.path.join(reports_dir, "benchmark_results.csv")
    fi_csv = os.path.join(reports_dir, "permutation_importance.csv")
    hasil_lengkap.to_csv(benchmark_csv, index=False)
    fi_df.to_csv(fi_csv, index=False)
    print(f"\n[INFO] Hasil benchmarking disimpan ke: {benchmark_csv}")
    print(f"[INFO] Permutation importance disimpan ke: {fi_csv}")

    # 5. Simpan Artefak Pipeline Terbaik ke joblib
    benchmark.save_best_model(
        processor=processor,
        output_path=model_path,
        hotspot_threshold=100.0,
    )

    # 6. Uji Muat Ulang & Simulasi Prediksi Luring (Offline)
    predictor = HotspotPredictor(model_path=model_path)
    skenario_simulasi = [
        {
            "label": "Kemarau Kering - Kalimantan Tengah (September)",
            "data": {
                "Provinsi": "Kalimantan Tengah",
                "Bulan": "September",
                "Curah Hujan": 30.0,
                "Suhu Min": 23.8,
                "Suhu Max": 34.5,
                "Suhu Harian": 28.5,
                "Kelembaban": 70.0,
                "Penyinaran": 7.5,
                "Angin Maks": 12.0,
                "Rata-rata Angin": 2.1,
            },
        },
        {
            "label": "Musim Hujan - Riau (Desember)",
            "data": {
                "Provinsi": "Riau",
                "Bulan": "Desember",
                "Curah Hujan": 1400.0,
                "Suhu Min": 23.0,
                "Suhu Max": 30.5,
                "Suhu Harian": 26.2,
                "Kelembaban": 89.0,
                "Penyinaran": 3.5,
                "Angin Maks": 10.0,
                "Rata-rata Angin": 1.5,
            },
        },
    ]

    print("\n=== SIMULASI PREDIKSI LURING (OFFLINE) ===")
    for item in skenario_simulasi:
        hasil_pred = predictor.predict_single(item["data"])
        print(f"\nSkenario: {item['label']}")
        for kunci, nilai in hasil_pred.items():
            print(f"  {kunci}: {nilai}")


if __name__ == "__main__":
    main()

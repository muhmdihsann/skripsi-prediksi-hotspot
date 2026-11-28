from src.data_processor import HotspotDataProcessor
from src.model_benchmark import HotspotModelBenchmark
from src.predictor import HotspotPredictor


def main():
    # 1. Proses Data
    processor = HotspotDataProcessor(filepath="data/Dataset_Final_Clean_Rapi.xlsx")
    X_train, X_test, y_train, y_test = processor.prepare_train_test(hotspot_threshold=100.0)

    # 2. Benchmarking 5 Algoritma
    benchmark = HotspotModelBenchmark()
    hasil = benchmark.evaluate_all(X_train, X_test, y_train, y_test)

    print("\n=== TABEL HASIL BENCHMARKING ALGORITMA ===")
    print(hasil.to_string(index=False))

    # 3. Simpan Model Terbaik
    benchmark.save_best_model(processor)

    # 4. Simulasi Prediksi Data Baru
    predictor = HotspotPredictor()
    contoh_cuaca = {
        "Provinsi": "Riau",
        "Bulan": "Agustus",
        "Curah Hujan": 45.0,
        "Suhu Min": 24.5,
        "Suhu Max": 34.2,
        "Suhu Harian": 28.9,
        "Kelembaban": 71.0,
        "Penyinaran": 7.8,
        "Angin Maks": 14.0,
        "Rata-rata Angin": 2.4,
    }
    print("\n=== SIMULASI PREDIKSI DATA BARU ===")
    print(predictor.predict_single(contoh_cuaca))


if __name__ == "__main__":
    main()
# src/main.py

from src import config
from src import data_processor
from src import model_trainer

def run_training_pipeline():
    """
    Chạy toàn bộ quy trình huấn luyện mô hình.
    """
    # ... (Các bước 1, 2, 3, 4 giữ nguyên) ...

    # Bước 1: Đọc dữ liệu
    df = data_processor.load_data(config.DATA_FILE_PATH)

    # Bước 2: Chuẩn bị dữ liệu
    X_train, X_test, y_train, y_test = data_processor.prepare_data_for_training(df)

    # Bước 3: Tạo pipeline
    pipeline = model_trainer.create_pipeline()

    # Bước 4: Huấn luyện mô hình
    trained_pipeline = model_trainer.train_model(pipeline, X_train, y_train)

    # Bước 5: Đánh giá mô hình bằng số liệu
    model_trainer.evaluate_model(trained_pipeline, X_test, y_test)

    # BƯỚC MỚI: Đánh giá mô hình bằng biểu đồ
    model_trainer.plot_confusion_matrix(trained_pipeline, X_test, y_test)
    model_trainer.plot_feature_importance(trained_pipeline, X_train.columns)

    # Bước 6: Lưu mô hình
    model_trainer.save_model_as_pmml(trained_pipeline, config.SAVED_MODEL_PATH)


if __name__ == '__main__':
    print("===== BẮT ĐẦU QUY TRÌNH HUẤN LUYỆN MÔ HÌNH DỰ ĐOÁN TIỂU ĐƯỜNG =====")
    run_training_pipeline()
    print("===== KẾT THÚC QUY TRÌNH HUẤN LUYỆN =====")
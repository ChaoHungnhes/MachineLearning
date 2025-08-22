# src/model_trainer.py
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn2pmml import sklearn2pmml
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from src import config

def create_pipeline():
    print("Đang tạo pipeline với SMOTE và RandomForest...")
    pipeline = ImbPipeline([
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=config.RANDOM_STATE)),
        ('classifier', RandomForestClassifier(random_state=config.RANDOM_STATE))
    ])
    return pipeline

#Dùng XGBoost (eXtreme Gradient Boosting)
def create_pipeline2():
    print("Đang tạo pipeline với XGBoost...")
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        # Thay RandomForestClassifier bằng XGBClassifier
        ('classifier', XGBClassifier(random_state=config.RANDOM_STATE, use_label_encoder=False, eval_metric='logloss'))
    ])
    return pipeline

#Dùng LightGBM (Light Gradient Boosting Machine)
def create_pipeline3():
    print("Đang tạo pipeline với LightGBM...")
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        # Thay RandomForestClassifier bằng LGBMClassifier
        ('classifier', LGBMClassifier(random_state=config.RANDOM_STATE))
    ])
    return pipeline


def train_model(pipeline, X_train, y_train):
    """
    Huấn luyện pipeline với dữ liệu training.
    """
    print("Đang huấn luyện mô hình...")
    pipeline.fit(X_train, y_train)
    print("Huấn luyện hoàn tất.")
    return pipeline

def evaluate_model(pipeline, X_test, y_test):
    """
    Đánh giá hiệu suất của mô hình trên tập dữ liệu test.
    """
    print("Đang đánh giá mô hình...")
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"Độ chính xác (Accuracy): {accuracy:.4f}")
    print("\nBáo cáo Phân loại (Classification Report):")
    print(report)

def save_model_as_pmml(pipeline, file_path):
    """
    Lưu pipeline đã được huấn luyện ra file PMML.
    """
    print(f"Đang lưu mô hình vào: {file_path}")
    sklearn2pmml(pipeline, file_path, with_repr=True)
    print("Lưu mô hình thành công!")


def plot_confusion_matrix(pipeline, X_test, y_test):
    """
    Vẽ và lưu biểu đồ ma trận nhầm lẫn.
    """
    print("Đang vẽ biểu đồ Ma trận nhầm lẫn...")

    # Thiết lập style cho biểu đồ đẹp hơn
    sns.set_theme(style="whitegrid")

    # Tạo biểu đồ từ mô hình và dữ liệu test
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay.from_estimator(
        pipeline,
        X_test,
        y_test,
        ax=ax,
        cmap=plt.cm.Blues,
        display_labels=['Không bệnh', 'Có bệnh']  # Gán nhãn cho các trục
    )

    ax.set_title('Ma trận nhầm lẫn (Confusion Matrix)')
    plt.savefig(config.CONFUSION_MATRIX_PATH)  # Lưu biểu đồ
    print(f"Đã lưu Ma trận nhầm lẫn vào: {config.CONFUSION_MATRIX_PATH}")
    plt.close(fig)  # Đóng biểu đồ để giải phóng bộ nhớ


def plot_feature_importance(pipeline, feature_names):
    """
    Vẽ và lưu biểu đồ mức độ quan trọng của các đặc trưng.
    Chỉ hoạt động với các mô hình cây như RandomForest.
    """
    print("Đang vẽ biểu đồ Mức độ quan trọng của đặc trưng...")

    # Trích xuất mô hình RandomForest từ pipeline
    # 'classifier' là tên ta đã đặt trong hàm create_pipeline
    model = pipeline.named_steps['classifier']

    # Lấy mức độ quan trọng từ mô hình
    importances = model.feature_importances_

    # Tạo một DataFrame để dễ dàng vẽ biểu đồ
    feature_importances = pd.Series(importances, index=feature_names).sort_values(ascending=False)

    # Vẽ biểu đồ
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(x=feature_importances, y=feature_importances.index, ax=ax)

    # Thêm nhãn và tiêu đề
    ax.set_title('Mức độ quan trọng của các Đặc trưng (Feature Importance)')
    ax.set_xlabel('Mức độ quan trọng')
    ax.set_ylabel('Đặc trưng')

    plt.tight_layout()  # Tự động điều chỉnh layout cho đẹp
    plt.savefig(config.FEATURE_IMPORTANCE_PATH)  # Lưu biểu đồ
    print(f"Đã lưu biểu đồ Mức độ quan trọng vào: {config.FEATURE_IMPORTANCE_PATH}")
    plt.close(fig)
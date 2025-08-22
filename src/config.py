# src/config.py

# Đường dẫn đến file dữ liệu đầu vào
DATA_FILE_PATH = "D:\PythonInfoPlus\HealthPredictionModel\data\pima-indians-diabetes.csv"

# Đường dẫn để lưu model PMML đầu ra
SAVED_MODEL_PATH = "D:\PythonInfoPlus\HealthPredictionModel\models\DiabetesModel.pmml"

# Định nghĩa tên các cột cho bộ dữ liệu
COLUMN_NAMES = [
    'Pregnancies',
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI',
    'DiabetesPedigreeFunction',
    'Age',
    'Outcome'
]

# Tên của cột mục tiêu (cột cần dự đoán)
TARGET_COLUMN = 'Outcome'

# Các tham số cho việc chia dữ liệu
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Đường dẫn để lưu các biểu đồ đánh giá
CONFUSION_MATRIX_PATH = "D:\\PythonInfoPlus\\HealthPredictionModel\\models\\confusion_matrix.png"
FEATURE_IMPORTANCE_PATH = "D:\\PythonInfoPlus\\HealthPredictionModel\\models\\feature_importance.png"
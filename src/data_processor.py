# src/data_processor.py
import pandas as pd
from sklearn.model_selection import train_test_split
from src import config

FEATURE_COLS = [c for c in config.COLUMN_NAMES if c != config.TARGET_COLUMN]

def _read_flex(file_path: str) -> pd.DataFrame:
    """
    Đọc CSV linh hoạt:
    - Nếu file có header khớp (chứa TARGET_COLUMN hoặc trùng tên cột), dùng header mặc định.
    - Nếu file không có header, dùng names=config.COLUMN_NAMES.
    """
    # Đọc thử vài dòng để suy luận
    preview = pd.read_csv(file_path, nrows=5)
    has_target_in_cols = config.TARGET_COLUMN in preview.columns
    cols_match = set(preview.columns) == set(config.COLUMN_NAMES)

    if has_target_in_cols or cols_match:
        # File có header đúng
        df = pd.read_csv(file_path)
        # Sắp xếp lại cột theo thứ tự chuẩn nếu cần
        if list(df.columns) != config.COLUMN_NAMES and set(df.columns) >= set(config.COLUMN_NAMES):
            df = df[config.COLUMN_NAMES]
    else:
        # File không có header -> gán names
        df = pd.read_csv(file_path, header=None, names=config.COLUMN_NAMES)

    return df

def load_data(file_path: str) -> pd.DataFrame:
    """
    Đọc dữ liệu từ file CSV và trả về DataFrame.
    Tự xử lý trường hợp có/không có header.
    """
    print(f"Đang đọc dữ liệu từ: {file_path}")
    df = _read_flex(file_path)

    # Ép numeric cho các cột feature (nếu có chuỗi rác sẽ thành NaN)
    df[FEATURE_COLS] = df[FEATURE_COLS].apply(pd.to_numeric, errors='coerce')

    # Loại bỏ hàng bị NaN ở feature
    bad_rows_before = df[FEATURE_COLS].isna().any(axis=1).sum()
    if bad_rows_before:
        print(f"Cảnh báo: loại {bad_rows_before} dòng có giá trị không numeric ở cột feature.")
    df = df.dropna(subset=FEATURE_COLS)

    # (Tuỳ chọn) ép target về int/binary nếu cần
    # df[config.TARGET_COLUMN] = pd.to_numeric(df[config.TARGET_COLUMN], errors='raise').astype(int)

    # Debug nhanh
    print("Mẫu dữ liệu sau khi đọc & ép kiểu:")
    print(df.head(3).to_string(index=False))
    print("dtypes:", df.dtypes.to_dict())

    return df

def prepare_data_for_training(df: pd.DataFrame):
    """
    Chuẩn bị dữ liệu để huấn luyện: tách X, y và chia tập train/test.
    """
    print("Đang chuẩn bị dữ liệu...")
    X = df.drop(columns=[config.TARGET_COLUMN])
    y = df[config.TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y if y.nunique() == 2 else None  # giữ tỷ lệ lớp nếu binary
    )

    print(f"Kích thước tập huấn luyện (X_train): {X_train.shape}")
    print(f"Kích thước tập kiểm tra (X_test): {X_test.shape}")

    return X_train, X_test, y_train, y_test

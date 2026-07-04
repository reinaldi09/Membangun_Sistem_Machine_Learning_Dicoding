"""
automate_Ahmad_Reinaldi.py
==========================
Automated data preprocessing pipeline for Titanic dataset.
Loads from raw CSV and outputs clean train/test splits.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


def load_dataset(csv_path: str = '../titanic_raw/Titanic-Dataset.csv') -> pd.DataFrame:
    """Load Titanic dataset from raw CSV file."""
    df = pd.read_csv(csv_path)
    print(f'[INFO] Dataset loaded from: {csv_path}')
    print(f'[INFO] Shape: {df.shape[0]} rows, {df.shape[1]} columns')
    print(f'[INFO] Columns: {list(df.columns)}')
    return df


def check_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Check and report missing values in the dataset."""
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing': missing,
        'Percentage (%)': missing_pct
    })
    missing_report = missing_df[missing_df['Missing'] > 0].sort_values(
        'Missing', ascending=False
    )
    if not missing_report.empty:
        print(f'[INFO] Missing values found:\n{missing_report}')
    else:
        print('[INFO] No missing values found')
    return missing_report


def check_duplicates(df: pd.DataFrame) -> int:
    """Check and report duplicate rows."""
    dup_count = df.duplicated().sum()
    print(f'[INFO] Duplicate rows: {dup_count}')
    return dup_count


def drop_irrelevant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove columns not needed for modeling."""
    cols_to_drop = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    existing_cols = [c for c in cols_to_drop if c in df.columns]
    df = df.drop(columns=existing_cols)
    print(f'[INFO] Dropped columns: {existing_cols}')
    print(f'[INFO] Remaining columns: {list(df.columns)}')
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values with appropriate strategies."""
    if 'Age' in df.columns:
        median_age = df['Age'].median()
        df['Age'] = df['Age'].fillna(median_age)
        print(f'[INFO] Filled missing Age with median: {median_age:.2f}')

    if 'Embarked' in df.columns:
        mode_embarked = df['Embarked'].mode()[0]
        df['Embarked'] = df['Embarked'].fillna(mode_embarked)
        print(f'[INFO] Filled missing Embarked with mode: {mode_embarked}')

    if 'Fare' in df.columns:
        median_fare = df['Fare'].median()
        df['Fare'] = df['Fare'].fillna(median_fare)
        print(f'[INFO] Filled missing Fare with median: {median_fare:.2f}')

    return df


def handle_outliers(df: pd.DataFrame, columns: list = None) -> pd.DataFrame:
    """Clip outliers using IQR method."""
    if columns is None:
        columns = ['Fare', 'Age']

    for col in columns:
        if col not in df.columns:
            continue
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df[col] = df[col].clip(lower=lower, upper=upper)
        print(f'[INFO] {col}: clipped [{lower:.2f}, {upper:.2f}] '
              f'(IQR={IQR:.2f})')
    return df


def encode_categorical(df: pd.DataFrame) -> tuple:
    """Encode categorical features using Label Encoding."""
    encoders = {}

    if 'Sex' in df.columns:
        le_sex = LabelEncoder()
        df['Sex_encoded'] = le_sex.fit_transform(df['Sex'])
        encoders['Sex'] = le_sex
        print(f'[INFO] Sex encoded: '
              f'{dict(zip(le_sex.classes_, le_sex.transform(le_sex.classes_)))}')

    if 'Embarked' in df.columns:
        le_embarked = LabelEncoder()
        df['Embarked_encoded'] = le_embarked.fit_transform(df['Embarked'])
        encoders['Embarked'] = le_embarked
        print(f'[INFO] Embarked encoded: '
              f'{dict(zip(le_embarked.classes_, le_embarked.transform(le_embarked.classes_)))}')

    encoded_cols = ['Sex', 'Embarked']
    df = df.drop(columns=[c for c in encoded_cols if c in df.columns])

    return df, encoders


def scale_numeric(df: pd.DataFrame, target_col: str = 'Survived') -> tuple:
    """Standardize numeric features."""
    numeric_features = ['Age', 'Fare', 'SibSp', 'Parch', 'Pclass']

    X = df.drop(columns=[target_col])
    y = df[target_col]

    scaler = StandardScaler()
    available_numeric = [c for c in numeric_features if c in X.columns]
    X[available_numeric] = scaler.fit_transform(X[available_numeric])

    print(f'[INFO] Scaled features: {available_numeric}')
    return X, y, scaler


def split_data(X: pd.DataFrame, y: pd.Series,
               test_size: float = 0.2, random_state: int = 42) -> tuple:
    """Split data into training and testing sets with stratification."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f'[INFO] X_train: {X_train.shape}, X_test: {X_test.shape}')
    print(f'[INFO] y_train: {y_train.shape}, y_test: {y_test.shape}')
    return X_train, X_test, y_train, y_test


def save_preprocessed_data(X_train: pd.DataFrame, X_test: pd.DataFrame,
                           y_train: pd.Series, y_test: pd.Series,
                           output_dir: str = '../titanic_preprocessing') -> str:
    """Save preprocessed data to CSV files."""
    os.makedirs(output_dir, exist_ok=True)

    X_train.to_csv(os.path.join(output_dir, 'X_train.csv'), index=False)
    X_test.to_csv(os.path.join(output_dir, 'X_test.csv'), index=False)
    y_train.to_csv(os.path.join(output_dir, 'y_train.csv'), index=False)
    y_test.to_csv(os.path.join(output_dir, 'y_test.csv'), index=False)

    print(f'[INFO] Preprocessed data saved to: {output_dir}')
    files = os.listdir(output_dir)
    print(f'[INFO] Files: {files}')
    return output_dir


def preprocess_pipeline(csv_path: str = '../titanic_raw/Titanic-Dataset.csv',
                         output_dir: str = './titanic_preprocessing') -> tuple:
    """Run the full preprocessing pipeline and return train/test splits."""
    print('=' * 60)
    print('AUTOMATED PREPROCESSING PIPELINE - TITANIC DATASET')
    print('=' * 60)

    df = load_dataset(csv_path)
    check_missing_values(df)
    check_duplicates(df)

    df = drop_irrelevant_columns(df)
    df = handle_missing_values(df)
    df = df.drop_duplicates()
    df = handle_outliers(df, columns=['Fare', 'Age'])
    df, encoders = encode_categorical(df)

    X, y, scaler = scale_numeric(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    save_preprocessed_data(X_train, X_test, y_train, y_test, output_dir)

    print('=' * 60)
    print('[SUCCESS] Preprocessing pipeline completed!')
    print(f'[RESULT] Training data: {X_train.shape[0]} samples, '
          f'{X_train.shape[1]} features')
    print(f'[RESULT] Test data: {X_test.shape[0]} samples')
    print('=' * 60)

    return X_train, X_test, y_train, y_test, scaler, encoders


if __name__ == '__main__':
    preprocess_pipeline()

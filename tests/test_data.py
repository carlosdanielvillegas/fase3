"""
Pruebas de calidad y validación de datos para el dataset clínico (pytest).
Verifica esquemas, nulos y rangos biológicos.
"""

import os
import pytest
import pandas as pd

DATA_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "resources",
    "archiv52e",
    "heart_statlog_cleveland_hungary_final.csv",
)


@pytest.fixture
def dataset():
    assert os.path.exists(DATA_PATH), f"El archivo {DATA_PATH} no existe."
    return pd.read_csv(DATA_PATH)


def test_dataset_schema_and_columns(dataset):
    expected_columns = [
        "age",
        "sex",
        "chest pain type",
        "resting bp s",
        "cholesterol",
        "fasting blood sugar",
        "resting ecg",
        "max heart rate",
        "exercise angina",
        "oldpeak",
        "ST slope",
        "target",
    ]
    assert list(dataset.columns) == expected_columns, "El esquema de columnas no coincide."


def test_dataset_no_null_values(dataset):
    null_counts = dataset.isnull().sum()
    assert null_counts.sum() == 0, f"Se encontraron valores nulos: {null_counts}"


def test_dataset_ranges(dataset):
    # Validaciones de rangos clínicos válidos
    assert (dataset["age"] >= 18).all() and (dataset["age"] <= 100).all()
    assert set(dataset["sex"].unique()).issubset({0, 1})
    assert set(dataset["target"].unique()).issubset({0, 1})
    assert (dataset["resting bp s"] > 0).all()
    assert (dataset["cholesterol"] >= 0).all()


def test_dataset_data_types_and_schema(dataset):
    """Valida los tipos de datos numéricos esperados para cada biomarcador."""
    numeric_columns = ["age", "resting bp s", "cholesterol", "max heart rate", "oldpeak"]
    categorical_or_binary_columns = [
        "sex",
        "chest pain type",
        "fasting blood sugar",
        "resting ecg",
        "exercise angina",
        "ST slope",
        "target",
    ]

    for col in numeric_columns:
        assert pd.api.types.is_numeric_dtype(dataset[col]), f"Columna {col} debe ser numérica"

    for col in categorical_or_binary_columns:
        assert pd.api.types.is_numeric_dtype(
            dataset[col]
        ), f"Columna {col} debe ser codificada numéricamente"
        # Verificar que no contengan valores decimales anómalos
        assert (dataset[col] % 1 == 0).all(), f"Columna discreta {col} contiene valores no enteros"

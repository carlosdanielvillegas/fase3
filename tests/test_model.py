"""
Pruebas automatizadas de validación del modelo de Machine Learning (pytest).
Verifica:
- Carga y deserialización del artefacto de modelo.
- Compatibilidad entre modelo y aplicación.
- Integridad de la estructura del Pipeline (StandardScaler + RandomForest).
- Número y nombres de características esperadas.
- Inferencia con datos de ejemplo y consistencia de salidas (probabilidades, clases).
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd
import joblib

# Asegurar importación de src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.main import FEATURE_COLUMNS, MODEL_PATH  # noqa: E402


@pytest.fixture
def loaded_model():
    assert os.path.exists(MODEL_PATH), f"El archivo de modelo no existe en {MODEL_PATH}"
    model = joblib.load(MODEL_PATH)
    assert model is not None, "El modelo cargado es None"
    return model


def test_model_deserialization_and_type(loaded_model):
    """Comprueba que el modelo se deserialice como un Pipeline de scikit-learn."""
    from sklearn.pipeline import Pipeline

    assert isinstance(
        loaded_model, Pipeline
    ), f"Se esperaba sklearn Pipeline, se obtuvo: {type(loaded_model)}"


def test_model_pipeline_steps(loaded_model):
    """Verifica que el Pipeline contenga el escalador y el clasificador esperados."""
    step_names = [name for name, _ in loaded_model.steps]
    assert "scaler" in step_names, "Falta el paso 'scaler' en el pipeline"
    assert "classifier" in step_names, "Falta el paso 'classifier' en el pipeline"


def test_model_feature_compatibility(loaded_model):
    """Verifica la compatibilidad de dimensionalidad con FEATURE_COLUMNS de la aplicación."""
    assert getattr(loaded_model, "n_features_in_", None) == len(FEATURE_COLUMNS), (
        f"Incompatibilidad de características: el modelo espera {loaded_model.n_features_in_} "
        f"y la aplicación provee {len(FEATURE_COLUMNS)}"
    )


def test_model_classes(loaded_model):
    """Comprueba que el clasificador esté entrenado para clasificación binaria [0, 1]."""
    classes = getattr(loaded_model, "classes_", None)
    assert classes is not None
    assert list(classes) == [0, 1], f"Clases inesperadas en el modelo: {classes}"


def test_model_inference_with_sample_patients(loaded_model):
    """Prueba inferencia con casos clínicos de prueba normales y patológicos."""
    patients = pd.DataFrame(
        [
            # Paciente 1: caso típico de bajo riesgo
            [45.0, 0, 1, 120.0, 180.0, 0, 0, 170.0, 0, 0.0, 1],
            # Paciente 2: caso típico de alto riesgo
            [65.0, 1, 4, 160.0, 280.0, 1, 2, 110.0, 1, 2.5, 3],
        ],
        columns=FEATURE_COLUMNS,
    )

    predictions = loaded_model.predict(patients)
    probabilities = loaded_model.predict_proba(patients)

    assert len(predictions) == 2
    assert set(predictions).issubset({0, 1})
    assert probabilities.shape == (2, 2)

    # Verificar que cada fila sume 1.0 en probabilidades
    for prob in probabilities:
        assert np.isclose(np.sum(prob), 1.0, atol=1e-5), f"Probabilidades no suman 1: {prob}"


def test_model_output_determinism(loaded_model):
    """Verifica que inferencias idénticas produzcan predicciones y probabilidades idénticas."""
    patient = pd.DataFrame(
        [[50.0, 1, 2, 130.0, 210.0, 0, 0, 150.0, 0, 0.5, 2]], columns=FEATURE_COLUMNS
    )
    pred1 = loaded_model.predict(patient)
    pred2 = loaded_model.predict(patient)
    proba1 = loaded_model.predict_proba(patient)
    proba2 = loaded_model.predict_proba(patient)

    assert pred1[0] == pred2[0]
    np.testing.assert_allclose(proba1, proba2)

"""
Pruebas unitarias para el código de API y módulo de drift (pytest).
Valida endpoints, predicción, alertas inteligentes y cálculo de drift.
"""

import os
import sys

# Asegurar que el directorio raíz del proyecto esté en el PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient  # noqa: E402
from src.main import app  # noqa: E402
from src.drift_analysis import calculate_feature_drift  # noqa: E402
import pandas as pd  # noqa: E402

client = TestClient(app)


def test_health_and_status_endpoints():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["estado"] == "online"

    response_status = client.get("/status")
    assert response_status.status_code == 200
    assert response_status.json()["estado"] == "online"


def test_indicadores_endpoint():
    response = client.get("/indicadores")
    assert response.status_code == 200
    data = response.json()
    assert "indicadores_desempeno" in data
    assert "logs_trazabilidad" in data
    assert "alertas_inteligentes" in data


def test_prediction_endpoint_defaults():
    response = client.post("/predict")
    assert response.status_code == 200
    data = response.json()
    assert "prediccion" in data
    assert "riesgo" in data
    assert "probabilidad" in data
    assert "id_ejecucion" in data
    assert "alertas" in data
    assert data["prediccion"] in [0, 1]


def test_prediction_endpoint_with_custom_values():
    params = {
        "age": 35.0,
        "sex": 0,
        "chest_pain_type": 1,
        "resting_bp_s": 115.0,
        "cholesterol": 190.0,
        "fasting_blood_sugar": 0,
        "resting_ecg": 0,
        "max_heart_rate": 175.0,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "ST_slope": 1,
    }
    response = client.post("/predict", params=params)
    assert response.status_code == 200
    data = response.json()
    assert data["alertas"]["alerta_outlier"] is False
    assert len(data["outliers_detectados"]) == 0


def test_prediction_endpoint_outlier_detection():
    # Colesterol extremo > 500 mg/dl (límite clínico máximo en CLINICAL_BOUNDS)
    params = {"age": 55.0, "cholesterol": 550.0, "resting_bp_s": 220.0}
    response = client.post("/predict", params=params)
    assert response.status_code == 200
    data = response.json()
    assert data["alertas"]["alerta_outlier"] is True
    assert len(data["outliers_detectados"]) >= 1


def test_simulate_error_endpoint():
    response = client.post("/simulate-error")

    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "success"
    assert data["error"] == "Error simulado para pruebas"
    assert "mlflow_registered" in data


def test_drift_analysis_calculation():
    base_df = pd.DataFrame({"age": [30, 35, 40, 45, 50]})
    prod_df = pd.DataFrame({"age": [31, 36, 41, 44, 49]})
    report = calculate_feature_drift(base_df, prod_df, ["age"])
    assert "age" in report["features"]
    assert "statistic" in report["features"]["age"]
    assert "p_value" in report["features"]["age"]
    assert report["overall_drift_detected"] is False

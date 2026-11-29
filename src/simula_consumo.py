import os
import sys
import time

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.main import predict, simulate_error

def ejecutar_caso(nombre_caso, params):
    print(f"\n==================================================")
    print(f"-> EJECUTANDO: {nombre_caso}")
    print(f"==================================================")
    data = predict(**params)
    print(f"Id Ejecucion       : {data.get('id_ejecucion')}")
    print(f"Timestamp          : {data.get('timestamp')}")
    print(f"Prediccion         : {data.get('prediccion')} ({data.get('riesgo')})")
    print(f"Probabilidad Riesgo: {data.get('probabilidad'):.4f}")
    print(f"Tiempo Inferencia  : {data.get('tiempo_ejecucion_ms')} ms")
    print(f"Alertas Evaluadas  : {data.get('alertas')}")
    if data.get('outliers_detectados'):
        print(f"Outliers Detectados: {data.get('outliers_detectados')}")
    return data

def ejecutar_simulaciones():
    print("Iniciando simulacion de consumo de API e instrumentacion MLflow...")

    # Caso 1: Paciente con Alto Riesgo (normal)
    caso1 = {
        "age": 49.0,
        "sex": 1,
        "chest_pain_type": 4,
        "resting_bp_s": 140.0,
        "cholesterol": 234.0,
        "fasting_blood_sugar": 0,
        "resting_ecg": 0,
        "max_heart_rate": 140.0,
        "exercise_angina": 1,
        "oldpeak": 1.0,
        "ST_slope": 2,
    }
    ejecutar_caso("Caso 1: Paciente Tipico con Alto Riesgo (Parametros Normales)", caso1)

    # Caso 2: Paciente con Bajo Riesgo (normal)
    caso2 = {
        "age": 32.0,
        "sex": 0,
        "chest_pain_type": 2,
        "resting_bp_s": 115.0,
        "cholesterol": 180.0,
        "fasting_blood_sugar": 0,
        "resting_ecg": 0,
        "max_heart_rate": 175.0,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "ST_slope": 1,
    }
    ejecutar_caso("Caso 2: Paciente Joven con Bajo Riesgo (Parametros Normales)", caso2)

    # Caso 3: Paciente con Outliers y Datos Anomalos
    caso3 = {
        "age": 58.0,
        "sex": 1,
        "chest_pain_type": 4,
        "resting_bp_s": 240.0,       # Outlier (> 200 mm Hg)
        "cholesterol": 780.0,        # Outlier (> 500 mg/dl)
        "fasting_blood_sugar": 1,
        "resting_ecg": 2,
        "max_heart_rate": 130.0,
        "exercise_angina": 1,
        "oldpeak": 3.5,
        "ST_slope": 2,
    }
    ejecutar_caso("Caso 3: Paciente con Outliers Clinicos (Activa alerta_outlier)", caso3)

    # Caso 4: Simulacion de Error de Proceso
    print(f"\n==================================================")
    print(f"-> EJECUTANDO: Caso 4: Simulacion de Proceso con Error (alerta_error)")
    print(f"==================================================")
    res_err = simulate_error()
    print("Respuesta de error simulado registrado en MLflow:", res_err)

    print("\n==================================================")
    print("Simulaciones finalizadas exitosamente.")
    print("Todas las trazas, logs, parametros y metricas fueron registradas en MLflow.")
    print("Para abrir el Dashboard de Monitoreo en MLflow:")
    print("  mlflow ui --backend-store-uri sqlite:///notebooks/mlflow.db")
    print("==================================================")

if __name__ == "__main__":
    ejecutar_simulaciones()

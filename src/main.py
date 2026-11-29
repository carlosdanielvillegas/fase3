import os
import time
import uuid
import sqlite3
import traceback
from datetime import datetime, date
from pathlib import Path

import joblib
import pandas as pd
import mlflow
from fastapi import FastAPI, HTTPException

# Desactivar avisos de MLflow
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

# Rutas del proyecto y resolución dinámica del artefacto del modelo
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Jerarquía de resolución de modelo:
# 1. Variable de entorno MODEL_PATH (e.g. configurada por contenedor o pipeline)
# 2. Directorio de artefactos desacoplado 'artifacts/modelo.pkl'
# 3. Directorio 'pkl/modelo.pkl'
# 4. Directorio 'resources/pkl/modelo.pkl' (compatibilidad local)
_env_model_path = os.getenv("MODEL_PATH")
_artifact_path = os.path.join(BASE_DIR, "artifacts", "modelo.pkl")
_pkl_path = os.path.join(BASE_DIR, "pkl", "modelo.pkl")
_resources_path = os.path.join(BASE_DIR, "resources", "pkl", "modelo.pkl")

if _env_model_path and os.path.exists(_env_model_path):
    MODEL_PATH = _env_model_path
elif os.path.exists(_artifact_path):
    MODEL_PATH = _artifact_path
elif os.path.exists(_pkl_path):
    MODEL_PATH = _pkl_path
elif os.path.exists(_resources_path):
    MODEL_PATH = _resources_path
else:
    # Ruta por defecto configurada o solicitada
    MODEL_PATH = _env_model_path if _env_model_path else _artifact_path

DB_PATH = os.path.join(BASE_DIR, "notebooks", "mlflow.db").replace("\\", "/")

# Configuración de MLflow Tracking hacia sqlite:///notebooks/mlflow.db
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{DB_PATH}")
EXPERIMENT_NAME = "Monitoreo_Inferencia_Heart_Disease"

# Sincronización portable de artifact_location en SQLite para Linux/Docker/Windows
try:
    _db_file = os.path.join(BASE_DIR, "notebooks", "mlflow.db")
    if os.path.exists(_db_file):
        _mlruns_base = Path(BASE_DIR) / "mlruns"
        _mlruns_base.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(_db_file) as _conn:
            _rows = _conn.execute("SELECT experiment_id FROM experiments").fetchall()
            for (_exp_id,) in _rows:
                _exp_dir = _mlruns_base / str(_exp_id)
                _exp_dir.mkdir(parents=True, exist_ok=True)
                _conn.execute(
                    "UPDATE experiments SET artifact_location = ? WHERE experiment_id = ?",
                    (_exp_dir.resolve().as_uri(), _exp_id),
                )
            _conn.commit()
except Exception as _e:
    print(f"Aviso al sincronizar artifact_location en MLflow: {_e}")

EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME",
    "Heart Disease Prediction"
)


def initialize_mlflow():
    """Inicializa MLflow cuando la aplicación lo necesita."""
    mlflow.set_experiment(EXPERIMENT_NAME)

# Carga del modelo serializado
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"No se encontró el artefacto del modelo en {MODEL_PATH}")
modelo = joblib.load(MODEL_PATH)

app = FastAPI(
    title="API de Monitoreo e Inferencia de Cardiopatía Isquémica",
    description=(
        "Microservicio con trazabilidad completa y monitoreo "
        "de alertas inteligentes integrado a MLflow"
    ),
    version="2.0.0",
)

# Columnas esperadas por el Pipeline del modelo
FEATURE_COLUMNS = [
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
]

# Límites clínicos y rangos de plausibilidad fisiológica para detección de outliers
CLINICAL_BOUNDS = {
    "age": {"min": 18.0, "max": 100.0, "desc": "Edad (años)"},
    "sex": {"valid": [0, 1], "desc": "Sexo (0: Femenino, 1: Masculino)"},
    "chest_pain_type": {
        "valid": [1, 2, 3, 4],
        "desc": "Tipo dolor pecho (1: TA, 2: ATA, 3: NAP, 4: ASY)",
    },
    "resting_bp_s": {
        "min": 60.0,
        "max": 200.0,
        "desc": "Presión arterial sistólica en reposo (mm Hg)",
    },
    "cholesterol": {"min": 80.0, "max": 500.0, "desc": "Colesterol sérico (mg/dl)"},
    "fasting_blood_sugar": {"valid": [0, 1], "desc": "Glucemia en ayunas > 120 mg/dl (0/1)"},
    "resting_ecg": {
        "valid": [0, 1, 2],
        "desc": "Electrocardiograma en reposo (0: Normal, 1: ST-T, 2: HVI)",
    },
    "max_heart_rate": {
        "min": 50.0,
        "max": 220.0,
        "desc": "Frecuencia cardíaca máxima alcanzada (ppm)",
    },
    "exercise_angina": {"valid": [0, 1], "desc": "Angina inducida por ejercicio (0: No, 1: Sí)"},
    "oldpeak": {
        "min": -2.6,
        "max": 6.2,
        "desc": "Depresión del segmento ST inducida por ejercicio",
    },
    "ST_slope": {
        "valid": [0, 1, 2, 3],
        "desc": (
            "Pendiente del segmento ST pico (0: Normal, 1: Ascendente, 2: Plano, 3: Descendente)"
        ),
    },
}

# Umbrales para alertas inteligentes
UMBRAL_TIEMPO_ALERTA_SEG = 0.5  # Alerta si latencia > 500 ms
UMBRAL_VOLUMEN_DIARIO = 100  # Alerta si volumen diario supera 100 ejecuciones

# Contador de ejecuciones diarias en memoria
DAILY_STATS = {"current_date": str(date.today()), "count": 0}


def get_daily_execution_count() -> int:
    today_str = str(date.today())
    if DAILY_STATS["current_date"] != today_str:
        DAILY_STATS["current_date"] = today_str
        DAILY_STATS["count"] = 0
    DAILY_STATS["count"] += 1
    return DAILY_STATS["count"]


def check_outliers(data_dict: dict) -> tuple:
    """
    Detecta outliers y valores anómalos o biológicamente implausibles
    contrastándolos con límites clínicos establecidos.
    """
    reasons = []
    for var, rules in CLINICAL_BOUNDS.items():
        val = data_dict.get(var)
        if val is None:
            continue
        try:
            val_num = float(val)
        except (ValueError, TypeError):
            reasons.append(f"{var}='{val}' no es un valor numérico válido")
            continue

        if "valid" in rules:
            if int(val_num) not in rules["valid"]:
                reasons.append(f"{var}={val_num} fuera de categorías esperadas {rules['valid']}")
        if "min" in rules and val_num < rules["min"]:
            reasons.append(
                f"{var}={val_num} inferior al límite fisiológico ({rules['min']} {rules['desc']})"
            )
        if "max" in rules and val_num > rules["max"]:
            desc = rules["desc"]
            reasons.append(
                f"{var}={val_num} superior al límite clínico plausible ({rules['max']} {desc})"
            )

    return (len(reasons) > 0), reasons


def generar_log_texto(
    id_ejecucion,
    timestamp_iso,
    estado,
    tiempo_ms,
    tiempo_seg,
    datos_dict,
    prediccion,
    riesgo,
    prob_alto,
    alerta_tiempo,
    alerta_outlier,
    alerta_vol,
    alerta_err,
    outliers_reasons,
):
    lineas = [
        "============================================================",
        "          LOG DE TRAZABILIDAD DE EJECUCIÓN DEL MODELO       ",
        "============================================================",
        f"Timestamp          : {timestamp_iso}",
        f"Id de Ejecución    : {id_ejecucion}",
        f"Estado Proceso     : {estado}",
        f"Tiempo Ejecución   : {tiempo_ms:.3f} ms ({tiempo_seg:.6f} segundos)",
        "------------------------------------------------------------",
        "DATOS DE ENTRADA (BIOMARCADORES CLÍNICOS):",
    ]
    for k, v in datos_dict.items():
        lineas.append(f"  * {k:<20}: {v}")
    lineas.extend(
        [
            "------------------------------------------------------------",
            "PREDICCIÓN DE SALIDA:",
            f"  * Predicción Binaria   : {prediccion}",
            f"  * Diagnóstico / Riesgo : {riesgo}",
            f"  * Probabilidad Riesgo  : {prob_alto:.4f}",
            "------------------------------------------------------------",
            "EVALUACIÓN DE ALERTAS INTELIGENTES:",
            (
                f"  * Alerta Tiempo       : {'ACTIVADA (Anómalo)' if alerta_tiempo else 'NORMAL'} "
                f"({tiempo_ms:.2f} ms)"
            ),
            (
                f"  * Alerta Outliers     : "
                f"{'ACTIVADA (Datos Anómalos)' if alerta_outlier else 'NORMAL'}"
            ),
            (
                f"  * Alerta Volumen Hoy  : "
                f"{'ACTIVADA (Capacidad Excedida)' if alerta_vol else 'NORMAL'}"
            ),
            (
                f"  * Alerta de Error     : "
                f"{'ACTIVADA' if alerta_err else 'NORMAL (Sin errores)'}"
            ),
        ]
    )
    if alerta_outlier and outliers_reasons:
        lineas.append("  * Detalle de Outliers Detectados:")
        for r in outliers_reasons:
            lineas.append(f"      - {r}")
    lineas.append("============================================================")
    return "\n".join(lineas)


@app.get("/health")
@app.get("/status")
def status():
    return {
        "status": "healthy",
        "mensaje": "API de predicción de riesgo de cardiopatía isquémica activa",
        "estado": "online",
        "model_path": MODEL_PATH,
        "app_version": os.getenv("APP_VERSION", "1.0.0"),
        "model_version": os.getenv("MODEL_VERSION", "1.0.0"),
        "mlflow_tracking_uri": MLFLOW_TRACKING_URI,
        "mlflow_experiment": EXPERIMENT_NAME,
        "ejecuciones_acumuladas_hoy": DAILY_STATS["count"],
        "fecha": DAILY_STATS["current_date"],
    }


@app.get("/indicadores")
def get_indicadores():
    """
    Retorna la definición de indicadores requeridos y estado del monitoreo.
    """
    return {
        "indicadores_desempeno": {
            "Precision": (
                "Proporción de predicciones de alto riesgo que son verdaderamente positivas."
            ),
            "Recall": (
                "Proporción de casos reales de alto riesgo detectados correctamente por el modelo."
            ),
            "F1_Score": "Media armónica balanceada entre Precision y Recall.",
            "Curva_AUC_ROC": (
                "Medida de la capacidad discriminativa del modelo binario a través de "
                "múltiples umbrales."
            ),
            "Error_Cuadratico_Medio": (
                "Magnitud promedio del error cuadrático entre valores predichos y observados."
            ),
            "Outliers_y_datos_anomalos": (
                "Detección de desviaciones biológicas o errores humanos en biomarcadores."
            ),
            "Data_Drift": (
                "Desplazamiento temporal de las distribuciones poblacionales de entrada "
                "respecto a la línea base."
            ),
        },
        "logs_trazabilidad": [
            "TimeStampt: Fecha y hora exacta de ejecución.",
            "Id de la ejecución: UUID para orden y auditoría de datos de entrada.",
            "Predicción de salida: Resultado numérico y categórico con probabilidad asociada.",
            "Tiempo de ejecución: Latencia del procesamiento en milisegundos y segundos.",
            "Errores o excepciones: Traza de excepciones generadas (nulo si no hubo errores).",
        ],
        "alertas_inteligentes": {
            "Tiempo": f"Se activa si la latencia supera {UMBRAL_TIEMPO_ALERTA_SEG * 1000} ms.",
            "Datos_outliers": (
                "Se activa si los valores no cumplen con límites fisiológicos plausibles."
            ),
            "Numero_ejecuciones_diarias": (
                f"Se activa si el volumen diario supera {UMBRAL_VOLUMEN_DIARIO} solicitudes."
            ),
            "Alerta_errores": (
                "Se activa ante fallos de formato, modelo o recursos (status=FAILED)."
            ),
        },
    }


@app.post("/predict")
def predict(
    age: float = 49.0,
    sex: int = 1,
    chest_pain_type: int = 4,
    resting_bp_s: float = 140.0,
    cholesterol: float = 234.0,
    fasting_blood_sugar: int = 0,
    resting_ecg: int = 0,
    max_heart_rate: float = 140.0,
    exercise_angina: int = 1,
    oldpeak: float = 1.0,
    ST_slope: int = 2,
):
    start_time = time.perf_counter()
    timestamp_dt = datetime.now()
    timestamp_iso = timestamp_dt.isoformat()
    id_ejecucion = str(uuid.uuid4())
    ejecuciones_diarias = get_daily_execution_count()

    datos_dict = {
        "age": age,
        "sex": sex,
        "chest_pain_type": chest_pain_type,
        "resting_bp_s": resting_bp_s,
        "cholesterol": cholesterol,
        "fasting_blood_sugar": fasting_blood_sugar,
        "resting_ecg": resting_ecg,
        "max_heart_rate": max_heart_rate,
        "exercise_angina": exercise_angina,
        "oldpeak": oldpeak,
        "ST_slope": ST_slope,
    }

    try:
        # 1. Detección de Outliers y Datos Anómalos
        is_outlier, outlier_reasons = check_outliers(datos_dict)

        # 2. Preparación del DataFrame con nombres de columnas esperados
        df_input = pd.DataFrame(
            [
                [
                    float(age),
                    int(sex),
                    int(chest_pain_type),
                    float(resting_bp_s),
                    float(cholesterol),
                    int(fasting_blood_sugar),
                    int(resting_ecg),
                    float(max_heart_rate),
                    int(exercise_angina),
                    float(oldpeak),
                    int(ST_slope),
                ]
            ],
            columns=FEATURE_COLUMNS,
        )

        # 3. Inferencia con el modelo y cálculo de probabilidades
        prediccion_val = int(modelo.predict(df_input)[0])
        probabilidades = modelo.predict_proba(df_input)[0]
        prob_alto_riesgo = float(probabilidades[1])
        prob_bajo_riesgo = float(probabilidades[0])
        riesgo = (
            "Alto riesgo de enfermedad cardiaca"
            if prediccion_val == 1
            else "Bajo riesgo de enfermedad cardiaca"
        )

        # 4. Cálculo del tiempo de ejecución
        tiempo_seg = time.perf_counter() - start_time
        tiempo_ms = tiempo_seg * 1000.0

        # 5. Evaluación de Alertas Inteligentes
        alerta_tiempo = 1 if tiempo_seg > UMBRAL_TIEMPO_ALERTA_SEG else 0
        alerta_outlier = 1 if is_outlier else 0
        alerta_volumen_diario = 1 if ejecuciones_diarias > UMBRAL_VOLUMEN_DIARIO else 0
        alerta_error = 0

        # 6. Preparación de Logs y Artefactos
        log_ejecucion_texto = generar_log_texto(
            id_ejecucion=id_ejecucion,
            timestamp_iso=timestamp_iso,
            estado="SUCCESS",
            tiempo_ms=tiempo_ms,
            tiempo_seg=tiempo_seg,
            datos_dict=datos_dict,
            prediccion=prediccion_val,
            riesgo=riesgo,
            prob_alto=prob_alto_riesgo,
            alerta_tiempo=alerta_tiempo,
            alerta_outlier=alerta_outlier,
            alerta_vol=alerta_volumen_diario,
            alerta_err=alerta_error,
            outliers_reasons=outlier_reasons,
        )

        log_error_texto = "null\nSin errores ni excepciones registradas durante la ejecución."

        resumen_prediccion = {
            "id_ejecucion": id_ejecucion,
            "timestamp": timestamp_iso,
            "prediccion": prediccion_val,
            "riesgo": riesgo,
            "probabilidad_alto_riesgo": prob_alto_riesgo,
            "probabilidad_bajo_riesgo": prob_bajo_riesgo,
            "tiempo_ejecucion_ms": round(tiempo_ms, 3),
            "tiempo_ejecucion_seg": round(tiempo_seg, 6),
            "alertas": {
                "alerta_tiempo": bool(alerta_tiempo),
                "alerta_outlier": bool(alerta_outlier),
                "alerta_volumen_diario": bool(alerta_volumen_diario),
                "alerta_error": False,
            },
            "outliers_detectados": outlier_reasons,
        }

        # 7. Registro de Trazabilidad en MLflow (Dashboard de Monitoreo)
        with mlflow.start_run(run_name=f"Inferencia_{id_ejecucion[:8]}"):
            # Tags para búsqueda y filtros rápidos en MLflow UI
            mlflow.set_tag("id_ejecucion", id_ejecucion)
            mlflow.set_tag("timestamp", timestamp_iso)
            mlflow.set_tag("riesgo", riesgo)
            mlflow.set_tag("status", "SUCCESS")
            mlflow.set_tag("alerta_tiempo", "SI" if alerta_tiempo else "NO")
            mlflow.set_tag("alerta_outlier", "SI" if alerta_outlier else "NO")
            mlflow.set_tag("alerta_error", "NO")
            mlflow.set_tag("alerta_volumen", "SI" if alerta_volumen_diario else "NO")
            mlflow.set_tag("tipo_proceso", "Inferencia_Online")

            # Parámetros (Datos de entrada individuales para inspección en dashboard)
            mlflow.log_params(
                {
                    "age": float(age),
                    "sex": int(sex),
                    "chest_pain_type": int(chest_pain_type),
                    "resting_bp_s": float(resting_bp_s),
                    "cholesterol": float(cholesterol),
                    "fasting_blood_sugar": int(fasting_blood_sugar),
                    "resting_ecg": int(resting_ecg),
                    "max_heart_rate": float(max_heart_rate),
                    "exercise_angina": int(exercise_angina),
                    "oldpeak": float(oldpeak),
                    "ST_slope": int(ST_slope),
                }
            )

            # Métricas analíticas para dashboards y gráficos
            mlflow.log_metrics(
                {
                    "tiempo_ejecucion_segundos": tiempo_seg,
                    "tiempo_ejecucion_ms": tiempo_ms,
                    "prediccion": prediccion_val,
                    "probabilidad_alto_riesgo": prob_alto_riesgo,
                    "probabilidad_bajo_riesgo": prob_bajo_riesgo,
                    "alerta_tiempo": alerta_tiempo,
                    "alerta_outlier": alerta_outlier,
                    "alerta_error": alerta_error,
                    "alerta_volumen_diario": alerta_volumen_diario,
                    "ejecuciones_diarias": ejecuciones_diarias,
                    "num_outliers": len(outlier_reasons),
                }
            )

            # Artefactos para visualización detallada al dar clic en la corrida
            mlflow.log_text(log_ejecucion_texto, "log_ejecucion.txt")
            mlflow.log_text(log_error_texto, "log_error.txt")
            mlflow.log_dict(datos_dict, "datos_entrada.json")
            mlflow.log_dict(resumen_prediccion, "resumen_prediccion.json")

        return {
            "prediccion": prediccion_val,
            "riesgo": riesgo,
            "probabilidad": prob_alto_riesgo,
            "id_ejecucion": id_ejecucion,
            "timestamp": timestamp_iso,
            "tiempo_ejecucion_ms": round(tiempo_ms, 3),
            "alertas": {
                "alerta_tiempo": bool(alerta_tiempo),
                "alerta_outlier": bool(alerta_outlier),
                "alerta_volumen_diario": bool(alerta_volumen_diario),
                "alerta_error": False,
            },
            "outliers_detectados": outlier_reasons,
        }

    except Exception as exc:
        tiempo_seg = time.perf_counter() - start_time
        tiempo_ms = tiempo_seg * 1000.0
        tb_str = traceback.format_exc()

        # Registrar excepción en MLflow
        try:
            with mlflow.start_run(run_name=f"Error_{id_ejecucion[:8]}"):
                mlflow.set_tag("id_ejecucion", id_ejecucion)
                mlflow.set_tag("timestamp", timestamp_iso)
                mlflow.set_tag("status", "FAILED")
                mlflow.set_tag("alerta_error", "SI")
                mlflow.set_tag("tipo_proceso", "Inferencia_Online")

                mlflow.log_metrics(
                    {
                        "tiempo_ejecucion_segundos": tiempo_seg,
                        "tiempo_ejecucion_ms": tiempo_ms,
                        "alerta_error": 1,
                        "ejecuciones_diarias": ejecuciones_diarias,
                    }
                )

                log_error_completo = (
                    f"EXCEPCIÓN EN INFERENCIA:\nId: {id_ejecucion}\n"
                    f"Timestamp: {timestamp_iso}\nDetalle: {str(exc)}\n\n"
                    f"Traceback:\n{tb_str}"
                )
                mlflow.log_text(log_error_completo, "log_error.txt")
                mlflow.log_text(
                    f"Fallo en ejecucion {id_ejecucion}: {str(exc)}", "log_ejecucion.txt"
                )
                mlflow.log_dict({"error": str(exc), "datos": datos_dict}, "datos_entrada.json")
        except Exception as mlf_err:
            print("Error al registrar fallo en MLflow:", mlf_err)

        raise HTTPException(
            status_code=500,
            detail={
                "id_ejecucion": id_ejecucion,
                "timestamp": timestamp_iso,
                "error": str(exc),
                "alerta_error": True,
            },
        )


@app.post("/simulate-error")
def simulate_error():
    """
    Endpoint para pruebas que simula una excepción controlada para
    demostrar la activación de 'alerta_error' y el registro de 'log_error.txt' en MLflow.
    """
    start_time = time.perf_counter()
    timestamp_iso = datetime.now().isoformat()
    id_ejecucion = str(uuid.uuid4())
    ejecuciones_diarias = get_daily_execution_count()
    tiempo_seg = time.perf_counter() - start_time
    tiempo_ms = tiempo_seg * 1000.0

    error_simulado = "ErrorSimulado: Fallo inducido de conexión con microservicio periférico"

    with mlflow.start_run(run_name=f"ErrorSimulado_{id_ejecucion[:8]}"):
        mlflow.set_tag("id_ejecucion", id_ejecucion)
        mlflow.set_tag("timestamp", timestamp_iso)
        mlflow.set_tag("status", "FAILED")
        mlflow.set_tag("alerta_error", "SI")
        mlflow.set_tag("tipo_proceso", "Simulacion_Error")

        mlflow.log_metrics(
            {
                "tiempo_ejecucion_segundos": tiempo_seg,
                "tiempo_ejecucion_ms": tiempo_ms,
                "alerta_error": 1,
                "ejecuciones_diarias": ejecuciones_diarias,
            }
        )

        mlflow.log_text(
            f"EXCEPCIÓN REGISTRADA:\nId: {id_ejecucion}\nError: {error_simulado}", "log_error.txt"
        )
        mlflow.log_text(
            f"Ejecución abortada por error simulado: {error_simulado}", "log_ejecucion.txt"
        )
        mlflow.log_dict({"simulacion": True, "id": id_ejecucion}, "datos_entrada.json")

    return {
        "id_ejecucion": id_ejecucion,
        "mensaje": "Error simulado registrado en MLflow con alerta_error=1",
        "log_error_generado": True,
    }


import os
import time
import uuid
import logging
import traceback

from datetime import datetime, date
from pathlib import Path

import joblib
import pandas as pd
import mlflow

from fastapi import FastAPI, HTTPException


# ============================================================
# 1. CONFIGURACIÓN GENERAL
# ============================================================

os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent


# ============================================================
# 2. CONFIGURACIÓN DEL MODELO
# ============================================================

_env_model_path = os.getenv("MODEL_PATH")

MODEL_CANDIDATES = [
    Path(_env_model_path) if _env_model_path else None,
    BASE_DIR / "artifacts" / "modelo.pkl",
    BASE_DIR / "pkl" / "modelo.pkl",
    BASE_DIR / "resources" / "pkl" / "modelo.pkl",
]

MODEL_PATH = next(
    (
        path.resolve()
        for path in MODEL_CANDIDATES
        if path is not None and path.is_file()
    ),
    None,
)

if MODEL_PATH is None:
    raise FileNotFoundError(
        "No se encontró el modelo. Rutas revisadas: "
        + ", ".join(
            str(path) for path in MODEL_CANDIDATES if path is not None
        )
    )

logger.info("Cargando modelo desde: %s", MODEL_PATH)

modelo = joblib.load(MODEL_PATH)

logger.info("Modelo cargado correctamente")


# ============================================================
# 3. CONFIGURACIÓN DE MLFLOW
# ============================================================

MLFLOW_DIR = BASE_DIR / "notebooks"
MLFLOW_DIR.mkdir(parents=True, exist_ok=True)

MLRUNS_DIR = BASE_DIR / "mlruns"
MLRUNS_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = MLFLOW_DIR / "mlflow.db"

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{DB_PATH.as_posix()}",
)

EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME",
    "Heart Disease Prediction",
)

MLFLOW_READY = False


def initialize_mlflow():
    """
    Configura el Tracking URI e inicializa el experimento.

    Se puede ejecutar más de una vez sin crear experimentos
    duplicados porque set_experiment reutiliza el existente.
    """
    global MLFLOW_READY

    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

        mlflow.set_experiment(EXPERIMENT_NAME)

        MLFLOW_READY = True

        logger.info(
            "MLflow inicializado correctamente. URI: %s",
            mlflow.get_tracking_uri(),
        )

        logger.info(
            "Experimento activo: %s",
            EXPERIMENT_NAME,
        )

        return True

    except Exception:
        MLFLOW_READY = False

        logger.exception(
            "No fue posible inicializar MLflow"
        )

        return False


def ensure_mlflow():
    """
    Comprueba que MLflow esté inicializado.
    Reintenta si la inicialización anterior falló.
    """
    global MLFLOW_READY

    if not MLFLOW_READY:
        return initialize_mlflow()

    return True


# Inicializar MLflow al importar la aplicación.
# Esto permite que TestClient y Uvicorn compartan la misma configuración.
initialize_mlflow()


def registrar_evento_mlflow(
    run_name,
    tags,
    metrics,
    datos_dict=None,
    artifacts=None,
    params=None,
):
    """
    Registra una ejecución en MLflow.

    Retorna True si se completó el registro y False si falló.
    No propaga excepciones al proceso de inferencia.
    """
    if not ensure_mlflow():
        logger.error(
            "No se registró la ejecución porque MLflow no está disponible"
        )
        return False

    try:
        with mlflow.start_run(run_name=run_name):

            if tags:
                mlflow.set_tags(tags)

            if params:
                mlflow.log_params(params)

            if metrics:
                mlflow.log_metrics(metrics)

            if datos_dict is not None:
                mlflow.log_dict(
                    datos_dict,
                    "datos_entrada.json",
                )

            if artifacts:
                for nombre, contenido in artifacts.items():
                    if isinstance(contenido, dict):
                        mlflow.log_dict(
                            contenido,
                            nombre,
                        )
                    else:
                        mlflow.log_text(
                            str(contenido),
                            nombre,
                        )

        return True

    except Exception:
        logger.exception(
            "Error al registrar ejecución en MLflow: %s",
            run_name,
        )
        return False


# ============================================================
# 4. CONFIGURACIÓN FASTAPI
# ============================================================

app = FastAPI(
    title="API de Monitoreo e Inferencia de Cardiopatía Isquémica",
    description=(
        "Microservicio con trazabilidad completa y monitoreo "
        "de alertas inteligentes integrado a MLflow"
    ),
    version="2.0.0",
)


# ============================================================
# 5. CARACTERÍSTICAS DEL MODELO
# ============================================================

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


# ============================================================
# 6. LÍMITES CLÍNICOS
# ============================================================

CLINICAL_BOUNDS = {
    "age": {
        "min": 18.0,
        "max": 100.0,
        "desc": "Edad (años)",
    },
    "sex": {
        "valid": [0, 1],
        "desc": "Sexo (0: Femenino, 1: Masculino)",
    },
    "chest_pain_type": {
        "valid": [1, 2, 3, 4],
        "desc": "Tipo dolor pecho (1: TA, 2: ATA, 3: NAP, 4: ASY)",
    },
    "resting_bp_s": {
        "min": 60.0,
        "max": 200.0,
        "desc": "Presión arterial sistólica en reposo (mm Hg)",
    },
    "cholesterol": {
        "min": 80.0,
        "max": 500.0,
        "desc": "Colesterol sérico (mg/dl)",
    },
    "fasting_blood_sugar": {
        "valid": [0, 1],
        "desc": "Glucemia en ayunas > 120 mg/dl (0/1)",
    },
    "resting_ecg": {
        "valid": [0, 1, 2],
        "desc": "Electrocardiograma en reposo (0: Normal, 1: ST-T, 2: HVI)",
    },
    "max_heart_rate": {
        "min": 50.0,
        "max": 220.0,
        "desc": "Frecuencia cardíaca máxima alcanzada (ppm)",
    },
    "exercise_angina": {
        "valid": [0, 1],
        "desc": "Angina inducida por ejercicio (0: No, 1: Sí)",
    },
    "oldpeak": {
        "min": -2.6,
        "max": 6.2,
        "desc": "Depresión del segmento ST inducida por ejercicio",
    },
    "ST_slope": {
        "valid": [0, 1, 2, 3],
        "desc": "Pendiente del segmento ST",
    },
}


# ============================================================
# 7. UMBRALES DE MONITOREO
# ============================================================

UMBRAL_TIEMPO_ALERTA_SEG = 0.5
UMBRAL_VOLUMEN_DIARIO = 100

DAILY_STATS = {
    "current_date": str(date.today()),
    "count": 0,
}


def get_daily_execution_count() -> int:
    today_str = str(date.today())

    if DAILY_STATS["current_date"] != today_str:
        DAILY_STATS["current_date"] = today_str
        DAILY_STATS["count"] = 0

    DAILY_STATS["count"] += 1

    return DAILY_STATS["count"]


# ============================================================
# 8. DETECCIÓN DE OUTLIERS
# ============================================================

def check_outliers(data_dict: dict) -> tuple:
    """
    Detecta valores fuera de los límites clínicos definidos.
    """
    reasons = []

    for var, rules in CLINICAL_BOUNDS.items():

        val = data_dict.get(var)

        if val is None:
            continue

        try:
            val_num = float(val)

        except (ValueError, TypeError):
            reasons.append(
                f"{var}='{val}' no es un valor numérico válido"
            )
            continue

        if "valid" in rules:

            if val_num != int(val_num) or int(val_num) not in rules["valid"]:
                reasons.append(
                    f"{var}={val_num} fuera de categorías esperadas "
                    f"{rules['valid']}"
                )

        if "min" in rules and val_num < rules["min"]:

            reasons.append(
                f"{var}={val_num} inferior al límite fisiológico "
                f"({rules['min']} {rules['desc']})"
            )

        if "max" in rules and val_num > rules["max"]:

            reasons.append(
                f"{var}={val_num} superior al límite clínico plausible "
                f"({rules['max']} {rules['desc']})"
            )

    return len(reasons) > 0, reasons


# ============================================================
# 9. GENERACIÓN DE LOGS
# ============================================================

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
                f"  * Alerta Tiempo       : "
                f"{'ACTIVADA (Anómalo)' if alerta_tiempo else 'NORMAL'} "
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


# ============================================================
# 10. REGISTRO DE ERRORES
# ============================================================

def registrar_error_mlflow(
    error,
    id_ejecucion,
    timestamp_iso,
    tiempo_seg,
    ejecuciones_diarias,
    datos_dict=None,
    traceback_text=None,
):
    """
    Registra un error sin sustituir la excepción original.
    """
    if traceback_text is None:
        traceback_text = traceback.format_exc()

    log_error_completo = (
        f"EXCEPCIÓN EN INFERENCIA:\n"
        f"Id: {id_ejecucion}\n"
        f"Timestamp: {timestamp_iso}\n"
        f"Detalle: {str(error)}\n\n"
        f"Traceback:\n{traceback_text}"
    )

    return registrar_evento_mlflow(
        run_name=f"Error_{id_ejecucion[:8]}",
        tags={
            "id_ejecucion": id_ejecucion,
            "timestamp": timestamp_iso,
            "status": "FAILED",
            "alerta_error": "SI",
            "tipo_proceso": "Inferencia_Online",
        },
        metrics={
            "tiempo_ejecucion_segundos": tiempo_seg,
            "tiempo_ejecucion_ms": tiempo_seg * 1000.0,
            "alerta_error": 1,
            "ejecuciones_diarias": ejecuciones_diarias,
        },
        datos_dict=datos_dict,
        artifacts={
            "log_error.txt": log_error_completo,
            "log_ejecucion.txt": (
                f"Fallo en ejecución {id_ejecucion}: {str(error)}"
            ),
        },
    )


# ============================================================
# 11. ENDPOINT HEALTH Y STATUS
# ============================================================

@app.get("/health")
@app.get("/status")
def status():

    return {
        "status": "healthy",
        "mensaje": "API de predicción de riesgo de cardiopatía isquémica activa",
        "estado": "online",
        "model_path": str(MODEL_PATH),
        "app_version": os.getenv("APP_VERSION", "1.0.0"),
        "model_version": os.getenv("MODEL_VERSION", "1.0.0"),
        "mlflow_tracking_uri": MLFLOW_TRACKING_URI,
        "mlflow_experiment": EXPERIMENT_NAME,
        "ejecuciones_acumuladas_hoy": DAILY_STATS["count"],
        "fecha": DAILY_STATS["current_date"],
    }


# ============================================================
# 12. ENDPOINT INDICADORES
# ============================================================

@app.get("/indicadores")
def get_indicadores():

    return {
        "indicadores_desempeno": {
            "Precision": (
                "Proporción de predicciones de alto riesgo que son verdaderamente positivas."
            ),
            "Recall": (
                "Proporción de casos reales de alto riesgo detectados correctamente por el modelo."
            ),
            "F1_Score": (
                "Media armónica balanceada entre Precision y Recall."
            ),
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
            "Tiempo": (
                f"Se activa si la latencia supera "
                f"{UMBRAL_TIEMPO_ALERTA_SEG * 1000} ms."
            ),
            "Datos_outliers": (
                "Se activa si los valores no cumplen con límites fisiológicos plausibles."
            ),
            "Numero_ejecuciones_diarias": (
                f"Se activa si el volumen diario supera "
                f"{UMBRAL_VOLUMEN_DIARIO} solicitudes."
            ),
            "Alerta_errores": (
                "Se activa ante fallos de formato, modelo o recursos (status=FAILED)."
            ),
        },
    }


# ============================================================
# 13. ENDPOINT PREDICT
# ============================================================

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

    timestamp_iso = datetime.now().isoformat()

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

        # ----------------------------------------------------
        # 1. Detección de outliers
        # ----------------------------------------------------

        is_outlier, outlier_reasons = check_outliers(datos_dict)

        # ----------------------------------------------------
        # 2. Preparación del DataFrame
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # 3. Inferencia
        # ----------------------------------------------------

        prediccion_val = int(modelo.predict(df_input)[0])

        probabilidades = modelo.predict_proba(df_input)[0]

        clases = list(modelo.classes_)

        if 1 not in clases or 0 not in clases:
            raise ValueError(
                f"El modelo no contiene las clases binarias esperadas: {clases}"
            )

        indice_alto = clases.index(1)
        indice_bajo = clases.index(0)

        prob_alto_riesgo = float(probabilidades[indice_alto])

        prob_bajo_riesgo = float(probabilidades[indice_bajo])

        riesgo = (
            "Alto riesgo de enfermedad cardiaca"
            if prediccion_val == 1
            else "Bajo riesgo de enfermedad cardiaca"
        )

        # ----------------------------------------------------
        # 4. Tiempo de ejecución
        # ----------------------------------------------------

        tiempo_seg = time.perf_counter() - start_time

        tiempo_ms = tiempo_seg * 1000.0

        # ----------------------------------------------------
        # 5. Alertas inteligentes
        # ----------------------------------------------------

        alerta_tiempo = int(
            tiempo_seg > UMBRAL_TIEMPO_ALERTA_SEG
        )

        alerta_outlier = int(is_outlier)

        alerta_volumen_diario = int(
            ejecuciones_diarias > UMBRAL_VOLUMEN_DIARIO
        )

        alerta_error = 0

        # ----------------------------------------------------
        # 6. Generación de logs
        # ----------------------------------------------------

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

        log_error_texto = (
            "null\n"
            "Sin errores ni excepciones registradas durante la ejecución."
        )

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

        # ----------------------------------------------------
        # 7. Registro en MLflow
        # ----------------------------------------------------

        mlflow_registrado = registrar_evento_mlflow(
            run_name=f"Inferencia_{id_ejecucion[:8]}",
            tags={
                "id_ejecucion": id_ejecucion,
                "timestamp": timestamp_iso,
                "riesgo": riesgo,
                "status": "SUCCESS",
                "alerta_tiempo": "SI" if alerta_tiempo else "NO",
                "alerta_outlier": "SI" if alerta_outlier else "NO",
                "alerta_error": "NO",
                "alerta_volumen": (
                    "SI" if alerta_volumen_diario else "NO"
                ),
                "tipo_proceso": "Inferencia_Online",
            },
            params={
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
            },
            metrics={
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
            },
            datos_dict=datos_dict,
            artifacts={
                "log_ejecucion.txt": log_ejecucion_texto,
                "log_error.txt": log_error_texto,
                "resumen_prediccion.json": resumen_prediccion,
            },
        )

        if not mlflow_registrado:
            logger.warning(
                "Predicción %s completada, pero no registrada en MLflow",
                id_ejecucion,
            )

        # ----------------------------------------------------
        # 8. Respuesta API
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # 9. Manejo de errores de inferencia
        # ----------------------------------------------------

        tiempo_seg = time.perf_counter() - start_time

        tb_str = traceback.format_exc()

        logger.exception(
            "Error durante la inferencia. ID: %s",
            id_ejecucion,
        )

        registrar_error_mlflow(
            error=exc,
            id_ejecucion=id_ejecucion,
            timestamp_iso=timestamp_iso,
            tiempo_seg=tiempo_seg,
            ejecuciones_diarias=ejecuciones_diarias,
            datos_dict=datos_dict,
            traceback_text=tb_str,
        )

        raise HTTPException(
            status_code=500,
            detail={
                "id_ejecucion": id_ejecucion,
                "timestamp": timestamp_iso,
                "error": str(exc),
                "alerta_error": True,
            },
        )


# ============================================================
# 14. ENDPOINT SIMULACIÓN DE ERROR
# ============================================================

@app.post("/simulate-error")
def simulate_error():

    start_time = time.perf_counter()

    timestamp_iso = datetime.now().isoformat()

    id_ejecucion = str(uuid.uuid4())

    ejecuciones_diarias = get_daily_execution_count()

    tiempo_seg = time.perf_counter() - start_time

    error_simulado = (
        "ErrorSimulado: Fallo inducido de conexión "
        "con microservicio periférico"
    )

    # La prueba exige que el evento quede registrado.
    # Si MLflow falla, no se afirma que se haya generado el log.
    registrado = registrar_evento_mlflow(
        run_name=f"ErrorSimulado_{id_ejecucion[:8]}",
        tags={
            "id_ejecucion": id_ejecucion,
            "timestamp": timestamp_iso,
            "status": "FAILED",
            "alerta_error": "SI",
            "tipo_proceso": "Simulacion_Error",
        },
        metrics={
            "tiempo_ejecucion_segundos": tiempo_seg,
            "tiempo_ejecucion_ms": tiempo_seg * 1000.0,
            "alerta_error": 1,
            "ejecuciones_diarias": ejecuciones_diarias,
        },
        datos_dict={
            "simulacion": True,
            "id": id_ejecucion,
        },
        artifacts={
            "log_error.txt": (
                f"EXCEPCIÓN REGISTRADA:\n"
                f"Id: {id_ejecucion}\n"
                f"Error: {error_simulado}"
            ),
            "log_ejecucion.txt": (
                f"Ejecución abortada por error simulado: {error_simulado}"
            ),
        },
    )

    if not registrado:
        raise HTTPException(
            status_code=500,
            detail={
                "id_ejecucion": id_ejecucion,
                "error": "No fue posible registrar el error simulado en MLflow",
            },
        )

    return {
        "id_ejecucion": id_ejecucion,
        "mensaje": "Error simulado registrado en MLflow con alerta_error=1",
        "log_error_generado": True,
    }

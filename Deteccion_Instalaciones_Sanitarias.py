from ultralytics import YOLO
import cv2
import os
import json
import time
from collections import deque
from datetime import datetime

# ==========================================================
# CONFIGURACION
# ==========================================================
BASE = os.path.dirname(os.path.abspath(__file__))
MODELO = os.path.join(BASE, "best.pt")
# Elige UNA fuente de video:
# FUENTE = 0                                  # Webcam
FUENTE = "http://192.168.1.62:4747/video"     # DroidCam 
# FUENTE = os.path.join(BASE, "video.mp4")    # Video pregrabado

CONF = 0.50          # confianza minima para aceptar una deteccion
VENTANA = 10        # frames usados para estabilizar el resultado
MIN_VISTO = 3       # una clase cuenta como "presente" si aparece en >=3 de los ultimos 10 frames

# Clases exigidas (deben llamarse EXACTAMENTE igual que en tu data.yaml)
REQUERIDAS = ["TUBO PVC", "CODO PVC", "UNION PVC", "WINCHA"]

CARPETA_EVIDENCIAS = os.path.join(BASE, "evidencias")
os.makedirs(CARPETA_EVIDENCIAS, exist_ok=True)

# ==========================================================
# CARGA DEL MODELO
# ==========================================================
model = YOLO(MODELO)
print("Clases del modelo:", model.names)

faltantes_nombre = [c for c in REQUERIDAS if c not in model.names.values()]
if faltantes_nombre:
    print("AVISO: estas clases de REQUERIDAS no existen en el modelo:", faltantes_nombre)
    print("Corrige los nombres para que coincidan con la lista de arriba.")

cap = cv2.VideoCapture(FUENTE)
if not cap.isOpened():
    print("No se pudo abrir la fuente de video")
    exit()

# ==========================================================
# VARIABLES DE ESTADO
# ==========================================================
historial = {c: deque(maxlen=VENTANA) for c in REQUERIDAS}
estadisticas = {c: {"frames_detectada": 0, "suma_conf": 0.0, "conf_max": 0.0} for c in REQUERIDAS}
total_frames = 0
inicio = time.time()


def texto(img, msg, pos, color, escala=0.65):
    """Dibuja texto con fondo oscuro para que se lea sobre cualquier imagen."""
    (w, h), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, escala, 2)
    x, y = pos
    cv2.rectangle(img, (x - 4, y - h - 6), (x + w + 4, y + 6), (0, 0, 0), -1)
    cv2.putText(img, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, 2)


def construir_resumen(presentes):
    faltan = [c for c in REQUERIDAS if c not in presentes]
    return {
        "fecha_hora": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "presentes": [c for c in REQUERIDAS if c in presentes],
        "faltantes": faltan,
        "estado": "COMPLETO" if not faltan else "INCOMPLETO",
    }


# ==========================================================
# BUCLE PRINCIPAL
# ==========================================================
presentes = set()
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Fin del video o no se pudo leer el frame")
        break

    total_frames += 1
    results = model(frame, conf=CONF, verbose=False)
    annotated = results[0].plot()      # cajas + nombre de clase + confianza

    # Mejor confianza por clase en este frame
    conf_frame = {}
    for box in results[0].boxes:
        nombre = model.names[int(box.cls)]
        conf_frame[nombre] = max(conf_frame.get(nombre, 0.0), float(box.conf))

    # Estabilizacion y estadisticas
    for c in REQUERIDAS:
        visto = c in conf_frame
        historial[c].append(1 if visto else 0)
        if visto:
            estadisticas[c]["frames_detectada"] += 1
            estadisticas[c]["suma_conf"] += conf_frame[c]
            estadisticas[c]["conf_max"] = max(estadisticas[c]["conf_max"], conf_frame[c])

    presentes = {c for c in REQUERIDAS if sum(historial[c]) >= MIN_VISTO}

    # Panel de verificacion
    y = 30
    for c in REQUERIDAS:
        ok = c in presentes
        estado = "OK" if ok else "NO DETECTADO"
        extra = f" ({conf_frame[c]:.2f})" if c in conf_frame else ""
        texto(annotated, f"{c}: {estado}{extra}", (10, y), (0, 200, 0) if ok else (0, 0, 255))
        y += 32

    # Interpretacion y recomendacion
    faltan = [c for c in REQUERIDAS if c not in presentes]
    y += 10
    if faltan:
        texto(annotated, "ALERTA: falta " + ", ".join(faltan), (10, y), (0, 0, 255), 0.7)
        texto(annotated, "Verificar materiales antes de iniciar la instalacion", (10, y + 34), (0, 165, 255), 0.6)
    else:
        texto(annotated, "KIT COMPLETO: listo para instalacion sanitaria", (10, y), (0, 200, 0), 0.7)

    cv2.imshow("Instalaciones Sanitarias - YOLO11", annotated)

    tecla = cv2.waitKey(1) & 0xFF
    if tecla == 27:                      # ESC = salir
        break
    if tecla in (ord("s"), ord("S")):    # S = guardar captura + resumen
        marca = datetime.now().strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(os.path.join(CARPETA_EVIDENCIAS, f"captura_{marca}.jpg"), annotated)
        with open(os.path.join(CARPETA_EVIDENCIAS, f"captura_{marca}.json"), "w", encoding="utf-8") as f:
            json.dump(construir_resumen(presentes), f, indent=2, ensure_ascii=False)
        print("Captura guardada:", marca)

cap.release()
cv2.destroyAllWindows()

# ==========================================================
# REPORTE DE SESION (se entrega a un LLM: ChatGPT, Gemini, Copilot)
# ==========================================================
duracion = time.time() - inicio
reporte = {
    "proyecto": "Instalaciones sanitarias - reconocimiento de elementos",
    "fecha_hora": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "duracion_segundos": round(duracion, 1),
    "frames_analizados": total_frames,
    "umbral_confianza": CONF,
    "estado_final": construir_resumen(presentes),
    "detalle_por_clase": {
        c: {
            "porcentaje_frames_detectada": round(100 * e["frames_detectada"] / max(total_frames, 1), 1),
            "confianza_promedio": round(e["suma_conf"] / e["frames_detectada"], 3) if e["frames_detectada"] else 0,
            "confianza_maxima": round(e["conf_max"], 3),
        }
        for c, e in estadisticas.items()
    },
}

ruta_reporte = os.path.join(CARPETA_EVIDENCIAS, "reporte_sesion.json")
with open(ruta_reporte, "w", encoding="utf-8") as f:
    json.dump(reporte, f, indent=2, ensure_ascii=False)

print("\nReporte guardado en:", ruta_reporte)
print(json.dumps(reporte, indent=2, ensure_ascii=False))

# Generar reporte con IA Generativa (Gemini)
try:
    import generar_reporte_ia
    generar_reporte_ia.main(ruta_reporte)
except Exception as e:
    print("No se pudo generar el reporte con IA:", e)

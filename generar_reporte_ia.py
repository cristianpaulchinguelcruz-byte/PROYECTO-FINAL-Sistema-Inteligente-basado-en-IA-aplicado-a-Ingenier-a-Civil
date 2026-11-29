"""
Genera un reporte tecnico con IA Generativa (Gemini) a partir del
archivo evidencias/reporte_sesion.json que produce el script de deteccion.

Uso:
    python generar_reporte_ia.py                       # usa evidencias/reporte_sesion.json
    python generar_reporte_ia.py ruta/otro_reporte.json

API key (gratuita, desde Google AI Studio) - elige UNA opcion:
    1) Variable de entorno GEMINI_API_KEY
    2) Archivo gemini_key.txt junto a este script (NO subirlo a GitHub)

Si no hay API key o no hay internet, genera un reporte local basado en reglas
para que el sistema nunca se quede sin salida.
"""
import json
import os
import sys
from datetime import datetime

BASE = os.path.dirname(os.path.abspath(__file__))
CARPETA_EVIDENCIAS = os.path.join(BASE, "evidencias")
RUTA_REPORTE = os.path.join(CARPETA_EVIDENCIAS, "reporte_sesion.json")

# Se prueban en orden; si uno no esta disponible en tu cuenta, pasa al siguiente.
MODELOS = ["gemini-3.5-flash", "gemini-2.5-flash", "gemini-3.8-flash", "gemini-2.0-flash"]

# Consecuencia tecnica de que falte cada elemento (reglas de negocio)
IMPACTO = {
    "TUBO PVC": "no hay tuberia para tender la red; no se puede iniciar el tramo.",
    "CODO PVC": "no se pueden hacer cambios de direccion en la red sanitaria.",
    "UNION PVC": "no se pueden empalmar tramos de tuberia; riesgo de fugas o improvisacion.",
    "WINCHA": "no se pueden verificar longitudes ni pendientes; riesgo de errores de medicion.",
}


def obtener_api_key():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key:
        return key.strip()
    ruta = os.path.join(BASE, "gemini_key.txt")
    if os.path.exists(ruta):
        with open(ruta, encoding="utf-8") as f:
            return f.read().strip()
    return None


def construir_prompt(datos):
    return f"""Eres un supervisor de obra especializado en instalaciones sanitarias.
Un sistema de vision computacional (YOLO11) reviso con una camara los materiales y
herramientas disponibles en el frente de trabajo. Los elementos que debe haber son:
TUBO PVC, CODO PVC, UNION PVC y WINCHA (cinta metrica).

Datos de la sesion de deteccion (JSON):
{json.dumps(datos, indent=2, ensure_ascii=False)}

Con base UNICAMENTE en esos datos, redacta en espanol un reporte tecnico breve con estas secciones:
1. Resumen de la inspeccion (estado final, duracion, frames analizados).
2. Observaciones (que elementos se detectaron, con que confianza y en que porcentaje de frames).
3. Alertas (elementos faltantes o con deteccion poco confiable; si todo esta completo, indicalo).
4. Recomendaciones (acciones concretas para el supervisor antes de iniciar la instalacion).
5. Conclusion (una frase: apto o no apto para iniciar el trabajo).

Reglas: no inventes datos que no esten en el JSON; si una confianza promedio es menor a 0.7
mencionalo como deteccion poco confiable; usa un tono profesional y conciso (maximo 300 palabras)."""


def reporte_local(datos):
    """Reporte basado en reglas, sin IA. Se usa si Gemini no esta disponible."""
    estado = datos.get("estado_final", {})
    faltan = estado.get("faltantes", [])
    detalle = datos.get("detalle_por_clase", {})
    lineas = [
        "# Reporte de inspeccion (generado por reglas, sin IA)",
        "",
        f"- Fecha: {datos.get('fecha_hora', '-')}",
        f"- Duracion: {datos.get('duracion_segundos', '-')} s | Frames: {datos.get('frames_analizados', '-')}",
        f"- Estado final: **{estado.get('estado', '-')}**",
        "",
        "## Observaciones",
    ]
    for clase, d in detalle.items():
        lineas.append(
            f"- {clase}: detectada en {d['porcentaje_frames_detectada']}% de los frames, "
            f"confianza promedio {d['confianza_promedio']}."
        )
    lineas += ["", "## Alertas"]
    if faltan:
        for c in faltan:
            lineas.append(f"- ALERTA: falta {c}: {IMPACTO.get(c, 'verificar disponibilidad.')}")
    else:
        lineas.append("- Sin alertas: los 4 elementos fueron detectados.")
    lineas += ["", "## Recomendacion"]
    if faltan:
        lineas.append("Reponer los elementos faltantes y repetir la verificacion antes de iniciar la instalacion.")
    else:
        lineas.append("El frente de trabajo cuenta con los materiales requeridos. Puede iniciar la instalacion.")
    return "\n".join(lineas)


def consultar_gemini(prompt, api_key):
    from google import genai  # pip install -U google-genai

    client = genai.Client(api_key=api_key)
    ultimo_error = None
    for modelo in MODELOS:
        try:
            resp = client.models.generate_content(model=modelo, contents=prompt)
            if resp.text:
                return resp.text, modelo
        except Exception as e:  # modelo no disponible, cuota, red, etc.
            ultimo_error = e
            print(f"  [{modelo}] no disponible: {str(e)[:120]}")
    raise RuntimeError(f"Ningun modelo respondio. Ultimo error: {ultimo_error}")


def main(ruta_json=RUTA_REPORTE):
    if not os.path.exists(ruta_json):
        print("No existe", ruta_json, "- ejecuta primero el script de deteccion.")
        return None

    with open(ruta_json, encoding="utf-8") as f:
        datos = json.load(f)

    texto, origen = None, None
    api_key = obtener_api_key()
    if api_key:
        try:
            print("Consultando a Gemini...")
            texto, modelo = consultar_gemini(construir_prompt(datos), api_key)
            origen = f"Gemini ({modelo})"
        except Exception as e:
            print("No se pudo usar Gemini:", e)
    else:
        print("No se encontro GEMINI_API_KEY ni gemini_key.txt.")

    if texto is None:
        texto, origen = reporte_local(datos), "reglas locales (sin IA)"

    marca = datetime.now().strftime("%Y%m%d_%H%M%S")
    salida = os.path.join(CARPETA_EVIDENCIAS, f"reporte_IA_{marca}.md")
    with open(salida, "w", encoding="utf-8") as f:
        f.write(f"<!-- Generado con: {origen} -->\n\n{texto}\n")

    print(f"\n=== REPORTE ({origen}) ===\n")
    print(texto)
    print("\nGuardado en:", salida)
    return salida


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else RUTA_REPORTE)

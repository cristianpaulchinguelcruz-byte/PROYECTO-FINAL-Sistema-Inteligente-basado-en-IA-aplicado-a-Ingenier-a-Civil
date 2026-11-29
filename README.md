# Verificación de materiales para instalaciones sanitarias con YOLO11

Sistema de visión computacional que revisa, con una cámara, si el frente de trabajo cuenta con los materiales y la herramienta necesarios para una instalación sanitaria. Cuando falta alguno, muestra una alerta en pantalla y, al terminar la sesión, genera un reporte con observaciones y recomendaciones mediante IA Generativa (Gemini).

![Sistema con las cuatro piezas detectadas](img/kit_completo.jpg)

Proyecto final · Universidad Tecnológica del Perú · 2026

## Contenido

[Integrantes](#integrantes) · [Problema](#problema) · [Objetivo](#objetivo) · [Clases detectadas](#clases-detectadas) · [Dataset](#dataset) · [Entrenamiento](#entrenamiento) · [Funcionamiento](#funcionamiento-del-sistema) · [Resultados](#resultados) · [Capturas](#capturas-del-sistema) · [Tecnologías](#tecnologías-utilizadas) · [Ejecución](#cómo-ejecutarlo) · [Estructura](#estructura-del-repositorio) · [Limitaciones](#limitaciones-y-mejoras) · [Enlaces](#enlaces)

## Integrantes

1. Chinguel Cruz, Cristian Paul
2. Farfan Ramos, Marcos Daniel
3. Huaman Velasquez, Jesus Teodoro
4. Lopez Valdiviezo, Fabian Edu

## Problema

Antes de instalar una red de agua o desagüe, el frente de trabajo debe contar con todos los materiales y con la herramienta de medición. Comprobarlo a simple vista es lento y está sujeto a olvidos. Si falta una pieza, la cuadrilla se detiene o improvisa, y eso genera retrasos, fugas y retrabajo.

**Situación de Ingeniería Civil:** instalaciones sanitarias, apoyo al reconocimiento de elementos para redes sanitarias.

## Objetivo

Detectar automáticamente cuatro elementos con YOLO11, determinar cuáles faltan y generar una alerta y un reporte técnico con recomendaciones para el supervisor.

## Clases detectadas

| Clase | Función en la instalación |
|---|---|
| `TUBO PVC` | Conduce el agua o el desagüe a lo largo de la red |
| `CODO PVC` | Cambia la dirección de la tubería |
| `UNION PVC` | Empalma dos tramos de tubo |
| `WINCHA` | Mide longitudes y pendientes antes de cortar |

## Dataset

Dataset propio, fotografiado por el equipo con celular y etiquetado en Roboflow. Incluye variación de superficies, ángulos, distancias e iluminación, además de escenas con personas sosteniendo las piezas.

| Versión | Imágenes | Train | Valid | Test |
|---|---|---|---|---|
| v1 | 650 | 455 | 130 | 65 |
| v2 | 1570 | 1375 | 130 | 65 |
| **v3 (usada)** | **2368** | **2173** | **130** | **65** |

- **Imágenes originales:** 1570. La versión 3 amplía el conjunto de entrenamiento a 2173 imágenes con aumento de datos de Roboflow; validación y test no se modifican.
- **Equilibrio (v3, train):** entre 1141 y 1196 cajas por clase.
- **Formato:** YOLOv11. El dataset completo no se sube al repositorio por su tamaño; las capturas de ejemplo están en `img/`.

## Entrenamiento

| Parámetro | Valor |
|---|---|
| Modelo base | `yolo11s.pt` |
| Épocas | 100 (máximo) |
| Tamaño de imagen | 640 |
| Batch | 16 |
| Patience | 20 |
| Entorno | Google Colab, GPU Tesla T4 |
| Duración | 0.973 horas (100 épocas completas) |

El notebook está en [`notebooks/`](notebooks/) y el modelo final en [`best.pt`](best.pt).

## Funcionamiento del sistema

```
Cámara (DroidCam / webcam / video)
        │
        ▼
   YOLO11s  ──►  cajas + clase + confianza
        │
        ▼
 Reglas de decisión
   · se descartan las detecciones con confianza menor a 0.50
   · una pieza se considera presente si aparece en 3 de los últimos 10 cuadros
   · si falta alguna: alerta en pantalla
        │
        ▼
 reporte_sesion.json ──► Gemini ──► reporte_IA_<fecha>.md
```

- **En pantalla:** panel OK / NO DETECTADO por clase (con la confianza del cuadro actual) y, según el caso, una alerta que pide verificar los materiales o el mensaje de kit completo.
- **Registro:** durante la sesión se acumula, por clase, el porcentaje de cuadros con detección y la confianza promedio y máxima. Al terminar se guarda todo en `reporte_sesion.json`, de modo que el reporte describe la sesión completa.
- **IA Generativa:** `generar_reporte_ia.py` envía el resumen de la sesión a Gemini (modelo `gemini-3.5-flash` en la prueba realizada) y guarda observaciones, alertas, recomendaciones y conclusión. Si no hay clave o conexión, genera un reporte local basado en reglas, que además indica la consecuencia técnica de cada pieza faltante.

## Resultados

### Métricas

Conjunto de validación (130 imágenes, 226 instancias):

| Métrica | v2 (1570 img) | v3 (2368 img) |
|---|---|---|
| Precisión | 0.975 | 0.982 |
| Recall | 0.987 | 0.987 |
| mAP50 | 0.982 | 0.981 |
| mAP50-95 | 0.934 | 0.934 |

| Clase | mAP50 v2 | mAP50-95 v2 | mAP50 v3 | mAP50-95 v3 |
|---|---|---|---|---|
| CODO PVC | 0.995 | 0.987 | 0.995 | 0.989 |
| TUBO PVC | 0.995 | 0.962 | 0.995 | 0.949 |
| UNION PVC | 0.995 | 0.977 | 0.995 | 0.979 |
| WINCHA | 0.942 | 0.809 | 0.941 | 0.820 |

**Velocidad.** En el entrenamiento, el modelo tarda 1.4 ms en preprocesar, 6.6 ms en inferir y 3.3 ms en postprocesar cada imagen (GPU T4). En la prueba en vivo con cámara, el sistema procesó 879 cuadros en 37.9 s, es decir, unos 23 FPS en promedio (calculado a partir del reporte de la sesión).

### Resultado final del entrenamiento

Salida de Google Colab al terminar las 100 épocas (modelo `best.pt`, evaluado en validación):

![Resultados del entrenamiento en Colab](img/resultados_entrenamiento.png)

### Análisis

- **CODO PVC, TUBO PVC y UNION PVC:** recall de 1.0 y precisión superior a 0.98. En validación no se escapó ninguna pieza y casi no hubo detecciones equivocadas.
- **WINCHA:** es la clase más débil. Su recall de 0.948 indica falsos negativos (unas 3 de las 58 wincha de validación no se detectaron) y su precisión de 0.945 indica falsos positivos (alrededor del 5 % de sus detecciones no eran wincha). Su mAP50-95 de 0.820 muestra además que las cajas están menos ajustadas que en las otras clases.
- **Umbral único:** el sistema usa el mismo umbral (0.50) para las cuatro clases, por lo que la mayor debilidad de la wincha no se compensa en las reglas de decisión. Fijar un umbral propio por clase es una de las mejoras propuestas.
- **Prueba en vivo:** en la sesión analizada, las cuatro piezas se detectaron entre el 63.5 % y el 84.8 % de los cuadros. Como la detección por cuadro no es continua, el sistema no reacciona a un solo cuadro y aplica la ventana de 3 en 10 cuadros.

## Capturas del sistema

| Kit completo | Falta una pieza |
|---|---|
| ![Kit completo](img/kit_completo.jpg) | ![Pieza faltante](img/pieza_faltante.jpg) |

| Piezas sostenidas por una persona | Reporte generado por Gemini |
|---|---|
| ![Personas](img/personas_sostienen.jpg) | ![Reporte Gemini](img/reporte_gemini.png) |

## Tecnologías utilizadas

Python · OpenCV · YOLO11 (Ultralytics) · Roboflow · Google Colab · Visual Studio Code · GitHub · Gemini API (Google AI Studio)

## Cómo ejecutarlo

1. Clona el repositorio e instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
2. (Opcional, para el reporte con IA) crea una clave gratuita en [Google AI Studio](https://aistudio.google.com/apikey) y guárdala en la variable de entorno `GEMINI_API_KEY` o en un archivo `gemini_key.txt` junto a los scripts. **No subas ese archivo a GitHub.**
3. Elige la fuente de video en `Deteccion_Instalaciones_Sanitarias.py`: webcam, DroidCam (con la IP de tu celular) o un video.
4. Ejecuta:
   ```bash
   python Deteccion_Instalaciones_Sanitarias.py
   ```
   - `S`: guarda una captura y su resumen en `evidencias/`.
   - `ESC`: termina, guarda `reporte_sesion.json` y genera el reporte con IA.

## Estructura del repositorio

```
├── README.md
├── index.html                  # página del proyecto (GitHub Pages)
├── Deteccion_Instalaciones_Sanitarias.py
├── generar_reporte_ia.py
├── best.pt                     # modelo YOLO11 entrenado (v3)
├── requirements.txt
├── notebooks/                  # entrenamiento en Colab
├── img/                        # capturas y gráficos
└── evidencias/                 # ejemplos de reportes generados
```

## Limitaciones y mejoras

- Las fotos agregadas en la v2 se asignaron a entrenamiento, por lo que validación y test siguen siendo las del primer lote y miden poco las escenas con personas.
- El conjunto de test (65 imágenes) solo se usó para predicciones visuales; no se calcularon métricas sobre él.
- Solo se reconocen cuatro piezas de PVC gris; otros colores, diámetros o marcas no están cubiertos.
- El umbral de confianza (0.50) es el mismo para todas las clases.
- El sistema verifica presencia, no cantidad ni medidas.
- Mejoras propuestas: rebalancear validación y test con las escenas nuevas, evaluar el modelo sobre test, definir un umbral por clase (más exigente para la wincha), sumar piezas (válvulas, tees) y contar unidades por clase.

## Enlaces

- Página del proyecto: https://cristianpaulchinguelcruz-byte.github.io/PROYECTO-FINAL-Sistema-Inteligente-basado-en-IA-aplicado-a-Ingenier-a-Civil/
- Video explicativo: https://drive.google.com/drive/folders/1UY2waMYXsBum1KNW_pv2Zuqp0ano7QLy?usp=drive_link
- Informe técnico: https://drive.google.com/drive/folders/1TKjknaTxG3VkmnZHWS97bHeqEBrsEfql?usp=sharing

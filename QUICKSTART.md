# QUICKSTART - Entrenamiento YOLO v11

Guía rápida para entrenar un modelo YOLO v11 usando Docker.

## Requisitos Previos

- Docker instalado
- Dataset con imágenes y labels en formato YOLO
- Archivo `clases.txt` con las clases (una por línea)

## Estructura del Dataset

El dataset debe tener la siguiente estructura:

```
dataset/
├── imagen1.jpg
├── imagen1.txt          # Labels en formato YOLO
├── imagen2.jpg
├── imagen2.txt
├── ...
└── clases.txt           # Archivo con las clases (una por línea)
```

### Formato de Labels (YOLO)

Cada archivo `.txt` debe contener las anotaciones en formato YOLO:
```
class_id center_x center_y width height
class_id center_x center_y width height
...
```

Donde:
- `class_id`: Índice de la clase (0, 1, 2, ...)
- `center_x`, `center_y`, `width`, `height`: Coordenadas normalizadas (0-1)

### Formato de clases.txt

Una clase por línea:
```
persona
coche
bicicleta
...
```

## Construcción de la Imagen Docker

```bash
docker build -t yolo11-trainer .
```

## Ejecución del Entrenamiento

### Uso Básico

```bash
docker run --rm \
  --gpus all \
  -v /ruta/a/tu/dataset:/data/dataset:ro \
  -v /ruta/a/salida:/models/output \
  yolo11-trainer \
  --dataset_path /data/dataset \
  --out /models/output
```

### Con Parámetros Personalizados

```bash
docker run --rm \
  --gpus all \
  -v /ruta/a/tu/dataset:/data/dataset:ro \
  -v /ruta/a/salida:/models/output \
  yolo11-trainer \
  --dataset_path /data/dataset \
  --out /models/output \
  --epochs 200 \
  --imgsz 1280 \
  --batch 8 \
  --model yolo11m.pt
```

### Usando CPU (si tienes problemas con GPU)

```bash
docker run --rm \
  -v /ruta/a/tu/dataset:/data/dataset:ro \
  -v /ruta/a/salida:/models/output \
  yolo11-trainer \
  --dataset_path /data/dataset \
  --out /models/output \
  --device cpu \
  --batch 8
```

## Parámetros Disponibles

- `--dataset_path`: Ruta al directorio del dataset (requerido)
- `--out`: Ruta donde se guardarán los modelos (requerido)
- `--epochs`: Número de épocas (default: 100)
- `--imgsz`: Tamaño de imagen (default: 640)
- `--batch`: Tamaño del batch (default: 16)
- `--model`: Modelo base a usar (default: yolo11n.pt)
  - Opciones: `yolo11n.pt`, `yolo11s.pt`, `yolo11m.pt`, `yolo11l.pt`, `yolo11x.pt`
- `--device`: Dispositivo a usar (default: auto-detectar)
  - Opciones: `cpu`, `cuda`
  - Use `--device cpu` si tiene problemas de compatibilidad con GPU

## Ejemplo Completo

```bash
# 1. Construir la imagen
docker build -t yolo11-trainer .

# 2. Ejecutar entrenamiento
docker run --rm \
  --gpus all \
  -v /home/usuario/datasets/mi_dataset:/data/dataset:ro \
  -v /home/usuario/models:/models/output \
  yolo11-trainer \
  --dataset_path /data/dataset \
  --out /models/output \
  --epochs 150 \
  --imgsz 640 \
  --batch 16
```

## Salida del Entrenamiento

Los modelos entrenados se guardarán en:
```
{--out}/yolo11_training/
├── weights/
│   ├── best.pt          # Mejor modelo
│   └── last.pt          # Último checkpoint
├── results.png          # Gráficas de resultados
├── confusion_matrix.png # Matriz de confusión
└── ...
```

## Notas

- Si no tienes GPU, elimina `--gpus all` del comando docker run
- El script organiza automáticamente el dataset en train/val (80/20) si no está organizado
- Si el dataset ya tiene estructura train/val, se usará directamente
- El entrenamiento puede tardar varias horas dependiendo del tamaño del dataset y hardware
- Si tu GPU es antigua (CUDA capability < 7.0), el script detectará automáticamente y usará CPU, o puedes forzar CPU con `--device cpu`

## Solución de Problemas

### Error: "No se encontró clases.txt"
Asegúrate de que el archivo `clases.txt` esté en el directorio del dataset.

### Error: "CUDA out of memory"
Reduce el tamaño del batch con `--batch 8` o `--batch 4`.

### Error: "CUDA error: no kernel image is available for execution on the device"
Tu GPU no es compatible con la versión de PyTorch. Soluciones:
1. Usar CPU: Agrega `--device cpu` al comando
2. Reconstruir la imagen Docker (ya incluye PyTorch con CUDA 11.8 compatible con GPUs más antiguas)

### Error: "No module named 'ultralytics'"
Reconstruye la imagen Docker: `docker build -t yolo11-trainer .`

## Uso sin Docker (Local)

Si prefieres ejecutar sin Docker:

```bash
# Instalar dependencias
pip install -r requirements.txt

# Ejecutar entrenamiento
python train_yolo.py \
  --dataset_path /ruta/a/dataset \
  --out /ruta/a/salida \
  --epochs 100
```


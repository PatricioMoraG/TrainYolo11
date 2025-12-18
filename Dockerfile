FROM python:3.10-slim

# Instalar dependencias del sistema
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Establecer directorio de trabajo
WORKDIR /app

# Copiar archivos de requisitos
COPY requirements.txt .

# Instalar PyTorch con CUDA 11.8 (compatible con GPUs más antiguas)
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Instalar otras dependencias de Python
RUN pip install --no-cache-dir -r requirements.txt

# Copiar script de entrenamiento
COPY train_yolo.py .

# Hacer el script ejecutable
RUN chmod +x train_yolo.py

# Establecer variables de entorno
ENV PYTHONUNBUFFERED=1

# Punto de entrada
ENTRYPOINT ["python", "train_yolo.py"]


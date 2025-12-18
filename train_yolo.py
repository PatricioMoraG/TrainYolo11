#!/usr/bin/env python3
"""
Script para entrenar un modelo YOLO v11
Uso: python train_yolo.py --dataset_path /path/to/dataset --out /path/to/output
"""

import argparse
import os
import shutil
import torch
from pathlib import Path
from ultralytics import YOLO


def find_classes_file(dataset_path):
    """Busca el archivo de clases con diferentes nombres posibles"""
    dataset_path = Path(dataset_path)
    possible_names = ['clases.txt', 'classes.txt', 'labels.txt', 'class.txt', 'label.txt']
    
    for name in possible_names:
        file_path = dataset_path / name
        if file_path.exists():
            return file_path
    
    return None


def read_classes(classes_file):
    """Lee las clases desde el archivo clases.txt"""
    with open(classes_file, 'r', encoding='utf-8') as f:
        classes = [line.strip() for line in f.readlines() if line.strip()]
    return classes


def organize_dataset(dataset_path, output_path, clases_file):
    """
    Organiza el dataset en la estructura que YOLO espera:
    dataset/
        train/
            images/
            labels/
        val/
            images/
            labels/
    """
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)
    clases_file = Path(clases_file)
    
    # Crear estructura de directorios
    train_images = output_path / 'train' / 'images'
    train_labels = output_path / 'train' / 'labels'
    val_images = output_path / 'val' / 'images'
    val_labels = output_path / 'val' / 'labels'
    
    for dir_path in [train_images, train_labels, val_images, val_labels]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Buscar todas las imágenes
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    images = []
    for ext in image_extensions:
        images.extend(dataset_path.glob(f'*{ext}'))
        images.extend(dataset_path.glob(f'*{ext.upper()}'))
    
    # Buscar todos los archivos de labels (formato YOLO: .txt)
    label_files = list(dataset_path.glob('*.txt'))
    # Excluir el archivo de clases
    label_files = [f for f in label_files if f.name != clases_file.name]
    
    # Crear mapeo de imágenes a labels
    image_to_label = {}
    for img_path in images:
        # Buscar el label correspondiente (mismo nombre, extensión .txt)
        label_path = dataset_path / f"{img_path.stem}.txt"
        if label_path.exists() and label_path.name != clases_file.name:
            image_to_label[img_path] = label_path
    
    # Dividir en train (80%) y val (20%)
    total_images = len(image_to_label)
    if total_images == 0:
        raise ValueError(f"No se encontraron imágenes con sus labels correspondientes en {dataset_path}")
    
    split_idx = int(total_images * 0.8)
    
    items = list(image_to_label.items())
    
    # Copiar archivos de train
    for img_path, label_path in items[:split_idx]:
        shutil.copy2(img_path, train_images / img_path.name)
        shutil.copy2(label_path, train_labels / label_path.name)
    
    # Copiar archivos de val
    for img_path, label_path in items[split_idx:]:
        shutil.copy2(img_path, val_images / img_path.name)
        shutil.copy2(label_path, val_labels / label_path.name)
    
    # Copiar archivo de clases al directorio de salida
    shutil.copy2(clases_file, output_path / 'clases.txt')
    
    print(f"Dataset organizado: {len(items[:split_idx])} imágenes en train, {len(items[split_idx:])} en val")
    
    return str(output_path)


def create_yaml_config(dataset_path, classes, output_yaml):
    """Crea el archivo de configuración YAML para YOLO"""
    dataset_path = Path(dataset_path)
    
    train_path = dataset_path / 'train' / 'images'
    val_path = dataset_path / 'val' / 'images'
    
    yaml_content = f"""# Dataset configuration for YOLO v11
path: {dataset_path.absolute()}
train: train/images
val: val/images

# Classes
names:
"""
    for idx, class_name in enumerate(classes):
        yaml_content += f"  {idx}: {class_name}\n"
    
    with open(output_yaml, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    
    return output_yaml


def check_cuda_compatibility():
    """Verifica si CUDA está disponible y es compatible"""
    if not torch.cuda.is_available():
        return False, "CPU"
    
    try:
        # Intentar crear un tensor en CUDA para verificar compatibilidad
        test_tensor = torch.zeros(1).cuda()
        del test_tensor
        torch.cuda.empty_cache()
        return True, "cuda"
    except Exception as e:
        print(f"Advertencia: CUDA no es compatible con esta GPU: {e}")
        print("Usando CPU en su lugar...")
        return False, "cpu"


def train_model(dataset_path, output_path, epochs=100, imgsz=640, batch=16, model_name='yolo11n.pt', device=None):
    
    """
    Entrena el modelo YOLO v11
    
    Args:
        dataset_path: Path al dataset organizado
        output_path: Path donde guardar los modelos
        epochs: Número de épocas de entrenamiento
        imgsz: Tamaño de imagen
        batch: Tamaño del batch
        model_name: Nombre del modelo base a usar
        device: Dispositivo a usar ('cuda', 'cpu', o None para auto-detectar)
    """
    # Leer clases
    clases_file = Path(dataset_path) / 'clases.txt'
    if not clases_file.exists():
        raise FileNotFoundError(f"No se encontró el archivo clases.txt en {dataset_path}")
    
    classes = read_classes(clases_file)
    print(f"Clases encontradas: {classes}")
    print(f"Número de clases: {len(classes)}")
    
    # Crear archivo de configuración YAML
    yaml_path = Path(output_path) / 'dataset.yaml'
    create_yaml_config(dataset_path, classes, yaml_path)
    print(f"Archivo de configuración creado: {yaml_path}")
    
    # Determinar dispositivo
    if device is None:
        cuda_available, device = check_cuda_compatibility()
    else:
        device = device.lower()
        if device == 'cuda' and not torch.cuda.is_available():
            print("Advertencia: CUDA solicitado pero no disponible, usando CPU")
            device = 'cpu'
    
    print(f"Dispositivo seleccionado: {device}")
    
    # Inicializar modelo YOLO v11 (yolo11n.pt, yolo11s.pt, yolo11m.pt, yolo11l.pt, yolo11x.pt)
    model = YOLO(model_name)
    print(f"Modelo YOLO v11 inicializado: {model_name}")
    
    # Entrenar
    print(f"Iniciando entrenamiento...")
    print(f"Dataset: {dataset_path}")
    print(f"Output: {output_path}")
    print(f"Épocas: {epochs}")
    print(f"Tamaño de imagen: {imgsz}")
    print(f"Batch size: {batch}")
    
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,  # Evitar problemas con DataLoader workers en Docker
        project=str(output_path),
        name='yolo11_training',
        exist_ok=True,
        save=True,
        plots=True
    )
    
    print(f"\nEntrenamiento completado!")
    print(f"Modelos guardados en: {output_path}/yolo11_training")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description='Entrena un modelo YOLO v11',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplo de uso:
  python train_yolo.py --dataset_path /data/dataset --out /models/output
  
El dataset debe contener:
  - Imágenes (jpg, png, etc.)
  - Archivos de labels en formato YOLO (.txt)
  - Archivo clases.txt con una clase por línea
        """
    )
    
    parser.add_argument(
        '--dataset_path',
        type=str,
        required=True,
        help='Ruta al directorio del dataset (contiene imágenes, labels y clases.txt)'
    )
    
    parser.add_argument(
        '--out',
        type=str,
        required=True,
        help='Ruta donde se guardarán los modelos entrenados'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Número de épocas de entrenamiento (default: 100)'
    )
    
    parser.add_argument(
        '--imgsz',
        type=int,
        default=640,
        help='Tamaño de imagen para entrenamiento (default: 640)'
    )
    
    parser.add_argument(
        '--batch',
        type=int,
        default=16,
        help='Tamaño del batch (default: 16)'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default='yolo11n.pt',
        choices=['yolo11n.pt', 'yolo11s.pt', 'yolo11m.pt', 'yolo11l.pt', 'yolo11x.pt'],
        help='Modelo base a usar (default: yolo11n.pt)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        choices=['cpu', 'cuda'],
        help='Dispositivo a usar para entrenamiento (default: auto-detectar). Use "cpu" si tiene problemas con GPU'
    )
    
    args = parser.parse_args()
    
    # Validar que existe el dataset_path
    if not os.path.exists(args.dataset_path):
        raise FileNotFoundError(f"El directorio del dataset no existe: {args.dataset_path}")
    
    # Buscar archivo de clases
    clases_file = find_classes_file(args.dataset_path)
    if not clases_file:
        # Mostrar archivos disponibles para ayudar al usuario
        dataset_path_obj = Path(args.dataset_path)
        txt_files = list(dataset_path_obj.glob('*.txt'))
        print(f"\nError: No se encontró archivo de clases en {args.dataset_path}")
        print(f"Archivos .txt encontrados en el directorio:")
        for txt_file in txt_files[:10]:  # Mostrar máximo 10 archivos
            print(f"  - {txt_file.name}")
        if len(txt_files) > 10:
            print(f"  ... y {len(txt_files) - 10} archivos más")
        print(f"\nNombres esperados: clases.txt, classes.txt, labels.txt")
        raise FileNotFoundError(
            f"No se encontró archivo de clases en {args.dataset_path}. "
            f"Por favor, asegúrate de que existe un archivo con las clases (clases.txt, classes.txt, etc.)"
        )
    
    print(f"Archivo de clases encontrado: {clases_file.name}")
    
    # Crear directorio de salida
    os.makedirs(args.out, exist_ok=True)
    
    # Organizar dataset si es necesario (verificar si ya está organizado)
    organized_path = Path(args.out) / 'organized_dataset'
    
    # Verificar si el dataset ya está organizado (tiene train/val)
    dataset_path_obj = Path(args.dataset_path)
    if (dataset_path_obj / 'train').exists() and (dataset_path_obj / 'val').exists():
        print("Dataset ya está organizado, usando estructura existente")
        organized_path = args.dataset_path
        # Verificar que existe clases.txt en el dataset organizado
        organized_clases_file = find_classes_file(organized_path)
        if not organized_clases_file:
            # Si no está en el dataset organizado, copiarlo
            shutil.copy2(clases_file, organized_path / 'clases.txt')
    else:
        print("Organizando dataset...")
        organized_path = organize_dataset(args.dataset_path, organized_path, clases_file)
        print(f"Dataset organizado en: {organized_path}")
    
    # Entrenar modelo
    train_model(
        dataset_path=organized_path,
        output_path=args.out,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        model_name=args.model,
        device=args.device
    )


if __name__ == '__main__':
    main()


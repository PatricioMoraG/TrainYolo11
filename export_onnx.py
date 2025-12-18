#!/usr/bin/env python3
"""
Script para exportar un modelo YOLO v11 a formato ONNX
Uso: python export_onnx.py --model /path/to/best.pt --out /path/to/output
"""

import argparse
import os
from pathlib import Path
from ultralytics import YOLO


def export_to_onnx(model_path, output_path, imgsz=640, simplify=True, opset=12):
    """
    Exporta un modelo YOLO a formato ONNX
    
    Args:
        model_path: Ruta al modelo .pt
        output_path: Ruta donde guardar el modelo ONNX
        imgsz: Tamaño de imagen
        simplify: Simplificar el modelo ONNX
        opset: Versión de ONNX opset
    """
    print(f"Cargando modelo: {model_path}")
    model = YOLO(model_path)
    
    print(f"Exportando a ONNX...")
    print(f"  Tamaño de imagen: {imgsz}")
    print(f"  Simplificar: {simplify}")
    print(f"  Opset: {opset}")
    
    # Exportar
    onnx_path = model.export(
        format='onnx',
        imgsz=imgsz,
        simplify=simplify,
        opset=opset
    )
    
    # Mover al directorio de salida si es diferente
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    onnx_file = Path(onnx_path)
    final_path = output_path / onnx_file.name
    
    if onnx_file != final_path:
        import shutil
        shutil.move(str(onnx_file), str(final_path))
        print(f"\nModelo ONNX guardado en: {final_path}")
    else:
        print(f"\nModelo ONNX guardado en: {onnx_path}")
    
    return str(final_path)


def main():
    parser = argparse.ArgumentParser(
        description='Exporta un modelo YOLO v11 a formato ONNX',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplo de uso:
  python export_onnx.py --model /models/best.pt --out /models/onnx
        """
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Ruta al modelo .pt a exportar'
    )
    
    parser.add_argument(
        '--out',
        type=str,
        required=True,
        help='Ruta donde guardar el modelo ONNX'
    )
    
    parser.add_argument(
        '--imgsz',
        type=int,
        default=640,
        help='Tamaño de imagen (default: 640)'
    )
    
    parser.add_argument(
        '--opset',
        type=int,
        default=12,
        help='Versión de ONNX opset (default: 12)'
    )
    
    parser.add_argument(
        '--no-simplify',
        action='store_true',
        help='No simplificar el modelo ONNX'
    )
    
    args = parser.parse_args()
    
    # Validar que existe el modelo
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"El modelo no existe: {args.model}")
    
    export_to_onnx(
        model_path=args.model,
        output_path=args.out,
        imgsz=args.imgsz,
        simplify=not args.no_simplify,
        opset=args.opset
    )


if __name__ == '__main__':
    main()


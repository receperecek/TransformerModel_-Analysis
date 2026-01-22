"""
GPU Kontrol ve Diagnostik
"""
 
print("="*60)
print("GPU KONTROL")
print("="*60)
 
import torch
import sys
 
# PyTorch versiyonu
print(f"\nPyTorch Version: {torch.__version__}")
 
# CUDA kontrolu
print(f"\nCUDA Available: {torch.cuda.is_available()}")
 
if torch.cuda.is_available():
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"GPU Count: {torch.cuda.device_count()}")
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print("\nSTATUS: GPU HAZIR")
else:
    print("\nSTATUS: GPU BULUNAMADI")
    print("\nOLASI NEDENLER:")
    print("1. Bilgisayarinda GPU yok (Laptop/Desktop GPU kontrolu gerekli)")
    print("2. PyTorch CPU versiyonu yuklenmis")
    print("3. CUDA driver yuklenmemis")
    # CPU/GPU tespiti
    try:
        import platform
        print(f"\nSistem: {platform.system()}")
        print(f"Islemci: {platform.processor()}")
    except:
        pass
    print("\nONERI:")
    print("- Google Colab kullanin (UCRETSIZ GPU)")
    print("- Veya PyTorch CUDA versiyonu kurun")
 
print("="*60)
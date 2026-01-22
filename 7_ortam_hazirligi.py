"""
Egitim Ortami Hazirlik Kontrolu
GPU, bellek ve kutuphaneleri kontrol eder
"""

print("="*60)
print("EGITIM ORTAMI HAZIRLIGI")
print("="*60)

import torch
import sys

# Python versiyonu
print("\\n1. PYTHON VERSIYONU")
print(f"   Python: {sys.version.split()[0]}")

# PyTorch versiyonu
print("\\n2. PYTORCH VERSIYONU")
print(f"   PyTorch: {torch.__version__}")

# CUDA (GPU) kontrolu
print("\\n3. GPU KONTROLU")
if torch.cuda.is_available():
    print(f"   CUDA mevcut: EVET")
    print(f"   CUDA versiyon: {torch.version.cuda}")
    print(f"   GPU sayisi: {torch.cuda.device_count()}")
    print(f"   GPU adi: {torch.cuda.get_device_name(0)}")
    print(f"   GPU bellek: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    device = "cuda"
else:
    print(f"   CUDA mevcut: HAYIR")
    print(f"   Egitim CPU ile yapilacak (yavas olacak)")
    device = "cpu"

print(f"\\n   Kullanilacak device: {device}")

# Bellek kontrolu
print("\\n4. SISTEM BELLEGI")
import psutil
ram_gb = psutil.virtual_memory().total / (1024**3)
ram_available = psutil.virtual_memory().available / (1024**3)
print(f"   Toplam RAM: {ram_gb:.2f} GB")
print(f"   Kullanilabilir RAM: {ram_available:.2f} GB")

if ram_available < 4:
    print("   UYARI: RAM az, batch size'i kucult")
elif ram_available < 8:
    print("   Yeterli RAM var ama dikkatli ol")
else:
    print("   RAM yeterli")

# Disk alani
print("\\n5. DISK ALANI")
import shutil
disk_usage = shutil.disk_usage(".")
disk_free_gb = disk_usage.free / (1024**3)
print(f"   Bos disk alani: {disk_free_gb:.2f} GB")

if disk_free_gb < 5:
    print("   UYARI: Disk alani az")
else:
    print("   Disk alani yeterli")

# Transformers versiyonu
print("\\n6. KUTUPHANELER")
import transformers
print(f"   Transformers: {transformers.__version__}")

import datasets
print(f"   Datasets: {datasets.__version__}")

# Onerilen konfigurasyonlar
print("\\n" + "="*60)
print("ONERILEN EGITIM KONFIGURASYON")
print("="*60)

if device == "cuda":
    print("\\nGPU mevcut - Hizli egitim yapilabilir:")
    print("   Batch size: 8-16")
    print("   Egitim suresi (tiny): 5-10 dakika")
    print("   Egitim suresi (small): 1-2 saat")
else:
    print("\\nCPU modu - Yavas egitim:")
    print("   Batch size: 2-4")
    print("   Egitim suresi (tiny): 20-30 dakika")
    print("   Egitim suresi (small): 6-8 saat")
    print("\\nONERI: Google Colab kullanin (ucretsiz GPU)")

print("\\n" + "="*60)
print("ORTAM HAZIRLIGI TAMAMLANDI")
print("="*60)
print(f"\\nCihaz: {device.upper()}")
print("Egitim icin hazir!")
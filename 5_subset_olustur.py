"""
Test Subsetleri Olusturma
Hizli deneme icin kucuk veri setleri olusturur
"""

print("="*60)
print("TEST SUBSETLERI OLUSTURULUYOR")
print("="*60)

import json
import random

# Formatlanmis verileri yukle
print("\\nFormatlanmis veriler yukleniyor...")
with open('train_t5_format.json', 'r', encoding='utf-8') as f:
    train_t5 = json.load(f)

with open('train_gpt2_format.json', 'r', encoding='utf-8') as f:
    train_gpt2 = json.load(f)

print(f"Yuklendi: {len(train_t5)} ornek")

# Farkli boyutlarda subsetler
subset_sizes = {
    'tiny': 100,      # Cok hizli test icin
    'small': 1000,    # Proof of concept icin
    'medium': 5000,   # Orta olcekli egitim icin
    'large': 10000    # Ciddi egitim icin
}

print("\\n" + "="*60)
print("SUBSET BOYUTLARI")
print("="*60)
print("\\nOlusturulacak subsetler:")
for name, size in subset_sizes.items():
    print(f"  {name:10} -> {size:6,} ornek")

# Random seed sabitle (tekrarlanabilirlik icin)
random.seed(42)

# Her boyut icin subset olustur
print("\\n" + "="*60)
print("SUBSETLER OLUSTURULUYOR")
print("="*60)

for name, size in subset_sizes.items():
    print(f"\\n{name.upper()} subset olusturuluyor ({size} ornek)...")
    
    # Random ornekler sec
    indices = random.sample(range(len(train_t5)), size)
    
    # T5 format
    subset_t5 = [train_t5[i] for i in indices]
    filename_t5 = f'train_t5_{name}.json'
    with open(filename_t5, 'w', encoding='utf-8') as f:
        json.dump(subset_t5, f, ensure_ascii=False, indent=2)
    print(f"  Kaydedildi: {filename_t5}")
    
    # GPT2 format
    subset_gpt2 = [train_gpt2[i] for i in indices]
    filename_gpt2 = f'train_gpt2_{name}.json'
    with open(filename_gpt2, 'w', encoding='utf-8') as f:
        json.dump(subset_gpt2, f, ensure_ascii=False, indent=2)
    print(f"  Kaydedildi: {filename_gpt2}")

# Validation seti icin de kucuk subset
print("\\n" + "="*60)
print("VALIDATION SUBSET")
print("="*60)

with open('val_t5_format.json', 'r', encoding='utf-8') as f:
    val_t5 = json.load(f)

with open('val_gpt2_format.json', 'r', encoding='utf-8') as f:
    val_gpt2 = json.load(f)

# Validation'dan 200 ornek al
val_subset_size = 200
val_indices = random.sample(range(len(val_t5)), val_subset_size)

val_subset_t5 = [val_t5[i] for i in val_indices]
with open('val_t5_subset.json', 'w', encoding='utf-8') as f:
    json.dump(val_subset_t5, f, ensure_ascii=False, indent=2)
print(f"\\nval_t5_subset.json kaydedildi ({val_subset_size} ornek)")

val_subset_gpt2 = [val_gpt2[i] for i in val_indices]
with open('val_gpt2_subset.json', 'w', encoding='utf-8') as f:
    json.dump(val_subset_gpt2, f, ensure_ascii=False, indent=2)
print(f"val_gpt2_subset.json kaydedildi ({val_subset_size} ornek)")

# Dosya boyutlarini goster
print("\\n" + "="*60)
print("OLUSTURULAN DOSYALAR")
print("="*60)

import os

print("\\nT5/BART format dosyalari:")
t5_files = [
    'train_t5_tiny.json',
    'train_t5_small.json',
    'train_t5_medium.json',
    'train_t5_large.json',
    'val_t5_subset.json'
]

for filename in t5_files:
    if os.path.exists(filename):
        size_mb = os.path.getsize(filename) / (1024 * 1024)
        print(f"  {filename:25} -> {size_mb:6.2f} MB")

print("\\nGPT-2 format dosyalari:")
gpt2_files = [
    'train_gpt2_tiny.json',
    'train_gpt2_small.json',
    'train_gpt2_medium.json',
    'train_gpt2_large.json',
    'val_gpt2_subset.json'
]

for filename in gpt2_files:
    if os.path.exists(filename):
        size_mb = os.path.getsize(filename) / (1024 * 1024)
        print(f"  {filename:25} -> {size_mb:6.2f} MB")

print("\\n" + "="*60)
print("KULLANIM ONERILERI")
print("="*60)

print("""
HANGI SUBSET NE ZAMAN KULLANILMALI?

1. TINY (100 ornek)
   - Amac: Kod test etme, pipeline dogrulama
   - Sure: 5-10 dakika
   - Kullanim: "Sistem calisiyor mu?" kontrolu

2. SMALL (1,000 ornek)
   - Amac: Proof of concept, ilk egitim
   - Sure: 1-2 saat
   - Kullanim: "Model ogrenebiliyor mu?" testi

3. MEDIUM (5,000 ornek)
   - Amac: Orta olcekli egitim, hiperparametre tuning
   - Sure: 4-6 saat
   - Kullanim: Ciddi deneyler

4. LARGE (10,000 ornek)
   - Amac: Gercek egitim, karsilastirma icin
   - Sure: 8-12 saat
   - Kullanim: Final model egitimi

5. FULL (~87,000 ornek)
   - Amac: En iyi performans
   - Sure: 24-48 saat
   - Kullanim: Yayina hazir model
""")

print("\\n" + "="*60)
print("STEP 4 - BOLUM 2 TAMAMLANDI")
print("="*60)
print("\\nTum subsetler hazir!")
print("\\nOnerilen ilk adim:")
print("  1. TINY ile kod test et (5 dakika)")
print("  2. SMALL ile ilk egitim (1-2 saat)")
print("  3. Sonuclari degerlendir")
print("  4. LARGE veya FULL ile devam et")
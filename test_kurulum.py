# test_kurulum.py
print("=" * 50)
print("KÜTÜPHANE KURULUM KONTROLÜ")
print("=" * 50)

kutuphaneler = {
    'transformers': 'Hugging Face Transformers',
    'datasets': 'Hugging Face Datasets',
    'torch': 'PyTorch',
    'accelerate': 'Accelerate',
    'pandas': 'Pandas',
    'matplotlib': 'Matplotlib',
    'sklearn': 'Scikit-learn',
    'streamlit': 'Streamlit',
    'wandb': 'Weights & Biases (opsiyonel)'
}

basarili = []
basarisiz = []

for modul, isim in kutuphaneler.items():
    try:
        exec(f"import {modul}")
        print(f"✅ {isim:40} → KURULU")
        basarili.append(isim)
    except ImportError:
        print(f"❌ {isim:40} → EKSİK!")
        basarisiz.append(isim)

print("\\n" + "=" * 50)
print(f"SONUÇ: {len(basarili)}/{len(kutuphaneler)} kütüphane kurulu")
print("=" * 50)

if len(basarisiz) > 0:
    print("\\n⚠️ Eksik kütüphaneler:")
    for k in basarisiz:
        print(f"  • {k}")
    print("\\nKurulum için:")
    for k in basarisiz:
        modul_adi = [m for m, i in kutuphaneler.items() if i == k][0]
        print(f"  pip install {modul_adi}")
else:
    print("\\n🎉 TÜM KÜTÜPHANELER BAŞARIYLA KURULDU!")
    print("Step 2 tamamlandı, Step 3'e geçebilirsin!")
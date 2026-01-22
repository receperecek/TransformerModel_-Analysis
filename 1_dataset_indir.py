"""
RACE Dataset İndirme ve İlk İnceleme
Bu script RACE dataset'ini indirir ve temel bilgileri gösterir
"""

print("=" * 60)
print("RACE DATASET İNDİRİLİYOR...")
print("=" * 60)
print("⏳ Bu işlem 2-5 dakika sürebilir (internet hızınıza bağlı)")
print("☕ Kahve molası verebilirsin!\\n")

# Gerekli kütüphaneleri import et
from datasets import load_dataset
import json

# RACE dataset'ini indir
# "all" = hem middle hem high level
print("📦 İndirme başlıyor...")
try:
    dataset = load_dataset("race", "all")
    print("✅ İndirme tamamlandı!\\n")
except Exception as e:
    print(f"❌ HATA: {e}")
    print("İnternet bağlantınızı kontrol edin ve tekrar deneyin.")
    exit(1)

# Dataset bilgilerini göster
print("=" * 60)
print("DATASET BİLGİLERİ")
print("=" * 60)

print(f"\\n📊 BÖLÜMLER:")
print(f"   • Train (Eğitim):      {len(dataset['train']):,} soru")
print(f"   • Validation (Doğrulama): {len(dataset['validation']):,} soru")
print(f"   • Test:                {len(dataset['test']):,} soru")
print(f"   • TOPLAM:              {len(dataset['train']) + len(dataset['validation']) + len(dataset['test']):,} soru")

# Bir örnek soru göster
print("\\n" + "=" * 60)
print("ÖRNEK BİR SORU (İlk soru)")
print("=" * 60)

example = dataset['train'][0]

print(f"\\n📖 PARAGRAF (ilk 300 karakter):")
print(f"{example['article'][:300]}...")

print(f"\\n❓ SORU:")
print(f"{example['question']}")

print(f"\\n📝 SEÇENEKLER:")
for i, option in enumerate(example['options']):
    print(f"   {chr(65+i)}) {option}")

print(f"\\n✅ DOĞRU CEVAP: {example['answer']}")

# Dataset yapısını göster
print("\\n" + "=" * 60)
print("DATASET YAPISI (Her örnek şunları içerir)")
print("=" * 60)
print(f"Keys: {list(example.keys())}")
print(f"\\n• article:   {type(example['article']).__name__} - Okuma parçası")
print(f"• question:  {type(example['question']).__name__} - Soru metni")
print(f"• options:   {type(example['options']).__name__} - 4 şık (liste)")
print(f"• answer:    {type(example['answer']).__name__} - Doğru cevap (A/B/C/D)")
print(f"• example_id: {type(example['example_id']).__name__} - Unique ID")

# Dataset'i diske kaydet (opsiyonel ama önerilen)
print("\\n" + "=" * 60)
print("DATASET KAYDEDİLİYOR...")
print("=" * 60)

# Cache'lenmiş olarak zaten var, ama yine de kontrol edelim
print("✅ Dataset otomatik olarak cache'lendi")
print(f"📁 Konum: ~/.cache/huggingface/datasets/race/")

print("\\n" + "=" * 60)
print("🎉 STEP 3 - BÖLÜM 1 TAMAMLANDI!")
print("=" * 60)
print("\\nSonraki adım: Dataset'i detaylı analiz edeceğiz")
print("Komut: python 2_dataset_analiz.py")
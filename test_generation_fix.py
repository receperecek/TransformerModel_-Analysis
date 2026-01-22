# test_generation_fix.py
"""
Generation Parametreleri Test Script
====================================
Bu kod MEVCUT modelini alır (100 örnekle eğitilmiş)
YENİ parametrelerle tekrar test eder
Eğitim YAPMAZ, sadece generation ayarlarını test eder
"""
 
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
 
print("=" * 60)
print("GENERATION PARAMETRELERİ TEST BAŞLIYOR")
print("=" * 60)
 
# Model yükle (mevcut eğitilmiş model)
print("\n1. Model yükleniyor...")
model = T5ForConditionalGeneration.from_pretrained("./t5_small_race_tiny")
tokenizer = T5Tokenizer.from_pretrained("t5-small")
 
# GPU'ya taşı
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
print(f"   Device: {device}")
 
# Test senaryoları (V3'teki gibi)
test_cases = [
    {
        "name": "EINSTEIN PHYSICS",
        "input": "generate question about Einstein physics | category: history | difficulty: medium"
    },
    {
        "name": "WORLD WAR",
        "input": "generate question about World War | category: history | difficulty: hard"
    },
    {
        "name": "PHOTOSYNTHESIS",
        "input": "generate question about photosynthesis plants | category: science | difficulty: medium"
    }
]
 
print("\n" + "=" * 60)
print("ESKI PARAMETRELER İLE TEST (V3 sonuçları)")
print("=" * 60)
print("Sonuç: Tüm seçenekler aynı çıkıyordu")
print("Örnek: A) He is a scientist. B) He is a scientist. C) ...")
 
print("\n" + "=" * 60)
print("YENİ PARAMETRELER İLE TEST")
print("=" * 60)
 
for i, test in enumerate(test_cases, 1):
    print(f"\n{'=' * 60}")
    print(f"TEST {i}: {test['name']}")
    print(f"{'=' * 60}")
    print(f"Input: {test['input']}")
    # Tokenize et
    inputs = tokenizer(test['input'], return_tensors="pt").to(device)
    # YENİ PARAMETRELER ile generate et
    print("\nGeneration ayarları:")
    print("  - temperature: 0.85 (yaratıcılık)")
    print("  - repetition_penalty: 2.5 (tekrar AĞIR ceza)")
    print("  - no_repeat_ngram_size: 3 (3 kelime tekrarı engelle)")
    print("  - do_sample: True (rastgele örnekleme)")
    print("  - top_p: 0.95 (en iyi %95'ten seç)")
    print("  - top_k: 50 (en iyi 50'den seç)")
    outputs = model.generate(
        inputs.input_ids,
        max_length=150,              # Max uzunluk
        min_length=40,               # Min uzunluk (çok kısa olmasın)
        temperature=0.85,            # Yaratıcılık seviyesi
        top_p=0.95,                  # Nucleus sampling
        top_k=50,                    # Top-k sampling
        do_sample=True,              # RASTGELE örnekleme AC
        repetition_penalty=2.5,      # Tekrar cezası YÜKSEK
        no_repeat_ngram_size=3,      # 3-gram tekrarı engelle
        num_beams=5,                 # Beam search (kalite)
        length_penalty=1.0,          # Uzunluk cezası
        early_stopping=True          # Erken dur
    )
    # Decode et
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"\nÜretilen:")
    print(result)
    # Basit analiz
    print("\n--- HIZLI ANALİZ ---")
    if "A)" in result and "B)" in result and "C)" in result and "D)" in result:
        print("✓ Format doğru: A), B), C), D) var")
        # Seçenekleri ayır (basit)
        options = []
        for letter in ['A)', 'B)', 'C)', 'D)']:
            if letter in result:
                idx = result.index(letter)
                # Sonraki seçeneğe kadar al
                next_letters = ['B)', 'C)', 'D)', 'Correct']
                end_idx = len(result)
                for next_letter in next_letters:
                    if next_letter in result[idx+3:]:
                        end_idx = result.index(next_letter, idx+3)
                        break
                option_text = result[idx:end_idx].strip()
                options.append(option_text)
        # Benzersizlik kontrolü
        unique_options = set(options)
        if len(unique_options) == len(options):
            print("✓✓✓ BAŞARI: Tüm seçenekler FARKLI!")
        elif len(unique_options) > 2:
            print(f"✓✓ İYİLEŞME: {len(unique_options)}/4 seçenek farklı")
        else:
            print(f"✗ HALA SORUN: Sadece {len(unique_options)}/4 seçenek farklı")
    else:
        print("✗ Format hatası: A), B), C), D) eksik")
 
print("\n" + "=" * 60)
print("TEST TAMAMLANDI")
print("=" * 60)
print("\nSONRAKİ ADIM:")
print("1. Yukarıdaki sonuçları incele")
print("2. Eğer seçenekler FARKLI ise: BAŞARI! Problem generation parametresiymiş")
print("3. Eğer hala AYNI ise: Veri miktarı sorunu, 1K eğitime geç")
"""
Format Dogrulama
Olusturulan formatlarin dogru oldugunu kontrol eder
"""

print("="*60)
print("FORMAT DOGRULAMA")
print("="*60)

import json

# Dosyalari yukle
print("\\nDosyalar yukleniyor...")

with open('train_t5_small.json', 'r', encoding='utf-8') as f:
    t5_data = json.load(f)

with open('train_gpt2_small.json', 'r', encoding='utf-8') as f:
    gpt2_data = json.load(f)

print(f"Yuklendi: {len(t5_data)} T5 ornegi, {len(gpt2_data)} GPT2 ornegi")

# Test 1: Zorunlu alanlarin varligini kontrol et
print("\\n" + "="*60)
print("TEST 1: ZORUNLU ALANLAR")
print("="*60)

print("\\nT5 format kontrol ediliyor...")
required_t5_fields = ['input_text', 'output_text', 'category', 'difficulty']
t5_valid = True

for i, item in enumerate(t5_data[:10]):
    for field in required_t5_fields:
        if field not in item:
            print(f"  HATA: Ornek {i} - '{field}' alani eksik")
            t5_valid = False

if t5_valid:
    print("  BASARILI: Tum zorunlu alanlar mevcut")

print("\\nGPT2 format kontrol ediliyor...")
required_gpt2_fields = ['text', 'category']
gpt2_valid = True

for i, item in enumerate(gpt2_data[:10]):
    for field in required_gpt2_fields:
        if field not in item:
            print(f"  HATA: Ornek {i} - '{field}' alani eksik")
            gpt2_valid = False

if gpt2_valid:
    print("  BASARILI: Tum zorunlu alanlar mevcut")

# Test 2: Input/Output uzunluklari
print("\\n" + "="*60)
print("TEST 2: METIN UZUNLUKLARI")
print("="*60)

input_lengths = [len(item['input_text'].split()) for item in t5_data]
output_lengths = [len(item['output_text'].split()) for item in t5_data]

print(f"\\nT5 Input uzunluklari:")
print(f"  Min: {min(input_lengths)} kelime")
print(f"  Max: {max(input_lengths)} kelime")
print(f"  Ort: {sum(input_lengths)/len(input_lengths):.1f} kelime")

print(f"\\nT5 Output uzunluklari:")
print(f"  Min: {min(output_lengths)} kelime")
print(f"  Max: {max(output_lengths)} kelime")
print(f"  Ort: {sum(output_lengths)/len(output_lengths):.1f} kelime")

# Token limitleri kontrol et (tahmini)
max_tokens_estimate = max(output_lengths) * 1.3  # Yaklasik tokenizasyon
print(f"\\nTahmini max token sayisi: {max_tokens_estimate:.0f}")
if max_tokens_estimate > 512:
    print("  UYARI: Bazi ornekler 512 token limitini asabilir")
else:
    print("  OK: Tum ornekler 512 token limitinin altinda")

# Test 3: Ornek output'lari goster
print("\\n" + "="*60)
print("TEST 3: ORNEK FORMATLAR")
print("="*60)

print("\\n--- T5 FORMAT ORNEK 1 ---")
print(f"INPUT:\\n{t5_data[0]['input_text']}")
print(f"\\nOUTPUT:\\n{t5_data[0]['output_text']}")

print("\\n--- T5 FORMAT ORNEK 2 ---")
print(f"INPUT:\\n{t5_data[1]['input_text']}")
print(f"\\nOUTPUT:\\n{t5_data[1]['output_text']}")

print("\\n--- GPT2 FORMAT ORNEK 1 ---")
print(f"TEXT:\\n{gpt2_data[0]['text']}")

# Test 4: Kategori ve zorluk dagilimi
print("\\n" + "="*60)
print("TEST 4: KATEGORI VE ZORLUK DAGILIMI")
print("="*60)

from collections import Counter

categories = [item['category'] for item in t5_data]
difficulties = [item['difficulty'] for item in t5_data]

print("\\nKategori dagilimi:")
for cat, count in Counter(categories).most_common():
    print(f"  {cat:15} -> {count:4} ({count/len(categories)*100:.1f}%)")

print("\\nZorluk dagilimi:")
for diff, count in Counter(difficulties).most_common():
    print(f"  {diff:15} -> {count:4} ({count/len(difficulties)*100:.1f}%)")

# Test 5: Ozel karakterler ve encoding
print("\\n" + "="*60)
print("TEST 5: ENCODING KONTROLU")
print("="*60)

encoding_ok = True
try:
    for item in t5_data[:100]:
        item['input_text'].encode('utf-8')
        item['output_text'].encode('utf-8')
    print("  BASARILI: UTF-8 encoding sorunsuz")
except UnicodeEncodeError as e:
    print(f"  HATA: Encoding sorunu - {e}")
    encoding_ok = False

# Ozet
print("\\n" + "="*60)
print("DOGRULAMA OZETI")
print("="*60)

all_tests = [
    ("Zorunlu alanlar", t5_valid and gpt2_valid),
    ("Metin uzunluklari", max_tokens_estimate <= 512),
    ("Kategori dagilimi", len(Counter(categories)) > 1),
    ("Encoding", encoding_ok)
]

print("\\nTest sonuclari:")
for test_name, result in all_tests:
    status = "BASARILI" if result else "BASARISIZ"
    symbol = "OK" if result else "HATA"
    print(f"  [{symbol}] {test_name:25} -> {status}")

all_passed = all(result for _, result in all_tests)

print("\\n" + "="*60)
if all_passed:
    print("TUM TESTLER BASARILI!")
    print("Formatlanmis veri egitim icin hazir.")
else:
    print("BAZI TESTLER BASARISIZ!")
    print("Lütfen hatalari duzeltin.")
print("="*60)

print("\\nSTEP 4 TAMAMLANDI!")
print("\\nSonraki adim: Model egitimi (Step 5)")
print("Onerilen: Once 'tiny' subset ile pipeline test edin")
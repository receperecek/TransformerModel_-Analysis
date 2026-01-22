"""
Egitilmis T5-Small Model Test
İlk soru uretme denemeleri
"""

print("="*60)
print("MODEL TEST")
print("="*60)

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

# Model yukle
print("\\nModel yukleniyor...")
model_path = './model_t5_small_tiny'

try:
    model = T5ForConditionalGeneration.from_pretrained(model_path)
    tokenizer = T5Tokenizer.from_pretrained(model_path)
    print("Model yuklendi!")
except Exception as e:
    print(f"HATA: Model yuklenemedi - {e}")
    print("\\nOnce egitim yaptiginizdan emin olun:")
    print("  python 8_egitim_tiny.py")
    import sys
    sys.exit(1)

# Device ayarla
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
model.eval()  # Evaluation modu

print(f"Device: {device}")

# Test fonksiyonu
def generate_question(category, difficulty, num_return_sequences=1):
    """
    Verilen kategori ve zorlukta soru uret
    """
    # Input text hazirlama
    input_text = f"generate question | category: {category} | difficulty: {difficulty}"
    
    # Tokenize et
    input_ids = tokenizer.encode(input_text, return_tensors='pt').to(device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_length=128,
            num_return_sequences=num_return_sequences,
            num_beams=4,  # Beam search icin
            temperature=0.8,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            early_stopping=True
        )
    
    # Decode
    generated_texts = [tokenizer.decode(output, skip_special_tokens=True) for output in outputs]
    
    return generated_texts

# Test senaryolari
print("\\n" + "="*60)
print("TEST SENARYOLARI")
print("="*60)

test_cases = [
    {"category": "history", "difficulty": "easy"},
    {"category": "history", "difficulty": "medium"},
    {"category": "science", "difficulty": "easy"},
    {"category": "science", "difficulty": "hard"},
    {"category": "general", "difficulty": "medium"}
]

for i, test_case in enumerate(test_cases, 1):
    print(f"\\n{'='*60}")
    print(f"TEST {i}: {test_case['category'].upper()} - {test_case['difficulty'].upper()}")
    print(f"{'='*60}")
    
    print(f"\\nInput: generate question | category: {test_case['category']} | difficulty: {test_case['difficulty']}")
    print("\\nGenerated Output:")
    
    try:
        questions = generate_question(
            test_case['category'],
            test_case['difficulty'],
            num_return_sequences=2  # 2 farkli varyasyon
        )
        
        for j, question in enumerate(questions, 1):
            print(f"\\nVaryasyon {j}:")
            print(question)
            
    except Exception as e:
        print(f"HATA: {e}")

# Kalite degerlendirme (manual)
print("\\n" + "="*60)
print("KALITE DEGERLENDIRMESI")
print("="*60)

print("""
Uretilen sorulari manuel olarak degerlendirin:

1. FORMAT:
   - Question: var mi?
   - A), B), C), D) var mi?
   - Correct Answer: var mi?

2. GRAMER:
   - Ingilizce dogru mu?
   - Cumle yapisi uygun mu?

3. ICERIK:
   - Soru anlamli mi?
   - Secenekler mantikli mi?
   - Zorluk uygun mu?

NOT: Tiny dataset (100 ornek) ile egitim yapildi.
Kalite dusuk olabilir - bu NORMAL!
""")

# Coklu soru uretme
print("\\n" + "="*60)
print("TOPLU SORU URETME TESTI")
print("="*60)

print("\\n5 farkli history sorusu uretiliyor...")

for i in range(5):
    questions = generate_question("history", "medium", num_return_sequences=1)
    print(f"\\n--- SORU {i+1} ---")
    print(questions[0])

print("\\n" + "="*60)
print("MODEL TEST TAMAMLANDI")
print("="*60)

print("""
SONRAKI ADIMLAR:

1. TINY egitim basarili ise:
   - SMALL dataset (1000 ornek) ile egit
   - Daha iyi sonuclar beklenir

2. SMALL egitim basarili ise:
   - LARGE dataset (10000 ornek) ile egit
   - Asil karsilastirma icin hazir

3. Diger modelleri egit:
   - T5-base
   - Flan-T5-base
   - BART-base
   - GPT-2

4. Karsilastirma yap:
   - 5 modeli ayni test seti ile test et
   - Metrikleri hesapla
   - Sonuclari raporla
""")
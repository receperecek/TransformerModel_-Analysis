"""
SMALL Model Test
1K ornekle egitilmis modeli test et
"""
 
print("="*60)
print("SMALL MODEL TEST")
print("="*60)
 
import torch
from transformers import T5ForConditionalGeneration, AutoTokenizer
 
# Model yukle
print("\nModel yukleniyor...")
model_path = './model_t5_small_1k'
 
try:
    model = T5ForConditionalGeneration.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    print("  OK: Model yuklendi")
except Exception as e:
    print(f"  HATA: {e}")
    import sys
    sys.exit(1)
 
# Device
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
model.eval()
 
print(f"  Device: {device}")
 
# Soru uretme fonksiyonu
def generate_question(category, difficulty, temperature=0.8):
    input_text = f"generate question | category: {category} | difficulty: {difficulty}"
    input_ids = tokenizer.encode(input_text, return_tensors='pt').to(device)
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_length=256,
            num_beams=4,
            temperature=temperature,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            early_stopping=True
        )
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated
 
# Test senaryolari
print("\n" + "="*60)
print("TEST SENARYOLARI")
print("="*60)
 
test_cases = [
    ("history", "easy"),
    ("history", "medium"),
    ("history", "hard"),
    ("science", "easy"),
    ("science", "medium"),
    ("general", "medium"),
]
 
for i, (cat, diff) in enumerate(test_cases, 1):
    print(f"\n{'='*60}")
    print(f"TEST {i}: {cat.upper()} - {diff.upper()}")
    print(f"{'='*60}")
    try:
        question = generate_question(cat, diff)
        print(f"\nGenerated Question:\n{question}")
    except Exception as e:
        print(f"HATA: {e}")
 
# Coklu uretim testi
print("\n" + "="*60)
print("COKLU URETIM TESTI")
print("="*60)
 
print("\n5 farkli history sorusu:")
 
for i in range(5):
    q = generate_question("history", "medium")
    print(f"\n--- SORU {i+1} ---")
    print(q)
 
# Kalite degerlendirme
print("\n" + "="*60)
print("KALITE DEGERLENDIRMESI")
print("="*60)
 
print("""
Manuel olarak degerlendirin:
 
1. FORMAT:
   - Question: var mi?
   - A), B), C), D) seçenekleri var mi?
   - Correct Answer: var mi?
 
2. GRAMER:
   - Ingilizce dogru mu?
   - Cumle yapisi uygun mu?
 
3. ICERIK:
   - Soru anlamli mi?
   - Secenekler mantikli mi?
   - Celdirici siklar makul mu?
 
4. TINY ile KARSILASTIRMA:
   - SMALL daha iyi mi?
   - Formatlar daha tutarli mi?
   - Kalite farki var mi?
 
Beklenti: SMALL, TINY'den %40-50 daha iyi olmali!
""")
 
print("\n" + "="*60)
print("TEST TAMAMLANDI")
print("="*60)
 
print("\nSonraki adim: TINY vs SMALL karsilastirmasi")
print("  python 14_karsilastir_tiny_small.py")
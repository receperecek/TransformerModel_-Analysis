# DOSYA: test_with_proper_generation.py
 
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer
 
print("="*60)
print("GELISMIS GENERATION PARAMETRELERI ILE TEST")
print("="*60)
 
# Model ve tokenizer yukle
model_path = "./models/t5_small_v3"  # Senin model path'in
model = T5ForConditionalGeneration.from_pretrained(model_path)
tokenizer = T5Tokenizer.from_pretrained(model_path)
 
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()
 
# TEST CASES
test_cases = [
    {
        "topic": "Einstein physics",
        "category": "history",
        "difficulty": "medium"
    },
    {
        "topic": "World War",
        "category": "history", 
        "difficulty": "hard"
    },
    {
        "topic": "Photosynthesis plants",
        "category": "science",
        "difficulty": "medium"
    },
    {
        "topic": "Shakespeare literature",
        "category": "literature",
        "difficulty": "medium"
    }
]
 
print("\n" + "="*60)
print("GENERATION STRATEGY: ADVANCED (Anti-Repetition)")
print("="*60)
 
for i, test in enumerate(test_cases, 1):
    print(f"\n{'='*60}")
    print(f"TEST {i}: {test['topic'].upper()}")
    print(f"Category: {test['category']} | Difficulty: {test['difficulty']}")
    print("="*60)
    # Input formatla
    input_text = f"generate question about {test['topic']} | category: {test['category']}"
    input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(device)
    print("\n🔧 Generation Parameters:")
    print("  - repetition_penalty: 2.5 (yüksek = daha fazla çeşitlilik)")
    print("  - no_repeat_ngram_size: 3 (3 kelimelik tekrar yasak)")
    print("  - temperature: 0.8 (0.7-0.9 arası optimal)")
    print("  - do_sample: True (randomness ekle)")
    print("  - top_k: 50 (en iyi 50 kelime arasından seç)")
    print("  - top_p: 0.92 (nucleus sampling)")
    print("\n⏳ Generating...")
    # KRITIK: Gelismis generation parameters
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_length=512,
            # ★★★ TEKRAR ONLEME ★★★
            repetition_penalty=2.5,        # 2.0-3.0 arası optimal
            no_repeat_ngram_size=3,        # 3 kelimelik tekrar yasak
            # ★★★ CESITLILIK ★★★
            do_sample=True,                # Deterministik değil, sample yap
            temperature=0.8,               # 0.7-0.9 ideal (1.0 = çok random)
            top_k=50,                      # En iyi 50 kelime havuzu
            top_p=0.92,                    # Nucleus sampling (0.9-0.95)
            # ★★★ DIGER ★★★
            num_beams=4,                   # Beam search ile kalite artır
            length_penalty=1.0,            # Uzunluk dengeleme
            early_stopping=True,           # EOS token'da dur
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\n✅ Generated:")
    print(generated_text)
    # Kalite kontrol
    print("\n📊 Quality Check:")
    # Sekmeleri say
    options_count = generated_text.count("A)") + generated_text.count("B)") + \
                   generated_text.count("C)") + generated_text.count("D)")
    print(f"  Options found: {options_count}/4")
    # Tekrar kontrolu (basit)
    lines = generated_text.split("\n")
    option_lines = [l for l in lines if l.strip().startswith(("A)", "B)", "C)", "D)"))]
    if len(option_lines) >= 4:
        unique_options = len(set(option_lines))
        print(f"  Unique options: {unique_options}/4")
        if unique_options == 4:
            print("  ✅ NO REPETITION - SUCCESS!")
        elif unique_options >= 3:
            print("  ⚠️  SLIGHT REPETITION - Acceptable")
        else:
            print("  ❌ HIGH REPETITION - Needs improvement")
    else:
        print("  ❌ INCOMPLETE GENERATION")
 
print("\n" + "="*60)
print("TEST TAMAMLANDI")
print("="*60)
 
print("\nSONRAKI ADIMLAR:")
print("1. Eger hala tekrar varsa -> repetition_penalty'yi 3.0'a cikar")
print("2. Eger sonuclar cok garip/anlamsizsa -> temperature'u 0.7'ye duşür")
print("3. Eger hic secenekler gelmiyorsa -> max_length'i 256'ya dus")
print("4. Eger BASARILI ise -> 10-20 ornekte daha test et, sonra STEP 7'ye gec!")
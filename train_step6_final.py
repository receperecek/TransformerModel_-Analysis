"""
==============================================================================
STEP 6: SMALL DATASET TRAINING - PRODUCTION READY VERSION (FIXED)
==============================================================================
Anti-Repetition built-in | Label smoothing | Best practices | Full pipeline
Author: Claude + Neva (edited/fixed)
Date: 2024
==============================================================================
"""

import torch
from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq
)
from datasets import load_dataset
import time
from datetime import datetime

print("="*80)
print("STEP 6: T5-SMALL EGITIMI - ANTI-REPETITION VERSION")
print("="*80)
print(f"Baslangiç zamani: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

# ==============================================================================
# KONFIGÜRASYON - BURADAN AYARLARI DEGISTIREBILIRSIN
# ==============================================================================

CONFIG = {
    # Model
    'model_name': 't5-small',
    'save_path': './models/t5_small_step6_final',

    # Dataset
    'num_examples': 1000,  # SMALL dataset = 1000 ornekler
    'train_split': 0.9,    # %90 egitim, %10 validasyon

    # Training
    'num_epochs': 5,       # Daha fazla epoch = daha iyi ogrenme
    'batch_size': 4,       # Kucuk batch = daha stabil
    'learning_rate': 3e-5, # Yavas ogrenme = daha iyi

    # Anti-repetition settings (TEST SIRASINDA KULLANILACAK)
    'repetition_penalty': 2.5,
    'no_repeat_ngram_size': 3,
    'temperature': 0.8,
    'top_k': 50,
    'top_p': 0.92,
}

print("KONFIGÜRASYON:")
for key, value in CONFIG.items():
    print(f"  {key}: {value}")
print()

# ==============================================================================
# STEP 1: DEVICE SECIMI
# ==============================================================================

print("[1/10] Device kontrol...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"  Device: {device}")

if device == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    try:
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    except:
        pass
else:
    print("  CPU modu - Uzun surecek")
print()

# ==============================================================================
# STEP 2: RACE DATASET YUKLE
# ==============================================================================

print("[2/10] RACE dataset yukleniyor...")
try:
    race_dataset = load_dataset("race", "all")
    print(f"  OK: {len(race_dataset['train'])} egitim ornegi yuklendi")
except Exception as e:
    print(f"  HATA: {e}")
    print("  Cozum: Internet baglantisini kontrol et")
    raise
print()

# ==============================================================================
# STEP 3: VERI FORMATLAMA - V4 FORMAT (ANTI-REPETITION)
# ==============================================================================

print("[3/10] Veri formatlaniyor (V4 - Special delimiters)...")

def format_example_v4(example):
    """
    V4 Format: Ozel ayiricilar ile (model siklari daha iyi ayirt eder)
    """

    # Kategori cikar (basit heuristic)
    article = example['article'].lower()
    if any(word in article for word in ['war', 'president', 'century', 'ancient', 'historical']):
        category = 'history'
    elif any(word in article for word in ['cell', 'plant', 'animal', 'biology', 'chemical']):
        category = 'science'
    elif any(word in article for word in ['story', 'character', 'novel', 'author', 'book']):
        category = 'literature'
    else:
        category = 'general'

    # Answer index'ini harfe cevir (A, B, C, D)
    answer_mapping = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}
    correct_answer = answer_mapping.get(example['answer'], 'A')

    # INPUT: Topic extraction (sorudan konu cikar)
    question_lower = example['question'].lower()

    # Keyword extraction (basit ama etkili)
    keywords = []
    for word in question_lower.split():
        if len(word) > 4 and word.isalpha():
            keywords.append(word)

    topic = ' '.join(keywords[:3]) if keywords else 'general topic'
    input_text = f"generate question about {topic} | category: {category}"

    # OUTPUT: V4 format with <OPTION_SEP>
    output_text = (
        f"Question: {example['question']}\n"
        f"<OPTION_SEP>\n"
        f"A) {example['options'][0]}\n"
        f"<OPTION_SEP>\n"
        f"B) {example['options'][1]}\n"
        f"<OPTION_SEP>\n"
        f"C) {example['options'][2]}\n"
        f"<OPTION_SEP>\n"
        f"D) {example['options'][3]}\n"
        f"<OPTION_SEP>\n"
        f"Correct Answer: {correct_answer}"
    )

    return {'input': input_text, 'output': output_text}

# Sadece SMALL subset al
small_subset = race_dataset['train'].select(range(CONFIG['num_examples']))

formatted_data = []
for example in small_subset:
    try:
        formatted_data.append(format_example_v4(example))
    except Exception:
        continue

print(f"  Formatlanmis: {len(formatted_data)} ornek")

if len(formatted_data) == 0:
    raise RuntimeError("Formatlanmis veri 0 geldi. Dataset/format fonksiyonunu kontrol et.")

print(f"  Ornek input: {formatted_data[0]['input'][:60]}...")
print(f"  Ornek output: {formatted_data[0]['output'][:80]}...")
print()

# Train/Val split
split_idx = int(len(formatted_data) * CONFIG['train_split'])
train_data = formatted_data[:split_idx]
val_data = formatted_data[split_idx:]

print(f"  Train: {len(train_data)} ornek")
print(f"  Validation: {len(val_data)} ornek")
print()

# ==============================================================================
# STEP 4: MODEL VE TOKENIZER YUKLE
# ==============================================================================

print("[4/10] Model ve tokenizer yukleniyor...")

try:
    tokenizer = T5Tokenizer.from_pretrained(CONFIG['model_name'], legacy=False)
    model = T5ForConditionalGeneration.from_pretrained(CONFIG['model_name'])
    print(f"  OK: {CONFIG['model_name']} yuklendi")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Toplam parametre: {total_params:,}")
    print(f"  Egitilecek parametre: {trainable_params:,}")

except Exception as e:
    print(f"  HATA: {e}")
    raise

model.to(device)
print()

# ==============================================================================
# STEP 5: TOKENIZATION
# ==============================================================================

print("[5/10] Tokenization...")

def tokenize_function(batch_examples):
    """Batch tokenization with proper padding + label -100 masking"""
    inputs = [ex['input'] for ex in batch_examples]
    outputs = [ex['output'] for ex in batch_examples]

    model_inputs = tokenizer(
        inputs,
        max_length=128,
        truncation=True,
        padding='max_length'
    )

    labels = tokenizer(
        outputs,
        max_length=512,
        truncation=True,
        padding='max_length'
    )

    # IMPORTANT: pad tokenlari loss'tan cikar
    label_ids = labels["input_ids"]
    label_ids = [
        [(tok if tok != tokenizer.pad_token_id else -100) for tok in seq]
        for seq in label_ids
    ]

    model_inputs['labels'] = label_ids
    return model_inputs

# Manual batch tokenization
print("  Train tokenization...")
train_tokenized = []
batch_size_tok = 32

for i in range(0, len(train_data), batch_size_tok):
    batch = train_data[i:i+batch_size_tok]
    tokenized_batch = tokenize_function(batch)

    for j in range(len(batch)):
        train_tokenized.append({
            'input_ids': tokenized_batch['input_ids'][j],
            'attention_mask': tokenized_batch['attention_mask'][j],
            'labels': tokenized_batch['labels'][j]
        })

print("  Val tokenization...")
val_tokenized = []

for i in range(0, len(val_data), batch_size_tok):
    batch = val_data[i:i+batch_size_tok]
    tokenized_batch = tokenize_function(batch)

    for j in range(len(batch)):
        val_tokenized.append({
            'input_ids': tokenized_batch['input_ids'][j],
            'attention_mask': tokenized_batch['attention_mask'][j],
            'labels': tokenized_batch['labels'][j]
        })

print(f"  Train tokenized: {len(train_tokenized)} ornekler")
print(f"  Val tokenized: {len(val_tokenized)} ornekler")
print()

# ==============================================================================
# STEP 6: DATA COLLATOR
# ==============================================================================

print("[6/10] Data collator olusturuluyor...")

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True
)
print("  OK")
print()

# ==============================================================================
# STEP 7: TRAINING ARGUMENTS - BEST PRACTICES
# ==============================================================================

print("[7/10] Training arguments (Best practices)...")

training_args = TrainingArguments(
    # Output
    output_dir=CONFIG['save_path'],

    # Training
    num_train_epochs=CONFIG['num_epochs'],
    per_device_train_batch_size=CONFIG['batch_size'],
    per_device_eval_batch_size=CONFIG['batch_size'],
    learning_rate=CONFIG['learning_rate'],

    # Optimization
    warmup_steps=200,
    weight_decay=0.01,
    label_smoothing_factor=0.1,
    max_grad_norm=1.0,

    # Logging
    logging_dir=f"{CONFIG['save_path']}/logs",
    logging_steps=20,

    # Evaluation (HF uyumlu isim - DUZELTME BURADA YAPILDI)
    eval_strategy="steps",  # 'evaluation_strategy' yerine 'eval_strategy'
    eval_steps=100,

    # Saving
    save_strategy="steps",
    save_steps=100,
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",

    # Performance
    fp16=(device == "cuda"),
    dataloader_num_workers=0,
    report_to="none",
)

print("  Epochs:", CONFIG['num_epochs'])
print("  Batch size:", CONFIG['batch_size'])
print("  Learning rate:", CONFIG['learning_rate'])
print("  Label smoothing:", training_args.label_smoothing_factor)
print("  Warmup steps:", training_args.warmup_steps)
print()

# ==============================================================================
# STEP 8: TRAINER
# ==============================================================================

print("[8/10] Trainer olusturuluyor...")

class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            'input_ids': torch.tensor(item['input_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(item['attention_mask'], dtype=torch.long),
            'labels': torch.tensor(item['labels'], dtype=torch.long)
        }

train_dataset = SimpleDataset(train_tokenized)
val_dataset = SimpleDataset(val_tokenized)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

print("  OK: Trainer hazir")
print()

# ==============================================================================
# STEP 9: TRAINING
# ==============================================================================

print("[9/10] EGITIM BASLIYOR!")
print("="*80)

total_steps = (len(train_data) // CONFIG['batch_size']) * CONFIG['num_epochs']
print(f"Toplam steps (yaklasik): {total_steps}")
print(f"Checkpoints: Her 100 step'te kaydedilecek")
print("\nEGITIM LOG'LARI:")
print("-"*80)

start_time = time.time()

try:
    train_result = trainer.train()

    elapsed_time = (time.time() - start_time) / 60

    print("-"*80)
    print("="*80)
    print("EGITIM TAMAMLANDI!")
    print("="*80)

    print(f"\nSure: {elapsed_time:.1f} dakika ({elapsed_time/60:.2f} saat)")
    print(f"Final training loss: {train_result.training_loss:.4f}")
    print(f"Steps: {train_result.global_step}")

except KeyboardInterrupt:
    print("\n\nEGITIM DURDURULDU (Ctrl+C)")
    print("Checkpoint'ler kaydedildi, devam edebilirsin!")
    raise

except Exception as e:
    print(f"\n\nEGITIM HATASI: {e}")
    print("Checkpoint'leri kontrol et, belki devam edilebilir")
    raise

# ==============================================================================
# STEP 10: MODEL KAYDET
# ==============================================================================

print("\n[10/10] Model kaydediliyor...")

model.save_pretrained(CONFIG['save_path'])
tokenizer.save_pretrained(CONFIG['save_path'])

print(f"  Model kaydedildi: {CONFIG['save_path']}")
print()

# ==============================================================================
# BONUS: HEMEN TEST ET!
# ==============================================================================

print("="*80)
print("BONUS: HEMEN TEST EDELIM!")
print("="*80)

model.eval()

test_cases = [
    {"topic": "Einstein physics", "category": "science"},
    {"topic": "World War", "category": "history"},
    {"topic": "Photosynthesis", "category": "science"},
    {"topic": "Shakespeare", "category": "literature"}
]

print("\nGENERATION PARAMETERS (ANTI-REPETITION):")
print(f"  repetition_penalty: {CONFIG['repetition_penalty']}")
print(f"  no_repeat_ngram_size: {CONFIG['no_repeat_ngram_size']}")
print(f"  temperature: {CONFIG['temperature']}")
print(f"  top_k: {CONFIG['top_k']}")
print(f"  top_p: {CONFIG['top_p']}")
print()

for i, test in enumerate(test_cases, 1):
    print("-"*80)
    print(f"TEST {i}: {test['topic'].upper()}")
    print(f"Category: {test['category']}")
    print("-"*80)

    input_text = f"generate question about {test['topic']} | category: {test['category']}"
    input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_length=512,

            # ANTI-REPETITION PARAMETERS
            repetition_penalty=CONFIG['repetition_penalty'],
            no_repeat_ngram_size=CONFIG['no_repeat_ngram_size'],

            # DIVERSITY PARAMETERS
            do_sample=True,
            temperature=CONFIG['temperature'],
            top_k=CONFIG['top_k'],
            top_p=CONFIG['top_p'],

            # OTHER
            num_beams=4,
            length_penalty=1.0,
            early_stopping=True,

            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print("\nGenerated:")
    print(generated)

    # Quick quality check
    print("\nQuality Check:")
    options_found = sum(1 for x in ['A)', 'B)', 'C)', 'D)'] if x in generated)
    print(f"  Options found: {options_found}/4")

    # Tekrar kontrolu
    lines = [
        l.strip() for l in generated.split('\n')
        if l.strip().startswith(('A)', 'B)', 'C)', 'D)'))
    ]

    if len(lines) >= 4:
        unique = len(set(lines))
        print(f"  Unique options: {unique}/4", end="")
        if unique == 4:
            print(" --> SUCCESS! No repetition!")
        elif unique >= 3:
            print(" --> Acceptable (slight repetition)")
        else:
            print(" --> HIGH REPETITION (needs adjustment)")

    print()

# ==============================================================================
# FINAL SUMMARY
# ==============================================================================

print("="*80)
print("STEP 6 TAMAMLANDI!")
print("="*80)

print(f"""
BASARI! Model egitildi ve kaydedildi!

Model lokasyonu: {CONFIG['save_path']}

SONRAKI ADIMLAR:

1. Test sonuclarini incele
   - Tekrar azaldi mi?
   - Siklar anlamli mi?
   - Format dogru mu?

2. Eger BASARILI:
   --> STEP 7'ye gec (MEDIUM dataset, 10,000 ornek)
   --> Daha fazla veri = daha iyi kalite

3. Eger hala sorun varsa:
   --> repetition_penalty'yi 3.0'a cikar
   --> temperature'u 0.7'ye dus

4. Model'i kullanmak icin:
   python test_step6_model.py

""")

print(f"Bitis zamani: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)
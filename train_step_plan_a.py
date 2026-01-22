"""
==============================================================================
PLAN A: SIMPLE FORMAT - NEWLINE DELIMITER (FIXED)
==============================================================================
<OPTION_SEP> yerine basit newline kullan
Model zaten newline'i biliyor - ogrenme kolay!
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
import json
import os
import time
from datetime import datetime

print("="*80)
print("PLAN A: SIMPLE FORMAT TRAINING (FIXED)")
print("="*80)
print(f"Baslangiç: {datetime.now().strftime('%H:%M:%S')}")
print()

# ==============================================================================
# KONFIG
# ==============================================================================

CONFIG = {
    'model_name': 't5-small',
    'save_path': './models/t5_small_plan_a',
    'num_examples': 1000,
    'train_split': 0.9,
    'num_epochs': 5,
    'batch_size': 4,
    'learning_rate': 3e-5,
    'repetition_penalty': 2.5,
    'no_repeat_ngram_size': 3,
    'temperature': 0.8,
}

print("KONFIG:")
for k, v in CONFIG.items():
    print(f"  {k}: {v}")
print()

# ==============================================================================
# DEVICE
# ==============================================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print()

# ==============================================================================
# DATASET
# ==============================================================================

print("[1/8] RACE dataset yukleniyor...")
race_dataset = load_dataset("race", "all")
print(f"  OK: {len(race_dataset['train'])} ornek")
print()

# ==============================================================================
# FORMAT - SIMPLE VERSION (KRITIK DEGISIKLIK!)
# ==============================================================================

print("[2/8] Veri formatlaniyor (SIMPLE FORMAT - PLAN A)...")

def format_simple(example):
    """
    SIMPLE FORMAT - NO SPECIAL DELIMITERS
    
    Sadece newline ile ayrilmis - model bunu zaten biliyor!
    """
    
    # Kategori cikar
    article = example['article'].lower()
    if any(w in article for w in ['war', 'president', 'century', 'historical']):
        category = 'history'
    elif any(w in article for w in ['cell', 'plant', 'animal', 'biology']):
        category = 'science'
    elif any(w in article for w in ['story', 'character', 'novel', 'author']):
        category = 'literature'
    else:
        category = 'general'
    
    # Answer harfi
    answer_map = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}
    correct = answer_map.get(example['answer'], 'A')
    
    # Topic extraction
    words = example['question'].lower().split()
    keywords = [w for w in words if len(w) > 4 and w.isalpha()]
    topic = ' '.join(keywords[:3]) if keywords else 'general topic'
    
    # INPUT
    input_text = f"generate question about {topic} | category: {category}"
    
    # OUTPUT - SIMPLE FORMAT
    # Her satir ayri - NO special tokens!
    output_text = f"""Question: {example['question']}
A) {example['options'][0]}
B) {example['options'][1]}
C) {example['options'][2]}
D) {example['options'][3]}
Correct Answer: {correct}"""
    
    return {
        'input': input_text,
        'output': output_text
    }

# Format data
small_subset = race_dataset['train'].select(range(CONFIG['num_examples']))
formatted_data = []

for ex in small_subset:
    try:
        formatted_data.append(format_simple(ex))
    except:
        continue

print(f"  Formatlanmis: {len(formatted_data)} ornek")

# Split
split_idx = int(len(formatted_data) * CONFIG['train_split'])
train_data = formatted_data[:split_idx]
val_data = formatted_data[split_idx:]

print(f"  Train: {len(train_data)}")
print(f"  Val: {len(val_data)}")
print()

print("ORNEK OUTPUT FORMAT:")
print("-"*80)
print(train_data[0]['output'][:200] + "...")
print("-"*80)
print()

# ==============================================================================
# MODEL
# ==============================================================================

print("[3/8] Model yukleniyor...")
# legacy=False hatasi almamak icin ekledim
try:
    tokenizer = T5Tokenizer.from_pretrained(CONFIG['model_name'], legacy=False)
except:
    tokenizer = T5Tokenizer.from_pretrained(CONFIG['model_name'])

model = T5ForConditionalGeneration.from_pretrained(CONFIG['model_name'])
model.to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"  Parametreler: {total_params:,}")
print()

# ==============================================================================
# TOKENIZATION
# ==============================================================================

print("[4/8] Tokenization...")

def tokenize_fn(examples):
    inputs = [ex['input'] for ex in examples]
    outputs = [ex['output'] for ex in examples]
    
    model_inputs = tokenizer(
        inputs,
        max_length=128,
        truncation=True,
        padding='max_length'
    )
    
    labels = tokenizer(
        outputs,
        max_length=256,  # Dusurduk! (512'den 256'ya)
        truncation=True,
        padding='max_length'
    )
    
    model_inputs['labels'] = labels['input_ids']
    return model_inputs

# Tokenize
train_tokenized = []
val_tokenized = []

for i in range(0, len(train_data), 32):
    batch = train_data[i:i+32]
    tok = tokenize_fn(batch)
    for j in range(len(batch)):
        train_tokenized.append({
            'input_ids': tok['input_ids'][j],
            'attention_mask': tok['attention_mask'][j],
            'labels': tok['labels'][j]
        })

for i in range(0, len(val_data), 32):
    batch = val_data[i:i+32]
    tok = tokenize_fn(batch)
    for j in range(len(batch)):
        val_tokenized.append({
            'input_ids': tok['input_ids'][j],
            'attention_mask': tok['attention_mask'][j],
            'labels': tok['labels'][j]
        })

print(f"  Train: {len(train_tokenized)}")
print(f"  Val: {len(val_tokenized)}")
print()

# ==============================================================================
# DATA COLLATOR
# ==============================================================================

print("[5/8] Data collator...")
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True
)
print("  OK")
print()

# ==============================================================================
# TRAINING ARGS
# ==============================================================================

print("[6/8] Training arguments...")

training_args = TrainingArguments(
    output_dir=CONFIG['save_path'],
    num_train_epochs=CONFIG['num_epochs'],
    per_device_train_batch_size=CONFIG['batch_size'],
    per_device_eval_batch_size=CONFIG['batch_size'],
    learning_rate=CONFIG['learning_rate'],
    warmup_steps=200,
    weight_decay=0.01,
    label_smoothing_factor=0.1,
    max_grad_norm=1.0,
    logging_dir=f"{CONFIG['save_path']}/logs",
    logging_steps=20,
    eval_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    fp16=(device == "cuda"),
    dataloader_num_workers=0,
    report_to="none",
)

print("  OK")
print()

# ==============================================================================
# TRAINER - (DUZELTME BURADA)
# ==============================================================================

print("[7/8] Trainer...")

class SimpleDataset(torch.utils.data.Dataset):
    # DUZELTME: _init_ yerine __init__ (iki alt cizgi)
    def __init__(self, data):
        self.data = data
    
    # DUZELTME: _len_ yerine __len__
    def __len__(self):
        return len(self.data)
    
    # DUZELTME: _getitem_ yerine __getitem__
    def __getitem__(self, idx):
        return {
            'input_ids': torch.tensor(self.data[idx]['input_ids']),
            'attention_mask': torch.tensor(self.data[idx]['attention_mask']),
            'labels': torch.tensor(self.data[idx]['labels'])
        }

train_ds = SimpleDataset(train_tokenized)
val_ds = SimpleDataset(val_tokenized)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

print("  OK")
print()

# ==============================================================================
# EGITIM
# ==============================================================================

print("[8/8] EGITIM BASLIYOR!")
print("="*80)

total_steps = (len(train_data) // CONFIG['batch_size']) * CONFIG['num_epochs']
print(f"Total steps: {total_steps}")
print(f"Tahmini sure: {total_steps * 2 / 60:.0f}-{total_steps * 3 / 60:.0f} dakika")
print()

start_time = time.time()

try:
    result = trainer.train()
    
    elapsed = (time.time() - start_time) / 60
    
    print("="*80)
    print("EGITIM TAMAMLANDI!")
    print("="*80)
    print(f"Sure: {elapsed:.1f} dakika")
    print(f"Final loss: {result.training_loss:.4f}")
    print()
    
    # Model kaydet
    model.save_pretrained(CONFIG['save_path'])
    tokenizer.save_pretrained(CONFIG['save_path'])
    print(f"Model kaydedildi: {CONFIG['save_path']}")
    print()
    
except Exception as e:
    print(f"HATA: {e}")
    exit(1)

# ==============================================================================
# HEMEN TEST
# ==============================================================================

print("="*80)
print("HEMEN TEST EDELIM!")
print("="*80)
print()

model.eval()

test_cases = [
    {"topic": "Einstein physics", "category": "history"},
    {"topic": "World War", "category": "history"},
    {"topic": "Photosynthesis", "category": "science"},
    {"topic": "Shakespeare", "category": "literature"}
]

print("GENERATION PARAMS:")
print(f"  repetition_penalty: {CONFIG['repetition_penalty']}")
print(f"  no_repeat_ngram: {CONFIG['no_repeat_ngram_size']}")
print(f"  temperature: {CONFIG['temperature']}")
print()

success_count = 0

for i, test in enumerate(test_cases, 1):
    print("-"*80)
    print(f"TEST {i}: {test['topic'].upper()}")
    print("-"*80)
    
    input_text = f"generate question about {test['topic']} | category: {test['category']}"
    input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_length=256,  # Dusurduk (512'den 256'ya)
            repetition_penalty=CONFIG['repetition_penalty'],
            no_repeat_ngram_size=CONFIG['no_repeat_ngram_size'],
            do_sample=True,
            temperature=CONFIG['temperature'],
            top_k=50,
            top_p=0.92,
            num_beams=4,
            early_stopping=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print("\nGenerated:")
    print(generated)
    
    # Quality check
    print("\nQuality:")
    options = sum(1 for x in ['A)', 'B)', 'C)', 'D)'] if x in generated)
    has_question = 'Question:' in generated or 'question:' in generated.lower()
    has_answer = 'Correct Answer:' in generated or 'correct answer:' in generated.lower()
    
    print(f"  Question: {'YES' if has_question else 'NO'}")
    print(f"  Options: {options}/4")
    print(f"  Answer: {'YES' if has_answer else 'NO'}")
    
    if options == 4 and has_question and has_answer:
        print("  STATUS: SUCCESS!")
        success_count += 1
        
        # Repetition check
        lines = [l.strip() for l in generated.split('\n') if l.strip().startswith(('A)', 'B)', 'C)', 'D)'))]
        if len(lines) >= 4:
            unique = len(set(lines))
            print(f"  Unique: {unique}/4", end="")
            if unique == 4:
                print(" -> NO REPETITION!")
            else:
                print(f" -> {4-unique} repetition(s)")
    else:
        print("  STATUS: INCOMPLETE")
    
    print()

# ==============================================================================
# FINAL SUMMARY
# ==============================================================================

print("="*80)
print("PLAN A SONUCLARI")
print("="*80)

success_rate = success_count / len(test_cases) * 100

print(f"\nBASARILI TESTLER: {success_count}/{len(test_cases)} ({success_rate:.0f}%)")

if success_rate >= 75:
    print("\nSTATUS: BASARILI!")
    print("  Format calisiyor!")
    print("  Sorular tam!")
    print("\nSONRAKI ADIM:")
    print("  python test_step6_model.py ile detayli test yap")
    print("  Eger hala iyi -> STEP 7 (10K data)")
    
elif success_rate >= 50:
    print("\nSTATUS: ORTA")
    print("  Format daha iyi ama henuz tam degil")
    print("\nSONRAKI ADIM:")
    print("  PLAN B'ye gec (5000 ornekle egit)")
    
else:
    print("\nSTATUS: YETERSIZ")
    print("  Format yine sorunlu")
    print("\nSONRAKI ADIM:")
    print("  PLAN B (daha fazla veri)")
    print("  VEYA bana sonuclari goster, beraber bakalim")

print("\n" + "="*80)
print(f"Bitis: {datetime.now().strftime('%H:%M:%S')}")
print("="*80)
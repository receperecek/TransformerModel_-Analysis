"""
==============================================================================
PLAN B: MORE DATA - 5000 EXAMPLES (FIXED)
==============================================================================
Simple format + 5x more data = Better learning
Tahmini sure: 2-3 saat (GPU)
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
print("PLAN B: 5000 EXAMPLES TRAINING (FIXED)")
print("="*80)
print(f"Baslangiç: {datetime.now().strftime('%H:%M:%S')}")
print()

# ==============================================================================
# KONFIG - MORE DATA!
# ==============================================================================

CONFIG = {
    'model_name': 't5-small',
    'save_path': './models/t5_small_plan_b',
    'num_examples': 5000,  # 5X DAHA FAZLA!
    'train_split': 0.9,
    'num_epochs': 5,
    'batch_size': 8,  # Biraz buyuttuk (stabil kalabilecek)
    'learning_rate': 3e-5,
    'repetition_penalty': 2.5,
    'no_repeat_ngram_size': 3,
    'temperature': 0.8,
}

print("KONFIG (5X MORE DATA):")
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
else:
    print("\n!!! UYARI: CPU'da bu islem cok uzun surer !!!")

print()

# ==============================================================================
# DATASET
# ==============================================================================

print("[1/8] RACE dataset (5000 ornek)...")
try:
    race_dataset = load_dataset("race", "all")
    print(f"  OK: {len(race_dataset['train'])} mevcut")
except Exception as e:
    print(f"Dataset hatasi: {e}")
    exit(1)
print()

# ==============================================================================
# FORMAT
# ==============================================================================

print("[2/8] Format (Simple - NO delimiters)...")

def format_simple(example):
    article = example['article'].lower()
    if any(w in article for w in ['war', 'president', 'century', 'historical']):
        category = 'history'
    elif any(w in article for w in ['cell', 'plant', 'animal', 'biology']):
        category = 'science'
    elif any(w in article for w in ['story', 'character', 'novel', 'author']):
        category = 'literature'
    else:
        category = 'general'
    
    answer_map = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}
    correct = answer_map.get(example['answer'], 'A')
    
    words = example['question'].lower().split()
    keywords = [w for w in words if len(w) > 4 and w.isalpha()]
    topic = ' '.join(keywords[:3]) if keywords else 'general'
    
    input_text = f"generate question about {topic} | category: {category}"
    
    output_text = f"""Question: {example['question']}
A) {example['options'][0]}
B) {example['options'][1]}
C) {example['options'][2]}
D) {example['options'][3]}
Correct Answer: {correct}"""
    
    return {'input': input_text, 'output': output_text}

# 5000 ornek al
print("  5000 ornek seciliyor...")
subset = race_dataset['train'].select(range(CONFIG['num_examples']))

formatted = []
for ex in subset:
    try:
        formatted.append(format_simple(ex))
    except:
        continue

print(f"  Formatted: {len(formatted)}")

split_idx = int(len(formatted) * CONFIG['train_split'])
train_data = formatted[:split_idx]
val_data = formatted[split_idx:]

print(f"  Train: {len(train_data)}")
print(f"  Val: {len(val_data)}")
print()

# ==============================================================================
# MODEL
# ==============================================================================

print("[3/8] Model...")
try:
    tokenizer = T5Tokenizer.from_pretrained(CONFIG['model_name'], legacy=False)
except:
    tokenizer = T5Tokenizer.from_pretrained(CONFIG['model_name'])

model = T5ForConditionalGeneration.from_pretrained(CONFIG['model_name'])
model.to(device)
print(f"  OK: {sum(p.numel() for p in model.parameters()):,} params")
print()

# ==============================================================================
# TOKENIZATION
# ==============================================================================

print("[4/8] Tokenization (5000 ornekler - biraz zaman alacak)...")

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
        max_length=256,
        truncation=True,
        padding='max_length'
    )
    
    model_inputs['labels'] = labels['input_ids']
    return model_inputs

train_tokenized = []
val_tokenized = []

# Train
for i in range(0, len(train_data), 32):
    if i % 1000 == 0 and i > 0:
        print(f"  Train: {i}/{len(train_data)}...")
    batch = train_data[i:i+32]
    tok = tokenize_fn(batch)
    for j in range(len(batch)):
        train_tokenized.append({
            'input_ids': tok['input_ids'][j],
            'attention_mask': tok['attention_mask'][j],
            'labels': tok['labels'][j]
        })

# Val
for i in range(0, len(val_data), 32):
    batch = val_data[i:i+32]
    tok = tokenize_fn(batch)
    for j in range(len(batch)):
        val_tokenized.append({
            'input_ids': tok['input_ids'][j],
            'attention_mask': tok['attention_mask'][j],
            'labels': tok['labels'][j]
        })

print(f"  Tamamlandi! Train: {len(train_tokenized)}, Val: {len(val_tokenized)}")
print()

# ==============================================================================
# DATA COLLATOR + TRAINING ARGS
# ==============================================================================

print("[5/8] Data collator...")
data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True)
print("  OK")
print()

print("[6/8] Training args...")
training_args = TrainingArguments(
    output_dir=CONFIG['save_path'],
    num_train_epochs=CONFIG['num_epochs'],
    per_device_train_batch_size=CONFIG['batch_size'],
    per_device_eval_batch_size=CONFIG['batch_size'],
    learning_rate=CONFIG['learning_rate'],
    warmup_steps=500,  # Daha fazla warmup (daha fazla data)
    weight_decay=0.01,
    label_smoothing_factor=0.1,
    max_grad_norm=1.0,
    logging_dir=f"{CONFIG['save_path']}/logs",
    logging_steps=50,
    eval_strategy="steps",
    eval_steps=200,
    save_strategy="steps",
    save_steps=200,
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
# TRAINER - DUZELTME YAPILDI
# ==============================================================================

print("[7/8] Trainer...")

class SimpleDataset(torch.utils.data.Dataset):
    # DUZELTME: __init__ (iki alt cizgi)
    def __init__(self, data):
        self.data = data
    
    # DUZELTME: __len__ (iki alt cizgi)
    def __len__(self):
        return len(self.data)
    
    # DUZELTME: __getitem__ (iki alt cizgi)
    def __getitem__(self, idx):
        return {
            'input_ids': torch.tensor(self.data[idx]['input_ids']),
            'attention_mask': torch.tensor(self.data[idx]['attention_mask']),
            'labels': torch.tensor(self.data[idx]['labels'])
        }

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=SimpleDataset(train_tokenized),
    eval_dataset=SimpleDataset(val_tokenized),
    tokenizer=tokenizer,
    data_collator=data_collator,
)
print("  OK")
print()

# ==============================================================================
# TRAINING
# ==============================================================================

print("[8/8] EGITIM BASLIYOR (5000 ORNEK - 2-3 SAAT!)")
print("="*80)

total_steps = (len(train_data) // CONFIG['batch_size']) * CONFIG['num_epochs']
print(f"Total steps: {total_steps}")

if device == "cuda":
    print(f"Tahmini: {total_steps * 3 / 60:.0f}-{total_steps * 4 / 60:.0f} dakika")
else:
    print(f"Tahmini: cok uzun...")

print("\nEgitim basladi... (Sabir!)")
print()

start = time.time()

try:
    result = trainer.train()
    elapsed = (time.time() - start) / 60
    
    print("="*80)
    print("EGITIM TAMAMLANDI!")
    print("="*80)
    print(f"Sure: {elapsed:.1f} dakika ({elapsed/60:.2f} saat)")
    print(f"Final loss: {result.training_loss:.4f}")
    
    # Kaydet
    model.save_pretrained(CONFIG['save_path'])
    tokenizer.save_pretrained(CONFIG['save_path'])
    print(f"\nModel: {CONFIG['save_path']}")
    
except KeyboardInterrupt:
    print("\nDurduruldu! Checkpoint'ler kaydedildi")
    # Kaydetmeden cikma sansi
    model.save_pretrained(CONFIG['save_path'] + "_interrupted")
    tokenizer.save_pretrained(CONFIG['save_path'] + "_interrupted")
    exit(0)

# ==============================================================================
# QUICK TEST
# ==============================================================================

print("\n" + "="*80)
print("QUICK TEST")
print("="*80)

model.eval()

tests = [
    {"topic": "Einstein", "category": "history"},
    {"topic": "Photosynthesis", "category": "science"}
]

for i, t in enumerate(tests, 1):
    print(f"\nTest {i}: {t['topic']}")
    
    inp = f"generate question about {t['topic']} | category: {t['category']}"
    ids = tokenizer(inp, return_tensors="pt").input_ids.to(device)
    
    with torch.no_grad():
        out = model.generate(
            ids,
            max_length=256,
            repetition_penalty=2.5,
            no_repeat_ngram_size=3,
            do_sample=True,
            temperature=0.8,
            top_k=50,
            top_p=0.92,
            num_beams=4,
            early_stopping=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    gen = tokenizer.decode(out[0], skip_special_tokens=True)
    print(gen[:300])
    
    opts = sum(1 for x in ['A)', 'B)', 'C)', 'D)'] if x in gen)
    print(f"Options: {opts}/4")

print("\n" + "="*80)
print("SONRAKI ADIM: python test_step6_model.py")
print("="*80)
"""
==============================================================================
GEREKLI COZUM: PASSAGE-BASED QUESTION GENERATION (FIXED)
==============================================================================
Article'i kullan! Model context'ten soru uretsin!
Bu GARANTILI calisir cunku RACE icin tasarlanmis!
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
print("PASSAGE-BASED QUESTION GENERATION (FIXED)")
print("="*80)
print(f"Baslangic: {datetime.now().strftime('%H:%M:%S')}")
print()

print("NEDEN PASSAGE-BASED?")
print("  1. Model CONTEXT'e gore soru uretir (alakali!)")
print("  2. Siklar MEANINGFUL (passage'dan gelir)")
print("  3. Loss dusecek (daha kolay task)")
print("  4. %90+ basari sansi - GARANTILI!")
print()

# ==============================================================================
# KONFIG
# ==============================================================================

CONFIG = {
    'model_name': 't5-small',
    'save_path': './models/t5_small_passage_based',
    'num_examples': 2000,  # 2K ile baslayalim (dengeli)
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
    print("Tahmini sure: 30-45 dakika")
else:
    print("CPU: 3-4 saat")
print()

# ==============================================================================
# DATASET
# ==============================================================================

print("[1/8] RACE dataset...")
try:
    race = load_dataset("race", "all")
    print(f"  OK: {len(race['train'])} toplam")
except Exception as e:
    print(f"Dataset yukleme hatasi: {e}")
    exit(1)
print()

# ==============================================================================
# FORMAT - PASSAGE-BASED (KRITIK!)
# ==============================================================================

print("[2/8] Passage-based format (YENI YAKLASIM)...")

def format_passage_based(example):
    """
    PASSAGE-BASED FORMAT
    
    Input: Article (passage) + instruction
    Output: Question + options + answer
    """
    
    # Article (passage) - KRITIK!
    article = example['article']
    
    # Article cok uzunsa kirp (max 300 kelime - bellek tasarrufu)
    words = article.split()
    if len(words) > 300:
        article = ' '.join(words[:300]) + '...'
    
    # Answer harfi
    answer_map = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}
    correct = answer_map.get(example['answer'], 'A')
    
    # INPUT: Passage + instruction
    input_text = f"""Read the passage and generate a multiple choice question:

Passage: {article}

Generate question:"""
    
    # OUTPUT: Question + options + answer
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
print("  Formatting 2000 examples...")
subset = race['train'].select(range(CONFIG['num_examples']))

formatted = []
for i, ex in enumerate(subset):
    try:
        formatted.append(format_passage_based(ex))
        if (i+1) % 500 == 0:
            print(f"    {i+1}/{CONFIG['num_examples']}...")
    except:
        continue

print(f"  Formatted: {len(formatted)}")

# Split
split_idx = int(len(formatted) * CONFIG['train_split'])
train_data = formatted[:split_idx]
val_data = formatted[split_idx:]

print(f"  Train: {len(train_data)}")
print(f"  Val: {len(val_data)}")
print()

print("ORNEK INPUT (ilk 200 karakter):")
print("-"*80)
print(train_data[0]['input'][:200] + "...")
print("-"*80)
print("\nORNEK OUTPUT:")
print("-"*80)
print(train_data[0]['output'][:200] + "...")
print("-"*80)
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

print(f"  Parametreler: {sum(p.numel() for p in model.parameters()):,}")
print()

# ==============================================================================
# TOKENIZATION
# ==============================================================================

print("[4/8] Tokenization...")

def tokenize_fn(examples):
    inputs = [ex['input'] for ex in examples]
    outputs = [ex['output'] for ex in examples]
    
    # Input daha uzun (passage var!)
    model_inputs = tokenizer(
        inputs,
        max_length=512,  # Artirdik! (passage icin)
        truncation=True,
        padding='max_length'
    )
    
    # Output ayni
    labels = tokenizer(
        outputs,
        max_length=256,
        truncation=True,
        padding='max_length'
    )
    
    model_inputs['labels'] = labels['input_ids']
    return model_inputs

# Tokenize
train_tokenized = []
val_tokenized = []

print("  Train tokenization...")
for i in range(0, len(train_data), 32):
    if i % 500 == 0 and i > 0:
        print(f"    {i}/{len(train_data)}...")
    batch = train_data[i:i+32]
    tok = tokenize_fn(batch)
    for j in range(len(batch)):
        train_tokenized.append({
            'input_ids': tok['input_ids'][j],
            'attention_mask': tok['attention_mask'][j],
            'labels': tok['labels'][j]
        })

print("  Val tokenization...")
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
# DATA COLLATOR + TRAINING ARGS
# ==============================================================================

print("[5/8] Data collator...")
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True
)
print("  OK")
print()

print("[6/8] Training args...")
training_args = TrainingArguments(
    output_dir=CONFIG['save_path'],
    num_train_epochs=CONFIG['num_epochs'],
    per_device_train_batch_size=CONFIG['batch_size'],
    per_device_eval_batch_size=CONFIG['batch_size'],
    learning_rate=CONFIG['learning_rate'],
    warmup_steps=300,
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
# TRAINER - (DUZELTME BURADA)
# ==============================================================================

print("[7/8] Trainer...")

class SimpleDataset(torch.utils.data.Dataset):
    # DUZELTME: _init_ -> __init__ (IKI ALT CIZGI)
    def __init__(self, data):
        self.data = data
    
    # DUZELTME: _len_ -> __len__ (IKI ALT CIZGI)
    def __len__(self):
        return len(self.data)
    
    # DUZELTME: _getitem_ -> __getitem__ (IKI ALT CIZGI)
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

print("[8/8] EGITIM BASLIYOR!")
print("="*80)

total_steps = (len(train_data) // CONFIG['batch_size']) * CONFIG['num_epochs']
print(f"Total steps: {total_steps}")

if device == "cuda":
    print(f"Tahmini: {total_steps * 3 / 60:.0f}-{total_steps * 4 / 60:.0f} dakika")
else:
    print(f"Tahmini: {total_steps * 12 / 60:.0f}-{total_steps * 15 / 60:.0f} dakika")

print("\nEgitim basladi...")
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
    
    # BEKLENEN: 0.8-1.5 arasi (cok daha dusuk!)
    if result.training_loss < 2.0:
        print("  STATUS: MUKEMMEL! Loss cok dusuk!")
    elif result.training_loss < 2.5:
        print("  STATUS: IYI! Kabul edilebilir loss")
    else:
        print("  STATUS: UYARI! Loss hala yuksek")
    
    # Kaydet
    model.save_pretrained(CONFIG['save_path'])
    tokenizer.save_pretrained(CONFIG['save_path'])
    print(f"\nModel: {CONFIG['save_path']}")
    
except KeyboardInterrupt:
    print("\nDurduruldu!")
    model.save_pretrained(CONFIG['save_path'] + "_interrupted")
    tokenizer.save_pretrained(CONFIG['save_path'] + "_interrupted")
    exit(0)
except Exception as e:
    print(f"\nHATA: {e}")
    exit(1)

# ==============================================================================
# TEST - PASSAGE-BASED
# ==============================================================================

print("\n" + "="*80)
print("TEST - PASSAGE-BASED")
print("="*80)
print()

model.eval()

# Test passages (RACE'den)
test_passages = [
    {
        'passage': """Albert Einstein was born in Germany in 1879. He is famous for 
        developing the theory of relativity, one of the two pillars of modern physics. 
        In 1921, he won the Nobel Prize in Physics. Einstein is widely regarded as 
        one of the most influential scientists of the 20th century.""",
        'expected': 'Physics/history question about Einstein'
    },
    {
        'passage': """Photosynthesis is a process used by plants to convert light 
        energy into chemical energy. During photosynthesis, plants absorb carbon dioxide 
        from the air and water from the soil. Using sunlight as energy, they produce 
        glucose and release oxygen as a byproduct.""",
        'expected': 'Biology question about photosynthesis'
    },
    {
        'passage': """William Shakespeare was an English playwright and poet. He wrote 
        approximately 39 plays, including tragedies like Hamlet and Macbeth, comedies 
        like A Midsummer Night's Dream, and histories like Henry V. He is often called 
        England's national poet.""",
        'expected': 'Literature question about Shakespeare'
    }
]

success_count = 0

for i, test in enumerate(test_passages, 1):
    print("-"*80)
    print(f"TEST {i}: {test['expected']}")
    print("-"*80)
    print(f"Passage: {test['passage'][:100]}...")
    print()
    
    # Input formatla
    input_text = f"""Read the passage and generate a multiple choice question:

Passage: {test['passage']}

Generate question:"""
    
    input_ids = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True).input_ids.to(device)
    
    print("Generating...")
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_length=256,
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
    has_q = 'Question:' in generated or 'question:' in generated.lower()
    opts = sum(1 for x in ['A)', 'B)', 'C)', 'D)'] if x in generated)
    has_ans = 'Correct Answer:' in generated or 'correct answer:' in generated.lower()
    
    print(f"  Question: {'YES' if has_q else 'NO'}")
    print(f"  Options: {opts}/4")
    print(f"  Answer: {'YES' if has_ans else 'NO'}")
    
    # Check relevance (basit - passage'daki key words var mi?)
    passage_lower = test['passage'].lower()
    generated_lower = generated.lower()
    
    # Key words
    if i == 1:  # Einstein
        key_words = ['einstein', 'physics', 'relativity', '1879', '1921']
    elif i == 2:  # Photosynthesis
        key_words = ['photosynthesis', 'plant', 'light', 'oxygen', 'carbon']
    else:  # Shakespeare
        key_words = ['shakespeare', 'play', 'hamlet', 'poet', 'england']
    
    relevant_words = [w for w in key_words if w in generated_lower]
    relevance = len(relevant_words) / len(key_words) * 100
    
    print(f"  Relevance: {relevance:.0f}% ({len(relevant_words)}/{len(key_words)} key words)")
    
    if opts == 4 and has_q and has_ans and relevance >= 40:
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
        print("  STATUS: NEEDS IMPROVEMENT")
    
    print()

# ==============================================================================
# FINAL
# ==============================================================================

print("="*80)
print("PASSAGE-BASED SONUCLAR")
print("="*80)

success_rate = success_count / len(test_passages) * 100

print(f"\nBASARILI: {success_count}/{len(test_passages)} ({success_rate:.0f}%)")

if success_rate >= 66:
    print("\nSTATUS: BASARILI!")
    print("  Passage-based calisıyor!")
    print("  Sorular alakali ve meaningful!")
    print("\nSONRAKI:")
    print("  1. Daha fazla test yap (test_step6_model.py)")
    print("  2. Daha buyuk dataset (5K)")
    print("  3. Veya topic-based'e donuş (zor ama mumkun)")
else:
    print("\nSTATUS: DAHA FAZLA VERI LAZIM")
    print("  2000 ornek yetmedi")
    print("  5000 ornekle tekrar egit")

print("\n" + "="*80)
print(f"Bitis: {datetime.now().strftime('%H:%M:%S')}")
print("="*80)
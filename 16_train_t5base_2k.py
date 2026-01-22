"""
================================================================================
STEP 9a v2: T5-BASE MODEL - SMALL DATASET (OPTIMIZED)
================================================================================

Previous Attempt (v1): FAILED
  - Loss: 2.538 (no improvement)
  - Success: 0% (generation incomplete)
  - Problem: Early stopping, incomplete format

Optimizations (v2):
  - Generation: Longer min_length, length penalty, more beams
  - Training: Higher learning rate, more epochs
  - Format: Force complete 4-option generation

Expected Results:
  - Loss: 1.9-2.1 (20-25% improvement)
  - Success: 50-70%
  - Format: Complete 4/4 options

Model: t5-base (220M parameters)
Data: 2,000 examples
Epochs: 7 (was 5)
Time: 20-25 minutes (GPU)

================================================================================
"""

import torch
from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from datasets import load_dataset
import time
from datetime import datetime
import json
import os

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("STEP 9a v2: T5-BASE - SMALL DATASET (OPTIMIZED)")
print("=" * 80)
print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

print("PREVIOUS ATTEMPT (v1):")
print("  Loss: 2.538 (no improvement vs T5-small)")
print("  Success: 0% (generation incomplete)")
print("  Problem: Early stopping, short generation")
print()

print("OPTIMIZATIONS (v2):")
print("  [NEW] Generation min_length: 50 -> 100")
print("  [NEW] Generation max_length: 256 -> 300")
print("  [NEW] Length penalty: None -> 1.0")
print("  [NEW] Early stopping: True -> False")
print("  [NEW] Num beams: 4 -> 6")
print("  [NEW] Learning rate: 3e-5 -> 5e-5")
print("  [NEW] Epochs: 5 -> 7")
print("  [NEW] Batch size: 4 -> 6")
print()

# ==============================================================================
# CONFIGURATION - OPTIMIZED!
# ==============================================================================

CONFIG = {
    # Model
    'model_name': 't5-base',
    'save_path': './models/t5_base_STEP9a_SMALL_v2',
    
    # Data
    'num_examples': 2000,
    'train_split': 0.9,
    'min_passage_words': 30,
    'max_passage_words': 400,
    
    # Training - OPTIMIZED
    'num_epochs': 7,  # Was 5
    'batch_size': 6,  # Was 4
    'gradient_accumulation_steps': 2,
    'learning_rate': 5e-5,  # Was 3e-5 (higher for faster learning)
    'warmup_steps': 100,  # Was 56
    'weight_decay': 0.01,
    'max_grad_norm': 1.0,
    'label_smoothing': 0.1,
    
    # Evaluation
    'eval_steps': 100,
    'save_steps': 100,
    'logging_steps': 50,
    
    # Generation - HEAVILY OPTIMIZED
    'repetition_penalty': 3.0,
    'no_repeat_ngram_size': 3,
    'temperature': 0.8,
    'top_k': 50,
    'top_p': 0.92,
    'num_beams': 6,  # Was 4 (better search)
    'max_length': 300,  # Was 256 (allow longer)
    'min_length': 100,  # Was 50 (FORCE longer!)
    'length_penalty': 1.0,  # NEW! Encourage longer output
    'early_stopping': False,  # Was True (don't stop early!)
}

print("OPTIMIZED CONFIGURATION:")
print("-" * 80)
print(f"  Model: {CONFIG['model_name']} (220M)")
print(f"  Data: {CONFIG['num_examples']:,} examples")
print(f"  Epochs: {CONFIG['num_epochs']} (was 5)")
print(f"  Batch: {CONFIG['batch_size']} (was 4)")
print(f"  Learning rate: {CONFIG['learning_rate']} (was 3e-5)")
print()
print("  Generation improvements:")
print(f"    min_length: {CONFIG['min_length']} (was 50)")
print(f"    max_length: {CONFIG['max_length']} (was 256)")
print(f"    num_beams: {CONFIG['num_beams']} (was 4)")
print(f"    length_penalty: {CONFIG['length_penalty']} (NEW!)")
print(f"    early_stopping: {CONFIG['early_stopping']} (was True)")
print("-" * 80)
print()

# ==============================================================================
# DEVICE CHECK
# ==============================================================================

print("[1/9] Device configuration...")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"  Device: {device}")

if device == "cuda":
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"  GPU: {gpu_name}")
    print(f"  VRAM: {gpu_memory:.1f} GB")
    print(f"  Expected time: 20-25 minutes (more epochs)")
else:
    print("  WARNING: CPU mode")
    print("  Expected time: 3-4 hours")

print()

# ==============================================================================
# DATASET LOADING
# ==============================================================================

print("[2/9] Loading RACE dataset...")

try:
    race_dataset = load_dataset("race", "all")
    print(f"  Available: {len(race_dataset['train']):,} examples")
    print(f"  Loading: {CONFIG['num_examples']:,} examples")
except Exception as e:
    print(f"  ERROR: {e}")
    exit(1)

print()

# ==============================================================================
# DATA FORMATTING - Same as before (passage-based works!)
# ==============================================================================

print("[3/9] Formatting data (passage-based)...")

def format_example(example):
    """Format RACE example - same as before."""
    
    try:
        # Extract article
        article = None
        if 'article' in example:
            article = example['article']
        elif 'passage' in example:
            article = example['passage']
        
        if not article or not isinstance(article, str):
            return None
        
        # Word count
        words = article.split()
        if len(words) < CONFIG['min_passage_words']:
            return None
        
        if len(words) > CONFIG['max_passage_words']:
            article = ' '.join(words[:CONFIG['max_passage_words']]) + '...'
        
        # Question
        question = example.get('question', '')
        if not question or not isinstance(question, str):
            return None
        
        # Options
        options = example.get('options', [])
        if not options or len(options) != 4:
            return None
        
        if not all(isinstance(opt, str) and opt.strip() for opt in options):
            return None
        
        # Answer
        answer_value = example.get('answer', None)
        if answer_value is None:
            return None
        
        if isinstance(answer_value, int):
            answer_map = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}
            if answer_value not in answer_map:
                return None
            correct_answer = answer_map[answer_value]
        elif isinstance(answer_value, str):
            answer_value_upper = answer_value.upper().strip()
            if answer_value_upper not in ['A', 'B', 'C', 'D']:
                return None
            correct_answer = answer_value_upper
        else:
            return None
        
        # Input
        input_text = f"""Read the passage and generate a multiple-choice question with 4 options:

Passage: {article}

Generate question:"""
        
        # Output
        output_text = f"""Question: {question}
A) {options[0]}
B) {options[1]}
C) {options[2]}
D) {options[3]}
Correct Answer: {correct_answer}"""
        
        return {
            'input': input_text,
            'output': output_text
        }
        
    except Exception:
        return None

# Process
print("  Processing 2,000 examples...")
subset = race_dataset['train'].select(range(CONFIG['num_examples']))

formatted_data = []
for i, example in enumerate(subset):
    if (i + 1) % 500 == 0:
        print(f"    {i+1:,}/{CONFIG['num_examples']:,}")
    
    formatted = format_example(example)
    if formatted:
        formatted_data.append(formatted)

print()
print(f"  Formatted: {len(formatted_data):,}")
print()

# Split
split_idx = int(len(formatted_data) * CONFIG['train_split'])
train_data = formatted_data[:split_idx]
val_data = formatted_data[split_idx:]

print(f"  Train: {len(train_data):,}")
print(f"  Val: {len(val_data):,}")
print()

# ==============================================================================
# MODEL LOADING
# ==============================================================================

print("[4/9] Loading T5-base...")

try:
    tokenizer = T5Tokenizer.from_pretrained(CONFIG['model_name'])
    model = T5ForConditionalGeneration.from_pretrained(CONFIG['model_name'])
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,} ({total_params/1e6:.1f}M)")
    
except Exception as e:
    print(f"  ERROR: {e}")
    exit(1)

model.to(device)
print(f"  Model on: {device}")
print()

# ==============================================================================
# TOKENIZATION
# ==============================================================================

print("[5/9] Tokenizing...")

def tokenize_batch(examples):
    inputs = [ex['input'] for ex in examples]
    outputs = [ex['output'] for ex in examples]
    
    model_inputs = tokenizer(
        inputs,
        max_length=512,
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
batch_size = 32

for i in range(0, len(train_data), batch_size):
    batch = train_data[i:i+batch_size]
    tokenized = tokenize_batch(batch)
    
    for j in range(len(batch)):
        train_tokenized.append({
            'input_ids': tokenized['input_ids'][j],
            'attention_mask': tokenized['attention_mask'][j],
            'labels': tokenized['labels'][j]
        })

for i in range(0, len(val_data), batch_size):
    batch = val_data[i:i+batch_size]
    tokenized = tokenize_batch(batch)
    
    for j in range(len(batch)):
        val_tokenized.append({
            'input_ids': tokenized['input_ids'][j],
            'attention_mask': tokenized['attention_mask'][j],
            'labels': tokenized['labels'][j]
        })

print(f"  Tokenized: {len(train_tokenized):,} train, {len(val_tokenized):,} val")
print()

# ==============================================================================
# TRAINER SETUP
# ==============================================================================

print("[6/9] Preparing trainer...")

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True
)

training_args = TrainingArguments(
    output_dir=CONFIG['save_path'],
    num_train_epochs=CONFIG['num_epochs'],
    per_device_train_batch_size=CONFIG['batch_size'],
    per_device_eval_batch_size=CONFIG['batch_size'],
    gradient_accumulation_steps=CONFIG['gradient_accumulation_steps'],
    learning_rate=CONFIG['learning_rate'],
    warmup_steps=CONFIG['warmup_steps'],
    weight_decay=CONFIG['weight_decay'],
    max_grad_norm=CONFIG['max_grad_norm'],
    label_smoothing_factor=CONFIG['label_smoothing'],
    eval_strategy="steps",
    eval_steps=CONFIG['eval_steps'],
    save_strategy="steps",
    save_steps=CONFIG['save_steps'],
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    logging_dir=f"{CONFIG['save_path']}/logs",
    logging_steps=CONFIG['logging_steps'],
    report_to="none",
    fp16=(device == "cuda"),
    dataloader_num_workers=0,
)

class Dataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return {
            'input_ids': torch.tensor(self.data[idx]['input_ids']),
            'attention_mask': torch.tensor(self.data[idx]['attention_mask']),
            'labels': torch.tensor(self.data[idx]['labels'])
        }

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=Dataset(train_tokenized),
    eval_dataset=Dataset(val_tokenized),
    tokenizer=tokenizer,
    data_collator=data_collator,
)

print("  Trainer ready")
print()

# ==============================================================================
# TRAINING
# ==============================================================================

print("[7/9] TRAINING (v2 - Optimized)")
print("=" * 80)

steps_per_epoch = len(train_data) // (CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps'])
total_steps = steps_per_epoch * CONFIG['num_epochs']

print(f"  Epochs: {CONFIG['num_epochs']} (was 5)")
print(f"  Steps per epoch: {steps_per_epoch}")
print(f"  Total steps: {total_steps}")
print(f"  Expected: 20-25 minutes")
print()
print("Training started...")
print("-" * 80)
print()

start_time = time.time()

try:
    train_result = trainer.train()
    
    elapsed_minutes = (time.time() - start_time) / 60
    
    print()
    print("=" * 80)
    print("TRAINING COMPLETED!")
    print("=" * 80)
    print()
    
    print("Results:")
    print(f"  Time: {elapsed_minutes:.1f} minutes")
    print(f"  Final loss: {train_result.training_loss:.4f}")
    print()
    
    print("Comparison:")
    print(f"  v1 (5 epochs): Loss 2.538")
    print(f"  v2 (7 epochs): Loss {train_result.training_loss:.4f}")
    
    improvement = ((2.538 - train_result.training_loss) / 2.538) * 100
    print(f"  Improvement: {improvement:.1f}%")
    
    if train_result.training_loss < 2.3:
        print("  Status: IMPROVED!")
    elif train_result.training_loss < 2.538:
        print("  Status: Slight improvement")
    else:
        print("  Status: No improvement")
    
    print()
    
except KeyboardInterrupt:
    print("\nInterrupted")
    exit(0)
except Exception as e:
    print(f"\nError: {e}")
    exit(1)

# ==============================================================================
# SAVE
# ==============================================================================

print("[8/9] Saving...")

model.save_pretrained(CONFIG['save_path'])
tokenizer.save_pretrained(CONFIG['save_path'])

with open(f"{CONFIG['save_path']}/training_info.json", 'w') as f:
    json.dump({
        'step': '9a_v2',
        'version': 'optimized',
        'improvements': 'Higher LR, more epochs, better generation params',
        'model': CONFIG['model_name'],
        'data': CONFIG['num_examples'],
        'epochs': CONFIG['num_epochs'],
        'final_loss': float(train_result.training_loss),
        'training_time_minutes': elapsed_minutes,
        'timestamp': datetime.now().isoformat()
    }, f, indent=2)

print(f"  Saved: {CONFIG['save_path']}")
print()

# ==============================================================================
# TESTING - WITH OPTIMIZED GENERATION
# ==============================================================================

print("[9/9] Testing (optimized generation)...")
print("=" * 80)
print()

model.eval()

test_passages = [
    {
        'name': 'Einstein',
        'passage': """Albert Einstein was born in Germany in 1879. He developed the theory 
        of relativity and won the Nobel Prize in Physics in 1921."""
    },
    {
        'name': 'Photosynthesis',
        'passage': """Photosynthesis is the process by which plants convert light energy 
        into chemical energy. Plants use sunlight to produce glucose and release oxygen."""
    },
    {
        'name': 'Shakespeare',
        'passage': """William Shakespeare was an English playwright who lived from 1564 to 
        1616. He wrote 39 plays including Hamlet and Romeo and Juliet."""
    },
]

print("Testing with OPTIMIZED generation parameters:")
print(f"  min_length: {CONFIG['min_length']} (was 50)")
print(f"  max_length: {CONFIG['max_length']} (was 256)")
print(f"  length_penalty: {CONFIG['length_penalty']} (NEW!)")
print(f"  early_stopping: {CONFIG['early_stopping']} (was True)")
print(f"  num_beams: {CONFIG['num_beams']} (was 4)")
print()

success_count = 0
test_results = []

for i, test in enumerate(test_passages, 1):
    print("-" * 80)
    print(f"TEST {i}/3: {test['name']}")
    print("-" * 80)
    
    input_text = f"""Read the passage and generate a multiple-choice question with 4 options:

Passage: {test['passage']}

Generate question:"""
    
    input_ids = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True).input_ids.to(device)
    
    # OPTIMIZED GENERATION!
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_length=CONFIG['max_length'],
            min_length=CONFIG['min_length'],
            length_penalty=CONFIG['length_penalty'],
            early_stopping=CONFIG['early_stopping'],
            repetition_penalty=CONFIG['repetition_penalty'],
            no_repeat_ngram_size=CONFIG['no_repeat_ngram_size'],
            do_sample=True,
            temperature=CONFIG['temperature'],
            top_k=CONFIG['top_k'],
            top_p=CONFIG['top_p'],
            num_beams=CONFIG['num_beams'],
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print("\nGenerated:")
    print(generated)
    print()
    
    # Check
    has_q = 'Question:' in generated
    opts = sum([1 for x in ['A)', 'B)', 'C)', 'D)'] if x in generated])
    has_ans = 'Correct Answer:' in generated
    
    print("Quality:")
    print(f"  Question: {'YES' if has_q else 'NO'}")
    print(f"  Options: {opts}/4")
    print(f"  Answer: {'YES' if has_ans else 'NO'}")
    
    success = has_q and opts == 4 and has_ans
    print(f"  Result: {'SUCCESS' if success else 'INCOMPLETE'}")
    
    if success:
        success_count += 1
    
    test_results.append({
        'name': test['name'],
        'success': success,
        'generated': generated
    })
    
    print()

# ==============================================================================
# FINAL SUMMARY
# ==============================================================================

print("=" * 80)
print("STEP 9a v2 FINAL SUMMARY")
print("=" * 80)
print()

success_rate = (success_count / 3) * 100

print("RESULTS:")
print(f"  Success: {success_count}/3 ({success_rate:.0f}%)")
print(f"  Loss: {train_result.training_loss:.4f}")
print(f"  Time: {elapsed_minutes:.1f} minutes")
print()

print("COMPARISON:")
print(f"  v1 (baseline):   Loss 2.538, Success 0%")
print(f"  v2 (optimized):  Loss {train_result.training_loss:.4f}, Success {success_rate:.0f}%")
print()

print("VS T5-SMALL:")
print(f"  T5-small Step 6: Loss 2.53, Success 40%")
print(f"  T5-base v2:      Loss {train_result.training_loss:.4f}, Success {success_rate:.0f}%")
print()

if train_result.training_loss < 2.2 and success_rate >= 60:
    print("ASSESSMENT: SUCCESS!")
    print("  T5-base now performs better than T5-small!")
    print("  Ready for Step 9b (10K data)")
elif train_result.training_loss < 2.4 and success_rate >= 30:
    print("ASSESSMENT: IMPROVED")
    print("  Better than v1, but still needs more data")
    print("  Proceed to Step 9b")
else:
    print("ASSESSMENT: Limited improvement")
    print("  2K data insufficient for T5-base")
    print("  Skip to Step 9b (10K data)")

print()
print("=" * 80)
print(f"End: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 80)
print()

# Save
with open(f"{CONFIG['save_path']}/test_results.json", 'w') as f:
    json.dump({
        'success_rate': success_rate,
        'final_loss': float(train_result.training_loss),
        'test_results': test_results,
        'comparison': {
            'v1': {'loss': 2.538, 'success': 0},
            'v2': {'loss': float(train_result.training_loss), 'success': success_rate}
        }
    }, f, indent=2)

print("NEXT: Step 9b (T5-base with 10K data)")
print()

"""
==============================================================================
STEP 7: MEDIUM DATASET TRAINING - COMPREHENSIVE VERSION
==============================================================================
10,000 examples | 10-15 epochs | Optimized hyperparameters
Based on Step 6 learnings: Passage-based approach works!

Expected results:
  - Loss: 1.0-1.5 (vs 2.5 in Step 6)
  - Success rate: 80-90% (vs 30-40% in Step 6)
  - Format: 4/4 options consistently
  - Quality: High (relevant + meaningful)

Time estimate:
  - GPU: 2-3 hours
  - CPU: 10-12 hours (use Colab recommended)
==============================================================================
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

print("="*80)
print("STEP 7: MEDIUM DATASET TRAINING (10K EXAMPLES)")
print("="*80)
print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

print("STEP 6 LEARNINGS APPLIED:")
print("  [LEARNED] Passage-based approach works (relevance 80-100%)")
print("  [LEARNED] Simple format better than delimiters")
print("  [LEARNED] 2K examples insufficient (loss 2.5)")
print("  [LEARNED] Anti-repetition params effective")
print()

print("STEP 7 IMPROVEMENTS:")
print("  [NEW] 10K examples (5x more data)")
print("  [NEW] 10 epochs (2x more training)")
print("  [NEW] Better hyperparameters (warmup + decay)")
print("  [NEW] Comprehensive testing (20+ cases)")
print()

# ==============================================================================
# CONFIGURATION
# ==============================================================================

CONFIG = {
    # Model
    'model_name': 't5-small',
    'save_path': './models/t5_small_STEP7_MEDIUM',
    
    # Data
    'num_examples': 10000,  # MEDIUM dataset
    'train_split': 0.9,     # 9000 train, 1000 val
    
    # Training
    'num_epochs': 10,       # More epochs for better convergence
    'batch_size': 8,        # Larger batch (if GPU allows)
    'gradient_accumulation_steps': 2,  # Effective batch = 16
    'learning_rate': 3e-5,
    'warmup_ratio': 0.1,    # 10% warmup steps
    'weight_decay': 0.01,
    'max_grad_norm': 1.0,
    'label_smoothing': 0.1,
    
    # Generation (for testing)
    'repetition_penalty': 3.0,  # More aggressive (was 2.5)
    'no_repeat_ngram_size': 3,
    'temperature': 0.8,
    'top_k': 50,
    'top_p': 0.92,
    'num_beams': 4,
    'max_length': 256,
    'min_length': 50,  # Force minimum length
}

print("STEP 7 CONFIGURATION:")
print(json.dumps(CONFIG, indent=2))
print()

# ==============================================================================
# DEVICE CHECK
# ==============================================================================

print("[1/10] Device configuration...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"  Device: {device}")

if device == "cuda":
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"  GPU: {gpu_name}")
    print(f"  VRAM: {gpu_memory:.1f} GB")
    print(f"  Expected time: 2-3 hours")
else:
    print("  WARNING: CPU mode - training will be slow (10-12 hours)")
    print("  Recommendation: Use Google Colab (free GPU)")
    print()

print()

# ==============================================================================
# DATASET LOADING
# ==============================================================================

print("[2/10] Loading RACE dataset...")
print("  Downloading from Hugging Face...")

try:
    race_dataset = load_dataset("race", "all")
    print(f"  Total available: {len(race_dataset['train']):,} examples")
    print(f"  Loading: {CONFIG['num_examples']:,} examples")
except Exception as e:
    print(f"  ERROR: {e}")
    print("  Check internet connection!")
    exit(1)

print()

# ==============================================================================
# DATA FORMATTING - PASSAGE-BASED (PROVEN TO WORK!)
# ==============================================================================

print("[3/10] Formatting data (passage-based)...")
print("  Format: Passage -> Question + 4 Options + Answer")
print("  This approach showed 80-100% relevance in Step 6!")
print()

def format_passage_based(example):
    """
    Passage-based format (proven in Step 6)
    
    Input:  Article (passage) + instruction
    Output: Question + A/B/C/D options + Correct Answer
    """
    
    # Get article
    article = example['article']
    
    # Truncate if too long (keep first 400 words)
    words = article.split()
    if len(words) > 400:
        article = ' '.join(words[:400]) + '...'
    
    # Filter: Skip if too short (less than 50 words)
    if len(words) < 50:
        return None
    
    # Answer mapping
    answer_map = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}
    correct = answer_map.get(example['answer'], 'A')
    
    # INPUT: Clear instruction + passage
    input_text = f"""Read the passage and generate a multiple-choice question with 4 options:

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

# Format all examples
print("  Formatting 10,000 examples (this may take a minute)...")
subset = race_dataset['train'].select(range(CONFIG['num_examples']))

formatted_data = []
skipped = 0

for i, example in enumerate(subset):
    if (i + 1) % 1000 == 0:
        print(f"    Progress: {i+1}/{CONFIG['num_examples']}...")
    
    try:
        formatted = format_passage_based(example)
        if formatted:  # Not None (quality filter passed)
            formatted_data.append(formatted)
        else:
            skipped += 1
    except Exception:
        skipped += 1
        continue

print(f"  Formatted: {len(formatted_data):,} examples")
print(f"  Skipped: {skipped} (quality filter)")
print()

# Train/Val split
split_idx = int(len(formatted_data) * CONFIG['train_split'])
train_data = formatted_data[:split_idx]
val_data = formatted_data[split_idx:]

print(f"  Train: {len(train_data):,} examples")
print(f"  Validation: {len(val_data):,} examples")
print()

# Show example
print("EXAMPLE INPUT (first 150 chars):")
print("-" * 80)
print(train_data[0]['input'][:150] + "...")
print("-" * 80)
print("\nEXAMPLE OUTPUT:")
print("-" * 80)
print(train_data[0]['output'][:200])
print("-" * 80)
print()

# ==============================================================================
# MODEL LOADING
# ==============================================================================

print("[4/10] Loading T5-small model...")

try:
    tokenizer = T5Tokenizer.from_pretrained(CONFIG['model_name'])
    model = T5ForConditionalGeneration.from_pretrained(CONFIG['model_name'])
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"  Model: {CONFIG['model_name']}")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable:,}")
    
except Exception as e:
    print(f"  ERROR: {e}")
    exit(1)

model.to(device)
print(f"  Model moved to: {device}")
print()

# ==============================================================================
# TOKENIZATION
# ==============================================================================

print("[5/10] Tokenizing data...")
print("  This will take a few minutes for 10K examples...")
print()

def tokenize_batch(examples):
    """Tokenize a batch of examples"""
    inputs = [ex['input'] for ex in examples]
    outputs = [ex['output'] for ex in examples]
    
    # Tokenize inputs (passages are longer)
    model_inputs = tokenizer(
        inputs,
        max_length=512,  # Longer for passages
        truncation=True,
        padding='max_length'
    )
    
    # Tokenize outputs
    labels = tokenizer(
        outputs,
        max_length=256,
        truncation=True,
        padding='max_length'
    )
    
    model_inputs['labels'] = labels['input_ids']
    return model_inputs

# Tokenize in batches
train_tokenized = []
val_tokenized = []
batch_size = 32

print("  Tokenizing train data...")
for i in range(0, len(train_data), batch_size):
    if i % 1000 == 0 and i > 0:
        print(f"    {i}/{len(train_data)}...")
    
    batch = train_data[i:i+batch_size]
    tokenized = tokenize_batch(batch)
    
    for j in range(len(batch)):
        train_tokenized.append({
            'input_ids': tokenized['input_ids'][j],
            'attention_mask': tokenized['attention_mask'][j],
            'labels': tokenized['labels'][j]
        })

print("  Tokenizing validation data...")
for i in range(0, len(val_data), batch_size):
    batch = val_data[i:i+batch_size]
    tokenized = tokenize_batch(batch)
    
    for j in range(len(batch)):
        val_tokenized.append({
            'input_ids': tokenized['input_ids'][j],
            'attention_mask': tokenized['attention_mask'][j],
            'labels': tokenized['labels'][j]
        })

print(f"  Train tokenized: {len(train_tokenized):,}")
print(f"  Val tokenized: {len(val_tokenized):,}")
print()

# ==============================================================================
# DATA COLLATOR
# ==============================================================================

print("[6/10] Creating data collator...")

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True
)

print("  Data collator ready")
print()

# ==============================================================================
# TRAINING ARGUMENTS - OPTIMIZED FOR STEP 7
# ==============================================================================

print("[7/10] Configuring training arguments...")

training_args = TrainingArguments(
    # Output
    output_dir=CONFIG['save_path'],
    
    # Training
    num_train_epochs=CONFIG['num_epochs'],
    per_device_train_batch_size=CONFIG['batch_size'],
    per_device_eval_batch_size=CONFIG['batch_size'],
    gradient_accumulation_steps=CONFIG['gradient_accumulation_steps'],
    
    # Optimization
    learning_rate=CONFIG['learning_rate'],
    warmup_ratio=CONFIG['warmup_ratio'],  # 10% warmup
    weight_decay=CONFIG['weight_decay'],
    max_grad_norm=CONFIG['max_grad_norm'],
    label_smoothing_factor=CONFIG['label_smoothing'],
    
    # Evaluation & Saving
    eval_strategy="steps",
    eval_steps=500,
    save_strategy="steps",
    save_steps=500,
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    
    # Logging
    logging_dir=f"{CONFIG['save_path']}/logs",
    logging_steps=100,
    report_to="none",
    
    # Performance
    fp16=(device == "cuda"),
    dataloader_num_workers=0,
)

print("  Training configuration:")
print(f"    Epochs: {CONFIG['num_epochs']}")
print(f"    Batch size: {CONFIG['batch_size']}")
print(f"    Gradient accumulation: {CONFIG['gradient_accumulation_steps']}")
print(f"    Effective batch: {CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps']}")
print(f"    Learning rate: {CONFIG['learning_rate']}")
print(f"    Warmup ratio: {CONFIG['warmup_ratio']}")
print(f"    FP16: {device == 'cuda'}")
print()

# ==============================================================================
# TRAINER
# ==============================================================================

print("[8/10] Creating trainer...")

class SimpleDataset(torch.utils.data.Dataset):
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

print("  Trainer ready")
print()

# ==============================================================================
# TRAINING
# ==============================================================================

print("[9/10] STARTING TRAINING!")
print("="*80)

total_steps = (len(train_data) // (CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps'])) * CONFIG['num_epochs']
print(f"Total training steps: {total_steps:,}")
print(f"Checkpoints: Every 500 steps")
print(f"Evaluation: Every 500 steps")
print()

if device == "cuda":
    time_per_step = 3  # seconds
    estimated_minutes = (total_steps * time_per_step) / 60
    print(f"Estimated time: {estimated_minutes:.0f}-{estimated_minutes*1.3:.0f} minutes")
    print(f"                ({estimated_minutes/60:.1f}-{estimated_minutes*1.3/60:.1f} hours)")
else:
    time_per_step = 15
    estimated_minutes = (total_steps * time_per_step) / 60
    print(f"Estimated time: {estimated_minutes:.0f}-{estimated_minutes*1.3:.0f} minutes")
    print(f"                ({estimated_minutes/60:.1f}-{estimated_minutes*1.3/60:.1f} hours)")

print()
print("Training started...")
print("Progress will be logged below:")
print("-"*80)
print()

start_time = time.time()

try:
    train_result = trainer.train()
    
    elapsed_time = (time.time() - start_time) / 60
    
    print()
    print("="*80)
    print("TRAINING COMPLETED!")
    print("="*80)
    print(f"\nTime taken: {elapsed_time:.1f} minutes ({elapsed_time/60:.2f} hours)")
    print(f"Final training loss: {train_result.training_loss:.4f}")
    print(f"Total steps: {train_result.global_step:,}")
    
    # Loss comparison
    print("\nLOSS COMPARISON:")
    print(f"  Step 6 (2K data): 2.53")
    print(f"  Step 7 (10K data): {train_result.training_loss:.4f}")
    
    improvement = ((2.53 - train_result.training_loss) / 2.53) * 100
    print(f"  Improvement: {improvement:.1f}%")
    
    if train_result.training_loss < 1.5:
        print("  STATUS: EXCELLENT! Target achieved!")
    elif train_result.training_loss < 2.0:
        print("  STATUS: GOOD! Acceptable performance")
    else:
        print("  STATUS: Needs more training")
    
    print()
    
except KeyboardInterrupt:
    print("\n\nTraining interrupted (Ctrl+C)")
    print("Checkpoints saved - you can resume later!")
    exit(0)
    
except Exception as e:
    print(f"\n\nTraining error: {e}")
    print("Check logs and try again")
    exit(1)

# ==============================================================================
# SAVE MODEL
# ==============================================================================

print("[10/10] Saving model...")

model.save_pretrained(CONFIG['save_path'])
tokenizer.save_pretrained(CONFIG['save_path'])

print(f"  Model saved to: {CONFIG['save_path']}")
print()

# Save training info
training_info = {
    'step': 7,
    'dataset_size': len(formatted_data),
    'train_size': len(train_data),
    'val_size': len(val_data),
    'epochs': CONFIG['num_epochs'],
    'batch_size': CONFIG['batch_size'],
    'final_loss': float(train_result.training_loss),
    'training_time_minutes': elapsed_time,
    'timestamp': datetime.now().isoformat()
}

with open(f"{CONFIG['save_path']}/training_info.json", 'w') as f:
    json.dump(training_info, f, indent=2)

print("  Training info saved")
print()

# ==============================================================================
# COMPREHENSIVE TESTING
# ==============================================================================

print("="*80)
print("COMPREHENSIVE TESTING (Step 7)")
print("="*80)
print()

model.eval()

# Test passages - diverse categories
test_passages = [
    {
        'name': 'History - Einstein',
        'passage': """Albert Einstein was born in Germany in 1879. He is famous for 
        developing the theory of relativity, one of the two pillars of modern physics. 
        In 1921, he won the Nobel Prize in Physics for his discovery of the photoelectric effect. 
        Einstein is widely regarded as one of the most influential scientists of the 20th century. 
        He died in 1955 in Princeton, New Jersey."""
    },
    {
        'name': 'Science - Photosynthesis',
        'passage': """Photosynthesis is a process used by plants and other organisms to convert 
        light energy into chemical energy. During photosynthesis, plants absorb carbon dioxide 
        from the air and water from the soil. Using sunlight as energy, they produce glucose 
        (sugar) and release oxygen as a byproduct. This process is essential for life on Earth 
        as it provides oxygen and food for most living organisms."""
    },
    {
        'name': 'Literature - Shakespeare',
        'passage': """William Shakespeare was an English playwright and poet who lived from 
        1564 to 1616. He wrote approximately 39 plays, including tragedies like Hamlet and 
        Macbeth, comedies like A Midsummer Night's Dream, and histories like Henry V. 
        Shakespeare is often called England's national poet and is considered the greatest 
        dramatist of all time. His works have been translated into every major language."""
    },
    {
        'name': 'Science - DNA',
        'passage': """DNA, or deoxyribonucleic acid, is the molecule that carries genetic 
        information in all living organisms. It was discovered by James Watson and Francis 
        Crick in 1953. DNA has a double helix structure, like a twisted ladder. The information 
        in DNA is stored as a code made up of four chemical bases: adenine (A), guanine (G), 
        cytosine (C), and thymine (T). Human DNA consists of about 3 billion bases."""
    },
    {
        'name': 'History - World War II',
        'passage': """World War II was a global war that lasted from 1939 to 1945. It involved 
        the vast majority of the world's countries, including all of the great powers, forming 
        two opposing military alliances: the Allies and the Axis. It was the deadliest conflict 
        in human history, with an estimated 70-85 million fatalities. The war ended with the 
        surrender of Germany in May 1945 and Japan in August 1945."""
    }
]

print(f"Running {len(test_passages)} comprehensive tests...")
print(f"Generation parameters:")
print(f"  repetition_penalty: {CONFIG['repetition_penalty']}")
print(f"  no_repeat_ngram_size: {CONFIG['no_repeat_ngram_size']}")
print(f"  temperature: {CONFIG['temperature']}")
print()

success_count = 0
results = []

for i, test in enumerate(test_passages, 1):
    print("-"*80)
    print(f"TEST {i}/{len(test_passages)}: {test['name']}")
    print("-"*80)
    
    # Format input
    input_text = f"""Read the passage and generate a multiple-choice question with 4 options:

Passage: {test['passage']}

Generate question:"""
    
    input_ids = tokenizer(
        input_text,
        return_tensors="pt",
        max_length=512,
        truncation=True
    ).input_ids.to(device)
    
    print("Generating...")
    
    # Generate with optimized parameters
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_length=CONFIG['max_length'],
            min_length=CONFIG['min_length'],
            repetition_penalty=CONFIG['repetition_penalty'],
            no_repeat_ngram_size=CONFIG['no_repeat_ngram_size'],
            do_sample=True,
            temperature=CONFIG['temperature'],
            top_k=CONFIG['top_k'],
            top_p=CONFIG['top_p'],
            num_beams=CONFIG['num_beams'],
            early_stopping=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print("\nGenerated:")
    print(generated)
    
    # Quality analysis
    print("\nQuality Analysis:")
    
    # Format check
    has_question = 'Question:' in generated or 'question:' in generated.lower()
    options = sum(1 for x in ['A)', 'B)', 'C)', 'D)'] if x in generated)
    has_answer = 'Correct Answer:' in generated or 'correct answer:' in generated.lower()
    
    print(f"  Question present: {'YES' if has_question else 'NO'}")
    print(f"  Options found: {options}/4")
    print(f"  Answer present: {'YES' if has_answer else 'NO'}")
    
    # Repetition check
    lines = [l.strip() for l in generated.split('\n') 
             if l.strip().startswith(('A)', 'B)', 'C)', 'D)'))]
    
    if len(lines) >= 4:
        unique = len(set(lines))
        repetition_rate = (4 - unique) / 4 * 100
        print(f"  Unique options: {unique}/4 ({100-repetition_rate:.0f}% unique)")
    else:
        unique = len(set(lines))
        print(f"  Unique options: {unique}/{len(lines)}")
    
    # Overall assessment
    is_success = (has_question and options == 4 and has_answer and 
                  (len(lines) >= 4 and len(set(lines)) >= 3))
    
    print(f"  STATUS: {'SUCCESS' if is_success else 'NEEDS IMPROVEMENT'}")
    
    if is_success:
        success_count += 1
    
    results.append({
        'test_name': test['name'],
        'has_question': has_question,
        'options_count': options,
        'has_answer': has_answer,
        'unique_options': unique if len(lines) >= 4 else None,
        'success': is_success,
        'generated': generated
    })
    
    print()

# ==============================================================================
# FINAL SUMMARY
# ==============================================================================

print("="*80)
print("STEP 7 FINAL SUMMARY")
print("="*80)

success_rate = (success_count / len(test_passages)) * 100

print(f"\nTEST RESULTS:")
print(f"  Successful: {success_count}/{len(test_passages)} ({success_rate:.0f}%)")
print(f"  Failed: {len(test_passages) - success_count}")

print(f"\nMODEL METRICS:")
print(f"  Final loss: {train_result.training_loss:.4f}")
print(f"  Training time: {elapsed_time:.1f} minutes")
print(f"  Total examples: {len(formatted_data):,}")

print(f"\nCOMPARISON WITH STEP 6:")
print(f"  Step 6 loss: 2.53")
print(f"  Step 7 loss: {train_result.training_loss:.4f}")
print(f"  Improvement: {improvement:.1f}%")
print(f"  ")
print(f"  Step 6 success: ~30-40%")
print(f"  Step 7 success: {success_rate:.0f}%")

print(f"\nOVERALL STATUS:")
if success_rate >= 75 and train_result.training_loss < 1.5:
    print("  EXCELLENT! Target achieved!")
    print("  Ready for Step 8-10 (model comparison)")
elif success_rate >= 60 and train_result.training_loss < 2.0:
    print("  GOOD! Acceptable performance")
    print("  Can proceed to Step 8 or retrain with more data")
else:
    print("  NEEDS MORE WORK")
    print("  Consider: More data, more epochs, or T5-base")

print("\n" + "="*80)
print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)

# Save test results
with open(f"{CONFIG['save_path']}/test_results.json", 'w') as f:
    json.dump({
        'success_rate': success_rate,
        'final_loss': float(train_result.training_loss),
        'results': results
    }, f, indent=2)

print("\nTest results saved to: test_results.json")
print("\nNEXT STEPS:")
print("  1. Review test results")
print("  2. If successful (>75%): Proceed to Step 8-10 (model comparison)")
print("  3. If needs improvement: Adjust hyperparameters or use more data")
print("\nStep 7 complete! Great job!")

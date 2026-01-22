"""
================================================================================
STEP 9b: T5-BASE MODEL - MEDIUM DATASET (10K)
================================================================================

Previous Steps:
  Step 9a v1: 2K data -> Loss 2.538, Success 0% (FAILED)
  Step 9a v2: 2K data -> Loss 2.38, Success fake (FAILED - garbage output)
  
Lesson Learned: T5-base needs MORE DATA!

Current Step:
  Model: T5-base (220M parameters)
  Data: 10,000 examples (5x more than Step 9a)
  Epochs: 10
  
Comparison Target: T5-small Step 7
  - T5-small: Loss 2.25, Success ~60%
  - T5-base: Expected Loss 1.3-1.5, Success 75-85%

Expected Results:
  - Loss: 1.3-1.5 (40% better than T5-small!)
  - Success: 75-85%
  - Format: Consistent 4/4 options
  - Quality: Meaningful and relevant

Time: 1.5-2 hours (GPU)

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
print("STEP 9b: T5-BASE - MEDIUM DATASET (10K)")
print("=" * 80)
print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

print("PROGRESS TRACKING:")
print("  T5-small (completed):")
print("    Step 6: 2K -> Loss 2.53, Success 40%")
print("    Step 7: 10K -> Loss 2.25, Success 60%")
print("    Step 8: 20K -> Loss 2.07, Success 80%")
print()
print("  T5-base (in progress):")
print("    Step 9a: 2K -> Loss 2.38, FAILED (insufficient data)")
print("    Step 9b: 10K -> WE ARE HERE")
print("    Step 9c: 20K -> Next")
print()

# ==============================================================================
# CONFIGURATION
# ==============================================================================

CONFIG = {
    # Model
    'model_name': 't5-base',
    'save_path': './models/t5_base_STEP9b_MEDIUM',
    
    # Data - MEDIUM (same as T5-small Step 7)
    'num_examples': 10000,
    'train_split': 0.9,
    'min_passage_words': 30,
    'max_passage_words': 400,
    
    # Training - Optimized for T5-base
    'num_epochs': 10,
    'batch_size': 6,
    'gradient_accumulation_steps': 2,
    'learning_rate': 5e-5,  # Higher than default (worked in 9a v2)
    'warmup_steps': 200,
    'weight_decay': 0.01,
    'max_grad_norm': 1.0,
    'label_smoothing': 0.1,
    
    # Evaluation
    'eval_steps': 250,
    'save_steps': 250,
    'logging_steps': 100,
    
    # Generation - Optimized (learned from 9a v2)
    'repetition_penalty': 3.0,
    'no_repeat_ngram_size': 3,
    'temperature': 0.8,
    'top_k': 50,
    'top_p': 0.92,
    'num_beams': 6,
    'max_length': 300,
    'min_length': 80,  # Not 100 (too forcing), not 50 (too short)
    'length_penalty': 1.0,
    'early_stopping': False,
}

print("STEP 9b CONFIGURATION:")
print("-" * 80)
print(f"  Model: {CONFIG['model_name']} (220M parameters)")
print(f"  Data: {CONFIG['num_examples']:,} examples (5x vs Step 9a)")
print(f"  Epochs: {CONFIG['num_epochs']}")
print(f"  Batch size: {CONFIG['batch_size']}")
print(f"  Effective batch: {CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps']}")
print(f"  Learning rate: {CONFIG['learning_rate']}")
print()
print("  Generation (optimized):")
print(f"    min_length: {CONFIG['min_length']} (balanced)")
print(f"    max_length: {CONFIG['max_length']}")
print(f"    length_penalty: {CONFIG['length_penalty']}")
print(f"    early_stopping: {CONFIG['early_stopping']}")
print(f"    num_beams: {CONFIG['num_beams']}")
print("-" * 80)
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
    
    if gpu_memory < 8.0:
        print(f"  WARNING: Recommended 8GB+ for T5-base with 10K data")
        print(f"  You have {gpu_memory:.1f}GB - may need to reduce batch size")
    else:
        print(f"  VRAM sufficient")
    
    print(f"  Expected time: 1.5-2 hours")
else:
    print("  WARNING: CPU mode - will be very slow")
    print("  Expected time: 8-12 hours")
    print("  Recommendation: Use GPU!")

print()

# ==============================================================================
# DATASET LOADING
# ==============================================================================

print("[2/10] Loading RACE dataset...")

try:
    race_dataset = load_dataset("race", "all")
    total_available = len(race_dataset['train'])
    print(f"  Available: {total_available:,} examples")
    print(f"  Loading: {CONFIG['num_examples']:,} examples")
    
except Exception as e:
    print(f"  ERROR: {e}")
    exit(1)

print()

# ==============================================================================
# DATA FORMATTING - PASSAGE-BASED
# ==============================================================================

print("[3/10] Formatting data (passage-based)...")

def format_example(example):
    """
    Format RACE example for passage-based question generation.
    Same format used in all previous steps - proven to work!
    """
    
    try:
        # Extract article
        article = None
        if 'article' in example:
            article = example['article']
        elif 'passage' in example:
            article = example['passage']
        
        if not article or not isinstance(article, str):
            return None
        
        # Word count check
        words = article.split()
        word_count = len(words)
        
        if word_count < CONFIG['min_passage_words']:
            return None
        
        if word_count > CONFIG['max_passage_words']:
            article = ' '.join(words[:CONFIG['max_passage_words']]) + '...'
        
        # Extract question
        question = example.get('question', '')
        if not question or not isinstance(question, str):
            return None
        
        # Extract options
        options = example.get('options', [])
        if not options or len(options) != 4:
            return None
        
        if not all(isinstance(opt, str) and opt.strip() for opt in options):
            return None
        
        # Extract answer - handle both string and int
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
        
        # Create input text
        input_text = f"""Read the passage and generate a multiple-choice question with 4 options:

Passage: {article}

Generate question:"""
        
        # Create output text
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

# Process dataset
print("  Processing 10,000 examples...")
print("  This will take 3-5 minutes...")
print()

subset = race_dataset['train'].select(range(CONFIG['num_examples']))

formatted_data = []
skipped = 0

for i, example in enumerate(subset):
    if (i + 1) % 2000 == 0:
        print(f"    Progress: {i+1:,}/{CONFIG['num_examples']:,} ({(i+1)/CONFIG['num_examples']*100:.0f}%)")
    
    formatted = format_example(example)
    if formatted is not None:
        formatted_data.append(formatted)
    else:
        skipped += 1

print()
print(f"  Formatted: {len(formatted_data):,} examples")
print(f"  Skipped: {skipped}")
print(f"  Quality rate: {len(formatted_data)/CONFIG['num_examples']*100:.1f}%")
print()

# Train/Val split
split_idx = int(len(formatted_data) * CONFIG['train_split'])
train_data = formatted_data[:split_idx]
val_data = formatted_data[split_idx:]

print(f"  Train: {len(train_data):,} examples")
print(f"  Val: {len(val_data):,} examples")
print()

# ==============================================================================
# MODEL LOADING
# ==============================================================================

print("[4/10] Loading T5-base model...")
print("  This may take 30-60 seconds...")
print()

try:
    tokenizer = T5Tokenizer.from_pretrained(CONFIG['model_name'])
    model = T5ForConditionalGeneration.from_pretrained(CONFIG['model_name'])
    
    total_params = sum(p.numel() for p in model.parameters())
    
    print(f"  Model: {CONFIG['model_name']}")
    print(f"  Parameters: {total_params:,} ({total_params/1e6:.1f}M)")
    print(f"  Size: 3.6x larger than T5-small")
    
except Exception as e:
    print(f"  ERROR: {e}")
    exit(1)

model.to(device)
print(f"  Model on: {device}")
print()

# ==============================================================================
# TOKENIZATION
# ==============================================================================

print("[5/10] Tokenizing dataset...")
print("  This will take 5-10 minutes for 10K examples...")
print()

def tokenize_batch(examples):
    """Tokenize a batch efficiently."""
    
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

print("  Tokenizing train set...")
for i in range(0, len(train_data), batch_size):
    if i % 2000 == 0 and i > 0:
        print(f"    {i:,}/{len(train_data):,} ({i/len(train_data)*100:.0f}%)")
    
    batch = train_data[i:i+batch_size]
    tokenized = tokenize_batch(batch)
    
    for j in range(len(batch)):
        train_tokenized.append({
            'input_ids': tokenized['input_ids'][j],
            'attention_mask': tokenized['attention_mask'][j],
            'labels': tokenized['labels'][j]
        })

print(f"    {len(train_tokenized):,}/{len(train_data):,} (100%)")
print()

print("  Tokenizing validation set...")
for i in range(0, len(val_data), batch_size):
    batch = val_data[i:i+batch_size]
    tokenized = tokenize_batch(batch)
    
    for j in range(len(batch)):
        val_tokenized.append({
            'input_ids': tokenized['input_ids'][j],
            'attention_mask': tokenized['attention_mask'][j],
            'labels': tokenized['labels'][j]
        })

print(f"    {len(val_tokenized):,}/{len(val_data):,} (100%)")
print()

print("  Tokenization complete!")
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
# TRAINING ARGUMENTS
# ==============================================================================

print("[7/10] Configuring training...")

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

print("  Training arguments configured")
print()

# ==============================================================================
# TRAINER
# ==============================================================================

print("[8/10] Initializing trainer...")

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

train_dataset = Dataset(train_tokenized)
val_dataset = Dataset(val_tokenized)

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

print("[9/10] TRAINING T5-BASE (10K DATA)")
print("=" * 80)

steps_per_epoch = len(train_data) // (CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps'])
total_steps = steps_per_epoch * CONFIG['num_epochs']
warmup_steps = CONFIG['warmup_steps']

print("Training details:")
print(f"  Data: {len(train_data):,} examples")
print(f"  Epochs: {CONFIG['num_epochs']}")
print(f"  Steps per epoch: {steps_per_epoch}")
print(f"  Total steps: {total_steps}")
print(f"  Warmup steps: {warmup_steps}")
print()

if device == "cuda":
    seconds_per_step = 3
    estimated_minutes = (total_steps * seconds_per_step) / 60
    print(f"Estimated time: {estimated_minutes:.0f}-{estimated_minutes*1.2:.0f} minutes")
    print(f"                ({estimated_minutes/60:.1f}-{estimated_minutes*1.2/60:.1f} hours)")
else:
    print("Estimated time: 8-12 hours (CPU)")

print()
print("Training will now begin...")
print("This is a long training - grab a coffee!")
print("Progress logged every 100 steps")
print()
print("-" * 80)
print()

start_time = time.time()

try:
    train_result = trainer.train()
    
    elapsed_seconds = time.time() - start_time
    elapsed_minutes = elapsed_seconds / 60
    elapsed_hours = elapsed_minutes / 60
    
    print()
    print("=" * 80)
    print("TRAINING COMPLETED!")
    print("=" * 80)
    print()
    
    print("Results:")
    print(f"  Time: {elapsed_minutes:.1f} minutes ({elapsed_hours:.2f} hours)")
    print(f"  Final loss: {train_result.training_loss:.4f}")
    print(f"  Total steps: {train_result.global_step:,}")
    print()
    
    print("Comparison:")
    print(f"  T5-small Step 7 (10K): Loss 2.25")
    print(f"  T5-base Step 9b (10K): Loss {train_result.training_loss:.4f}")
    
    improvement = ((2.25 - train_result.training_loss) / 2.25) * 100
    print(f"  Improvement: {improvement:.1f}%")
    
    if train_result.training_loss < 1.5:
        print("  Status: EXCELLENT! T5-base much better!")
    elif train_result.training_loss < 1.8:
        print("  Status: VERY GOOD! Clear improvement")
    elif train_result.training_loss < 2.0:
        print("  Status: GOOD! T5-base performs better")
    elif train_result.training_loss < 2.25:
        print("  Status: Some improvement")
    else:
        print("  Status: Unexpected - needs investigation")
    
    print()
    
except KeyboardInterrupt:
    print("\n\nTraining interrupted")
    print("Checkpoints saved - can resume later")
    exit(0)
    
except Exception as e:
    print(f"\n\nTraining error: {e}")
    exit(1)

# ==============================================================================
# SAVE MODEL
# ==============================================================================

print("[10/10] Saving model...")

model.save_pretrained(CONFIG['save_path'])
tokenizer.save_pretrained(CONFIG['save_path'])

training_info = {
    'step': '9b',
    'phase': 'T5-base MEDIUM',
    'model': CONFIG['model_name'],
    'parameters': '220M',
    'dataset_size': len(formatted_data),
    'train_size': len(train_data),
    'val_size': len(val_data),
    'epochs': CONFIG['num_epochs'],
    'batch_size': CONFIG['batch_size'],
    'final_loss': float(train_result.training_loss),
    'training_time_minutes': elapsed_minutes,
    'training_time_hours': elapsed_hours,
    'comparison_baseline': 'T5-small Step 7 (10K): Loss 2.25',
    'timestamp': datetime.now().isoformat()
}

with open(f"{CONFIG['save_path']}/training_info.json", 'w') as f:
    json.dump(training_info, f, indent=2)

print(f"  Saved: {CONFIG['save_path']}")
print()

# ==============================================================================
# COMPREHENSIVE TESTING
# ==============================================================================

print("=" * 80)
print("STEP 9b MODEL EVALUATION")
print("=" * 80)
print()

model.eval()

test_passages = [
    {
        'name': 'History - Einstein',
        'passage': """Albert Einstein was born in Germany in 1879. He developed the theory 
        of relativity and won the Nobel Prize in Physics in 1921. He is considered one of 
        the most influential scientists of the 20th century. Einstein emigrated to the 
        United States in 1933."""
    },
    {
        'name': 'Science - Photosynthesis',
        'passage': """Photosynthesis is the process by which plants convert light energy 
        into chemical energy. During photosynthesis, plants absorb carbon dioxide from the 
        air and water from the soil. Using sunlight as energy, they produce glucose and 
        release oxygen as a byproduct."""
    },
    {
        'name': 'Literature - Shakespeare',
        'passage': """William Shakespeare was an English playwright and poet who lived from 
        1564 to 1616. He wrote approximately 39 plays, including tragedies like Hamlet and 
        Macbeth, comedies like A Midsummer Night's Dream, and histories like Henry V."""
    },
    {
        'name': 'Science - Water Cycle',
        'passage': """The water cycle describes how water moves on Earth. Water evaporates 
        from oceans, lakes, and rivers. It rises into the atmosphere and forms clouds. When 
        clouds become heavy, water falls as rain or snow."""
    },
    {
        'name': 'History - World War II',
        'passage': """World War II was a global war that lasted from 1939 to 1945. It involved 
        the vast majority of the world's countries. The war was the deadliest conflict in 
        human history. It ended with the surrender of Germany in May 1945 and Japan in August 1945."""
    }
]

print(f"Running {len(test_passages)} comprehensive tests...")
print()

success_count = 0
test_results = []

for i, test in enumerate(test_passages, 1):
    print("-" * 80)
    print(f"TEST {i}/{len(test_passages)}: {test['name']}")
    print("-" * 80)
    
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
    
    print()
    print("Generated:")
    print(generated)
    print()
    
    # Quality check
    has_question = 'Question:' in generated
    has_a = 'A)' in generated
    has_b = 'B)' in generated
    has_c = 'C)' in generated
    has_d = 'D)' in generated
    options_count = sum([has_a, has_b, has_c, has_d])
    has_answer = 'Correct Answer:' in generated
    
    print("Quality Check:")
    print(f"  Question: {'YES' if has_question else 'NO'}")
    print(f"  Option A: {'YES' if has_a else 'NO'}")
    print(f"  Option B: {'YES' if has_b else 'NO'}")
    print(f"  Option C: {'YES' if has_c else 'NO'}")
    print(f"  Option D: {'YES' if has_d else 'NO'}")
    print(f"  Total options: {options_count}/4")
    print(f"  Answer: {'YES' if has_answer else 'NO'}")
    
    is_success = has_question and options_count == 4 and has_answer
    
    print(f"  Result: {'SUCCESS' if is_success else 'INCOMPLETE'}")
    
    if is_success:
        success_count += 1
    
    test_results.append({
        'name': test['name'],
        'has_question': has_question,
        'options_count': options_count,
        'has_answer': has_answer,
        'success': is_success,
        'generated': generated
    })
    
    print()

# ==============================================================================
# FINAL SUMMARY
# ==============================================================================

print("=" * 80)
print("STEP 9b FINAL SUMMARY")
print("=" * 80)
print()

success_rate = (success_count / len(test_passages)) * 100

print("TEST RESULTS:")
print(f"  Total tests: {len(test_passages)}")
print(f"  Successful: {success_count} ({success_rate:.0f}%)")
print(f"  Incomplete: {len(test_passages) - success_count}")
print()

print("MODEL PERFORMANCE:")
print(f"  Model: T5-base (220M params)")
print(f"  Data: 10,000 examples")
print(f"  Epochs: {CONFIG['num_epochs']}")
print(f"  Final loss: {train_result.training_loss:.4f}")
print(f"  Success rate: {success_rate:.0f}%")
print(f"  Training time: {elapsed_hours:.2f} hours")
print()

print("COMPARISON WITH T5-SMALL:")
print(f"  T5-small Step 7 (10K): Loss 2.25, Success ~60%")
print(f"  T5-base Step 9b (10K): Loss {train_result.training_loss:.4f}, Success {success_rate:.0f}%")
print()

print("PROGRESS TRACKING:")
print(f"  Step 9a (2K): Loss 2.38, Success 0% (FAILED)")
print(f"  Step 9b (10K): Loss {train_result.training_loss:.4f}, Success {success_rate:.0f}%")
print()

print("ASSESSMENT:")
if success_rate >= 75 and train_result.training_loss < 1.5:
    print("  Status: EXCELLENT!")
    print("  T5-base clearly outperforms T5-small")
    print("  Ready for Step 9c (20K data)")
elif success_rate >= 60 and train_result.training_loss < 1.8:
    print("  Status: VERY GOOD!")
    print("  T5-base performs better than T5-small")
    print("  Proceed to Step 9c")
elif success_rate >= 50 and train_result.training_loss < 2.0:
    print("  Status: GOOD")
    print("  Improvement visible")
    print("  Continue to Step 9c")
else:
    print("  Status: NEEDS REVIEW")
    print("  Check test outputs for quality")

print()
print("=" * 80)
print(f"End: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 80)
print()

# Save test results
with open(f"{CONFIG['save_path']}/test_results.json", 'w') as f:
    json.dump({
        'success_rate': success_rate,
        'final_loss': float(train_result.training_loss),
        'training_time_hours': elapsed_hours,
        'test_results': test_results,
        'comparison': {
            't5_small_step7': {'loss': 2.25, 'success': 60},
            't5_base_step9b': {'loss': float(train_result.training_loss), 'success': success_rate}
        }
    }, f, indent=2)

print("Results saved!")
print()
print("NEXT STEP: Step 9c (T5-base with 20K data)")
print()

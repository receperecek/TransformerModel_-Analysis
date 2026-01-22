"""
================================================================================
STEP 9c: T5-BASE MODEL - LARGE DATASET (20K) - FINAL ATTEMPT
================================================================================

Previous Attempts:
  Step 9a (2K): Loss 2.38, FAILED (garbage output, insufficient data)
  Step 9b (10K): Loss 2.42, FAILED (worse than T5-small, multilingual garbage)
  
Current Step - FINAL CHANCE:
  Model: T5-base (220M parameters)
  Data: 20,000 examples (2x Step 9b, 10x Step 9a)
  Epochs: 15
  
Hypothesis: T5-base needs MUCH more data than T5-small
  - 2K: Too little
  - 10K: Still insufficient
  - 20K: Should be enough!

Comparison Target: T5-small Step 8
  - T5-small: Loss 2.07, Success 80%
  - T5-base: Expected Loss 1.5-1.8, Success 80-85%

Expected Results:
  - Loss: 1.5-1.8 (better than T5-small!)
  - Success: 80-85%
  - Format: Consistent 4/4 options
  - Quality: Clean, no garbage
  
If this fails: T5-base not suitable for this task with available data

Time: 6-8 hours (GPU) - LONGEST training yet!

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
print("STEP 9c: T5-BASE - LARGE DATASET (20K) - FINAL ATTEMPT")
print("=" * 80)
print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

print("COMPLETE PROGRESS TRACKING:")
print()
print("T5-SMALL (COMPLETED - SUCCESSFUL):")
print("  Step 6: 2K -> Loss 2.53, Success 40%")
print("  Step 7: 10K -> Loss 2.25, Success 60%")
print("  Step 8: 20K -> Loss 2.07, Success 80%")
print("  Trend: Clear improvement with more data")
print()
print("T5-BASE (PREVIOUS ATTEMPTS - FAILED):")
print("  Step 9a: 2K -> Loss 2.38, Success 0% (garbage)")
print("  Step 9b: 10K -> Loss 2.42, Success 60% (still garbage)")
print("  Problem: Multilingual garbage, random words")
print()
print("T5-BASE (FINAL ATTEMPT):")
print("  Step 9c: 20K -> WE ARE HERE - LAST CHANCE!")
print("  Strategy: Maximum data, optimized params")
print("  Goal: Clean output, loss < 1.8, success 80%+")
print()

# ==============================================================================
# CONFIGURATION - MAXIMUM OPTIMIZATION
# ==============================================================================

CONFIG = {
    # Model
    'model_name': 't5-base',
    'save_path': './models/t5_base_STEP9c_LARGE',
    
    # Data - LARGE (same as T5-small Step 8)
    'num_examples': 20000,
    'train_split': 0.9,
    'min_passage_words': 30,
    'max_passage_words': 400,
    
    # Training - HEAVILY OPTIMIZED for large model + large data
    'num_epochs': 15,
    'batch_size': 6,
    'gradient_accumulation_steps': 2,
    'learning_rate': 3e-5,  # Lower than 9b (5e-5 might be too high)
    'warmup_steps': 300,  # More warmup for stability
    'weight_decay': 0.01,
    'max_grad_norm': 1.0,
    'label_smoothing': 0.1,
    
    # Evaluation
    'eval_steps': 500,
    'save_steps': 500,
    'logging_steps': 100,
    
    # Generation - MAXIMUM QUALITY SETTINGS
    'repetition_penalty': 3.5,  # Higher (was 3.0)
    'no_repeat_ngram_size': 4,  # Larger (was 3)
    'temperature': 0.7,  # Lower (was 0.8) - more focused
    'top_k': 40,  # Lower (was 50) - more selective
    'top_p': 0.9,  # Lower (was 0.92) - more conservative
    'num_beams': 6,
    'max_length': 280,  # Slightly lower (was 300)
    'min_length': 75,  # Slightly lower (was 80)
    'length_penalty': 1.2,  # Higher (was 1.0) - encourage complete
    'early_stopping': False,
    'diversity_penalty': 0.5,  # NEW! Encourage diverse tokens
}

print("STEP 9c CONFIGURATION (MAXIMUM OPTIMIZATION):")
print("-" * 80)
print(f"  Model: {CONFIG['model_name']} (220M parameters)")
print(f"  Data: {CONFIG['num_examples']:,} examples (MAXIMUM)")
print(f"  Epochs: {CONFIG['num_epochs']}")
print(f"  Batch size: {CONFIG['batch_size']}")
print(f"  Effective batch: {CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps']}")
print(f"  Learning rate: {CONFIG['learning_rate']} (lower for stability)")
print(f"  Warmup steps: {CONFIG['warmup_steps']} (extended)")
print()
print("  Generation (anti-garbage settings):")
print(f"    repetition_penalty: {CONFIG['repetition_penalty']} (higher)")
print(f"    no_repeat_ngram: {CONFIG['no_repeat_ngram_size']} (larger)")
print(f"    temperature: {CONFIG['temperature']} (lower - more focused)")
print(f"    top_k: {CONFIG['top_k']} (lower - more selective)")
print(f"    top_p: {CONFIG['top_p']} (lower - conservative)")
print(f"    diversity_penalty: {CONFIG['diversity_penalty']} (NEW!)")
print("-" * 80)
print()

# ==============================================================================
# DEVICE CHECK
# ==============================================================================

print("[1/11] Device configuration...")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"  Device: {device}")

if device == "cuda":
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"  GPU: {gpu_name}")
    print(f"  VRAM: {gpu_memory:.1f} GB")
    
    if gpu_memory < 10.0:
        print(f"  WARNING: Recommended 10GB+ for T5-base with 20K data")
        print(f"  You have {gpu_memory:.1f}GB")
        print(f"  Training may be slower or run out of memory")
        print(f"  Consider reducing batch_size if OOM occurs")
    else:
        print(f"  VRAM sufficient for large training")
    
    print()
    print(f"  Expected time: 6-8 hours")
    print(f"  This is the LONGEST training in the project")
    print(f"  Grab multiple coffees! :)")
else:
    print("  WARNING: CPU mode - will be EXTREMELY slow")
    print("  Expected time: 24-36 hours!")
    print("  STRONGLY recommend GPU!")

print()

# ==============================================================================
# DATASET LOADING
# ==============================================================================

print("[2/11] Loading RACE dataset...")

try:
    race_dataset = load_dataset("race", "all")
    total_available = len(race_dataset['train'])
    print(f"  Available: {total_available:,} examples")
    print(f"  Loading: {CONFIG['num_examples']:,} examples (MAXIMUM for project)")
    
except Exception as e:
    print(f"  ERROR: {e}")
    exit(1)

print()

# ==============================================================================
# DATA FORMATTING
# ==============================================================================

print("[3/11] Formatting data (passage-based)...")
print("  Same proven format as all previous steps")
print()

def format_example(example):
    """
    Format RACE example for passage-based question generation.
    Battle-tested format from Steps 6-8 (T5-small) and 9a-9b (T5-base).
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
        
        # Extract answer - handle both formats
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
        
        # Create input
        input_text = f"""Read the passage and generate a multiple-choice question with 4 options:

Passage: {article}

Generate question:"""
        
        # Create output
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
print("  Processing 20,000 examples...")
print("  This will take 5-10 minutes...")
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

# Split
split_idx = int(len(formatted_data) * CONFIG['train_split'])
train_data = formatted_data[:split_idx]
val_data = formatted_data[split_idx:]

print(f"  Train: {len(train_data):,} examples")
print(f"  Val: {len(val_data):,} examples")
print()

# ==============================================================================
# MODEL LOADING
# ==============================================================================

print("[4/11] Loading T5-base model...")
print("  Loading from cache (should be fast)...")
print()

try:
    tokenizer = T5Tokenizer.from_pretrained(CONFIG['model_name'])
    model = T5ForConditionalGeneration.from_pretrained(CONFIG['model_name'])
    
    total_params = sum(p.numel() for p in model.parameters())
    
    print(f"  Model: {CONFIG['model_name']}")
    print(f"  Parameters: {total_params:,} ({total_params/1e6:.1f}M)")
    print(f"  Size: 3.6x larger than T5-small (60M)")
    
except Exception as e:
    print(f"  ERROR: {e}")
    exit(1)

model.to(device)
print(f"  Model on: {device}")
print()

# ==============================================================================
# TOKENIZATION
# ==============================================================================

print("[5/11] Tokenizing dataset...")
print("  This will take 10-15 minutes for 20K examples...")
print()

def tokenize_batch(examples):
    """Efficient batch tokenization."""
    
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
    if i % 3000 == 0 and i > 0:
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

print("[6/11] Creating data collator...")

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

print("[7/11] Configuring training arguments...")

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

print("[8/11] Initializing trainer...")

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

print("[9/11] TRAINING T5-BASE (20K DATA - FINAL ATTEMPT)")
print("=" * 80)

steps_per_epoch = len(train_data) // (CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps'])
total_steps = steps_per_epoch * CONFIG['num_epochs']

print("Training details:")
print(f"  Dataset: {len(train_data):,} training examples")
print(f"  Epochs: {CONFIG['num_epochs']}")
print(f"  Steps per epoch: {steps_per_epoch}")
print(f"  Total steps: {total_steps}")
print(f"  Warmup steps: {CONFIG['warmup_steps']}")
print(f"  Eval every: {CONFIG['eval_steps']} steps")
print(f"  Save every: {CONFIG['save_steps']} steps")
print()

if device == "cuda":
    # Estimate based on Step 9b: 130 min for 7500 steps
    # Step 9c: ~11250 steps (15 epochs vs 10)
    estimated_minutes = 130 * (total_steps / 7500)
    estimated_hours = estimated_minutes / 60
    
    print(f"Time estimate:")
    print(f"  Based on Step 9b performance")
    print(f"  Estimated: {estimated_minutes:.0f}-{estimated_minutes*1.2:.0f} minutes")
    print(f"             ({estimated_hours:.1f}-{estimated_hours*1.2:.1f} hours)")
    print()
    print(f"  This is a LONG training session!")
    print(f"  Progress logged every {CONFIG['logging_steps']} steps")
    print(f"  You can safely leave it running")
else:
    print("Time estimate: 24-36 hours (CPU - NOT recommended!)")
    print()

print("Training objectives:")
print("  1. Loss < 1.8 (better than T5-small's 2.07)")
print("  2. Success rate 80%+ (match T5-small)")
print("  3. NO garbage output (clean Romanian/German tokens)")
print("  4. Consistent 4/4 format")
print()
print("If achieved: T5-base VALIDATED for this task")
print("If not achieved: T5-base NOT suitable, proceed to BART")
print()
print("-" * 80)
print()
print("Starting training NOW...")
print("Go grab coffee (or several)!")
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
    
    print("Comprehensive Comparison:")
    print()
    print("T5-small Step 8 (20K):")
    print(f"  Loss: 2.07")
    print(f"  Success: 80%")
    print()
    print("T5-base Step 9c (20K):")
    print(f"  Loss: {train_result.training_loss:.4f}")
    
    if train_result.training_loss < 2.07:
        improvement = ((2.07 - train_result.training_loss) / 2.07) * 100
        print(f"  Improvement: {improvement:.1f}%")
        print()
        
        if train_result.training_loss < 1.5:
            print("  Status: EXCELLENT! T5-base significantly better!")
        elif train_result.training_loss < 1.8:
            print("  Status: VERY GOOD! Clear improvement over T5-small")
        elif train_result.training_loss < 2.0:
            print("  Status: GOOD! T5-base performs better")
        else:
            print("  Status: MARGINAL improvement")
    else:
        worsening = ((train_result.training_loss - 2.07) / 2.07) * 100
        print(f"  Worse by: {worsening:.1f}%")
        print()
        print("  Status: FAILURE - T5-base worse than T5-small even with 20K!")
        print("  Conclusion: T5-base NOT suitable for this task")
    
    print()
    
except KeyboardInterrupt:
    print("\n\nTraining interrupted by user")
    print("Checkpoints saved - can resume if needed")
    exit(0)
    
except Exception as e:
    print(f"\n\nTraining error: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# ==============================================================================
# SAVE MODEL
# ==============================================================================

print("[10/11] Saving final model...")

model.save_pretrained(CONFIG['save_path'])
tokenizer.save_pretrained(CONFIG['save_path'])

training_info = {
    'step': '9c',
    'phase': 'T5-base LARGE (FINAL)',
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
    'comparison_baseline': 'T5-small Step 8 (20K): Loss 2.07, Success 80%',
    'previous_attempts': {
        'step_9a_2k': {'loss': 2.38, 'success': 0, 'status': 'FAILED'},
        'step_9b_10k': {'loss': 2.42, 'success': 60, 'status': 'FAILED'}
    },
    'timestamp': datetime.now().isoformat()
}

with open(f"{CONFIG['save_path']}/training_info.json", 'w') as f:
    json.dump(training_info, f, indent=2)

print(f"  Saved to: {CONFIG['save_path']}")
print()

# ==============================================================================
# COMPREHENSIVE TESTING
# ==============================================================================

print("[11/11] COMPREHENSIVE MODEL EVALUATION")
print("=" * 80)
print()

model.eval()

test_passages = [
    {
        'name': 'History - Einstein',
        'passage': """Albert Einstein was born in Germany in 1879. He developed the theory 
        of relativity and won the Nobel Prize in Physics in 1921. He is considered one of 
        the most influential scientists of the 20th century. Einstein emigrated to the 
        United States in 1933 and became a professor at Princeton University."""
    },
    {
        'name': 'Science - Photosynthesis',
        'passage': """Photosynthesis is the process by which plants convert light energy 
        into chemical energy. During photosynthesis, plants absorb carbon dioxide from the 
        air and water from the soil. Using sunlight as energy, they produce glucose and 
        release oxygen as a byproduct. This process is essential for life on Earth."""
    },
    {
        'name': 'Literature - Shakespeare',
        'passage': """William Shakespeare was an English playwright and poet who lived from 
        1564 to 1616. He wrote approximately 39 plays, including tragedies like Hamlet and 
        Macbeth, comedies like A Midsummer Night's Dream, and histories like Henry V. His 
        works explore themes of love, power, jealousy, betrayal, and the human condition."""
    },
    {
        'name': 'Science - Water Cycle',
        'passage': """The water cycle describes how water moves on Earth. Water evaporates 
        from oceans, lakes, and rivers, rising into the atmosphere. As water vapor cools, 
        it condenses and forms clouds. When clouds become heavy with water droplets, water 
        falls back to Earth as rain or snow, completing the cycle."""
    },
    {
        'name': 'History - World War II',
        'passage': """World War II was a global war that lasted from 1939 to 1945. It involved 
        the vast majority of the world's countries, including all great powers, forming two 
        opposing military alliances. The war was the deadliest conflict in human history. 
        It ended with the surrender of Germany in May 1945 and Japan in August 1945."""
    }
]

print("Testing with ANTI-GARBAGE generation parameters:")
print(f"  repetition_penalty: {CONFIG['repetition_penalty']} (high)")
print(f"  no_repeat_ngram: {CONFIG['no_repeat_ngram_size']} (large)")
print(f"  temperature: {CONFIG['temperature']} (low - focused)")
print(f"  top_k: {CONFIG['top_k']} (selective)")
print(f"  diversity_penalty: {CONFIG['diversity_penalty']} (NEW!)")
print()

success_count = 0
clean_count = 0  # Count tests WITHOUT garbage
test_results = []

for i, test in enumerate(test_passages, 1):
    print("-" * 80)
    print(f"TEST {i}/5: {test['name']}")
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
            diversity_penalty=CONFIG['diversity_penalty'],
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
    
    # Garbage check - look for Romanian/German/random words
    garbage_words = [
        'rosii', 'iubire', 'taiat', 'dimineata', 'senzati', 'Constanta',
        'frunze', 'gardinen', 'machiaj', 'formularul', 'nastere', 'ciocolat',
        'nebun', 'Eminescu', 'greutate', 'Craciun', 'bucati', 'reteta',
        'gradini', 'clientilor', 'frumoasa', 'fructe', 'Muzeul', 'culori',
        'plăcut', 'modificari', 'dorinta', 'compozitie', 'iluminat'
    ]
    
    has_garbage = any(word in generated for word in garbage_words)
    is_clean = not has_garbage
    
    print("Quality Check:")
    print(f"  Question: {'YES' if has_question else 'NO'}")
    print(f"  Option A: {'YES' if has_a else 'NO'}")
    print(f"  Option B: {'YES' if has_b else 'NO'}")
    print(f"  Option C: {'YES' if has_c else 'NO'}")
    print(f"  Option D: {'YES' if has_d else 'NO'}")
    print(f"  Total options: {options_count}/4")
    print(f"  Answer: {'YES' if has_answer else 'NO'}")
    print(f"  Clean output: {'YES' if is_clean else 'NO - GARBAGE DETECTED!'}")
    
    is_success = has_question and options_count == 4 and has_answer
    
    if is_clean:
        clean_count += 1
    
    print(f"  Result: {'SUCCESS' if is_success else 'INCOMPLETE'}")
    if is_success and not is_clean:
        print("  WARNING: Format correct but contains garbage!")
    
    if is_success:
        success_count += 1
    
    test_results.append({
        'name': test['name'],
        'has_question': has_question,
        'options_count': options_count,
        'has_answer': has_answer,
        'is_clean': is_clean,
        'success': is_success,
        'generated': generated
    })
    
    print()

# ==============================================================================
# FINAL COMPREHENSIVE SUMMARY
# ==============================================================================

print("=" * 80)
print("STEP 9c FINAL SUMMARY - T5-BASE VERDICT")
print("=" * 80)
print()

success_rate = (success_count / 5) * 100
clean_rate = (clean_count / 5) * 100

print("TEST RESULTS:")
print(f"  Total tests: 5")
print(f"  Format success: {success_count}/5 ({success_rate:.0f}%)")
print(f"  Clean output: {clean_count}/5 ({clean_rate:.0f}%)")
print(f"  Garbage output: {5-clean_count}/5 ({100-clean_rate:.0f}%)")
print()

print("MODEL PERFORMANCE:")
print(f"  Model: T5-base (220M params)")
print(f"  Data: 20,000 examples")
print(f"  Epochs: {CONFIG['num_epochs']}")
print(f"  Final loss: {train_result.training_loss:.4f}")
print(f"  Success rate: {success_rate:.0f}%")
print(f"  Clean rate: {clean_rate:.0f}%")
print(f"  Training time: {elapsed_hours:.2f} hours")
print()

print("COMPLETE T5-BASE PROGRESSION:")
print(f"  Step 9a (2K):  Loss 2.38, Success 0%, Clean 0%")
print(f"  Step 9b (10K): Loss 2.42, Success 100%, Clean 60%")
print(f"  Step 9c (20K): Loss {train_result.training_loss:.4f}, Success {success_rate:.0f}%, Clean {clean_rate:.0f}%")
print()

print("COMPARISON WITH T5-SMALL:")
print(f"  T5-small (20K): Loss 2.07, Success 80%, Clean 100%")
print(f"  T5-base (20K):  Loss {train_result.training_loss:.4f}, Success {success_rate:.0f}%, Clean {clean_rate:.0f}%")
print()

print("=" * 80)
print("FINAL VERDICT ON T5-BASE")
print("=" * 80)
print()

if train_result.training_loss < 1.8 and clean_rate >= 80 and success_rate >= 80:
    print("VERDICT: SUCCESS!")
    print()
    print("T5-base with 20K data VALIDATED:")
    print("  - Loss significantly better than T5-small")
    print("  - High success rate (80%+)")
    print("  - Clean output (minimal garbage)")
    print("  - Ready for production use")
    print()
    print("CONCLUSION: T5-base is suitable for this task with sufficient data")
    print("NEXT STEP: Proceed to BART comparison (Step 10)")
    
elif train_result.training_loss < 2.0 and clean_rate >= 60:
    print("VERDICT: MARGINAL SUCCESS")
    print()
    print("T5-base shows some improvement:")
    print("  - Loss better than or equal to T5-small")
    print("  - Acceptable success rate")
    print("  - Some garbage issues remain")
    print()
    print("CONCLUSION: T5-base works but not significantly better than T5-small")
    print("NEXT STEP: Proceed to BART - might perform better")
    
else:
    print("VERDICT: FAILURE")
    print()
    print("T5-base is NOT suitable for this task:")
    print(f"  - Loss: {train_result.training_loss:.4f} (target: <1.8)")
    print(f"  - Clean rate: {clean_rate:.0f}% (target: >80%)")
    print(f"  - Even with 20K data, performance inadequate")
    print()
    print("ROOT CAUSE:")
    print("  - Large model requires even MORE data (50K+)")
    print("  - OR different architecture needed")
    print("  - Multilingual tokenizer causing garbage")
    print()
    print("CONCLUSION: T5-base NOT recommended for this project")
    print("NEXT STEP: Proceed to BART - different architecture may work better")

print()
print("=" * 80)
print(f"End: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 80)
print()

# Save comprehensive results
with open(f"{CONFIG['save_path']}/test_results.json", 'w') as f:
    json.dump({
        'success_rate': success_rate,
        'clean_rate': clean_rate,
        'final_loss': float(train_result.training_loss),
        'training_time_hours': elapsed_hours,
        'test_results': test_results,
        'progression': {
            'step_9a_2k': {'loss': 2.38, 'success': 0, 'clean': 0},
            'step_9b_10k': {'loss': 2.42, 'success': 100, 'clean': 60},
            'step_9c_20k': {'loss': float(train_result.training_loss), 'success': success_rate, 'clean': clean_rate}
        },
        'comparison': {
            't5_small_20k': {'loss': 2.07, 'success': 80, 'clean': 100},
            't5_base_20k': {'loss': float(train_result.training_loss), 'success': success_rate, 'clean': clean_rate}
        }
    }, f, indent=2)

print("Results saved!")
print()

if train_result.training_loss >= 1.8 or clean_rate < 80:
    print("RECOMMENDATION: Proceed to BART (Step 10)")
    print("  BART has different architecture and may handle this task better")
else:
    print("NEXT: Compare T5-base vs BART vs other models")

print()

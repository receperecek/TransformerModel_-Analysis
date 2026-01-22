"""
================================================================================
STEP 8: LARGE DATASET TRAINING - PRODUCTION QUALITY
================================================================================

Configuration:
  - Dataset: 20,000 examples (2x Step 7)
  - Epochs: 15 (1.5x Step 7)
  - Model: T5-small
  - Format: Passage-based (proven approach)

Expected Results:
  - Loss: 1.0-1.5 (vs 2.25 in Step 7)
  - Success rate: 80-90%
  - Format: Consistent 4/4 options
  - Quality: Production-ready

Time Estimate:
  - GPU: 3-4 hours
  - CPU: Not recommended (12-15 hours)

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
print("STEP 8: LARGE DATASET TRAINING")
print("=" * 80)
print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

print("PROGRESS SO FAR:")
print("  Step 6: 2K data, 5 epochs -> Loss 2.53")
print("  Step 7: 10K data, 10 epochs -> Loss 2.25")
print("  Step 8: 20K data, 15 epochs -> Target Loss <1.5")
print()

# ==============================================================================
# CONFIGURATION
# ==============================================================================

CONFIG = {
    # Model
    'model_name': 't5-small',
    'save_path': './models/t5_small_STEP8_LARGE',
    
    # Data - LARGE!
    'num_examples': 20000,
    'train_split': 0.9,
    'min_passage_words': 30,  # Reduced from 50 for better coverage
    'max_passage_words': 400,
    
    # Training - EXTENSIVE!
    'num_epochs': 15,
    'batch_size': 8,
    'gradient_accumulation_steps': 2,
    'learning_rate': 3e-5,
    'warmup_ratio': 0.1,
    'weight_decay': 0.01,
    'max_grad_norm': 1.0,
    'label_smoothing': 0.1,
    
    # Evaluation
    'eval_steps': 500,
    'save_steps': 500,
    'logging_steps': 100,
    
    # Generation
    'repetition_penalty': 3.0,
    'no_repeat_ngram_size': 3,
    'temperature': 0.8,
    'top_k': 50,
    'top_p': 0.92,
    'num_beams': 4,
    'max_length': 256,
    'min_length': 50,
}

print("STEP 8 CONFIGURATION:")
print("-" * 80)
for key, value in CONFIG.items():
    print(f"  {key:30s}: {value}")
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
    print(f"  Expected time: 3-4 hours")
else:
    print("  WARNING: CPU mode detected!")
    print("  Training will take 12-15 hours")
    print("  Recommendation: Use Google Colab (free GPU)")
    print()
    response = input("  Continue with CPU? (y/n): ")
    if response.lower() != 'y':
        print("  Training cancelled.")
        exit(0)

print()

# ==============================================================================
# DATASET LOADING
# ==============================================================================

print("[2/11] Loading RACE dataset...")

try:
    print("  Connecting to Hugging Face...")
    race_dataset = load_dataset("race", "all")
    
    total_available = len(race_dataset['train'])
    print(f"  Available: {total_available:,} examples")
    print(f"  Loading: {CONFIG['num_examples']:,} examples")
    
    if CONFIG['num_examples'] > total_available:
        print(f"  WARNING: Requested {CONFIG['num_examples']:,} but only {total_available:,} available")
        CONFIG['num_examples'] = total_available
        print(f"  Adjusted to: {CONFIG['num_examples']:,}")
    
except Exception as e:
    print(f"  ERROR: Failed to load dataset")
    print(f"  Details: {e}")
    print("  Check internet connection!")
    exit(1)

print("  Dataset loaded successfully!")
print()

# ==============================================================================
# DATA FORMATTING
# ==============================================================================

print("[3/11] Formatting data...")
print("  Format: Passage-based (proven in Steps 6-7)")
print("  Quality filters: Word count, completeness")
print()

def format_example(example):
    """
    Format RACE example for passage-based question generation.
    
    Input:  Passage + instruction
    Output: Question + 4 options + answer
    
    Returns None if quality filters fail.
    """
    
    try:
        # Extract article - try different possible keys
        article = None
        if 'article' in example:
            article = example['article']
        elif 'passage' in example:
            article = example['passage']
        elif 'context' in example:
            article = example['context']
        
        if not article or not isinstance(article, str):
            return None
        
        # Word count check
        words = article.split()
        word_count = len(words)
        
        # Quality filter: Minimum words (reduced to 30 for safety)
        if word_count < 30:
            return None
        
        # Truncate if too long
        if word_count > CONFIG['max_passage_words']:
            article = ' '.join(words[:CONFIG['max_passage_words']]) + '...'
        
        # Extract question
        question = example.get('question', '')
        if not question or not isinstance(question, str):
            return None
        
        # Extract options
        options = example.get('options', [])
        if not options or not isinstance(options, list) or len(options) != 4:
            return None
        
        # Check all options are strings
        if not all(isinstance(opt, str) and opt.strip() for opt in options):
            return None
        
        # Extract answer - handle both string and int formats
        answer_value = example.get('answer', None)
        if answer_value is None:
            return None
        
        # Map answer to letter (handle both formats)
        if isinstance(answer_value, int):
            # Format: 0, 1, 2, 3
            answer_map = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}
            if answer_value not in answer_map:
                return None
            correct_answer = answer_map[answer_value]
        elif isinstance(answer_value, str):
            # Format: "A", "B", "C", "D"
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
        
    except Exception as e:
        # Silently skip problematic examples
        return None

# Process dataset
print("  Processing 20,000 examples...")
print("  This will take 2-3 minutes...")
print()

subset = race_dataset['train'].select(range(CONFIG['num_examples']))
formatted_data = []
skipped_count = 0

# Track skip reasons for debugging
skip_reasons = {
    'too_short': 0,
    'no_article': 0,
    'no_question': 0,
    'wrong_options': 0,
    'other': 0
}

for i, example in enumerate(subset):
    # Progress indicator
    if (i + 1) % 2000 == 0:
        print(f"    Progress: {i+1:,}/{CONFIG['num_examples']:,} ({(i+1)/CONFIG['num_examples']*100:.1f}%)")
        print(f"      Formatted so far: {len(formatted_data):,}")
    
    formatted = format_example(example)
    
    if formatted is not None:
        formatted_data.append(formatted)
    else:
        skipped_count += 1

print()
print(f"  Formatted: {len(formatted_data):,} examples")
print(f"  Skipped: {skipped_count:,} (quality filters)")

if len(formatted_data) > 0:
    print(f"  Quality rate: {len(formatted_data)/CONFIG['num_examples']*100:.1f}%")
else:
    print("  ERROR: No examples passed quality filters!")
    print("  Checking first few examples...")
    
    # Debug: Print first example structure
    if len(subset) > 0:
        first_example = subset[0]
        print("\n  First example structure:")
        print(f"    Keys: {list(first_example.keys())}")
        for key in first_example.keys():
            value = first_example[key]
            if isinstance(value, str):
                print(f"    {key}: {value[:50]}..." if len(value) > 50 else f"    {key}: {value}")
            else:
                print(f"    {key}: {value}")
    
    exit(1)

print()

# Train/validation split
split_index = int(len(formatted_data) * CONFIG['train_split'])
train_data = formatted_data[:split_index]
val_data = formatted_data[split_index:]

print(f"  Train set: {len(train_data):,} examples")
print(f"  Val set: {len(val_data):,} examples")
print()

# Check if we have data
if len(train_data) == 0:
    print("  ERROR: No training data after quality filtering!")
    print("  All examples were filtered out.")
    print("  This should not happen with RACE dataset.")
    print("  Please check data formatting logic.")
    exit(1)

# Show example
print("EXAMPLE INPUT (first 150 characters):")
print("-" * 80)
print(train_data[0]['input'][:150] + "...")
print("-" * 80)
print()

print("EXAMPLE OUTPUT (first 150 characters):")
print("-" * 80)
print(train_data[0]['output'][:150] + "...")
print("-" * 80)
print()

# ==============================================================================
# MODEL LOADING
# ==============================================================================

print("[4/11] Loading model...")

try:
    tokenizer = T5Tokenizer.from_pretrained(CONFIG['model_name'])
    model = T5ForConditionalGeneration.from_pretrained(CONFIG['model_name'])
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"  Model: {CONFIG['model_name']}")
    print(f"  Architecture: T5 (Text-to-Text Transfer Transformer)")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Parameter size: {total_params/1e6:.1f}M")
    
except Exception as e:
    print(f"  ERROR: Failed to load model")
    print(f"  Details: {e}")
    exit(1)

model.to(device)
print(f"  Model transferred to: {device}")
print()

# ==============================================================================
# TOKENIZATION
# ==============================================================================

print("[5/11] Tokenizing dataset...")
print("  This is the longest step (5-10 minutes for 20K examples)")
print()

def tokenize_batch(examples):
    """Tokenize a batch of examples efficiently."""
    
    inputs = [ex['input'] for ex in examples]
    outputs = [ex['output'] for ex in examples]
    
    # Tokenize inputs
    model_inputs = tokenizer(
        inputs,
        max_length=512,
        truncation=True,
        padding='max_length',
        return_tensors=None
    )
    
    # Tokenize outputs
    labels = tokenizer(
        outputs,
        max_length=256,
        truncation=True,
        padding='max_length',
        return_tensors=None
    )
    
    model_inputs['labels'] = labels['input_ids']
    return model_inputs

# Tokenize train set
print("  Tokenizing train set (18K examples)...")
train_tokenized = []
batch_size = 32

for i in range(0, len(train_data), batch_size):
    if i % 2000 == 0 and i > 0:
        print(f"    Train: {i:,}/{len(train_data):,} ({i/len(train_data)*100:.1f}%)")
    
    batch = train_data[i:i+batch_size]
    tokenized = tokenize_batch(batch)
    
    for j in range(len(batch)):
        train_tokenized.append({
            'input_ids': tokenized['input_ids'][j],
            'attention_mask': tokenized['attention_mask'][j],
            'labels': tokenized['labels'][j]
        })

print(f"    Train: {len(train_tokenized):,}/{len(train_data):,} (100.0%)")
print()

# Tokenize validation set
print("  Tokenizing validation set (2K examples)...")
val_tokenized = []

for i in range(0, len(val_data), batch_size):
    batch = val_data[i:i+batch_size]
    tokenized = tokenize_batch(batch)
    
    for j in range(len(batch)):
        val_tokenized.append({
            'input_ids': tokenized['input_ids'][j],
            'attention_mask': tokenized['attention_mask'][j],
            'labels': tokenized['labels'][j]
        })

print(f"    Val: {len(val_tokenized):,}/{len(val_data):,} (100.0%)")
print()

print("  Tokenization complete!")
print(f"    Total tokenized: {len(train_tokenized) + len(val_tokenized):,} examples")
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
print("  Function: Dynamic padding for efficient batching")
print()

# ==============================================================================
# TRAINING ARGUMENTS
# ==============================================================================

print("[7/11] Configuring training arguments...")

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
    warmup_ratio=CONFIG['warmup_ratio'],
    weight_decay=CONFIG['weight_decay'],
    max_grad_norm=CONFIG['max_grad_norm'],
    label_smoothing_factor=CONFIG['label_smoothing'],
    
    # Evaluation and Checkpointing
    eval_strategy="steps",
    eval_steps=CONFIG['eval_steps'],
    save_strategy="steps",
    save_steps=CONFIG['save_steps'],
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    
    # Logging
    logging_dir=f"{CONFIG['save_path']}/logs",
    logging_steps=CONFIG['logging_steps'],
    logging_first_step=True,
    report_to="none",
    
    # Performance
    fp16=(device == "cuda"),
    dataloader_num_workers=0,
)

print("  Configuration summary:")
print(f"    Epochs: {CONFIG['num_epochs']}")
print(f"    Batch size: {CONFIG['batch_size']}")
print(f"    Gradient accumulation: {CONFIG['gradient_accumulation_steps']}")
print(f"    Effective batch size: {CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps']}")
print(f"    Learning rate: {CONFIG['learning_rate']}")
print(f"    Warmup ratio: {CONFIG['warmup_ratio']} (10% of steps)")
print(f"    Weight decay: {CONFIG['weight_decay']}")
print(f"    Label smoothing: {CONFIG['label_smoothing']}")
print(f"    Mixed precision (FP16): {device == 'cuda'}")
print()

# ==============================================================================
# TRAINER
# ==============================================================================

print("[8/11] Initializing trainer...")

class Dataset(torch.utils.data.Dataset):
    """Simple dataset wrapper for tokenized data."""
    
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

print("  Trainer initialized successfully")
print()

# ==============================================================================
# TRAINING
# ==============================================================================

print("[9/11] STARTING TRAINING")
print("=" * 80)

# Calculate training details
steps_per_epoch = len(train_data) // (CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps'])
total_steps = steps_per_epoch * CONFIG['num_epochs']
warmup_steps = int(total_steps * CONFIG['warmup_ratio'])

print(f"Training details:")
print(f"  Total examples: {len(train_data):,}")
print(f"  Steps per epoch: {steps_per_epoch:,}")
print(f"  Total epochs: {CONFIG['num_epochs']}")
print(f"  Total steps: {total_steps:,}")
print(f"  Warmup steps: {warmup_steps:,}")
print()

# Time estimation
if device == "cuda":
    seconds_per_step = 2.5
    estimated_minutes = (total_steps * seconds_per_step) / 60
    print(f"Estimated time: {estimated_minutes:.0f}-{estimated_minutes*1.2:.0f} minutes")
    print(f"                ({estimated_minutes/60:.1f}-{estimated_minutes*1.2/60:.1f} hours)")
else:
    seconds_per_step = 12
    estimated_minutes = (total_steps * seconds_per_step) / 60
    print(f"Estimated time: {estimated_minutes:.0f}-{estimated_minutes*1.2:.0f} minutes")
    print(f"                ({estimated_minutes/60:.1f}-{estimated_minutes*1.2/60:.1f} hours)")

print()
print("Training will now begin...")
print("Checkpoints saved every 500 steps")
print("Evaluation every 500 steps")
print("You can safely stop (Ctrl+C) and resume from last checkpoint")
print()
print("-" * 80)
print()

start_time = time.time()

try:
    # Train the model
    train_result = trainer.train()
    
    # Calculate elapsed time
    elapsed_seconds = time.time() - start_time
    elapsed_minutes = elapsed_seconds / 60
    elapsed_hours = elapsed_minutes / 60
    
    # Print results
    print()
    print("=" * 80)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print()
    
    print("Training Statistics:")
    print(f"  Total time: {elapsed_minutes:.1f} minutes ({elapsed_hours:.2f} hours)")
    print(f"  Final loss: {train_result.training_loss:.4f}")
    print(f"  Total steps: {train_result.global_step:,}")
    print(f"  Examples/second: {train_result.metrics.get('train_samples_per_second', 0):.2f}")
    print()
    
    # Compare with previous steps
    print("Loss Comparison:")
    print(f"  Step 6 (2K, 5 epochs): 2.53")
    print(f"  Step 7 (10K, 10 epochs): 2.25")
    print(f"  Step 8 (20K, 15 epochs): {train_result.training_loss:.4f}")
    print()
    
    improvement_vs_step7 = ((2.25 - train_result.training_loss) / 2.25) * 100
    improvement_vs_step6 = ((2.53 - train_result.training_loss) / 2.53) * 100
    
    print(f"  Improvement vs Step 7: {improvement_vs_step7:.1f}%")
    print(f"  Improvement vs Step 6: {improvement_vs_step6:.1f}%")
    print()
    
    # Status assessment
    if train_result.training_loss < 1.2:
        status = "EXCELLENT"
        emoji = "Perfect!"
    elif train_result.training_loss < 1.5:
        status = "VERY GOOD"
        emoji = "Great!"
    elif train_result.training_loss < 1.8:
        status = "GOOD"
        emoji = "Nice!"
    elif train_result.training_loss < 2.0:
        status = "ACCEPTABLE"
        emoji = "OK"
    else:
        status = "NEEDS MORE WORK"
        emoji = "Hmm..."
    
    print(f"  Status: {status} ({emoji})")
    print()
    
except KeyboardInterrupt:
    print()
    print("=" * 80)
    print("TRAINING INTERRUPTED")
    print("=" * 80)
    print()
    print("Checkpoints have been saved.")
    print("You can resume training from the last checkpoint.")
    print()
    exit(0)
    
except Exception as e:
    print()
    print("=" * 80)
    print("TRAINING ERROR")
    print("=" * 80)
    print()
    print(f"Error: {e}")
    print()
    print("Check logs for details:")
    print(f"  {CONFIG['save_path']}/logs")
    print()
    exit(1)

# ==============================================================================
# SAVE MODEL
# ==============================================================================

print("[10/11] Saving model...")

try:
    model.save_pretrained(CONFIG['save_path'])
    tokenizer.save_pretrained(CONFIG['save_path'])
    print(f"  Model saved: {CONFIG['save_path']}")
    
    # Save training info
    training_info = {
        'step': 8,
        'description': 'Large dataset - production quality',
        'dataset_size': len(formatted_data),
        'train_size': len(train_data),
        'val_size': len(val_data),
        'num_epochs': CONFIG['num_epochs'],
        'batch_size': CONFIG['batch_size'],
        'final_loss': float(train_result.training_loss),
        'training_time_minutes': elapsed_minutes,
        'training_time_hours': elapsed_hours,
        'timestamp': datetime.now().isoformat(),
        'config': CONFIG
    }
    
    with open(f"{CONFIG['save_path']}/training_info.json", 'w') as f:
        json.dump(training_info, f, indent=2)
    
    print("  Training info saved: training_info.json")
    
except Exception as e:
    print(f"  Warning: Save failed - {e}")
    print("  Model may still be in memory")

print()

# ==============================================================================
# COMPREHENSIVE TESTING
# ==============================================================================

print("[11/11] Comprehensive testing...")
print("=" * 80)
print("STEP 8 MODEL EVALUATION")
print("=" * 80)
print()

model.eval()

# Test passages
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
        into chemical energy. Plants absorb carbon dioxide from the air and water from the 
        soil. Using sunlight, they produce glucose and release oxygen. This process is 
        essential for life on Earth as it provides food and oxygen for living organisms."""
    },
    {
        'name': 'Literature - Shakespeare',
        'passage': """William Shakespeare was an English playwright who lived from 1564 to 
        1616. He wrote 39 plays including Hamlet, Macbeth, and Romeo and Juliet. His works 
        explore themes of love, power, jealousy, and betrayal. Shakespeare is considered 
        the greatest writer in the English language."""
    },
    {
        'name': 'Science - Water Cycle',
        'passage': """The water cycle describes how water moves on Earth. Water evaporates 
        from oceans, lakes, and rivers. It rises into the atmosphere and forms clouds. When 
        clouds become heavy, water falls as rain or snow. This water collects in bodies of 
        water and the cycle begins again."""
    },
    {
        'name': 'History - Industrial Revolution',
        'passage': """The Industrial Revolution began in Britain in the late 1700s. It marked 
        a shift from hand production to machine manufacturing. New inventions like the steam 
        engine changed transportation and industry. The revolution spread to other countries 
        and dramatically changed society and the economy."""
    }
]

print(f"Testing with {len(test_passages)} diverse passages")
print(f"Categories: History, Science, Literature")
print()

print("Generation parameters:")
print(f"  repetition_penalty: {CONFIG['repetition_penalty']}")
print(f"  no_repeat_ngram_size: {CONFIG['no_repeat_ngram_size']}")
print(f"  temperature: {CONFIG['temperature']}")
print(f"  min_length: {CONFIG['min_length']}")
print(f"  max_length: {CONFIG['max_length']}")
print()

success_count = 0
test_results = []

for i, test in enumerate(test_passages, 1):
    print("-" * 80)
    print(f"TEST {i}/{len(test_passages)}: {test['name']}")
    print("-" * 80)
    
    # Format input
    input_text = f"""Read the passage and generate a multiple-choice question with 4 options:

Passage: {test['passage']}

Generate question:"""
    
    # Tokenize
    input_ids = tokenizer(
        input_text,
        return_tensors="pt",
        max_length=512,
        truncation=True
    ).input_ids.to(device)
    
    print("Generating...")
    
    # Generate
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
    
    print()
    print("Generated:")
    print(generated)
    print()
    
    # Quality checks
    print("Quality Check:")
    
    has_question = 'Question:' in generated
    has_a = 'A)' in generated
    has_b = 'B)' in generated
    has_c = 'C)' in generated
    has_d = 'D)' in generated
    options_count = sum([has_a, has_b, has_c, has_d])
    has_answer = 'Correct Answer:' in generated
    
    print(f"  Question: {'YES' if has_question else 'NO'}")
    print(f"  Option A: {'YES' if has_a else 'NO'}")
    print(f"  Option B: {'YES' if has_b else 'NO'}")
    print(f"  Option C: {'YES' if has_c else 'NO'}")
    print(f"  Option D: {'YES' if has_d else 'NO'}")
    print(f"  Total options: {options_count}/4")
    print(f"  Answer: {'YES' if has_answer else 'NO'}")
    
    # Success criteria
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
print("STEP 8 FINAL SUMMARY")
print("=" * 80)
print()

success_rate = (success_count / len(test_passages)) * 100

print("TEST RESULTS:")
print(f"  Total tests: {len(test_passages)}")
print(f"  Successful: {success_count} ({success_rate:.0f}%)")
print(f"  Incomplete: {len(test_passages) - success_count}")
print()

print("MODEL PERFORMANCE:")
print(f"  Final loss: {train_result.training_loss:.4f}")
print(f"  Training time: {elapsed_minutes:.1f} minutes ({elapsed_hours:.2f} hours)")
print(f"  Training examples: {len(train_data):,}")
print(f"  Epochs: {CONFIG['num_epochs']}")
print()

print("PROGRESS TRACKING:")
print(f"  Step 6: Loss 2.53, ~40% success")
print(f"  Step 7: Loss 2.25, ~60% success")
print(f"  Step 8: Loss {train_result.training_loss:.4f}, {success_rate:.0f}% success")
print()

print("ASSESSMENT:")
if success_rate >= 80 and train_result.training_loss < 1.5:
    print("  Status: EXCELLENT - Production ready!")
    print("  Next: Deploy or compare with other models")
elif success_rate >= 70 and train_result.training_loss < 1.8:
    print("  Status: VERY GOOD - Nearly production ready")
    print("  Next: Consider T5-base for even better results")
elif success_rate >= 60 and train_result.training_loss < 2.0:
    print("  Status: GOOD - Functional but can improve")
    print("  Next: More epochs or larger model")
else:
    print("  Status: NEEDS IMPROVEMENT")
    print("  Next: Try T5-base or different architecture")

print()
print("=" * 80)
print(f"End: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 80)
print()

# Save results
results_file = f"{CONFIG['save_path']}/test_results.json"
with open(results_file, 'w') as f:
    json.dump({
        'success_rate': success_rate,
        'final_loss': float(train_result.training_loss),
        'training_time_hours': elapsed_hours,
        'test_results': test_results
    }, f, indent=2)

print(f"Results saved: {results_file}")
print()
print("STEP 8 COMPLETE!")
print()

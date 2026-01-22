"""
================================================================================
STEP 12a: BART MODEL - SMALL DATASET (2K)
================================================================================

NEW MODEL: BART (Bidirectional and Auto-Regressive Transformers)

Architecture: Encoder-Decoder (like T5, but different pre-training)
  - Encoder: Bidirectional (BERT-like)
  - Decoder: Autoregressive (GPT-like)
  - Pre-training: Denoising autoencoder
  
Key Differences from T5:
  - T5: Text-to-text framework
  - BART: Denoising reconstruction
  - BART: Trained on document corruption
  - BART: Often better for generation tasks

Previous Models:
  T5-small (2K):  Loss 2.53, Success 40% (encoder-decoder)
  T5-base (2K):   Loss 2.38, Success 0% (encoder-decoder, too large)
  GPT-2 (2K):     Loss 2.70, Success 0% (decoder-only, format issues)
  
Current Model:
  BART-base: 140M parameters (between T5-small 60M and T5-base 220M)
  Expected: Loss 2.3-2.5, Success 50-60%
  
Why BART Might Be Better:
  1. Pre-trained on denoising (similar to our task)
  2. Strong at text generation
  3. Good balance of size (140M)
  4. Proven for generation tasks

Data: 2,000 examples
Epochs: 5
Time: 15-20 minutes (GPU)

================================================================================
"""

import torch
from transformers import (
    BartForConditionalGeneration,
    BartTokenizer,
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
print("STEP 12a: BART - SMALL DATASET (2K)")
print("=" * 80)
print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

print("COMPLETE MODEL COMPARISON:")
print()
print("T5-SMALL (Encoder-Decoder - SUCCESS):")
print("  2K: Loss 2.53, Success 40%")
print()
print("T5-BASE (Encoder-Decoder - FAILED):")
print("  2K: Loss 2.38, Success 0%")
print()
print("GPT-2 (Decoder-Only - FAILED):")
print("  2K: Loss 2.70, Success 0%")
print()
print("BART-BASE (Encoder-Decoder - NEW!):")
print("  2K: WE ARE HERE")
print("  Size: 140M (T5-small < BART < T5-base)")
print("  Pre-training: Denoising (good for generation)")
print()

# ==============================================================================
# CONFIGURATION
# ==============================================================================

CONFIG = {
    # Model
    'model_name': 'facebook/bart-base',  # 140M parameters
    'save_path': './models/bart_base_STEP12a_SMALL',
    
    # Data - SMALL (same as others)
    'num_examples': 2000,
    'train_split': 0.9,
    'min_passage_words': 30,
    'max_passage_words': 400,
    
    # Training - Optimized for BART
    'num_epochs': 5,
    'batch_size': 4,
    'gradient_accumulation_steps': 2,
    'learning_rate': 3e-5,
    'warmup_ratio': 0.1,
    'weight_decay': 0.01,
    'max_grad_norm': 1.0,
    'label_smoothing': 0.1,
    
    # Evaluation
    'eval_steps': 100,
    'save_steps': 100,
    'logging_steps': 50,
    
    # Generation - BART specific
    'repetition_penalty': 3.0,
    'no_repeat_ngram_size': 3,
    'temperature': 0.8,
    'top_k': 50,
    'top_p': 0.92,
    'num_beams': 4,
    'max_length': 256,
    'min_length': 50,
}

print("STEP 12a CONFIGURATION:")
print("-" * 80)
print(f"  Model: {CONFIG['model_name']}")
print(f"  Parameters: 140M")
print(f"  Architecture: Encoder-Decoder (seq2seq)")
print(f"  Data: {CONFIG['num_examples']:,} examples")
print(f"  Epochs: {CONFIG['num_epochs']}")
print(f"  Batch size: {CONFIG['batch_size']}")
print(f"  Effective batch: {CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps']}")
print(f"  Learning rate: {CONFIG['learning_rate']}")
print()
print("  BART Advantages:")
print("    - Denoising pre-training (good for generation)")
print("    - Bidirectional encoder (captures full context)")
print("    - Autoregressive decoder (generates text)")
print("    - 140M params (sweet spot size)")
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
    print(f"  Expected time: 15-20 minutes")
else:
    print("  WARNING: CPU mode")
    print("  Expected time: 2-3 hours")

print()

# ==============================================================================
# DATASET LOADING
# ==============================================================================

print("[2/10] Loading RACE dataset...")

try:
    race_dataset = load_dataset("race", "all")
    print(f"  Available: {len(race_dataset['train']):,} examples")
    print(f"  Loading: {CONFIG['num_examples']:,} examples")
except Exception as e:
    print(f"  ERROR: {e}")
    exit(1)

print()

# ==============================================================================
# DATA FORMATTING - PASSAGE-BASED (Same as T5)
# ==============================================================================

print("[3/10] Formatting data (passage-based seq2seq)...")
print("  Format: Same proven format as T5")
print()

def format_example(example):
    """
    Format RACE example for BART.
    Same format as T5 (proven to work).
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
        
        # Word count
        words = article.split()
        if len(words) < CONFIG['min_passage_words']:
            return None
        
        if len(words) > CONFIG['max_passage_words']:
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
        
        # Extract answer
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
        
        # Create input/output (same as T5)
        input_text = f"""Read the passage and generate a multiple-choice question with 4 options:

Passage: {article}

Generate question:"""
        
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

print("[4/10] Loading BART model...")
print("  Loading facebook/bart-base...")
print()

try:
    tokenizer = BartTokenizer.from_pretrained(CONFIG['model_name'])
    model = BartForConditionalGeneration.from_pretrained(CONFIG['model_name'])
    
    total_params = sum(p.numel() for p in model.parameters())
    
    print(f"  Model: {CONFIG['model_name']}")
    print(f"  Parameters: {total_params:,} ({total_params/1e6:.1f}M)")
    print(f"  Architecture: Encoder-Decoder")
    print(f"  Encoder layers: 6")
    print(f"  Decoder layers: 6")
    
except Exception as e:
    print(f"  ERROR: {e}")
    exit(1)

model.to(device)
print(f"  Model on: {device}")
print()

# ==============================================================================
# TOKENIZATION
# ==============================================================================

print("[5/10] Tokenizing...")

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

for i, example in enumerate(train_data):
    tokenized = tokenizer(
        example['input'],
        max_length=512,
        truncation=True,
        padding='max_length'
    )
    labels = tokenizer(
        example['output'],
        max_length=256,
        truncation=True,
        padding='max_length'
    )
    tokenized['labels'] = labels['input_ids']
    train_tokenized.append(tokenized)

for example in val_data:
    tokenized = tokenizer(
        example['input'],
        max_length=512,
        truncation=True,
        padding='max_length'
    )
    labels = tokenizer(
        example['output'],
        max_length=256,
        truncation=True,
        padding='max_length'
    )
    tokenized['labels'] = labels['input_ids']
    val_tokenized.append(tokenized)

print(f"  Tokenized: {len(train_tokenized):,} train, {len(val_tokenized):,} val")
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
    warmup_ratio=CONFIG['warmup_ratio'],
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

print("[9/10] TRAINING BART")
print("=" * 80)

steps_per_epoch = len(train_data) // (CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps'])
total_steps = steps_per_epoch * CONFIG['num_epochs']

print("Training details:")
print(f"  Data: {len(train_data):,} examples")
print(f"  Epochs: {CONFIG['num_epochs']}")
print(f"  Steps per epoch: {steps_per_epoch}")
print(f"  Total steps: {total_steps}")
print(f"  Expected: 15-20 minutes")
print()
print("Hypothesis: BART should outperform T5-small and GPT-2 at 2K")
print("Expected: Loss 2.3-2.5, Success 50-60%")
print()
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
    
    print("COMPREHENSIVE COMPARISON (2K Data):")
    print(f"  T5-small:  Loss 2.53, Success 40%")
    print(f"  T5-base:   Loss 2.38, Success 0%")
    print(f"  GPT-2:     Loss 2.70, Success 0%")
    print(f"  BART-base: Loss {train_result.training_loss:.4f}, Success TBD")
    print()
    
    if train_result.training_loss < 2.53:
        improvement = ((2.53 - train_result.training_loss) / 2.53) * 100
        print(f"  BART vs T5-small: {improvement:.1f}% better!")
        print("  Status: BART WINS!")
    elif train_result.training_loss < 2.60:
        print("  Status: BART competitive with T5-small")
    else:
        print("  Status: T5-small still better")
    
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

print("[10/10] Saving...")

model.save_pretrained(CONFIG['save_path'])
tokenizer.save_pretrained(CONFIG['save_path'])

with open(f"{CONFIG['save_path']}/training_info.json", 'w') as f:
    json.dump({
        'step': '12a',
        'phase': 'BART SMALL',
        'model': CONFIG['model_name'],
        'parameters': '140M',
        'data': CONFIG['num_examples'],
        'epochs': CONFIG['num_epochs'],
        'final_loss': float(train_result.training_loss),
        'training_time_minutes': elapsed_minutes,
        'timestamp': datetime.now().isoformat()
    }, f, indent=2)

print(f"  Saved: {CONFIG['save_path']}")
print()

# ==============================================================================
# TESTING
# ==============================================================================

print("=" * 80)
print("STEP 12a MODEL EVALUATION")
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
    }
]

print("Running 3 tests...")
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
    
    print("Generating...")
    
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
    
    # Quality check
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
print("STEP 12a FINAL SUMMARY")
print("=" * 80)
print()

success_rate = (success_count / 3) * 100

print("RESULTS:")
print(f"  Success: {success_count}/3 ({success_rate:.0f}%)")
print(f"  Loss: {train_result.training_loss:.4f}")
print(f"  Time: {elapsed_minutes:.1f} minutes")
print()

print("MODEL COMPARISON (2K Data):")
print()
print(f"  T5-small (60M):   Loss 2.53, Success 40%")
print(f"  T5-base (220M):   Loss 2.38, Success 0%")
print(f"  GPT-2 (117M):     Loss 2.70, Success 0%")
print(f"  BART-base (140M): Loss {train_result.training_loss:.4f}, Success {success_rate:.0f}%")
print()

# Determine winner
best_loss = min(2.53, 2.38, 2.70, train_result.training_loss)
best_success = max(40, 0, 0, success_rate)

if train_result.training_loss == best_loss and success_rate == best_success:
    print("WINNER: BART-base! Best loss AND success!")
elif train_result.training_loss < 2.4 and success_rate >= 50:
    print("ASSESSMENT: EXCELLENT!")
    print("  BART outperforms all others at 2K")
elif train_result.training_loss < 2.53 and success_rate >= 40:
    print("ASSESSMENT: VERY GOOD!")
    print("  BART competitive with T5-small")
else:
    print("ASSESSMENT: GOOD START")
    print("  More data will help")

print()
print("=" * 80)
print(f"End: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 80)
print()

with open(f"{CONFIG['save_path']}/test_results.json", 'w') as f:
    json.dump({
        'success_rate': success_rate,
        'final_loss': float(train_result.training_loss),
        'test_results': test_results,
        'comparison_2k': {
            't5_small': {'loss': 2.53, 'success': 40},
            't5_base': {'loss': 2.38, 'success': 0},
            'gpt2': {'loss': 2.70, 'success': 0},
            'bart': {'loss': float(train_result.training_loss), 'success': success_rate}
        }
    }, f, indent=2)

print("Results saved!")
print()
print("NEXT STEP: Step 12b (BART with 10K data)")
print()

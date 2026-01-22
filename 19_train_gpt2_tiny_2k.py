"""
================================================================================
STEP 11a: GPT-2 MODEL - SMALL DATASET (2K)
================================================================================

NEW MODEL FAMILY: GPT-2 (Decoder-Only Transformer)

Previous Models Tested:
  T5-small: Encoder-Decoder, successful (2K: Loss 2.53, 40% success)
  T5-base: Encoder-Decoder, failed (2K: Loss 2.38, 0% success)
  
Current Model:
  GPT-2: Decoder-Only (Causal Language Model)
  Architecture: Autoregressive generation
  Parameters: 117M (between T5-small 60M and T5-base 220M)

Key Differences:
  - Causal masking (only see previous tokens)
  - Single unified sequence (no separate input/output)
  - Pre-trained on diverse text generation
  - Different format requirements

Comparison Target: T5-small Step 6
  - T5-small: Loss 2.53, Success 40%
  - GPT-2: Expected Loss 2.3-2.5, Success 40-50%

Data: 2,000 examples
Epochs: 5
Time: 15-20 minutes (GPU)

================================================================================
"""

import torch
from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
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
print("STEP 11a: GPT-2 - SMALL DATASET (2K)")
print("=" * 80)
print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

print("MODEL PROGRESSION:")
print()
print("  T5-small (completed):")
print("    2K: Loss 2.53, Success 40% (encoder-decoder)")
print()
print("  T5-base (attempted):")
print("    2K: Loss 2.38, Success 0% (failed - encoder-decoder)")
print()
print("  GPT-2 (starting):")
print("    2K: WE ARE HERE (decoder-only)")
print("    Architecture: Completely different approach!")
print()

# ==============================================================================
# CONFIGURATION
# ==============================================================================

CONFIG = {
    # Model
    'model_name': 'gpt2',  # 117M parameters
    'save_path': './models/gpt2_STEP11a_SMALL',
    
    # Data - SMALL (same as T5-small Step 6)
    'num_examples': 2000,
    'train_split': 0.9,
    'min_passage_words': 30,
    'max_passage_words': 400,
    
    # Training - Optimized for GPT-2
    'num_epochs': 5,
    'batch_size': 4,  # GPT-2 needs smaller batch
    'gradient_accumulation_steps': 4,  # Effective batch = 16
    'learning_rate': 5e-5,
    'warmup_steps': 100,
    'weight_decay': 0.01,
    'max_grad_norm': 1.0,
    
    # Evaluation
    'eval_steps': 100,
    'save_steps': 100,
    'logging_steps': 50,
    
    # Generation - GPT-2 specific
    'max_length': 512,  # Full sequence length
    'repetition_penalty': 1.5,
    'no_repeat_ngram_size': 3,
    'temperature': 0.8,
    'top_k': 50,
    'top_p': 0.92,
    'num_beams': 1,  # GPT-2 works better with sampling
    'do_sample': True,
}

print("STEP 11a CONFIGURATION:")
print("-" * 80)
print(f"  Model: {CONFIG['model_name']} (117M parameters)")
print(f"  Architecture: Decoder-Only (Causal LM)")
print(f"  Data: {CONFIG['num_examples']:,} examples")
print(f"  Epochs: {CONFIG['num_epochs']}")
print(f"  Batch size: {CONFIG['batch_size']}")
print(f"  Effective batch: {CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps']}")
print(f"  Learning rate: {CONFIG['learning_rate']}")
print()
print("  GPT-2 Specifics:")
print("    - Causal masking (left-to-right)")
print("    - Single sequence format")
print("    - Next token prediction")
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
# DATA FORMATTING - GPT-2 STYLE
# ==============================================================================

print("[3/10] Formatting data (GPT-2 causal format)...")
print("  Format: Single sequence with special separators")
print()

def format_example_gpt2(example):
    """
    Format RACE example for GPT-2 causal language modeling.
    
    GPT-2 Format (single sequence):
    Passage: [text] <|sep|> Question: [q] A) [a] B) [b] C) [c] D) [d] Correct Answer: [ans]<|endoftext|>
    
    Different from T5/BART:
    - No separate input/output
    - Everything in one sequence
    - Model learns to generate from left to right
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
        
        # Create SINGLE sequence for GPT-2
        # Format: Passage: [text] <|sep|> Question: [q] A) [a] B) [b] C) [c] D) [d] Correct Answer: [ans]
        full_text = f"""Passage: {article}

Question: {question}
A) {options[0]}
B) {options[1]}
C) {options[2]}
D) {options[3]}
Correct Answer: {correct_answer}"""
        
        return {
            'text': full_text
        }
        
    except Exception:
        return None

# Process dataset
print("  Processing 2,000 examples...")
subset = race_dataset['train'].select(range(CONFIG['num_examples']))

formatted_data = []
skipped = 0

for i, example in enumerate(subset):
    if (i + 1) % 500 == 0:
        print(f"    {i+1:,}/{CONFIG['num_examples']:,}")
    
    formatted = format_example_gpt2(example)
    if formatted is not None:
        formatted_data.append(formatted)
    else:
        skipped += 1

print()
print(f"  Formatted: {len(formatted_data):,} examples")
print(f"  Skipped: {skipped}")
print()

# Split
split_idx = int(len(formatted_data) * CONFIG['train_split'])
train_data = formatted_data[:split_idx]
val_data = formatted_data[split_idx:]

print(f"  Train: {len(train_data):,} examples")
print(f"  Val: {len(val_data):,} examples")
print()

# Show example format
print("Example GPT-2 format:")
print("-" * 80)
print(train_data[0]['text'][:300] + "...")
print("-" * 80)
print()

# ==============================================================================
# MODEL LOADING
# ==============================================================================

print("[4/10] Loading GPT-2 model...")
print("  Loading gpt2 (117M parameters)...")
print()

try:
    tokenizer = GPT2Tokenizer.from_pretrained(CONFIG['model_name'])
    model = GPT2LMHeadModel.from_pretrained(CONFIG['model_name'])
    
    # GPT-2 needs pad token
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id
    
    total_params = sum(p.numel() for p in model.parameters())
    
    print(f"  Model: {CONFIG['model_name']}")
    print(f"  Parameters: {total_params:,} ({total_params/1e6:.1f}M)")
    print(f"  Architecture: Decoder-Only (Causal LM)")
    print(f"  Vocab size: {len(tokenizer):,}")
    
except Exception as e:
    print(f"  ERROR: {e}")
    exit(1)

model.to(device)
print(f"  Model on: {device}")
print()

# ==============================================================================
# TOKENIZATION - GPT-2 STYLE
# ==============================================================================

print("[5/10] Tokenizing (single sequence format)...")

def tokenize_function(examples):
    """Tokenize for GPT-2 causal language modeling."""
    return tokenizer(
        examples['text'],
        truncation=True,
        max_length=CONFIG['max_length'],
        padding='max_length'
    )

train_tokenized = []
val_tokenized = []

print("  Tokenizing train set...")
for i, example in enumerate(train_data):
    tokenized = tokenizer(
        example['text'],
        truncation=True,
        max_length=CONFIG['max_length'],
        padding='max_length'
    )
    train_tokenized.append(tokenized)

print("  Tokenizing validation set...")
for i, example in enumerate(val_data):
    tokenized = tokenizer(
        example['text'],
        truncation=True,
        max_length=CONFIG['max_length'],
        padding='max_length'
    )
    val_tokenized.append(tokenized)

print(f"  Tokenized: {len(train_tokenized):,} train, {len(val_tokenized):,} val")
print()

# ==============================================================================
# DATA COLLATOR - CAUSAL LM
# ==============================================================================

print("[6/10] Creating data collator (causal LM)...")

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False  # Causal LM, not masked LM
)

print("  Data collator ready (causal language modeling)")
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
        item = {
            'input_ids': torch.tensor(self.data[idx]['input_ids']),
            'attention_mask': torch.tensor(self.data[idx]['attention_mask']),
        }
        # For causal LM, labels are the same as input_ids
        item['labels'] = item['input_ids'].clone()
        return item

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

print("[9/10] TRAINING GPT-2")
print("=" * 80)

steps_per_epoch = len(train_data) // (CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps'])
total_steps = steps_per_epoch * CONFIG['num_epochs']

print("Training details:")
print(f"  Data: {len(train_data):,} examples")
print(f"  Epochs: {CONFIG['num_epochs']}")
print(f"  Steps per epoch: {steps_per_epoch}")
print(f"  Total steps: {total_steps}")
print(f"  Expected time: 15-20 minutes")
print()
print("Starting training...")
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
    print(f"  T5-small Step 6 (2K): Loss 2.53")
    print(f"  GPT-2 Step 11a (2K): Loss {train_result.training_loss:.4f}")
    
    if train_result.training_loss < 2.53:
        improvement = ((2.53 - train_result.training_loss) / 2.53) * 100
        print(f"  Improvement: {improvement:.1f}%")
        print("  Status: GPT-2 better!")
    else:
        worsening = ((train_result.training_loss - 2.53) / 2.53) * 100
        print(f"  Worse by: {worsening:.1f}%")
        print("  Status: T5-small better")
    
    print()
    
except KeyboardInterrupt:
    print("\nInterrupted")
    exit(0)
except Exception as e:
    print(f"\nError: {e}")
    exit(1)

# ==============================================================================
# SAVE MODEL
# ==============================================================================

print("[10/10] Saving model...")

model.save_pretrained(CONFIG['save_path'])
tokenizer.save_pretrained(CONFIG['save_path'])

with open(f"{CONFIG['save_path']}/training_info.json", 'w') as f:
    json.dump({
        'step': '11a',
        'phase': 'GPT-2 SMALL',
        'model': CONFIG['model_name'],
        'architecture': 'Decoder-Only (Causal LM)',
        'parameters': '117M',
        'data': CONFIG['num_examples'],
        'epochs': CONFIG['num_epochs'],
        'final_loss': float(train_result.training_loss),
        'training_time_minutes': elapsed_minutes,
        'comparison_baseline': 'T5-small Step 6 (2K): Loss 2.53',
        'timestamp': datetime.now().isoformat()
    }, f, indent=2)

print(f"  Saved: {CONFIG['save_path']}")
print()

# ==============================================================================
# TESTING
# ==============================================================================

print("=" * 80)
print("STEP 11a MODEL EVALUATION")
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

print(f"Running {len(test_passages)} tests with GPT-2 generation...")
print()

success_count = 0
test_results = []

for i, test in enumerate(test_passages, 1):
    print("-" * 80)
    print(f"TEST {i}/3: {test['name']}")
    print("-" * 80)
    
    # GPT-2 prompt: Start with passage, let it complete
    prompt = f"""Passage: {test['passage']}

Question: """
    
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    
    print("Generating...")
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_length=300,
            repetition_penalty=CONFIG['repetition_penalty'],
            no_repeat_ngram_size=CONFIG['no_repeat_ngram_size'],
            do_sample=CONFIG['do_sample'],
            temperature=CONFIG['temperature'],
            top_k=CONFIG['top_k'],
            top_p=CONFIG['top_p'],
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the generated part (after prompt)
    generated_part = generated[len(prompt):]
    
    print()
    print("Generated:")
    print(generated_part)
    print()
    
    # Quality check
    has_q = 'Question:' in generated or len(generated_part) > 20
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
        'generated': generated_part
    })
    
    print()

# ==============================================================================
# FINAL SUMMARY
# ==============================================================================

print("=" * 80)
print("STEP 11a FINAL SUMMARY")
print("=" * 80)
print()

success_rate = (success_count / 3) * 100

print("RESULTS:")
print(f"  Success: {success_count}/3 ({success_rate:.0f}%)")
print(f"  Loss: {train_result.training_loss:.4f}")
print(f"  Time: {elapsed_minutes:.1f} minutes")
print()

print("COMPARISON:")
print(f"  T5-small (2K): Loss 2.53, Success 40%")
print(f"  GPT-2 (2K):    Loss {train_result.training_loss:.4f}, Success {success_rate:.0f}%")
print()

print("ARCHITECTURE COMPARISON:")
print(f"  T5-small: Encoder-Decoder (seq2seq)")
print(f"  GPT-2:    Decoder-Only (causal LM)")
print()

if success_rate >= 40 and train_result.training_loss <= 2.6:
    print("ASSESSMENT: GOOD START!")
    print("  GPT-2 competitive with T5-small")
    print("  Ready for Step 11b (20K data)")
elif success_rate >= 20:
    print("ASSESSMENT: PROMISING")
    print("  Shows potential, needs more data")
    print("  Proceed to Step 11b")
else:
    print("ASSESSMENT: CHALLENGING")
    print("  Causal LM struggling with structured output")
    print("  Step 11b will show if more data helps")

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
        'comparison': {
            't5_small_2k': {'loss': 2.53, 'success': 40},
            'gpt2_2k': {'loss': float(train_result.training_loss), 'success': success_rate}
        }
    }, f, indent=2)

print("Results saved!")
print()
print("NEXT STEP: Step 11b (GPT-2 with 20K data)")
print()
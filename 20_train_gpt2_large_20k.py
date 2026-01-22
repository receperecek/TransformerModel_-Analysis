"""
================================================================================
STEP 11b: GPT-2 MODEL - MEDIUM DATASET (10K)
================================================================================

Previous Step:
  Step 11a (2K): Loss 2.70, Success 0%
  Problem: Causal LM struggling with structured output
  Output: Random text, no format learning

Current Step:
  Step 11b (10K): 5x more data
  Goal: Test if more data helps format learning
  Architecture: Still Decoder-Only (Causal LM)

Comparison Target: T5-small Step 7
  - T5-small: Loss 2.25, Success 60%
  - GPT-2: Expected Loss 2.4-2.6, Success 40-50%

Hypothesis:
  - 2K was insufficient for format learning
  - 10K might enable partial format understanding
  - Loss should improve significantly

Model: gpt2 (117M parameters)
Data: 10,000 examples (5x vs Step 11a)
Epochs: 10
Time: 1-1.5 hours (GPU)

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
print("STEP 11b: GPT-2 - MEDIUM DATASET (10K)")
print("=" * 80)
print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

print("COMPLETE MODEL PROGRESSION:")
print()
print("T5-SMALL (Encoder-Decoder - SUCCESSFUL):")
print("  2K:  Loss 2.53, Success 40%")
print("  10K: Loss 2.25, Success 60%")
print("  20K: Loss 2.07, Success 80%")
print()
print("T5-BASE (Encoder-Decoder - FAILED):")
print("  2K:  Loss 2.38, Success 0%")
print("  10K: Loss 2.42, Success 60% (garbage)")
print()
print("GPT-2 (Decoder-Only - TESTING):")
print("  2K:  Loss 2.70, Success 0% (random text)")
print("  10K: WE ARE HERE")
print("  20K: Next")
print()

# ==============================================================================
# CONFIGURATION
# ==============================================================================

CONFIG = {
    # Model
    'model_name': 'gpt2',
    'save_path': './models/gpt2_STEP11b_MEDIUM',
    
    # Data - MEDIUM
    'num_examples': 10000,
    'train_split': 0.9,
    'min_passage_words': 30,
    'max_passage_words': 400,
    
    # Training - More epochs for better learning
    'num_epochs': 10,  # Was 5 in Step 11a
    'batch_size': 4,
    'gradient_accumulation_steps': 4,
    'learning_rate': 5e-5,
    'warmup_steps': 200,  # More warmup
    'weight_decay': 0.01,
    'max_grad_norm': 1.0,
    
    # Evaluation
    'eval_steps': 250,
    'save_steps': 10000,  # Very high to avoid checkpoint errors
    'logging_steps': 100,
    
    # Generation - Optimized for format
    'max_length': 512,
    'repetition_penalty': 2.0,  # Higher (was 1.5)
    'no_repeat_ngram_size': 3,
    'temperature': 0.7,  # Lower (was 0.8) - more focused
    'top_k': 40,  # Lower (was 50) - more selective
    'top_p': 0.9,  # Lower (was 0.92) - more conservative
    'num_beams': 1,
    'do_sample': True,
}

print("STEP 11b CONFIGURATION:")
print("-" * 80)
print(f"  Model: {CONFIG['model_name']} (117M parameters)")
print(f"  Data: {CONFIG['num_examples']:,} examples (5x vs Step 11a)")
print(f"  Epochs: {CONFIG['num_epochs']} (was 5)")
print(f"  Batch size: {CONFIG['batch_size']}")
print(f"  Effective batch: {CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps']}")
print()
print("  Optimizations vs Step 11a:")
print(f"    epochs: 5 -> {CONFIG['num_epochs']} (more learning)")
print(f"    temperature: 0.8 -> {CONFIG['temperature']} (more focused)")
print(f"    top_k: 50 -> {CONFIG['top_k']} (more selective)")
print(f"    repetition_penalty: 1.5 -> {CONFIG['repetition_penalty']} (stronger)")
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
    print(f"  Expected time: 1-1.5 hours")
else:
    print("  WARNING: CPU mode")
    print("  Expected time: 6-8 hours")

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
# DATA FORMATTING
# ==============================================================================

print("[3/10] Formatting data (GPT-2 causal format)...")

def format_example_gpt2(example):
    """
    Format RACE example for GPT-2.
    Single sequence with clear structure.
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
        
        # Create single sequence
        full_text = f"""Passage: {article}

Question: {question}
A) {options[0]}
B) {options[1]}
C) {options[2]}
D) {options[3]}
Correct Answer: {correct_answer}"""
        
        return {'text': full_text}
        
    except Exception:
        return None

# Process
print("  Processing 10,000 examples...")
print("  This will take 2-3 minutes...")
print()

subset = race_dataset['train'].select(range(CONFIG['num_examples']))

formatted_data = []
skipped = 0

for i, example in enumerate(subset):
    if (i + 1) % 2000 == 0:
        print(f"    {i+1:,}/{CONFIG['num_examples']:,} ({(i+1)/CONFIG['num_examples']*100:.0f}%)")
    
    formatted = format_example_gpt2(example)
    if formatted is not None:
        formatted_data.append(formatted)
    else:
        skipped += 1

print()
print(f"  Formatted: {len(formatted_data):,}")
print(f"  Skipped: {skipped}")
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

print("[4/10] Loading GPT-2...")

try:
    tokenizer = GPT2Tokenizer.from_pretrained(CONFIG['model_name'])
    model = GPT2LMHeadModel.from_pretrained(CONFIG['model_name'])
    
    # Set pad token
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id
    
    total_params = sum(p.numel() for p in model.parameters())
    
    print(f"  Model: {CONFIG['model_name']}")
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

print("[5/10] Tokenizing...")

train_tokenized = []
val_tokenized = []

print("  Tokenizing train set...")
for i, example in enumerate(train_data):
    if i % 2000 == 0 and i > 0:
        print(f"    {i:,}/{len(train_data):,}")
    
    tokenized = tokenizer(
        example['text'],
        truncation=True,
        max_length=CONFIG['max_length'],
        padding='max_length'
    )
    train_tokenized.append(tokenized)

print(f"    {len(train_tokenized):,}/{len(train_data):,} (100%)")
print()

print("  Tokenizing val set...")
for example in val_data:
    tokenized = tokenizer(
        example['text'],
        truncation=True,
        max_length=CONFIG['max_length'],
        padding='max_length'
    )
    val_tokenized.append(tokenized)

print(f"    {len(val_tokenized):,}/{len(val_data):,} (100%)")
print()

# ==============================================================================
# DATA COLLATOR
# ==============================================================================

print("[6/10] Creating data collator...")

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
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
    eval_strategy="steps",
    eval_steps=CONFIG['eval_steps'],
    save_strategy="steps",
    save_steps=CONFIG['save_steps'],
    save_total_limit=1,  # Only keep final checkpoint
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
        item['labels'] = item['input_ids'].clone()
        return item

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

print("[9/10] TRAINING GPT-2 (10K DATA)")
print("=" * 80)

steps_per_epoch = len(train_data) // (CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps'])
total_steps = steps_per_epoch * CONFIG['num_epochs']

print("Training details:")
print(f"  Data: {len(train_data):,} examples")
print(f"  Epochs: {CONFIG['num_epochs']}")
print(f"  Steps per epoch: {steps_per_epoch}")
print(f"  Total steps: {total_steps}")
print(f"  Expected: 1-1.5 hours")
print()
print("Goal: Test if more data helps format learning")
print("Expected: Loss 2.4-2.6, Success 40-50%")
print()
print("-" * 80)
print()

start_time = time.time()

try:
    train_result = trainer.train()
    
    elapsed_minutes = (time.time() - start_time) / 60
    elapsed_hours = elapsed_minutes / 60
    
    print()
    print("=" * 80)
    print("TRAINING COMPLETED!")
    print("=" * 80)
    print()
    
    print("Results:")
    print(f"  Time: {elapsed_minutes:.1f} minutes ({elapsed_hours:.2f} hours)")
    print(f"  Final loss: {train_result.training_loss:.4f}")
    print()
    
    print("Comparison:")
    print(f"  GPT-2 Step 11a (2K):  Loss 2.70")
    print(f"  GPT-2 Step 11b (10K): Loss {train_result.training_loss:.4f}")
    
    improvement_vs_2k = ((2.70 - train_result.training_loss) / 2.70) * 100
    print(f"  Improvement vs 2K: {improvement_vs_2k:.1f}%")
    print()
    
    print("  T5-small Step 7 (10K): Loss 2.25")
    print(f"  GPT-2 Step 11b (10K):  Loss {train_result.training_loss:.4f}")
    
    if train_result.training_loss < 2.25:
        improvement_vs_t5 = ((2.25 - train_result.training_loss) / 2.25) * 100
        print(f"  Improvement vs T5: {improvement_vs_t5:.1f}%")
        print("  Status: GPT-2 BETTER than T5-small!")
    else:
        worse = ((train_result.training_loss - 2.25) / 2.25) * 100
        print(f"  Worse than T5: {worse:.1f}%")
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
        'step': '11b',
        'phase': 'GPT-2 MEDIUM',
        'model': CONFIG['model_name'],
        'data': CONFIG['num_examples'],
        'epochs': CONFIG['num_epochs'],
        'final_loss': float(train_result.training_loss),
        'training_time_minutes': elapsed_minutes,
        'comparison': {
            'gpt2_2k': 2.70,
            'gpt2_10k': float(train_result.training_loss),
            't5_small_10k': 2.25
        },
        'timestamp': datetime.now().isoformat()
    }, f, indent=2)

print(f"  Saved: {CONFIG['save_path']}")
print()

# ==============================================================================
# COMPREHENSIVE TESTING
# ==============================================================================

print("=" * 80)
print("STEP 11b MODEL EVALUATION")
print("=" * 80)
print()

model.eval()

test_passages = [
    {
        'name': 'History - Einstein',
        'passage': """Albert Einstein was born in Germany in 1879. He developed the theory 
        of relativity and won the Nobel Prize in Physics in 1921. He is considered one of 
        the most influential scientists of the 20th century."""
    },
    {
        'name': 'Science - Photosynthesis',
        'passage': """Photosynthesis is the process by which plants convert light energy 
        into chemical energy. During photosynthesis, plants absorb carbon dioxide and water, 
        using sunlight to produce glucose and release oxygen."""
    },
    {
        'name': 'Literature - Shakespeare',
        'passage': """William Shakespeare was an English playwright who lived from 1564 to 
        1616. He wrote approximately 39 plays including Hamlet, Macbeth, and Romeo and Juliet. 
        His works explore themes of love, power, and betrayal."""
    },
    {
        'name': 'Science - Water Cycle',
        'passage': """The water cycle describes how water moves on Earth. Water evaporates 
        from oceans and lakes, rises into the atmosphere, and forms clouds. When clouds 
        become heavy, water falls as rain or snow."""
    },
    {
        'name': 'History - WWII',
        'passage': """World War II lasted from 1939 to 1945. It was the deadliest conflict 
        in human history. The war ended with Germany's surrender in May 1945 and Japan's 
        surrender in August 1945."""
    }
]

print(f"Running {len(test_passages)} tests...")
print()

success_count = 0
test_results = []

for i, test in enumerate(test_passages, 1):
    print("-" * 80)
    print(f"TEST {i}/5: {test['name']}")
    print("-" * 80)
    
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
    generated_part = generated[len(prompt):]
    
    print()
    print("Generated:")
    print(generated_part[:500] if len(generated_part) > 500 else generated_part)
    if len(generated_part) > 500:
        print("... (truncated)")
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
print("STEP 11b FINAL SUMMARY")
print("=" * 80)
print()

success_rate = (success_count / 5) * 100

print("TEST RESULTS:")
print(f"  Success: {success_count}/5 ({success_rate:.0f}%)")
print(f"  Loss: {train_result.training_loss:.4f}")
print(f"  Time: {elapsed_hours:.2f} hours")
print()

print("GPT-2 PROGRESSION:")
print(f"  2K:  Loss 2.70, Success 0%")
print(f"  10K: Loss {train_result.training_loss:.4f}, Success {success_rate:.0f}%")
print()

print("COMPARISON WITH T5-SMALL (10K):")
print(f"  T5-small: Loss 2.25, Success 60%")
print(f"  GPT-2:    Loss {train_result.training_loss:.4f}, Success {success_rate:.0f}%")
print()

print("ASSESSMENT:")
if success_rate >= 50 and train_result.training_loss < 2.4:
    print("  Status: GOOD IMPROVEMENT!")
    print("  10K data helps significantly")
    print("  GPT-2 learning format")
    print("  Ready for Step 11c (20K)")
elif success_rate >= 30 and train_result.training_loss < 2.6:
    print("  Status: MODERATE IMPROVEMENT")
    print("  Some format learning")
    print("  Still behind T5-small")
    print("  Step 11c (20K) may help further")
else:
    print("  Status: LIMITED IMPROVEMENT")
    print("  Architecture issue persists")
    print("  Causal LM struggling with structured output")
    print("  Consider: GPT-2 may not be suitable for this task")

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
        'progression': {
            'gpt2_2k': {'loss': 2.70, 'success': 0},
            'gpt2_10k': {'loss': float(train_result.training_loss), 'success': success_rate}
        },
        'comparison': {
            't5_small_10k': {'loss': 2.25, 'success': 60},
            'gpt2_10k': {'loss': float(train_result.training_loss), 'success': success_rate}
        }
    }, f, indent=2)

print("Results saved!")
print()
print("NEXT: Step 11c (GPT-2 with 20K data) - Final test")
print()

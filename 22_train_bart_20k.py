"""
================================================================================
STEP 12b: BART MODEL - MEDIUM DATASET (20K)
================================================================================

Previous Step:
  Step 12a (2K): TBD (running now)
  
Current Step:
  Step 12b (20K): 5x more data
  Goal: Test BART with medium dataset
  
Comparison Target: T5-small Step 7
  - T5-small: Loss 2.25, Success 60%
  - BART: Expected Loss 1.8-2.0, Success 70-80%

Why BART Should Excel at 20K:
  1. Optimal size (140M - not too big, not too small)
  2. Denoising pre-training (fits generation task)
  3. Strong encoder + decoder
  4. Proven for text generation

Model: facebook/bart-base (140M parameters)
Data: 10,000 examples
Epochs: 10
Time: 1.5-2 hours (GPU)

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
print("STEP 12b: BART - MEDIUM DATASET (10K)")
print("=" * 80)
print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

print("MODEL PROGRESSION (10K Data Comparison):")
print()
print("T5-SMALL (60M):")
print("  10K: Loss 2.25, Success 60%")
print()
print("T5-BASE (220M):")
print("  10K: Loss 2.42, Success 60% (garbage output)")
print()
print("GPT-2 (117M):")
print("  10K: Pending")
print()
print("BART-BASE (140M):")
print("  10K: WE ARE HERE")
print("  Hypothesis: Best performer at 10K")
print("  Expected: Loss 1.8-2.0, Success 70-80%")
print()

# ==============================================================================
# CONFIGURATION
# ==============================================================================

CONFIG = {
    # Model
    'model_name': 'facebook/bart-base',
    'save_path': './models/bart_base_STEP12b_MEDIUM',
    
    # Data - 
    'num_examples': 20000,
    'train_split': 0.9,
    'min_passage_words': 30,
    'max_passage_words': 400,
    
    # Training - Optimized for BART + 20K
    'num_epochs': 10,
    'batch_size': 4,
    'gradient_accumulation_steps': 2,
    'learning_rate': 3e-5,
    'warmup_steps': 200,
    'weight_decay': 0.01,
    'max_grad_norm': 1.0,
    'label_smoothing': 0.1,
    
    # Evaluation
    'eval_steps': 250,
    'save_steps': 250,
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

print("STEP 12b CONFIGURATION:")
print("-" * 80)
print(f"  Model: {CONFIG['model_name']}")
print(f"  Parameters: 140M")
print(f"  Data: {CONFIG['num_examples']:,} examples")
print(f"  Epochs: {CONFIG['num_epochs']}")
print(f"  Batch: {CONFIG['batch_size']}")
print(f"  Effective batch: {CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps']}")
print(f"  Learning rate: {CONFIG['learning_rate']}")
print()
print("  BART Advantages:")
print("    - Optimal size for 10K data")
print("    - Denoising pre-training (good for generation)")
print("    - Proven architecture for seq2seq")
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
    print(f"  Expected time: 1.5-2 hours")
else:
    print("  WARNING: CPU mode")
    print("  Expected time: 8-12 hours")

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

print("[3/10] Formatting data (passage-based)...")

def format_example(example):
    """Format RACE example for BART."""
    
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
        
        # Create input/output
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
print("  Processing 10,000 examples...")
print("  This will take 2-3 minutes...")
print()

subset = race_dataset['train'].select(range(CONFIG['num_examples']))

formatted_data = []
for i, example in enumerate(subset):
    if (i + 1) % 2000 == 0:
        print(f"    {i+1:,}/{CONFIG['num_examples']:,} ({(i+1)/CONFIG['num_examples']*100:.0f}%)")
    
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

try:
    tokenizer = BartTokenizer.from_pretrained(CONFIG['model_name'])
    model = BartForConditionalGeneration.from_pretrained(CONFIG['model_name'])
    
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
print("  This will take 5-8 minutes...")
print()

train_tokenized = []
val_tokenized = []

print("  Tokenizing train set...")
for i, example in enumerate(train_data):
    if i % 2000 == 0 and i > 0:
        print(f"    {i:,}/{len(train_data):,} ({i/len(train_data)*100:.0f}%)")
    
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

print(f"    {len(train_tokenized):,}/{len(train_data):,} (100%)")
print()

print("  Tokenizing val set...")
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

print(f"    {len(val_tokenized):,}/{len(val_data):,} (100%)")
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

print("[9/10] TRAINING BART (10K DATA)")
print("=" * 80)

steps_per_epoch = len(train_data) // (CONFIG['batch_size'] * CONFIG['gradient_accumulation_steps'])
total_steps = steps_per_epoch * CONFIG['num_epochs']

print("Training details:")
print(f"  Data: {len(train_data):,} examples")
print(f"  Epochs: {CONFIG['num_epochs']}")
print(f"  Steps per epoch: {steps_per_epoch}")
print(f"  Total steps: {total_steps}")
print(f"  Expected: 1.5-2 hours")
print()
print("Goal: Outperform T5-small at 10K")
print("Target: Loss < 2.0, Success > 70%")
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
    
    print("COMPARISON (10K Data):")
    print(f"  T5-small:  Loss 2.25, Success 60%")
    print(f"  T5-base:   Loss 2.42, Success 60% (garbage)")
    print(f"  BART-base: Loss {train_result.training_loss:.4f}, Success TBD")
    print()
    
    if train_result.training_loss < 2.25:
        improvement = ((2.25 - train_result.training_loss) / 2.25) * 100
        print(f"  Improvement vs T5-small: {improvement:.1f}%")
        print("  Status: BART BETTER than T5-small!")
    elif train_result.training_loss < 2.4:
        print("  Status: BART competitive with T5-small")
    else:
        print("  Status: T5-small performs better")
    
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
        'step': '12b',
        'phase': 'BART MEDIUM',
        'model': CONFIG['model_name'],
        'data': CONFIG['num_examples'],
        'epochs': CONFIG['num_epochs'],
        'final_loss': float(train_result.training_loss),
        'training_time_hours': elapsed_hours,
        'timestamp': datetime.now().isoformat()
    }, f, indent=2)

print(f"  Saved: {CONFIG['save_path']}")
print()

# ==============================================================================
# COMPREHENSIVE TESTING
# ==============================================================================

print("=" * 80)
print("STEP 12b MODEL EVALUATION")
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
print("STEP 12b FINAL SUMMARY")
print("=" * 80)
print()

success_rate = (success_count / 5) * 100

print("RESULTS:")
print(f"  Success: {success_count}/5 ({success_rate:.0f}%)")
print(f"  Loss: {train_result.training_loss:.4f}")
print(f"  Time: {elapsed_hours:.2f} hours")
print()

print("MODEL COMPARISON (10K Data):")
print(f"  T5-small:  Loss 2.25, Success 60%")
print(f"  T5-base:   Loss 2.42, Success 60% (garbage)")
print(f"  BART-base: Loss {train_result.training_loss:.4f}, Success {success_rate:.0f}%")
print()

print("ASSESSMENT:")
if success_rate >= 75 and train_result.training_loss < 2.0:
    print("  Status: EXCELLENT!")
    print("  BART significantly outperforms T5-small")
    print("  Best model so far at 10K")
elif success_rate >= 65 and train_result.training_loss < 2.2:
    print("  Status: VERY GOOD!")
    print("  BART better than T5-small")
    print("  Strong candidate for best model")
elif success_rate >= 55 and train_result.training_loss < 2.25:
    print("  Status: GOOD!")
    print("  BART competitive with T5-small")
    print("  Comparable performance")
else:
    print("  Status: MODERATE")
    print("  Similar to T5-small")
    print("  More data may help")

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
        'comparison_10k': {
            't5_small': {'loss': 2.25, 'success': 60},
            't5_base': {'loss': 2.42, 'success': 60},
            'bart': {'loss': float(train_result.training_loss), 'success': success_rate}
        }
    }, f, indent=2)

print("Results saved!")
print()
print("NEXT: Step 12c (BART with 20K data) - Final comparison")
print()

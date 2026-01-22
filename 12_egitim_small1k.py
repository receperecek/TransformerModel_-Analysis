"""

T5-Small SMALL Dataset Egitimi

1000 ornekle ciddi egitim

"""
 
print("="*60)

print("T5-SMALL EGITIM - SMALL DATASET")

print("Dataset: 1,000 ornek")

print("="*60)
 
import sys

import os

import json

import time
 
# 1. KUTUPHANELER

print("\n[1/10] Kutuphaneler yukleniyor...")
 
try:

    import sentencepiece

    import torch

    from transformers import (

        AutoTokenizer,

        T5ForConditionalGeneration,

        TrainingArguments,

        Trainer,

        DataCollatorForSeq2Seq

    )

    from datasets import Dataset

    print("  OK: Tum kutuphaneler yuklendi")

except ImportError as e:

    print(f"  HATA: {e}")

    print("  Cozum: pip install transformers datasets torch sentencepiece")

    sys.exit(1)
 
# 2. GPU KONTROLU

print("\n[2/10] GPU kontrolu...")
 
if torch.cuda.is_available():

    device = "cuda"

    gpu_name = torch.cuda.get_device_name(0)

    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9

    print(f"  GPU: {gpu_name}")

    print(f"  Bellek: {gpu_memory:.2f} GB")

    batch_size = 8

    max_length = 256

    learning_rate = 3e-4

    num_epochs = 5

    print(f"\n  Tahmini egitim suresi: 1-2 SAAT")

else:

    print("  UYARI: GPU yok, CPU kullanilacak")

    print("  CPU ile egitim 6-8 SAAT surecek")

    response = input("\n  CPU ile devam edilsin mi? (e/h): ").lower()

    if response != 'e':

        print("\n  Google Colab kullanmanizi oneririz!")

        sys.exit(0)

    device = "cpu"

    batch_size = 2

    max_length = 128

    learning_rate = 2e-4

    num_epochs = 3
 
print(f"\n  Device: {device.upper()}")

print(f"  Batch size: {batch_size}")

print(f"  Epochs: {num_epochs}")
 
# 3. VERI YUKLEME

print("\n[3/10] Veri yukleniyor...")
 
try:

    with open('train_t5_small.json', 'r', encoding='utf-8') as f:

        train_data = json.load(f)

    print(f"  Train: {len(train_data)} ornek yuklendi")

    with open('val_t5_subset.json', 'r', encoding='utf-8') as f:

        val_data = json.load(f)

    val_data = val_data[:200]

    print(f"  Validation: {len(val_data)} ornek yuklendi")

except FileNotFoundError as e:

    print(f"\n  HATA: Dosya bulunamadi - {e}")

    print("  Once bu dosyalari calistirin:")

    print("    python 4_veri_formatlama.py")

    print("    python 5_subset_olustur.py")

    sys.exit(1)
 
train_dataset = Dataset.from_list(train_data)

val_dataset = Dataset.from_list(val_data)
 
# 4. MODEL VE TOKENIZER

print("\n[4/10] Model yukleniyor...")
 
model_name = "t5-small"

print(f"  Model: {model_name}")
 
try:

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    model = T5ForConditionalGeneration.from_pretrained(model_name)

    print(f"  OK: Model yuklendi ({model.num_parameters():,} parametre)")

except Exception as e:

    print(f"\n  HATA: {e}")

    sys.exit(1)
 
model = model.to(device)

print(f"  Model {device} uzerinde")
 
# 5. TOKENIZASYON

print("\n[5/10] Tokenizasyon...")
 
def tokenize_function(examples):

    model_inputs = tokenizer(

        examples['input_text'],

        max_length=max_length,

        truncation=True,

        padding='max_length'

    )

    with tokenizer.as_target_tokenizer():

        labels = tokenizer(

            examples['output_text'],

            max_length=max_length,

            truncation=True,

            padding='max_length'

        )

    model_inputs['labels'] = labels['input_ids']

    return model_inputs
 
print("  Train tokenize ediliyor...")

tokenized_train = train_dataset.map(

    tokenize_function,

    batched=True,

    remove_columns=train_dataset.column_names,

    desc="Tokenizing train"

)
 
print("  Validation tokenize ediliyor...")

tokenized_val = val_dataset.map(

    tokenize_function,

    batched=True,

    remove_columns=val_dataset.column_names,

    desc="Tokenizing validation"

)
 
print("  OK: Tokenizasyon tamamlandi")
 
# 6. DATA COLLATOR

data_collator = DataCollatorForSeq2Seq(

    tokenizer=tokenizer,

    model=model,

    padding=True

)
 
# 7. EGITIM ARGUMANLARI (DUZELTILMIS)

print("\n[6/10] Egitim konfigurasyonu...")
 
training_args = TrainingArguments(

    output_dir='./results_small',

    num_train_epochs=num_epochs,

    per_device_train_batch_size=batch_size,

    per_device_eval_batch_size=batch_size,

    learning_rate=learning_rate,

    warmup_steps=100,

    weight_decay=0.01,

    logging_dir='./logs_small',

    logging_steps=20,

    eval_strategy="steps",  # DEGISTI: evaluation_strategy yerine eval_strategy

    eval_steps=50,

    save_steps=100,

    save_total_limit=3,

    save_strategy="steps",

    load_best_model_at_end=True,

    metric_for_best_model="eval_loss",

    report_to="none",

    fp16=(device == "cuda"),  # DUZELTILDI

    dataloader_num_workers=0,

)
 
print(f"  Epochs: {num_epochs}")

print(f"  Learning rate: {learning_rate}")

print(f"  Save steps: 100")

print(f"  Eval steps: 50")
 
# 8. TRAINER

print("\n[7/10] Trainer olusturuluyor...")
 
trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=tokenized_train,

    eval_dataset=tokenized_val,

    tokenizer=tokenizer,

    data_collator=data_collator,

)
 
print("  OK: Trainer hazir")
 
# 9. EGITIM ONCESI BILGI

print("\n[8/10] Egitim bilgileri...")
 
total_steps = (len(train_data) // batch_size) * num_epochs

print(f"  Toplam ornekler: {len(train_data)}")

print(f"  Batch size: {batch_size}")

print(f"  Steps per epoch: {len(train_data) // batch_size}")

print(f"  Total steps: {total_steps}")

print(f"  Checkpoints: Her 100 step'te")
 
if device == "cuda":

    estimated_time = total_steps * 2

    print(f"\n  Tahmini sure: {estimated_time/60:.0f}-{estimated_time*1.5/60:.0f} dakika")

else:

    estimated_time = total_steps * 10

    print(f"\n  Tahmini sure: {estimated_time/60:.0f}-{estimated_time*2/60:.0f} dakika")
 
# 10. EGITIM BASLAT

print("\n[9/10] EGITIM BASLIYOR")

print("="*60)
 
if device == "cuda":

    print("\nGPU modu - Bu 1-2 saat surecek")

else:

    print("\nCPU modu - Bu 6-8 saat surecek")

    print("SABIR! Uzun bir yolculuk...")
 
print("\nEgitim basladi...")

print("Checkpoint'ler kaydediliyor, endise etme!")

print("")
 
start_time = time.time()
 
try:

    train_result = trainer.train()

    elapsed_time = time.time() - start_time

    elapsed_minutes = elapsed_time / 60

    print("\n" + "="*60)

    print("EGITIM TAMAMLANDI")

    print("="*60)

    print(f"\nToplam sure: {elapsed_minutes:.1f} dakika ({elapsed_minutes/60:.2f} saat)")

    print(f"Toplam step: {train_result.global_step}")

    print(f"Final training loss: {train_result.training_loss:.4f}")

    print(f"Ornek/saniye: {train_result.metrics['train_samples_per_second']:.2f}")

except KeyboardInterrupt:

    print("\n\nEgitim durduruldu!")

    print("Checkpoint'ler kaydedildi, devam edebilirsin")

    sys.exit(0)

except RuntimeError as e:

    if "out of memory" in str(e).lower():

        print("\n\nBellek hatasi!")

        print("Cozum: Batch size'i azalt (8 -> 4 veya 2)")

    else:

        print(f"\n\nHata: {e}")

    sys.exit(1)
 
# 11. MODELI KAYDET

print("\n[10/10] Model kaydediliyor...")
 
save_path = './model_t5_small_1k'
 
try:

    os.makedirs(save_path, exist_ok=True)

    trainer.save_model(save_path)

    tokenizer.save_pretrained(save_path)

    print(f"  OK: Model kaydedildi -> {save_path}")

except Exception as e:

    print(f"  UYARI: {e}")
 
# 12. FINAL EVALUATION

print("\nFinal evaluation...")
 
eval_results = trainer.evaluate()

print(f"  Final validation loss: {eval_results['eval_loss']:.4f}")
 
# 13. OZET

print("\n" + "="*60)

print("SMALL EGITIM TAMAMLANDI")

print("="*60)
 
print(f"""

Dataset: SMALL (1,000 ornek)

Device: {device.upper()}

Sure: {elapsed_minutes:.1f} dakika
 
Training Loss: {train_result.training_loss:.4f}

Validation Loss: {eval_results['eval_loss']:.4f}
 
Model: {save_path}
 
Sonraki adimlar:

  1. python 13_test_small.py (Model test)

  2. python 14_karsilastir_tiny_small.py (Karsilastirma)

""")
 
print("="*60)

print("STEP 6 TAMAMLANDI")

print("="*60)
 
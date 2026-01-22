"""
T5-Small Ilk Egitim (TINY Dataset) - GPU Optimized
100 ornekle hizli test egitimi
"""

print("="*60)
print("T5-SMALL EGITIM BASLIYOR (GPU)")
print("Dataset: TINY (100 ornek)")
print("="*60)

import sys
import os

# 1. SENTENCEPIECE KONTROLU
print("\n[1/10] SentencePiece kontrolu...")
try:
    import sentencepiece as spm
    print("  OK: SentencePiece yuklendi")
except ImportError:
    print("\n  HATA: SentencePiece kutuphanesi bulunamadi!")
    print("\n  COZUM:")
    print("  Terminal'de bu komutlari calistir:")
    print("    pip install sentencepiece")
    print("    pip install protobuf")
    print("\n  Sonra bu scripti tekrar calistir")
    sys.exit(1)

# 2. PROTOBUF KONTROLU
print("\n[2/10] Protobuf kontrolu...")
try:
    import google.protobuf
    print("  OK: Protobuf yuklendi")
except ImportError:
    print("\n  HATA: Protobuf bulunamadi!")
    print("\n  COZUM:")
    print("    pip install protobuf")
    sys.exit(1)

# 3. IMPORT'LAR
print("\n[3/10] Kutuphaneler yukleniyor...")
try:
    import json
    import torch
    from transformers import (
        AutoTokenizer,
        T5ForConditionalGeneration,
        TrainingArguments,
        Trainer,
        DataCollatorForSeq2Seq
    )
    from datasets import Dataset
    import numpy as np
    print("  OK: Tum kutuphaneler yuklendi")
except ImportError as e:
    print(f"\n  HATA: Kutuphane yukleme hatasi - {e}")
    sys.exit(1)

# 4. GPU KONTROLU
print("\n[4/10] GPU kontrolu...")
print("-"*60)

if torch.cuda.is_available():
    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    
    print(f"  GPU BULUNDU")
    print(f"  GPU Adi: {gpu_name}")
    print(f"  GPU Bellek: {gpu_memory:.2f} GB")
    print(f"  CUDA Versiyon: {torch.version.cuda}")
    print(f"  PyTorch CUDA: {torch.version.cuda}")
    
    # GPU ayarlari
    batch_size = 8
    max_length = 128
    learning_rate = 5e-4
    num_epochs = 3
    
    print(f"\n  Egitim GPU ile yapilacak (HIZLI)")
    print(f"  Tahmini sure: 5-10 dakika")
    
else:
    print("  UYARI: GPU bulunamadi, CPU kullanilacak")
    print("  CPU ile egitim YAVAS olacak (20-30 dakika)")
    
    device = "cpu"
    batch_size = 2
    max_length = 64
    learning_rate = 3e-4
    num_epochs = 2

print(f"\n  Device: {device.upper()}")
print(f"  Batch size: {batch_size}")
print(f"  Max length: {max_length} tokens")
print("-"*60)

# 5. VERI YUKLEME
print("\n[5/10] Veri yukleniyor...")

try:
    with open('train_t5_tiny.json', 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    print(f"  Train: {len(train_data)} ornek yuklendi")
except FileNotFoundError:
    print("\n  HATA: train_t5_tiny.json bulunamadi")
    print("  Once bu dosyalari calistirin:")
    print("    python 4_veri_formatlama.py")
    print("    python 5_subset_olustur.py")
    sys.exit(1)

try:
    with open('val_t5_subset.json', 'r', encoding='utf-8') as f:
        val_data = json.load(f)
    val_data = val_data[:20]
    print(f"  Validation: {len(val_data)} ornek yuklendi")
except FileNotFoundError:
    print("  UYARI: val_t5_subset.json bulunamadi")
    print("  Validation yapilmayacak")
    val_data = []

# Dataset objelerine cevir
train_dataset = Dataset.from_list(train_data)
if val_data:
    val_dataset = Dataset.from_list(val_data)
else:
    val_dataset = None

print("  OK: Veri hazir")

# 6. TOKENIZER VE MODEL YUKLEME
print("\n[6/10] Model ve tokenizer yukleniyor...")

model_name = "t5-small"
print(f"  Model: {model_name}")

try:
    # AutoTokenizer kullan (daha guvenli)
    print("  Tokenizer yukleniyor...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    print("  OK: Tokenizer yuklendi")
    
    print("  Model yukleniyor...")
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    print(f"  OK: Model yuklendi")
    print(f"  Parametre sayisi: {model.num_parameters():,}")
    
except Exception as e:
    print(f"\n  HATA: Model yukleme hatasi")
    print(f"  Detay: {e}")
    print("\n  COZUM:")
    print("    1. Internet baglantisinizi kontrol edin")
    print("    2. Hugging Face cache temizleyin:")
    print("       import shutil")
    print("       shutil.rmtree('~/.cache/huggingface', ignore_errors=True)")
    sys.exit(1)

# Modeli GPU'ya gonder
print(f"  Model {device} cihazina gonderiliyor...")
model = model.to(device)
print(f"  OK: Model {device} uzerinde")

# 7. TOKENIZASYON
print("\n[7/10] Veri tokenize ediliyor...")

def tokenize_function(examples):
    """Input ve output textleri tokenize et"""
    
    # Input tokenization
    model_inputs = tokenizer(
        examples['input_text'],
        max_length=max_length,
        truncation=True,
        padding='max_length'
    )
    
    # Output tokenization (labels)
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            examples['output_text'],
            max_length=max_length,
            truncation=True,
            padding='max_length'
        )
    
    model_inputs['labels'] = labels['input_ids']
    return model_inputs

print("  Train seti tokenize ediliyor...")
tokenized_train = train_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=train_dataset.column_names
)

if val_dataset:
    print("  Validation seti tokenize ediliyor...")
    tokenized_val = val_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=val_dataset.column_names
    )
else:
    tokenized_val = None

print("  OK: Tokenizasyon tamamlandi")

# 8. DATA COLLATOR
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True
)

# 9. EGITIM ARGUMANLARI
print("\n[8/10] Egitim konfigurasyonu...")

print(f"  Epochs: {num_epochs}")
print(f"  Learning rate: {learning_rate}")
print(f"  Batch size: {batch_size}")
print(f"  Mixed precision: {device == 'cuda'}")

training_args = TrainingArguments(
    output_dir='./results_tiny',
    num_train_epochs=num_epochs,
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size,
    learning_rate=learning_rate,
    warmup_steps=10,
    weight_decay=0.01,
    logging_dir='./logs_tiny',
    logging_steps=5,
    save_steps=50,
    save_total_limit=2,
    report_to="none",
    fp16=True if device == "cuda" else False,
    dataloader_num_workers=0,
    eval_strategy="steps" if val_dataset else "no",
    eval_steps=10 if val_dataset else None,
    load_best_model_at_end=True if val_dataset else False,
    metric_for_best_model="eval_loss" if val_dataset else None,
)

# 10. TRAINER
print("\n[9/10] Trainer olusturuluyor...")

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val if val_dataset else None,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

print("  OK: Trainer hazir")

# 11. EGITIM
print("\n[10/10] EGITIM BASLIYOR")
print("="*60)

if device == "cuda":
    print("\nGPU modu aktif")
    print("Tahmini sure: 5-10 dakika")
else:
    print("\nCPU modu - Yavas olacak")
    print("Tahmini sure: 20-30 dakika")

print("\nEgitim basladi...")
print("")

import time
start_time = time.time()

try:
    train_result = trainer.train()
    
    elapsed_time = time.time() - start_time
    elapsed_minutes = elapsed_time / 60
    
    print("\n" + "="*60)
    print("EGITIM TAMAMLANDI")
    print("="*60)
    
    print(f"\nSure: {elapsed_minutes:.1f} dakika")
    print(f"Toplam adim: {train_result.global_step}")
    print(f"Final training loss: {train_result.training_loss:.4f}")
    print(f"Ornek/saniye: {train_result.metrics['train_samples_per_second']:.2f}")
    
    if device == "cuda":
        print(f"GPU kullanimi: BASARILI")
    
except RuntimeError as e:
    error_msg = str(e).lower()
    
    if "out of memory" in error_msg or "cuda" in error_msg:
        print("\n" + "="*60)
        print("HATA: GPU Bellek Yetersiz")
        print("="*60)
        print("\nCOZUMLER:")
        print("  1. Batch size'i azalt:")
        print("     Dosyada 'batch_size = 8' satirini bul")
        print("     'batch_size = 4' veya 'batch_size = 2' yap")
        print("\n  2. Max length'i azalt:")
        print("     'max_length = 128' satirini")
        print("     'max_length = 64' yap")
        print("\n  3. Modeli kucult:")
        print("     'model_name = \"t5-small\"' yerine")
        print("     Daha kucuk model dene")
    else:
        print(f"\nEGITIM HATASI: {e}")
    
    sys.exit(1)

except KeyboardInterrupt:
    print("\n\nEgitim kullanici tarafindan durduruldu")
    sys.exit(0)

except Exception as e:
    print(f"\nBEKLENMEYEN HATA: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 12. MODELI KAYDET
print("\n" + "="*60)
print("MODEL KAYDEDILIYOR")
print("="*60)

save_path = './model_t5_small_tiny'

try:
    os.makedirs(save_path, exist_ok=True)
    trainer.save_model(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"\nModel basariyla kaydedildi: {save_path}")
    print(f"Dosya boyutu: ~240 MB")
except Exception as e:
    print(f"\nUYARI: Model kaydetme hatasi - {e}")
    print("Model hafizada ama diske kaydedilemedi")

# 13. FINAL EVALUATION
if val_dataset:
    print("\n" + "="*60)
    print("FINAL EVALUATION")
    print("="*60)
    
    try:
        eval_results = trainer.evaluate()
        print(f"\nValidation loss: {eval_results['eval_loss']:.4f}")
    except Exception as e:
        print(f"Evaluation hatasi: {e}")

# 14. OZET
print("\n" + "="*60)
print("EGITIM OZETI")
print("="*60)

summary = f"""
Device: {device.upper()}
GPU: {gpu_name if device == 'cuda' else 'Yok'}
Sure: {elapsed_minutes:.1f} dakika
Batch Size: {batch_size}
Epochs: {num_epochs}
Learning Rate: {learning_rate}

Training Loss: {train_result.training_loss:.4f}
"""

if val_dataset:
    summary += f"Validation Loss: {eval_results['eval_loss']:.4f}\n"

summary += f"\nModel Lokasyonu: {save_path}"

print(summary)

print("\n" + "="*60)
print("STEP 5 TAMAMLANDI")
print("="*60)

print("\nSonraki adimlar:")
print("  1. python 9_model_test.py  (Modeli test et)")
print("  2. python 10_loss_grafik.py  (Loss grafigi ciz)")
print("  3. python 11_tiny_rapor.py  (Rapor olustur)")
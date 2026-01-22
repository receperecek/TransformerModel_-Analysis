"""
RACE Dataset Formatlama
RACE formatini model eğitimi için uygun formatlara dönüştürür
"""

print("="*60)
print("RACE DATASET FORMATLAMA")
print("="*60)

from datasets import load_dataset
import json
import random

# Dataset yukle
print("\\nDataset yukleniyor...")
dataset = load_dataset("race", "all")
print("Yuklendi!")

# Kategori cikarsama fonksiyonu (basit versiyon)
def infer_category(article, question):
    """
    Basit keyword bazli kategori cikarimi
    """
    text = (article + " " + question).lower()
    
    if any(word in text for word in ['war', 'president', 'century', 'ancient', 'historical']):
        return 'history'
    elif any(word in text for word in ['scientist', 'experiment', 'chemical', 'biology', 'physics']):
        return 'science'
    elif any(word in text for word in ['novel', 'author', 'poem', 'character', 'story']):
        return 'literature'
    elif any(word in text for word in ['economy', 'business', 'market', 'trade']):
        return 'economics'
    else:
        return 'general'

# Zorluk cikarimi (RACE'de var ama bazen eksik olabilir)
def infer_difficulty(article):
    """
    Paragraf uzunluguna gore zorluk tahmini
    """
    word_count = len(article.split())
    if word_count < 200:
        return 'easy'
    elif word_count < 400:
        return 'medium'
    else:
        return 'hard'

# T5/BART Format
def format_for_t5(example):
    """
    T5, Flan-T5 ve BART icin format
    Encoder-Decoder modeller icin
    """
    category = infer_category(example['article'], example['question'])
    difficulty = infer_difficulty(example['article'])
    
    # Input: Modele ne istedigimizi soyluyoruz
    input_text = f"generate question | category: {category} | difficulty: {difficulty}"
    
    # Output: Modelin uretmesi gereken tam format
    output_text = f"Question: {example['question']}\\n"
    output_text += f"A) {example['options'][0]}\\n"
    output_text += f"B) {example['options'][1]}\\n"
    output_text += f"C) {example['options'][2]}\\n"
    output_text += f"D) {example['options'][3]}\\n"
    output_text += f"Correct Answer: {example['answer']}"
    
    return {
        'input_text': input_text,
        'output_text': output_text,
        'category': category,
        'difficulty': difficulty,
        'original_question': example['question'],
        'example_id': example['example_id']
    }

# GPT-2 Format
def format_for_gpt2(example):
    """
    GPT-2 icin format
    Decoder-only model icin
    """
    category = infer_category(example['article'], example['question'])
    
    # GPT-2 icin tek bir text (input ve output birleşik)
    full_text = f"Generate a multiple choice question about {category}.\\n\\n"
    full_text += f"Question: {example['question']}\\n"
    full_text += f"A) {example['options'][0]}\\n"
    full_text += f"B) {example['options'][1]}\\n"
    full_text += f"C) {example['options'][2]}\\n"
    full_text += f"D) {example['options'][3]}\\n"
    full_text += f"Correct Answer: {example['answer']}"
    
    return {
        'text': full_text,
        'category': category,
        'example_id': example['example_id']
    }

# Test: Ilk ornegi formatla
print("\\n" + "="*60)
print("ORNEK FORMAT DONUSUMLERI")
print("="*60)

example = dataset['train'][0]

print("\\nORIJINAL RACE FORMATI:")
print(f"Question: {example['question']}")
print(f"Options: {example['options']}")
print(f"Answer: {example['answer']}")

print("\\n" + "-"*60)
print("T5/BART FORMATI:")
t5_format = format_for_t5(example)
print(f"\\nINPUT:\\n{t5_format['input_text']}")
print(f"\\nOUTPUT:\\n{t5_format['output_text']}")

print("\\n" + "-"*60)
print("GPT-2 FORMATI:")
gpt2_format = format_for_gpt2(example)
print(f"\\nTEXT:\\n{gpt2_format['text']}")

# Tum dataset'i formatla (sadece train seti)
print("\\n" + "="*60)
print("TUM DATASET FORMATLANIYOR")
print("="*60)

print("\\nTrain seti formatlaniyor (T5/BART icin)...")
train_t5 = []
for i, example in enumerate(dataset['train']):
    if i % 10000 == 0:
        print(f"  Islenen: {i}/{len(dataset['train'])}")
    train_t5.append(format_for_t5(example))

print(f"\\nToplam {len(train_t5)} ornek formatlandı (T5/BART)")

print("\\nTrain seti formatlaniyor (GPT-2 icin)...")
train_gpt2 = []
for i, example in enumerate(dataset['train']):
    if i % 10000 == 0:
        print(f"  Islenen: {i}/{len(dataset['train'])}")
    train_gpt2.append(format_for_gpt2(example))

print(f"Toplam {len(train_gpt2)} ornek formatlandı (GPT-2)")

# Validation ve Test setlerini de formatla
print("\\nValidation seti formatlaniyor...")
val_t5 = [format_for_t5(ex) for ex in dataset['validation']]
val_gpt2 = [format_for_gpt2(ex) for ex in dataset['validation']]
print(f"Tamamlandı: {len(val_t5)} ornek")

print("\\nTest seti formatlaniyor...")
test_t5 = [format_for_t5(ex) for ex in dataset['test']]
test_gpt2 = [format_for_gpt2(ex) for ex in dataset['test']]
print(f"Tamamlandı: {len(test_t5)} ornek")

# Istatistikler
print("\\n" + "="*60)
print("KATEGORI DAGILIMI")
print("="*60)

from collections import Counter
categories = [item['category'] for item in train_t5]
category_counts = Counter(categories)

print("\\nTrain setindeki kategori dagilimi:")
for cat, count in category_counts.most_common():
    percentage = (count / len(categories)) * 100
    print(f"  {cat:15} -> {count:6,} ({percentage:5.1f}%)")

# Zorluk dagilimi
difficulties = [item['difficulty'] for item in train_t5]
difficulty_counts = Counter(difficulties)

print("\\nTrain setindeki zorluk dagilimi:")
for diff, count in difficulty_counts.most_common():
    percentage = (count / len(difficulties)) * 100
    print(f"  {diff:15} -> {count:6,} ({percentage:5.1f}%)")

# Kaydetme
print("\\n" + "="*60)
print("FORMATLANMIŞ VERİ KAYDEDİLİYOR")
print("="*60)

# JSON formatinda kaydet
print("\\nJSON dosyalari olusturuluyor...")

with open('train_t5_format.json', 'w', encoding='utf-8') as f:
    json.dump(train_t5, f, ensure_ascii=False, indent=2)
print("  train_t5_format.json kaydedildi")

with open('val_t5_format.json', 'w', encoding='utf-8') as f:
    json.dump(val_t5, f, ensure_ascii=False, indent=2)
print("  val_t5_format.json kaydedildi")

with open('test_t5_format.json', 'w', encoding='utf-8') as f:
    json.dump(test_t5, f, ensure_ascii=False, indent=2)
print("  test_t5_format.json kaydedildi")

with open('train_gpt2_format.json', 'w', encoding='utf-8') as f:
    json.dump(train_gpt2, f, ensure_ascii=False, indent=2)
print("  train_gpt2_format.json kaydedildi")

with open('val_gpt2_format.json', 'w', encoding='utf-8') as f:
    json.dump(val_gpt2, f, ensure_ascii=False, indent=2)
print("  val_gpt2_format.json kaydedildi")

with open('test_gpt2_format.json', 'w', encoding='utf-8') as f:
    json.dump(test_gpt2, f, ensure_ascii=False, indent=2)
print("  test_gpt2_format.json kaydedildi")

print("\\n" + "="*60)
print("STEP 4 - BOLUM 1 TAMAMLANDI")
print("="*60)
print("\\nFormatlanmiş dosyalar hazir!")
print("Sonraki: Test subset'leri olusturma")
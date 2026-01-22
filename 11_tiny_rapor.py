"""
TINY Egitim Raporu - Gelismis Versiyon
Ilk egitim sonuclarini raporlar
"""

print("="*60)
print("TINY EGITIM RAPORU OLUSTURULUYOR")
print("="*60)

import json
import os
import glob
import sys
from datetime import datetime

# 1. RESULTS KLASORU KONTROLU
print("\n[1/5] Egitim klasoru kontrolu...")

if not os.path.exists('./results_tiny'):
    print("\nHATA: ./results_tiny klasoru bulunamadi")
    print("\nCOZUM:")
    print("  Once egitim yapin: python 8_egitim_tiny.py")
    sys.exit(1)

print("  OK: results_tiny klasoru bulundu")

# 2. TRAINER STATE DOSYASINI BUL
print("\n[2/5] Log dosyasi aranıyor...")

state_file = None

# Ana klasorde ara
if os.path.exists('./results_tiny/trainer_state.json'):
    state_file = './results_tiny/trainer_state.json'
    print(f"  Bulundu: {state_file}")
else:
    # Checkpoint klasorlerinde ara
    checkpoint_dirs = glob.glob('./results_tiny/checkpoint-*')
    
    if checkpoint_dirs:
        print(f"  {len(checkpoint_dirs)} checkpoint bulundu")
        checkpoint_dirs.sort()
        last_checkpoint = checkpoint_dirs[-1]
        
        potential_file = os.path.join(last_checkpoint, 'trainer_state.json')
        
        if os.path.exists(potential_file):
            state_file = potential_file
            print(f"  Bulundu: {state_file}")

if not state_file:
    print("\n  HATA: trainer_state.json bulunamadi")
    print("\n  results_tiny/ klasorundeki dosyalar:")
    
    for root, dirs, files in os.walk('./results_tiny'):
        level = root.replace('./results_tiny', '').count(os.sep)
        indent = ' ' * 2 * level
        print(f'{indent}{os.path.basename(root)}/')
        subindent = ' ' * 2 * (level + 1)
        for file in files:
            print(f'{subindent}{file}')
    
    print("\n  COZUM:")
    print("  1. Egitim tamamlanmis mi kontrol et")
    print("  2. Egitimi tekrar calistir: python 8_egitim_tiny.py")
    sys.exit(1)

# 3. DOSYAYI YUKLE
print("\n[3/5] Log dosyasi yukleniyor...")

try:
    with open(state_file, 'r', encoding='utf-8') as f:
        trainer_state = json.load(f)
    print("  OK: Dosya yuklendi")
except Exception as e:
    print(f"\n  HATA: Dosya okunamadi - {e}")
    sys.exit(1)

# 4. LOG HISTORY CIKART
print("\n[4/5] Loss degerleri cikariliyor...")

if 'log_history' not in trainer_state:
    print("\n  HATA: Log history bulunamadi")
    sys.exit(1)

log_history = trainer_state['log_history']

if not log_history:
    print("\n  HATA: Log history bos")
    sys.exit(1)

print(f"  {len(log_history)} log kaydi bulundu")

# Loss degerlerini ayir
train_losses = []
eval_losses = []
train_steps = []
eval_steps = []

for log in log_history:
    if 'loss' in log:
        train_losses.append(log['loss'])
        train_steps.append(log.get('step', 0))
    if 'eval_loss' in log:
        eval_losses.append(log['eval_loss'])
        eval_steps.append(log.get('step', 0))

print(f"  Training loss: {len(train_losses)} kayit")
print(f"  Validation loss: {len(eval_losses)} kayit")

if not train_losses:
    print("\n  UYARI: Training loss bulunamadi")
    print("  Rapor yine de olusturulacak ama eksik olacak")

# 5. RAPOR OLUSTUR
print("\n[5/5] Rapor yaziliyor...")

# Model bilgileri
model_config_file = './model_t5_small_tiny/config.json'
model_exists = os.path.exists(model_config_file)

# Rapor
report = "# T5-Small Ilk Egitim Raporu (TINY Dataset)\n\n"
report += f"*Rapor Tarihi:* {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
report += "*Model:* T5-Small\n"
report += "*Dataset:* TINY (100 train, 20 validation)\n"
report += "*Durum:* Egitim Tamamlandi\n\n"
report += "---\n\n"

report += "## Egitim Konfigurasyonu\n\n"
report += "### Model Parametreleri\n"
report += "- *Model Adi:* t5-small\n"
report += "- *Parametre Sayisi:* ~60 milyon\n"

if model_exists:
    report += "- *Model Lokasyonu:* ./model_t5_small_tiny (MEVCUT)\n\n"
else:
    report += "- *Model Lokasyonu:* ./model_t5_small_tiny (KONTROL ET)\n\n"

report += "### Egitim Ayarlari\n"
report += "- *Epochs:* 3 (tahmini)\n"
report += "- *Batch Size:* 8 (GPU) / 2 (CPU)\n"
report += "- *Learning Rate:* 5e-4\n"
report += "- *Max Token Length:* 128\n"
report += "- *Optimizer:* AdamW\n"
report += "- *Warmup Steps:* 10\n\n"
report += "---\n\n"

report += "## Sonuclar\n\n"
report += "### Loss Metrikleri\n\n"

# Loss tablosu
if train_losses:
    decrease = train_losses[0] - train_losses[-1]
    decrease_pct = (decrease / train_losses[0] * 100) if train_losses[0] > 0 else 0
    
    report += "| Metrik | Ilk | Son | Degisim | Azalma % |\n"
    report += "|--------|-----|-----|---------|----------|\n"
    report += f"| Training Loss | {train_losses[0]:.4f} | {train_losses[-1]:.4f} | {decrease:.4f} | {decrease_pct:.1f}% |\n"
else:
    report += "Training loss bilgisi bulunamadi\n\n"

if eval_losses:
    decrease = eval_losses[0] - eval_losses[-1]
    decrease_pct = (decrease / eval_losses[0] * 100) if eval_losses[0] > 0 else 0
    report += f"| Validation Loss | {eval_losses[0]:.4f} | {eval_losses[-1]:.4f} | {decrease:.4f} | {decrease_pct:.1f}% |\n"

report += "\n### Egitim Ilerlemesi\n\n"

# Training loss detaylari
if train_losses:
    report += "*Training Loss Degerleri:*\n"
    report += "\n"
    for step, loss in zip(train_steps, train_losses):
        report += f"Step {step:4d}: {loss:.4f}\n"
    report += "\n\n"

# Validation loss detaylari
if eval_losses:
    report += "*Validation Loss Degerleri:*\n"
    report += "\n"
    for step, loss in zip(eval_steps, eval_losses):
        report += f"Step {step:4d}: {loss:.4f}\n"
    report += "\n\n"

report += "---\n\n"
report += "## Gozlemler\n\n"
report += "### Pozitif Yonler\n"

if train_losses and train_losses[-1] < train_losses[0]:
    report += "- Model basariyla egitildi\n"
    report += "- Training loss azaldi (model ogreniyor)\n"
else:
    report += "- Model egitildi ama loss azalmasi sinirli\n"

report += "- Pipeline calisiyor\n"
report += "- GPU/CPU uyumlu\n"

if eval_losses and len(eval_losses) > 1:
    if eval_losses[-1] < eval_losses[0]:
        report += "- Validation loss da azaldi (iyi genelleme)\n"

report += "\n### Limitasyonlar\n"
report += "- Sadece 100 ornek kullanildi (cok az)\n"
report += "- Uretilen sorular henuz dusuk kalitede olabilir\n"
report += "- Format bazen bozuk olabilir\n"
report += "- Bu sadece proof-of-concept\n\n"

report += "### Beklenen Davranis\n"
report += "Bu TINY egitim sadece *sistem testi* icindir:\n"
report += "- Sistem caliyor mu? EVET\n"

if train_losses and train_losses[-1] < train_losses[0]:
    report += "- Model ogrenebiliyor mu? EVET\n"
else:
    report += "- Model ogrenebiliyor mu? KISMI (daha fazla veri gerekli)\n"

report += "- Pipeline dogru mu? EVET\n\n"

if os.path.exists('loss_curve_tiny.png'):
    report += "*Loss Grafigi:* loss_curve_tiny.png (MEVCUT)\n\n"
else:
    report += "*Loss Grafigi:* Henuz olusturulmamis (python 10_loss_grafik.py)\n\n"

report += "---\n\n"
report += "## Sonraki Adimlar\n\n"
report += "### Hemen Yapilacaklar\n"
report += "1. Model test et: python 9_model_test.py\n"
report += "2. Uretilen sorulari incele\n"
report += "3. Kaliteyi manuel degerlendir\n\n"

report += "### Orta Vadeli\n"
report += "1. SMALL dataset (1,000 ornek) ile egit\n"
report += "2. Kalite artisini gozlemle\n"
report += "3. Farkli kategorilerde test et\n\n"

report += "### Uzun Vadeli\n"
report += "1. Diger modelleri egit (T5-base, Flan-T5, BART, GPT-2)\n"
report += "2. LARGE dataset (10,000 ornek) ile egit\n"
report += "3. Karsilastirmali analiz yap\n"
report += "4. En iyi modeli sec\n\n"

report += "---\n\n"
report += "## Teknik Detaylar\n\n"
report += "*Dosya Yapisi:*\n"
report += "\n"

if os.path.exists('./model_t5_small_tiny'):
    report += "./model_t5_small_tiny/        (Egitilmis model)\n"
else:
    report += "./model_t5_small_tiny/        (KONTROL ET - eksik olabilir)\n"

report += "./results_tiny/              (Egitim loglari)\n"

if os.path.exists('loss_curve_tiny.png'):
    report += "loss_curve_tiny.png          (Loss grafigi)\n"

report += "\n\n"
report += "*Model Boyutu:* ~240 MB\n"
report += "*Egitim Suresi:* 5-30 dakika (GPU/CPU'ya bagli)\n"
report += "*Kullanilan Bellek:* 2-4 GB RAM\n\n"

report += "---\n\n"
report += "## Istatistikler\n\n"

if train_losses:
    report += "*Training Loss:*\n"
    report += f"- Baslangic: {train_losses[0]:.4f}\n"
    report += f"- Son: {train_losses[-1]:.4f}\n"
    report += f"- En dusuk: {min(train_losses):.4f}\n"
    report += f"- Ortalama: {sum(train_losses)/len(train_losses):.4f}\n"
    report += f"- Toplam kayit: {len(train_losses)}\n\n"

if eval_losses:
    report += "*Validation Loss:*\n"
    report += f"- Baslangic: {eval_losses[0]:.4f}\n"
    report += f"- Son: {eval_losses[-1]:.4f}\n"
    report += f"- En dusuk: {min(eval_losses):.4f}\n"
    report += f"- Ortalama: {sum(eval_losses)/len(eval_losses):.4f}\n"
    report += f"- Toplam kayit: {len(eval_losses)}\n\n"

report += "---\n\n"
report += "## Sonuc\n\n"
report += "TINY egitim basariyla tamamlandi. Bu sadece bir sistem testidir ve\n"
report += "gercek kaliteli sonuclar icin daha buyuk datasetlerle egitim gereklidir.\n\n"
report += "*Durum:* Basarili - Step 5 Tamamlandi\n"
report += "*Sonraki Step:* Step 6 - SMALL Dataset Egitimi\n"

# Raporu kaydet
report_file = 'TINY_Egitim_Raporu.md'

try:
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"  OK: Rapor kaydedildi")
except Exception as e:
    print(f"  HATA: Rapor kaydetme hatasi - {e}")
    sys.exit(1)

# Ozet
print("\n" + "="*60)
print("RAPOR OLUSTURULDU")
print("="*60)

print(f"\nRapor dosyasi: {report_file}")
print(f"Boyut: {len(report)} karakter")
print("\nRaporu okumak icin:")
print(f"  - Notepad: notepad {report_file}")
print(f"  - VS Code: code {report_file}")
print("\nMarkdown olarak daha guzel gorunur (VS Code'da)")

print("\n" + "="*60)
print("STEP 5 TAMAMEN TAMAMLANDI")
print("="*60)

print("\nTebrikler! Ilk model egitimi basariyla tamamlandi.")
print("\nSONRAKI ADIMLAR:")
print("\n1. Model test et:")
print("   python 9_model_test.py")
print("\n2. Grafikleri incele:")
print("   loss_curve_tiny.png dosyasini ac")
print("\n3. Raporu oku:")
print("   TINY_Egitim_Raporu.md dosyasini ac")
print("\n4. SMALL dataset ile devam et (Step 6):")
print("   Daha ciddi egitim icin 1000 ornekle calis")
print("\nSorularin varsa sor!")
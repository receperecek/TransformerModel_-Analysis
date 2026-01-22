"""
Egitim Loss Grafigi - Gelismis Versiyon
Training ve validation loss'u gorsellestirir
"""

print("="*60)
print("LOSS GRAFIGI OLUSTURULUYOR")
print("="*60)

import json
import matplotlib.pyplot as plt
import os
import glob

# 1. RESULTS KLASORU KONTROLU
print("\n[1/4] Egitim klasoru kontrolu...")

if not os.path.exists('./results_tiny'):
    print("\nHATA: ./results_tiny klasoru bulunamadi")
    print("\nBu şu anlama gelir:")
    print("  - Egitim hic yapilmadi")
    print("  - Veya egitim bitmeden durduruldu")
    print("\nCOZUM:")
    print("  Once egitim yapin: python 8_egitim_tiny.py")
    import sys
    sys.exit(1)

print("  OK: results_tiny klasoru bulundu")

# 2. DOSYALARI BUL
print("\n[2/4] Log dosyalari aranıyor...")

# Tum olasi dosya isimlerini dene
possible_files = [
    './results_tiny/trainer_state.json',
    './results_tiny/checkpoint-*/trainer_state.json',
]

state_file = None

# Direkt dosya kontrolu
if os.path.exists('./results_tiny/trainer_state.json'):
    state_file = './results_tiny/trainer_state.json'
    print(f"  Bulundu: {state_file}")
else:
    # Checkpoint klasorlerinde ara
    checkpoint_dirs = glob.glob('./results_tiny/checkpoint-*')
    
    if checkpoint_dirs:
        print(f"  {len(checkpoint_dirs)} checkpoint klasoru bulundu")
        # En son checkpoint'i al
        checkpoint_dirs.sort()
        last_checkpoint = checkpoint_dirs[-1]
        
        state_file = os.path.join(last_checkpoint, 'trainer_state.json')
        
        if os.path.exists(state_file):
            print(f"  Bulundu: {state_file}")
        else:
            state_file = None

# Hala bulunamadiysa alternatif yontem
if not state_file:
    print("\n  UYARI: trainer_state.json bulunamadi")
    print("  Alternatif yontem deneniyor...")
    
    # Logging dosyalarini ara
    log_files = glob.glob('./results_tiny/*/events.out.tfevents.', recursive=True)
    
    if log_files:
        print(f"  {len(log_files)} tensorboard log dosyasi bulundu")
        print("  Ancak simdilik sadece trainer_state.json destekleniyor")
    
    # Results klasorundeki tum dosyalari listele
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
    print("  2. Egitim 'EGITIM TAMAMLANDI' mesaji verdi mi?")
    print("  3. Egitimi tekrar calistir: python 8_egitim_tiny.py")
    
    import sys
    sys.exit(1)

# 3. DOSYAYI YUKLE
print("\n[3/4] Log dosyasi yukleniyor...")

try:
    with open(state_file, 'r', encoding='utf-8') as f:
        trainer_state = json.load(f)
    print("  OK: Dosya yuklendi")
except Exception as e:
    print(f"\n  HATA: Dosya okunamadi - {e}")
    import sys
    sys.exit(1)

# Log history kontrolu
if 'log_history' not in trainer_state:
    print("\n  HATA: Log history bulunamadi")
    print("  Dosya bozuk olabilir")
    import sys
    sys.exit(1)

log_history = trainer_state['log_history']

if not log_history:
    print("\n  HATA: Log history bos")
    print("  Egitim hic log kaydetmemis")
    import sys
    sys.exit(1)

print(f"  {len(log_history)} log kaydi bulundu")

# 4. LOSS DEGERLERINI CIKART
print("\n[4/4] Loss degerleri cikariliyor...")

train_steps = []
train_losses = []
eval_steps = []
eval_losses = []

for log in log_history:
    if 'loss' in log and 'step' in log:
        train_steps.append(log['step'])
        train_losses.append(log['loss'])
    
    if 'eval_loss' in log and 'step' in log:
        eval_steps.append(log['step'])
        eval_losses.append(log['eval_loss'])

print(f"  Training loss kayitlari: {len(train_losses)}")
print(f"  Validation loss kayitlari: {len(eval_losses)}")

if not train_losses and not eval_losses:
    print("\n  HATA: Hic loss degeri bulunamadi")
    print("\n  Log history icerigi:")
    for i, log in enumerate(log_history[:5]):
        print(f"    Log {i}: {list(log.keys())}")
    import sys
    sys.exit(1)

# 5. GRAFIK OLUSTUR
print("\nGrafik olusturuluyor...")

fig, ax = plt.subplots(figsize=(12, 7))

# Training loss ciz
if train_losses:
    ax.plot(train_steps, train_losses, 
            'b-', 
            label='Training Loss', 
            linewidth=2,
            alpha=0.8)
    print(f"  Training loss grafige eklendi")

# Validation loss ciz
if eval_losses:
    ax.plot(eval_steps, eval_losses, 
            'r--', 
            label='Validation Loss', 
            linewidth=2.5,
            marker='o',
            markersize=8,
            alpha=0.9)
    print(f"  Validation loss grafige eklendi")

# Grafik ozellikleri
ax.set_xlabel('Training Steps', fontsize=13, fontweight='bold')
ax.set_ylabel('Loss', fontsize=13, fontweight='bold')
ax.set_title('T5-Small Training Progress (TINY Dataset)', 
             fontsize=15, 
             fontweight='bold',
             pad=20)
ax.legend(fontsize=11, loc='upper right')
ax.grid(True, alpha=0.3, linestyle='--')

# Y ekseni 0'dan baslasin
ax.set_ylim(bottom=0)

# X ekseni
if train_steps:
    ax.set_xlim(left=0, right=max(train_steps)*1.05)

# Grafigi kaydet
output_file = 'loss_curve_tiny.png'
plt.tight_layout()
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"\nGrafik kaydedildi: {output_file}")

# 6. ISTATISTIKLER
print("\n" + "="*60)
print("LOSS ISTATISTIKLERI")
print("="*60)

if train_losses:
    print(f"\nTraining Loss:")
    print(f"  Baslangic: {train_losses[0]:.4f}")
    print(f"  Son: {train_losses[-1]:.4f}")
    print(f"  Azalma: {train_losses[0] - train_losses[-1]:.4f}")
    
    if train_losses[0] > 0:
        decrease_pct = ((train_losses[0] - train_losses[-1]) / train_losses[0] * 100)
        print(f"  Yuzde azalma: {decrease_pct:.1f}%")
    
    print(f"  En dusuk: {min(train_losses):.4f}")
    print(f"  Ortalama: {sum(train_losses)/len(train_losses):.4f}")

if eval_losses:
    print(f"\nValidation Loss:")
    print(f"  Baslangic: {eval_losses[0]:.4f}")
    print(f"  Son: {eval_losses[-1]:.4f}")
    print(f"  En dusuk: {min(eval_losses):.4f}")
    print(f"  Ortalama: {sum(eval_losses)/len(eval_losses):.4f}")
    
    # Overfitting kontrolu
    if len(eval_losses) >= 3:
        son_3 = eval_losses[-3:]
        if son_3[-1] > son_3[0]:
            print(f"\n  UYARI: Son 3 adimda validation loss artiyor")
            print(f"         Overfitting baslayabilir")
        else:
            print(f"\n  OK: Model hala ogrenmeye devam ediyor")

# 7. DETAYLI LOG TABLOSU
print("\n" + "="*60)
print("DETAYLI EGITIM LOGLARI")
print("="*60)

print("\nStep | Train Loss | Eval Loss")
print("-" * 40)

# Her log'u goster
for log in log_history:
    step = log.get('step', '?')
    train_loss = log.get('loss', None)
    eval_loss = log.get('eval_loss', None)
    
    if train_loss is not None:
        print(f"{step:4} | {train_loss:10.4f} | {'-':10}")
    elif eval_loss is not None:
        print(f"{step:4} | {'-':10} | {eval_loss:10.4f}")

# 8. OZET
print("\n" + "="*60)
print("GRAFIK OLUSTURMA TAMAMLANDI")
print("="*60)

print(f"""
Grafik dosyasi: {output_file}
Grafigi gormek icin bu dosyayi acin

Log kaydi sayisi: {len(log_history)}
Training loss kaydi: {len(train_losses)}
Validation loss kaydi: {len(eval_losses)}

Sonraki adim:
  python 11_tiny_rapor.py
""")

print("="*60)
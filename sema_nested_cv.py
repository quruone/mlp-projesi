"""Nested CV akış şeması (rapor Şekil 1). Çalıştır: python sema_nested_cv.py  ->  figures/nested_cv_flow.png"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

os.makedirs("figures", exist_ok=True)
fig, ax = plt.subplots(figsize=(11, 9.5))
ax.set_xlim(0, 1.06)
ax.set_ylim(0, 1)
ax.axis("off")


def kutu(x, y, w, h, metin, renk, kesikli=False, kalin=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                facecolor=renk, edgecolor="#555555", linewidth=1.2 if kesikli else 0.8,
                                linestyle="--" if kesikli else "-"))
    if metin:
        ax.text(x, y, metin, ha="center", va="center", fontsize=9.5, fontweight="bold" if kalin else "normal")


def ok(x1, y1, x2, y2, etiket=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#444444", lw=1.1))
    if etiket:
        ax.text((x1 + x2) / 2 + 0.01, (y1 + y2) / 2, etiket, fontsize=8, color="#444444", va="center")


GRI, MAVI, TURUNCU, YESIL, KIRMIZI = "#eeeeee", "#dbe9fb", "#fde4d6", "#d7f3ea", "#fbdcdc"
kutu(0.40, 0.955, 0.52, 0.06, "Ham veri: bank-additional.csv (4.119 gözlem, duration çıkarıldı)", GRI, kalin=True)
kutu(0.30, 0.845, 0.44, 0.07, "Geliştirme kümesi (%80, 3.295)\nEDA, nested CV, nihai seçim ve eğitim", MAVI)
kutu(0.82, 0.845, 0.30, 0.07, "Bağımsız test (%20, 824)\nkilitli; yalnızca en sonda bir kez", KIRMIZI)
ok(0.33, 0.925, 0.30, 0.882, "stratified bölme")
ok(0.56, 0.925, 0.80, 0.882)

kutu(0.30, 0.735, 0.44, 0.065, "Dış CV: StratifiedKFold (3 kat)\nher kat bir kez dış değerlendirme olur", MAVI)
ok(0.30, 0.808, 0.30, 0.769)
kutu(0.30, 0.635, 0.30, 0.05, "Dış eğitim (2/3)", MAVI)
ok(0.30, 0.702, 0.30, 0.662)
kutu(0.82, 0.635, 0.30, 0.05, "Dış değerlendirme (1/3)", TURUNCU)
ok(0.52, 0.735, 0.82, 0.662)

kutu(0.30, 0.44, 0.56, 0.30, "", "#fafafa", kesikli=True)
ax.text(0.03, 0.575, "İç CV: StratifiedKFold (3 kat), iki arama AYNI iç katları kullanır", fontsize=9, fontweight="bold")
kutu(0.17, 0.51, 0.22, 0.06, "Manuel arama\nM1–M6", YESIL)
kutu(0.43, 0.51, 0.22, 0.06, "Otomatik arama\nR1–R6 (Random Search)", YESIL)
ax.text(0.30, 0.43, "Her iç katta, her aday için:\n"
        "iç eğitim → fit %85 (ön işleme fit + MLP ağırlıkları)\n"
        "               + izleme %15 (erken durdurma, LR scheduler: BCE)\n"
        "iç doğrulama → AP (aday seçme metriği)", ha="center", va="center", fontsize=8.6)
ax.text(0.30, 0.345, "3 dış × 3 iç kat × 12 aday = 108 eğitim", ha="center", fontsize=8.6, style="italic")
ok(0.30, 0.61, 0.30, 0.592)

kutu(0.30, 0.225, 0.52, 0.07, "Her aramadan iç CV ortalama AP'si en yüksek aday\n→ dış eğitimin tamamında yeniden eğitim", MAVI)
ok(0.30, 0.29, 0.30, 0.262)
kutu(0.82, 0.38, 0.30, 0.13, "Dış değerlendirmede bir kez ölçüm\nAP, ROC-AUC, F1, Sensitivity,\nSpecificity, Balanced Acc.\n+ Dummy ve Logistic Regression\n(aynı dış katlar)", TURUNCU)
ok(0.82, 0.61, 0.82, 0.447)
ok(0.56, 0.225, 0.67, 0.33)
ax.text(0.82, 0.29, "→ yöntem başına ortalama ± SD (n = 3)", ha="center", fontsize=8.6)

kutu(0.30, 0.085, 0.56, 0.10, "Nested CV bittikten sonra: tüm geliştirme kümesinde iç CV\n(12 aday × 3 kat) → nihai konfigürasyon → 3 seed ile eğitim\n→ etiketsiz test tahminleri kilitlenir (ayrı GitHub commit)", MAVI)
ok(0.30, 0.19, 0.30, 0.136)
kutu(0.82, 0.085, 0.30, 0.10, "Test metrikleri, bootstrap %95 GA,\nkarışıklık matrisi, ROC/PR\n(commit'ten sonra, bir kez)", KIRMIZI)
ok(0.58, 0.085, 0.67, 0.085)
ax.plot([0.97, 1.01, 1.01], [0.845, 0.845, 0.085], color="#a33", lw=1.1)
ok(1.01, 0.085, 0.975, 0.085)
ax.text(1.022, 0.50, "test en sona kadar kullanılmaz", fontsize=8, color="#a33", ha="left", va="center", rotation=90)

plt.savefig("figures/nested_cv_flow.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: figures/nested_cv_flow.png")

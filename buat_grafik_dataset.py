
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import DATASET_DIR, REPORT_DIR, VALID_EXT

# Menghitung jumlah gambar di setiap folder kelas
kelas = sorted(
    folder for folder in DATASET_DIR.iterdir()
    if folder.is_dir() and folder.name != "Bukan_TOGA"
)

nama_kelas = []
jumlah_citra = []

for folder in kelas:
    jumlah = sum(
        1 for file in folder.rglob("*")
        if file.is_file() and file.suffix.lower() in VALID_EXT
    )
    nama_kelas.append(folder.name)
    jumlah_citra.append(jumlah)

# Membuat folder laporan jika belum tersedia
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Membuat grafik
plt.figure(figsize=(10, 6))
bars = plt.bar(nama_kelas, jumlah_citra)

plt.title("Grafik Jumlah Citra per Kelas Tanaman TOGA")
plt.xlabel("Kelas Tanaman")
plt.ylabel("Jumlah Citra")
plt.xticks(rotation=15)
plt.grid(axis="y", linestyle="--", alpha=0.4)

# Menampilkan angka di atas setiap batang
for bar, jumlah in zip(bars, jumlah_citra):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        str(jumlah),
        ha="center",
        va="bottom"
    )

plt.tight_layout()

output = REPORT_DIR / "grafik_jumlah_citra_per_kelas.png"
plt.savefig(output, dpi=300, bbox_inches="tight")
plt.close()

print("\nJumlah citra per kelas:")
for nama, jumlah in zip(nama_kelas, jumlah_citra):
    print(f"{nama}: {jumlah} citra")

print(f"\nGrafik berhasil disimpan di:\n{output}")

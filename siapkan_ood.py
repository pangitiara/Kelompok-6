"""Menyalin foto acak dari dataset lain ke dataset_ood/ (objek di luar 5 kelas TOGA).

Cara pakai:
 1. Ubah dua jalur di bagian PENGATURAN (hasil ekstrak zip yang sudah kamu unduh).
 2. Simpan file ini di C:\\toga-app\\ lalu jalankan:  python siapkan_ood.py
Hasil: dataset_ood/ berisi 220 foto IHLD (5 spesies x 44) + 30 foto Daun Teh = 250 foto.
Sisa 50 foto = foto objek umum buatan sendiri (tangan, meja, buku, dll.) yang kamu masukkan manual.
"""
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

# ===================== PENGATURAN =====================
IHLD_DIR = Path(r"C:\Users\User\Downloads\Indonesian Herb Leaf Dataset 3500")   
HERBAL_CNN_DIR = Path(r"C:\Users\User\Downloads\Dataset Daun Herbal CNN")        
OUT_DIR = Path("dataset_ood")
SEED = 42
# (folder sumber, kata kunci nama folder, jumlah foto)
PLAN = [
    (IHLD_DIR, ("blimbing", "belimbing"), 44),
    (IHLD_DIR, ("nangka",), 44),
    (IHLD_DIR, ("pandan",), 44),
    (IHLD_DIR, ("pepaya",), 44),
    (IHLD_DIR, ("seledri",), 44),
    (HERBAL_CNN_DIR, ("teh", "tea"), 30),
]
# =======================================================

TOGA_KEYS = ("jambu", "jeruk", "kemangi", "lidah", "sirih")   # kelas TOGA: TIDAK BOLEH diambil
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def find_class_dir(root, keys):
    """Cari folder (nama memuat kata kunci) lalu kumpulkan gambar di dalamnya, termasuk subfolder."""
    cands = []
    for d in [root, *root.rglob("*")]:
        if not d.is_dir():
            continue
        name = d.name.lower()
        if any(t in name for t in TOGA_KEYS) or not any(k in name for k in keys):
            continue
        cands.append(d)
    # buang folder yang berada di dalam folder cocok lain (mis. 'Daun Teh\\Daun Teh')
    tops = [d for d in cands if not any(o != d and o in d.parents for o in cands)]
    hits = []
    for d in tops:
        files = [f for f in d.rglob("*") if f.is_file()]
        imgs = [f for f in files if f.suffix.lower() in EXT]
        hits.append((d, imgs, Counter(f.suffix.lower() or "(tanpa ekstensi)" for f in files)))
    return hits


def main():
    rng = random.Random(SEED)
    OUT_DIR.mkdir(exist_ok=True)
    total, problems = 0, []
    for root, keys, n in PLAN:
        if not root.exists():
            problems.append(f"Jalur tidak ditemukan: {root}")
            continue
        hits = find_class_dir(root, keys)
        if len(hits) != 1:
            problems.append(f"Kata kunci {keys} di {root.name}: ditemukan {len(hits)} folder (harus tepat 1). "
                            f"Folder yang cocok: {[str(h[0]) for h in hits]}")
            continue
        folder, imgs, exts = hits[0]
        if len(imgs) < n:
            problems.append(f"Folder {folder} berisi {len(imgs)} gambar yang dikenali (butuh {n}). "
                            f"Isi folder menurut ekstensi: {dict(exts)}")
            continue
        for f in rng.sample(imgs, n):
            shutil.copy2(f, OUT_DIR / f"{folder.name.replace(' ', '_')}_{f.name}")
        total += n
        print(f"OK  {folder.name:<22} -> {n} foto (dari {len(imgs)})")
    print(f"\nTotal disalin: {total} foto ke {OUT_DIR.resolve()}")
    if problems:
        print("\nMASALAH (perbaiki lalu jalankan ulang):")
        print("\n".join(" - " + p for p in problems))
        sys.exit(1)


if __name__ == "__main__":
    main()
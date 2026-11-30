#!/usr/bin/env bash
# SignBridge-XMF — tambah dataset alfabet Mendeley ke pipeline (jalankan di laptop, dari folder repo).
#
#   bash scripts/xmf_alphabet_ext.sh
#
# Langkah: ekstrak ZIP dari ~/Downloads -> ingest (manifest gabungan) -> preprocess alfabet (MediaPipe)
#          -> xmf_alphabet_v2.zip -> salin ke Google Drive/SignBridge untuk training di Colab
#          (notebooks/xmf_colab_alphabet_v2.ipynb).
# Aman diulang: ZIP yang sudah diekstrak dan sampel yang sudah diproses dilewati.
set -euo pipefail
cd "$(dirname "$0")/.."

DL="${DL:-$HOME/Downloads}"
EXT=data/raw/alphabet_ext
WORKERS="${WORKERS:-4}"
MAX_PER_LETTER="${MAX_PER_LETTER:-400}"
mkdir -p "$EXT"

extract() {   # extract <nama zip> <nama sumber>
  local zip="$DL/$1" dst="$EXT/$2"
  if [ -d "$dst" ] && [ -n "$(ls -A "$dst" 2>/dev/null)" ]; then
    echo "==> $2: sudah diekstrak, lewati"
  elif [ -f "$zip" ]; then
    echo "==> ekstrak $1 -> $dst"
    mkdir -p "$dst"
    unzip -q -o "$zip" -d "$dst" -x "__MACOSX/*" "*/Video/*"
    # ZIP berisi satu ZIP lagi (mis. dataset Wiryawan) -> ekstrak juga
    find "$dst" -name "*.zip" -print0 | while IFS= read -r -d '' inner; do
      unzip -q -o "$inner" -d "$(dirname "$inner")" -x "__MACOSX/*" && rm -f "$inner"
    done
  else
    echo "==> $2: $zip tidak ditemukan, lewati"
  fi
}

extract "A Multimodal BISINDO Corpus Annotated Images and V.zip" mbc
extract "BISINDO DATASET.zip" bisindo_dataset
extract "BISINDO SIGN LANGUAGE RECOGNITION.zip" wiryawan

echo "==> jumlah gambar per sumber:"
for d in "$EXT"/*/; do
  printf "   %-18s %s\n" "$(basename "$d")" "$(find "$d" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l | tr -d ' ')"
done

echo "==> ingest (maks $MAX_PER_LETTER gambar/huruf/sumber)"
python -m signbridge.xmf.ingest --ext-max-per-letter "$MAX_PER_LETTER"

if [ ! -f data/xmf/bank/alphabet_audio.npz ]; then
  echo "==> bank audio alfabet belum ada, buat dulu"
  python -m signbridge.xmf.audio_bank --task alphabet --tts edge,gtts
fi

echo "==> preprocess alfabet ($WORKERS worker; foto Kawan Tuli yang sudah diproses dilewati)"
caffeinate -i python -m signbridge.xmf.preprocess --task alphabet --workers "$WORKERS"

echo "==> kemas xmf_alphabet_v2.zip"
OUT="$DL/xmf_alphabet_v2.zip"
rm -f "$OUT"
( cd data/xmf && zip -q -r "$OUT" processed/alphabet processed/alphabet_processed.csv bank/alphabet_audio.npz )
ls -lh "$OUT"

GD="$(ls -d "$HOME"/Library/CloudStorage/GoogleDrive-*/"My Drive"/SignBridge 2>/dev/null | head -1 || true)"
[ -z "$GD" ] && GD="$(ls -d "$HOME"/Library/CloudStorage/GoogleDrive-*/"Drive Saya"/SignBridge 2>/dev/null | head -1 || true)"
if [ -n "$GD" ]; then
  cp "$OUT" "$GD/" && echo "==> disalin ke Drive: $GD/xmf_alphabet_v2.zip (tunggu ikon Drive selesai upload)"
else
  echo "==> folder Drive SignBridge tidak ketemu; upload $OUT manual ke Drive folder SignBridge/"
fi
echo "Selesai. Lanjut di Colab: notebooks/xmf_colab_alphabet_v2.ipynb"

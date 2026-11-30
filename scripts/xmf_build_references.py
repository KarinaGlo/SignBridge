"""
Bangun peraga isyarat dari DATA ASLI (bukan kerangka sintetis) untuk web.

    python scripts/xmf_build_references.py            # -> web/model/reference_signs.json

Sumber:
  * 32 kata  : klip WL-BISINDO hasil preprocess (pose [64, 86, 3], ternormalisasi bahu)
  * 26 huruf : foto alfabet Kawan Tuli yang tervalidasi komunitas (tangan [86, 3], relatif pergelangan)

Per kelas dipilih MEDOID, yaitu sampel yang rata-rata paling mirip dengan sampel lain di kelas yang sama.
Jadi yang tampil di Panduan Bahasa adalah peragaan asli yang paling khas, bukan rata-rata yang kabur
dan bukan animasi buatan.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from signbridge.xmf.data import row_source  # noqa: E402

PROC = ROOT / "data/xmf/processed"
# Bahu di kanvas web (sama dengan kerangka sintetis lama di web/js/vision.js): pusat (0.50, 0.44), lebar 0.24
CENTER = np.array([0.50, 0.44], np.float32)
SHOULDER_W = 0.24
L_HAND, R_HAND = slice(9, 30), slice(30, 51)


def medoid(stack: np.ndarray, max_n: int = 60, seed: int = 0) -> int:
    """stack [N, D] -> indeks sampel dengan jarak rata-rata terkecil ke sampel lain."""
    n = len(stack)
    if n <= 2:
        return 0
    idx = np.arange(n)
    if n > max_n:
        idx = np.random.default_rng(seed).choice(n, max_n, replace=False)
    sub = stack[idx].astype(np.float32)
    d = np.sqrt(((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1))
    return int(idx[d.mean(1).argmin()])


def resample(seq: np.ndarray, n: int) -> np.ndarray:
    t = np.linspace(0, len(seq) - 1, n).round().astype(int)
    return seq[t]


def gloss_refs(frames_out: int) -> Dict[str, Dict]:
    rows = [r for r in csv.DictReader(open(PROC / "gloss_processed.csv")) if r.get("has_video") == "1"]
    by: Dict[str, List[Dict]] = {}
    for r in rows:
        by.setdefault(r["class_name"], []).append(r)
    out = {}
    for name, rs in sorted(by.items()):
        poses = []
        for r in rs:
            with np.load(ROOT / r["npz_path"]) as z:
                poses.append(z["pose"].astype(np.float32))           # [64, 86, 3]
        P = np.stack(poses)
        feat = P[:, :, :51, :2].reshape(len(P), -1)                    # badan + 2 tangan
        k = medoid(feat)
        seq = resample(P[k], frames_out)[:, :, :2]                     # [T, 86, 2]
        missing = np.abs(seq).sum(-1) < 1e-6
        xy = CENTER + seq * SHOULDER_W
        xy[missing] = 0.0                                              # titik hilang tetap 0 (tidak digambar)
        out[name] = {"frames": np.round(xy, 3).tolist(), "sample_id": rs[k]["sample_id"],
                     "signer": rs[k].get("signer", ""), "n_candidates": len(rs)}
    return out


def alphabet_refs() -> Dict[str, Dict]:
    rows = [r for r in csv.DictReader(open(PROC / "alphabet_processed.csv"))
            if r.get("has_video") == "1" and row_source(r) == "kawantuli"]
    by: Dict[str, List[Dict]] = {}
    for r in rows:
        by.setdefault(r["class_name"], []).append(r)
    out = {}
    for letter, rs in sorted(by.items()):
        hands, slots, kept = [], [], []
        for r in rs:
            with np.load(ROOT / r["npz_path"]) as z:
                p = z["pose"].astype(np.float32)[0]                    # [86, 3]
            if np.abs(p[R_HAND]).sum() > 1e-6:
                hands.append(p[R_HAND, :2]); slots.append("right"); kept.append(r)
            elif np.abs(p[L_HAND]).sum() > 1e-6:
                hands.append(p[L_HAND, :2]); slots.append("left"); kept.append(r)
        if not hands:
            continue
        H = np.stack(hands)                                            # [N, 21, 2], satuan = ukuran telapak
        k = medoid(H.reshape(len(H), -1))
        out[letter] = {"hand": np.round(H[k], 3).tolist(), "slot": slots[k],
                       "sample_id": kept[k]["sample_id"],
                       "n_candidates": len(H)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "web/model/reference_signs.json")
    ap.add_argument("--frames", type=int, default=32)
    a = ap.parse_args(argv)
    data = {
        "version": 1,
        "note": "Peraga dari data asli: medoid per kelas. Kata = WL-BISINDO; huruf = foto Kawan Tuli tervalidasi.",
        "canvas": {"shoulder_center": CENTER.tolist(), "shoulder_width": SHOULDER_W},
        "gloss": gloss_refs(a.frames) if (PROC / "gloss_processed.csv").exists() else {},
        "alphabet": alphabet_refs() if (PROC / "alphabet_processed.csv").exists() else {},
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(data, separators=(",", ":")))
    print(f"[refs] {len(data['gloss'])} kata, {len(data['alphabet'])} huruf -> {a.out} "
          f"({a.out.stat().st_size / 1024:.0f} KB)")
    missing_l = sorted(set(chr(65 + i) for i in range(26)) - set(data["alphabet"]))
    if missing_l:
        print(f"[refs] huruf tanpa foto Kawan Tuli bertangan terdeteksi (pakai kerangka lama): {missing_l}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

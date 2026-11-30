"""
signbridge/xmf/ingest.py — TAHAP 2 (INGESTION): satukan sumber mentah menjadi SATU manifest per tugas.

Struktur sumber (salinan folder Google Drive "WL-BISINDO"):
    <drive_root>/video/signer{S}_label{L}_sample{N}.mp4          (1.600 klip WL-BISINDO)
    <drive_root>/citra/<nama_folder>/signer{S}_label{L}_sample{N}_f{00..15}.jpg
                                                                  (16 frame DARI KLIP YANG SAMA)
    <drive_root>/alfabet/<A..Z>/<huruf>_<latar>_<merek>_<tipe>.jpg (foto huruf, tervalidasi Kawan Tuli)
    [opsional] data/raw/audio/<KONSEP>/*.wav                       (rekaman suara relawan)
    [opsional] data/raw/alphabet_ext/<sumber>/**/<A..Z>/*.jpg      (dataset alfabet publik, mis. Mendeley)

Keluaran (data/xmf/ingest/):
    gloss_manifest.csv     1 baris = 1 klip; kolom video_path + daftar 16 path citra (berpasangan)
    alphabet_manifest.csv  1 baris = 1 foto huruf
    ingest_report.json     cakupan data, ketidakcocokan nama folder, klip tanpa citra, dll.

Label SELALU dari nama file (lihat catatan di config.py). Mendukung "cicil": jalankan ulang kapan saja
setelah upload bertambah; klip yang citranya belum lengkap ditandai `image_source=video_fallback`.

Contoh:
    python -m signbridge.xmf.ingest --drive-root data/raw/wlbisindo_drive
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from signbridge.xmf.config import GLOSSES, LETTERS, parse_alphabet_name, parse_wlb_name

ROOT = Path(__file__).resolve().parents[2]
VIDEO_EXT = {".mp4", ".mov", ".webm", ".avi", ".mkv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXPECTED_CITRA_PER_CLIP = 16

GLOSS_COLUMNS = [
    "sample_id", "task", "signer", "label", "gloss", "sample",
    "video_path", "citra_paths", "n_citra", "image_source",
    "split_sd", "split_si", "split_final",
]
ALPHA_COLUMNS = ["sample_id", "task", "label", "letter", "source", "group", "image_path",
                 "split", "split_xsrc", "split_final"]
DEFAULT_XSRC_TEST = "bisindo_dataset"     # Mendeley "BISINDO DATASET" (Arya Raden): orang & kamera berbeda


def find_subdir(root: Path, name: str) -> Path:
    """Cari subfolder tanpa peduli spasi/kapitalisasi (folder Drive tim bernama 'citra ' dengan spasi di akhir)."""
    exact = root / name
    if exact.is_dir():
        return exact
    if root.is_dir():
        for p in root.iterdir():
            if p.is_dir() and p.name.strip().lower() == name.lower():
                return p
    return exact


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p.resolve())


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
def _load_repo_sd_split() -> Dict[str, str]:
    """Pakai split signer-dependent lama (data/manifest_wl_bisindo.csv) agar sebanding dengan M0."""
    path = ROOT / "data" / "manifest_wl_bisindo.csv"
    out: Dict[str, str] = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = parse_wlb_name(row.get("video_id", ""))
                if key and row.get("split_sd"):
                    out[key.clip_id] = row["split_sd"].strip()
    return out


def split_sd_rule(sample: int) -> str:
    return "test" if sample in (9, 10) else ("val" if sample == 8 else "train")


def split_si(signer: int, sample: int, test_signer: int) -> str:
    """Signer-independent: 1 penanda disimpan untuk test; val = sampel 9-10 penanda lain."""
    if signer == test_signer:
        return "test"
    return "val" if sample in (9, 10) else "train"


def split_final(sample: int) -> str:
    """Model deploy: semua penanda dipakai, sisakan sampel 10 sebagai val untuk early-stopping."""
    return "val" if sample == 10 else "train"


def _group_bucket(group: str) -> int:
    return int(hashlib.sha1(group.encode("utf-8")).hexdigest(), 16) % 100


# ---------------------------------------------------------------------------
# Gloss (video + citra)
# ---------------------------------------------------------------------------
def ingest_gloss(drive_root: Path, test_signer: int) -> Dict:
    video_dir, citra_dir = find_subdir(drive_root, "video"), find_subdir(drive_root, "citra")
    videos: Dict[str, Path] = {}
    for p in sorted(video_dir.rglob("*")) if video_dir.exists() else []:
        if p.suffix.lower() in VIDEO_EXT:
            k = parse_wlb_name(p.name)
            if k:
                videos[k.clip_id] = p

    citra: Dict[str, Dict[int, Path]] = defaultdict(dict)
    folder_vs_label = Counter()
    for p in sorted(citra_dir.rglob("*")) if citra_dir.exists() else []:
        if p.suffix.lower() not in IMAGE_EXT:
            continue
        k = parse_wlb_name(p.name)
        if not k or k.frame is None:
            continue
        citra[k.clip_id][k.frame] = p
        folder_vs_label[(p.parent.name, k.gloss)] += 1

    keys = {}
    for cid in set(videos) | set(citra):
        keys[cid] = parse_wlb_name(cid)

    repo_sd = _load_repo_sd_split()
    rows: List[Dict] = []
    for cid in sorted(keys, key=lambda c: (keys[c].label, keys[c].signer, keys[c].sample)):
        k = keys[cid]
        frames = citra.get(cid, {})
        ordered = [frames[i] for i in sorted(frames)]
        has_video = cid in videos
        if len(ordered) >= EXPECTED_CITRA_PER_CLIP:
            src = "citra"
        elif has_video:
            src = "video_fallback"   # upload citra belum lengkap -> frame diambil dari mp4 yang sama
        else:
            src = "citra_partial"
        if not has_video and not ordered:
            continue
        rows.append({
            "sample_id": cid, "task": "gloss", "signer": k.signer, "label": k.label, "gloss": k.gloss,
            "sample": k.sample,
            "video_path": _rel(videos[cid]) if has_video else "",
            "citra_paths": ";".join(_rel(p) for p in ordered),
            "n_citra": len(ordered), "image_source": src,
            "split_sd": repo_sd.get(cid, split_sd_rule(k.sample)),
            "split_si": split_si(k.signer, k.sample, test_signer),
            "split_final": split_final(k.sample),
        })

    mismatch = sorted(
        {f"{folder} -> {gloss}" for (folder, gloss), n in folder_vs_label.items()
         if folder.replace("_", "").upper() != gloss.replace("_", "")}
    )
    return {
        "rows": rows,
        "report": {
            "videos_found": len(videos),
            "clips_with_citra": sum(1 for r in rows if r["n_citra"] > 0),
            "clips_with_full_citra": sum(1 for r in rows if r["n_citra"] >= EXPECTED_CITRA_PER_CLIP),
            "citra_images_found": sum(len(v) for v in citra.values()),
            "clips_missing_video": sum(1 for r in rows if not r["video_path"]),
            "image_source": dict(Counter(r["image_source"] for r in rows)),
            "per_signer": dict(sorted(Counter(f"signer{r['signer']}" for r in rows).items())),
            "per_gloss": {g: sum(1 for r in rows if r["gloss"] == g) for g in GLOSSES},
            "citra_dir": str(citra_dir),
            "citra_folder_name_mismatch": mismatch,
            "note": "Label diambil dari nama file (labelN). Nama folder citra diabaikan.",
        },
    }


# ---------------------------------------------------------------------------
# Alfabet (foto)
# ---------------------------------------------------------------------------
def ingest_alphabet(drive_root: Path) -> Dict:
    adir = find_subdir(drive_root, "alfabet")
    rows: List[Dict] = []
    for p in sorted(adir.rglob("*")) if adir.exists() else []:
        if p.suffix.lower() not in IMAGE_EXT:
            continue
        parsed = parse_alphabet_name(p.name, p.parent.name)
        if not parsed:
            continue
        letter, group = parsed
        b = _group_bucket(group)
        rows.append({
            "sample_id": f"{letter}/{p.stem}", "task": "alphabet", "label": LETTERS.index(letter),
            "letter": letter, "source": "kawantuli", "group": group, "image_path": _rel(p),
            "split": "train" if b < 70 else ("val" if b < 85 else "test"),
            "split_final": "val" if b >= 92 else "train",
        })
        rows[-1]["split_xsrc"] = rows[-1]["split"]
    return {
        "rows": rows,
        "report": {
            "images_found": len(rows),
            "groups": len({r["group"] for r in rows}),
            "per_letter": {L: sum(1 for r in rows if r["letter"] == L) for L in LETTERS},
            "per_split": dict(Counter(r["split"] for r in rows)),
            "note": "Split berbasis grup perangkat/kontributor agar foto sumber yang sama tidak bocor ke test.",
        },
    }


# ---------------------------------------------------------------------------
# Alfabet eksternal (dataset publik) — adapter generik "<sumber>/**/<HURUF>/*.jpg"
# ---------------------------------------------------------------------------
_RF_SUFFIX = re.compile(r"_(jpg|jpeg|png)\.rf\.[0-9a-f]+$", re.I)   # ekspor Roboflow: <asli>_jpg.rf.<hash>
_TAG = re.compile(r"_([A-Za-z]{2,4})$")                              # mis. E_0102_AR -> pemeragaan "AR"


def source_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "ext"


def parse_external_name(stem: str) -> Tuple[str, str, Optional[int]]:
    """
    -> (kunci_dasar, tag, nomor). Kunci dasar menyatukan semua turunan Roboflow dari foto/frame yang sama
    supaya tidak terpecah ke train & test.
        frame_1151_jpg.rf.4726e5…   -> ("frame_1151", "", 1151)
        E_0102_AR                   -> ("E_0102_AR", "AR", 102)
        frame_2023-2-_jpg.rf.1653…  -> ("frame_2023-2-", "", 2023)
    """
    base = _RF_SUFFIX.sub("", stem)
    m = _TAG.search(base)
    tag = m.group(1).upper() if m and not m.group(1).isdigit() and m.group(1).lower() not in ("jpg", "png") else ""
    nums = re.findall(r"\d+", base)
    num = int(nums[0]) if nums else None
    return base, tag, num


def _official_split(parts: List[str]) -> str:
    low = [x.lower() for x in parts]
    if "test" in low or "testing" in low:
        return "test"
    if "val" in low or "valid" in low or "validation" in low:
        return "val"
    if "train" in low or "training" in low:
        return "train"
    return ""


def ingest_alphabet_external(ext_root: Path, max_per_letter: int = 400, block: int = 0,
                             xsrc_test: str = DEFAULT_XSRC_TEST) -> Dict:
    """
    Tiap subfolder langsung di bawah `ext_root` = satu SUMBER. Label = nama folder huruf terdekat.

    Kebocoran dicegah lewat GRUP: frame video yang berurutan (nomor frame // blok) dan semua turunan Roboflow
    dari gambar yang sama selalu satu grup, jadi tidak bisa ada di train dan test sekaligus.

    Kolom split:
      split       : pakai split resmi sumber (folder Train/Test) bila ada; selain itu 80/10/10 per grup.
      split_xsrc  : protokol LINTAS SUMBER (dipakai `--protocol si` untuk alfabet). Sumber `xsrc_test`
                    seluruhnya jadi test (orang & kamera yang tidak pernah dilihat), sumber lain train/val.
      split_final : model deploy; semua dipakai, ~8% grup jadi val untuk early stopping.
    `max_per_letter` membatasi jumlah per huruf per sumber (diambil merata antar-grup) karena frame video
    berurutan sangat mirip satu sama lain dan hanya memperlambat preprocessing.
    """
    rows: List[Dict] = []
    report: Dict = {"sources": {}}
    if not ext_root.exists():
        return {"rows": rows, "report": report}
    for src_dir in sorted(d for d in ext_root.iterdir() if d.is_dir() and not d.name.startswith((".", "__"))):
        src = source_slug(src_dir.name)
        by_letter: Dict[str, Dict[str, List[Dict]]] = defaultdict(lambda: defaultdict(list))
        n_seen = 0
        for p in sorted(src_dir.rglob("*")):
            if p.suffix.lower() not in IMAGE_EXT or "__MACOSX" in p.parts or p.name.startswith("."):
                continue
            rel_parts = list(p.relative_to(src_dir).parts[:-1])
            letter = next((x.strip().upper() for x in reversed(rel_parts) if x.strip().upper() in LETTERS), "")
            if not letter:
                continue
            n_seen += 1
            base, tag, num = parse_external_name(p.stem)
            off = _official_split(rel_parts)
            # frame video (nama "frame_") -> blok 150 frame (~5 dtk); foto bernomor -> blok 20
            blk = block or (150 if base.lower().startswith("frame") else 20)
            gkey = f"{src}:{letter}:{tag}:{off}:" + (str(num // blk) if num is not None else base)
            by_letter[letter][gkey].append({"path": p, "base": base, "tag": tag, "official": off})

        kept = 0
        per_split: Counter = Counter()
        for letter, groups in sorted(by_letter.items()):
            # ambil merata antar-grup sampai batas per huruf; satu kunci dasar Roboflow cukup diwakili sekali
            queues = []
            for gkey in sorted(groups, key=lambda g: _group_bucket(g)):
                seen_base, uniq = set(), []
                for it in groups[gkey]:
                    if it["base"] not in seen_base:
                        seen_base.add(it["base"])
                        uniq.append(it)
                queues.append((gkey, uniq))
            picked: List[Tuple[str, Dict]] = []
            i = 0
            while len(picked) < max_per_letter and any(i < len(q) for _, q in queues):
                for gkey, q in queues:
                    if i < len(q) and len(picked) < max_per_letter:
                        picked.append((gkey, q[i]))
                i += 1
            for gkey, it in picked:
                b = _group_bucket(gkey)
                if it["official"]:
                    sp = it["official"]
                    if sp == "train" and b >= 90:
                        sp = "val"
                else:
                    sp = "train" if b < 80 else ("val" if b < 90 else "test")
                xs = "test" if src == xsrc_test else ("val" if sp == "test" else sp)
                rows.append({
                    "sample_id": f"{letter}/{src}__{it['path'].stem}", "task": "alphabet",
                    "label": LETTERS.index(letter), "letter": letter, "source": src, "group": gkey,
                    "image_path": _rel(it["path"]), "split": sp, "split_xsrc": xs,
                    "split_final": "val" if b >= 92 else "train",
                })
                per_split[sp] += 1
                kept += 1
        report["sources"][src] = {
            "folder": str(src_dir), "images_seen": n_seen, "images_kept": kept,
            "letters": len(by_letter), "groups": sum(len(g) for g in by_letter.values()),
            "per_split": dict(per_split), "xsrc_role": "test" if src == xsrc_test else "train/val",
        }
    return {"rows": rows, "report": report}


def _write(path: Path, rows: List[Dict], cols: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drive-root", type=Path, default=ROOT / "data/raw/wlbisindo_drive")
    ap.add_argument("--out", type=Path, default=ROOT / "data/xmf/ingest")
    ap.add_argument("--test-signer", type=int, default=4, help="penanda yang disimpan untuk uji signer-independent")
    ap.add_argument("--alphabet-ext", type=Path, default=ROOT / "data/raw/alphabet_ext",
                    help="folder dataset alfabet eksternal; tiap subfolder = satu sumber")
    ap.add_argument("--ext-max-per-letter", type=int, default=400)
    ap.add_argument("--xsrc-test", default=DEFAULT_XSRC_TEST,
                    help="sumber yang seluruhnya dijadikan test pada protokol lintas sumber (si)")
    args = ap.parse_args(argv)

    if not args.drive_root.exists():
        raise SystemExit(
            f"Folder sumber tidak ditemukan: {args.drive_root}\n"
            "Salin folder Drive 'WL-BISINDO' (video/, citra/, alfabet/) ke sana — lihat scripts/xmf_sync_drive.sh"
        )
    g = ingest_gloss(args.drive_root, args.test_signer)
    a = ingest_alphabet(args.drive_root)
    ext = ingest_alphabet_external(args.alphabet_ext, args.ext_max_per_letter, xsrc_test=args.xsrc_test)
    if ext["rows"]:
        a["rows"] += ext["rows"]
        a["report"]["external"] = ext["report"]
        a["report"]["images_found"] = len(a["rows"])
        a["report"]["per_split"] = dict(Counter(r["split"] for r in a["rows"]))
        a["report"]["per_split_xsrc"] = dict(Counter(r["split_xsrc"] for r in a["rows"]))
        a["report"]["per_letter"] = {L: sum(1 for r in a["rows"] if r["letter"] == L) for L in LETTERS}
    _write(args.out / "gloss_manifest.csv", g["rows"], GLOSS_COLUMNS)
    _write(args.out / "alphabet_manifest.csv", a["rows"], ALPHA_COLUMNS)
    report = {"drive_root": str(args.drive_root), "test_signer": args.test_signer,
              "gloss": g["report"], "alphabet": a["report"]}
    (args.out / "ingest_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    gr, ar = g["report"], a["report"]
    print(f"[ingest] gloss   : {len(g['rows'])} klip | video={gr['videos_found']} | "
          f"citra lengkap={gr['clips_with_full_citra']} | sumber citra={gr['image_source']}")
    if gr["citra_folder_name_mismatch"]:
        print(f"[ingest] PERINGATAN: {len(gr['citra_folder_name_mismatch'])} folder citra bernama tidak sesuai "
              "label resmi -> label diambil dari nama file. Contoh:", gr["citra_folder_name_mismatch"][:3])
    print(f"[ingest] alfabet : {ar['images_found']} foto, {ar['groups']} grup perangkat, split={ar['per_split']}")
    for src, sr in ar.get("external", {}).get("sources", {}).items():
        print(f"[ingest]   + {src}: {sr['images_kept']}/{sr['images_seen']} dipakai, {sr['groups']} grup, "
              f"split={sr['per_split']}, lintas-sumber={sr['xsrc_role']}")
    if "per_split_xsrc" in ar:
        print(f"[ingest] alfabet lintas sumber (--protocol si): {ar['per_split_xsrc']}")
    print(f"[ingest] tulis   : {args.out}")


if __name__ == "__main__":
    main()

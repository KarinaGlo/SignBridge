# Studi Perbandingan Model SignBridge-XMF

Disusun dari masukan Dosen pada presentasi progres 27 November 2026. Masukannya: *"kok modelnya cuma satu?"*, tambah gated / white / re-fusion, coba Conformer dan ResNet untuk audio, coba ShuffleNet untuk citra, dan jelaskan model teks.

SignBridge-XMF sekarang adalah **satu kerangka model yang komponennya bisa ditukar**. Ada 6 strategi fusion dan 3–4 encoder per modalitas. Semua varian:
- memakai hasil preprocessing yang sama (`data/xmf/processed/*.npz`), jadi preprocessing tidak perlu diulang,
- memakai input dan output ONNX yang sama, jadi aplikasi web tidak perlu diubah,
- dibandingkan dengan protokol yang sama (split SD dan SI, metrik yang sama).

## 1. Komponen yang dibandingkan

### Fusion (`signbridge/xmf/fusion.py`)

| Kunci | Nama | Cara kerja | Jenis |
|---|---|---|---|
| `early` | Early fusion | Ringkasan tiap modalitas digabung (concat) + indikator ketersediaan, lalu MLP | feature-level |
| `weighted` | Weighted-sum fusion | Satu bobot skalar per modalitas yang dipelajari. Bobotnya sama untuk semua input | feature-level |
| `gated` | Gated Multimodal Unit (Arevalo dkk., 2017) | Gerbang per dimensi yang bergantung pada input: z = softmax(W[u₁..u₄]), h = Σ z_m ⊙ tanh(W_m u_m) | feature-level, adaptif |
| `late` | Late fusion | Classifier terpisah per modalitas. Skornya digabung dengan bobot yang dipelajari | decision-level |
| `refusion` | Re-fusion / progressive fusion (mirip Shankar dkk., 2022) | Hasil GMU diumpankan balik ke representasi tiap modalitas, lalu di-fusion ulang (2 putaran) | iteratif |
| `attention` | **Cross-Modal Attention Fusion Transformer** (default) | [CLS] + semua token masuk Transformer bersama. Token satu modalitas meng-attend token modalitas lain, lalu gating | token-level, adaptif |

### Encoder (`signbridge/xmf/encoders.py`)

| Modalitas | Pilihan | Keterangan |
|---|---|---|
| Video (keypoint MediaPipe) | `transformer` (default), `bigru`, `tcn` | Front-end yang sama untuk semua: embedding per bagian tubuh (badan, 2 tangan, wajah) + kecepatan |
| Citra | `mobilenetv3` (default), `shufflenetv2`, `efficientnet_b0`, `resnet18` | Semua pra-latih ImageNet, 1 token per frame, lalu Transformer temporal |
| Audio | `cnn_transformer` (default), `conformer`, `resnet` | Log-mel 64 bin dihitung **di dalam graf model**. Conformer = Gulati dkk. (2020). ResNet = blok residual 2D pada spektrogram |
| Teks | `transformer` (default), `bilstm`, `textcnn` | Semuanya **tingkat karakter**. TextCNN = Kim (2014) |

Contoh ukuran dari uji asap. Ukuran ONNX dan latensi diukur dengan ONNX Runtime CPU di sandbox, jadi angkanya hanya perkiraan:

| Varian | Parameter | ONNX |
|---|---|---|
| default (attention) | 2,1 jt | 8–9 MB |
| citra shufflenetv2 | 2,5 jt | 10–12 MB |
| citra efficientnet_b0 | 5,3 jt | 21–24 MB |
| citra resnet18 | 12,4 jt | 49–52 MB (terlalu berat untuk browser HP) |
| audio conformer | 2,7 jt | 11–13 MB |
| audio resnet | 2,5 jt | 10–13 MB |

## 2. Rancangan eksperimen

Supaya perbandingannya adil, **setiap run hanya mengubah satu faktor**. Faktor lainnya tetap: data, split, augmentasi, epoch maksimum, seed, dan sampling subset modalitas.

- **Fase A – fusion:** 6 run, encoder default.
- **Fase B – encoder:** fusion terbaik dari fase A, lalu ganti satu encoder per run (10 run).
  Setiap encoder dinilai pada subset modalitasnya sendiri:

  | Encoder | Dinilai dengan |
  |---|---|
  | video | V-F1 |
  | citra | I-F1 |
  | audio | A-F1 (ucapan → konsep) |
  | teks | T-F1 (teks → konsep) |

- **Metrik utama keseluruhan:** macro-F1 subset **VI** (kamera saja). Ini kondisi nyata pengguna Tuli di browser.
- **Protokol:** SD (penanda yang sama) dan **SI** (penanda 4 tidak pernah dilihat saat training). SI lebih jujur untuk klaim generalisasi.
- **Laporan otomatis:** akurasi, macro-F1, top-5, jumlah parameter, ukuran ONNX, latensi ONNX Runtime 1 thread, dan bobot kontribusi modalitas.
- **Model deploy:** varian dengan VI macro-F1 SI terbaik yang tetap muat di browser (ONNX ≲ 25 MB, latensi ≲ 300 ms).

```bash
python -m signbridge.xmf.compare --task gloss --phase all --dry-run          # lihat rencana
python -m signbridge.xmf.compare --task gloss --phase all --protocol sd      # jalankan (bisa dilanjutkan)
python -m signbridge.xmf.compare --task gloss --phase all --protocol si
python -m signbridge.xmf.compare --task gloss --report                       # tabel -> outputs/xmf/compare/
# satu varian saja:
python -m signbridge.xmf.train --config configs/xmf_gloss.yaml --protocol sd \
       --set model.fusion=gated --set model.encoders.audio=conformer
```

**Perkiraan biaya:** 16 run per protokol. Sebaiknya jalankan di GPU (Colab). Untuk perbandingan awal, `--epochs 30` sudah cukup. Run yang sudah selesai otomatis dilewati, jadi kalau Colab terputus, cukup jalankan perintah yang sama lagi.

## 3. Hasil

Semua angka di bawah berasal dari kondisi **VI (video + citra saja)**, yaitu kondisi nyata pengguna Tuli di depan kamera, karena audio dan teks tidak tersedia saat berisyarat. Training dijalankan di Colab GPU T4. Tabel lengkapnya ada di `outputs/xmf/compare/*/results.md` di Google Drive.

### 3.1 Gloss (32 kata WL-BISINDO), protokol SI: penanda ke-4 tidak pernah dilihat saat training

| Varian | Akurasi | Macro-F1 | ONNX | Latensi |
|---|---|---|---|---|
| **Late + citra EfficientNet-B0** (dipakai di web) | **84,7%** | **0,840** | 20,9 MB | 78 ms |
| Late + audio Conformer | 83,4% | 0,824 | 10,8 MB | 24 ms |
| Late + video TCN | 83,4% | 0,821 | 8,1 MB | 14 ms |
| Late + teks BiLSTM | 81,6% | 0,798 | 8,0 MB | 15 ms |
| Kombinasi late + TCN + EfficientNet-B0 + Conformer | 81,9% | 0,790 | – | – |
| Late (encoder default) | 80,9% | 0,787 | 8,2 MB | 15 ms |
| Gated (GMU) | 79,7% | 0,779 | 9,5 MB | 14 ms |
| Cross-modal attention (model awal) | 79,4% | 0,771 | 9,3 MB | 26 ms |

Varian lain: weighted 77,5%, refusion 76,3%, early 74,4%, BiGRU 80,0%, TextCNN 80,0%, audio ResNet 78,8%, citra ResNet-18 70,3%.

Temuan:
- **Late fusion** konsisten terbaik untuk gloss.
- Menggabungkan encoder terbaik dari tiap modalitas **tidak otomatis** menghasilkan model terbaik (81,9% < 84,7%).
- Data uji hanya 320 sampel, jadi 1 sampel ≈ 0,3%. Selisih di bawah sekitar 3 poin bisa saja kebetulan.

Model final gloss (late + EfficientNet-B0) dilatih dengan 1.460 data latih dan checkpoint terbaik di epoch 38. Paritas ONNX terhadap PyTorch: selisih 0,0006.

### 3.2 Alfabet A–Z: perbandingan fusion (protokol SD, foto Kawan Tuli)

| Fusion | Akurasi | Macro-F1 | ONNX |
|---|---|---|---|
| **Refusion** (dipakai di web) | **82,1%** | **0,820** | 9,8 MB |
| Early | 80,8% | 0,809 | 7,7 MB |
| Attention | 80,1% | 0,800 | 8,2 MB |
| Weighted | 79,6% | 0,795 | 7,0 MB |
| Late | 79,4% | 0,792 | 7,0 MB |
| Gated | 77,7% | 0,775 | 8,3 MB |

Untuk alfabet urutannya berbeda dengan gloss: refusion unggul. Alfabet adalah pose statis satu foto, sehingga umpan balik fusion antara bentuk tangan (citra) dan landmark lebih berguna daripada keputusan per modalitas.

### 3.3 Alfabet v2: penambahan dataset publik (protokol lintas sumber)

Data alfabet diperluas dengan tiga dataset publik BISINDO dari Mendeley Data (lisensi CC BY 4.0) yang sudah divalidasi bersama Kawan Tuli Soloraya:

| Sumber | Peran | Gambar | Tangan terdeteksi |
|---|---|---|---|
| Foto Kawan Tuli (milik tim) | latih / val / uji | 4.466 | 80% |
| Multimodal BISINDO Corpus (Nur Hayati dkk., 2025) | latih / val | 10.063 (maks. 400/huruf) | 94% |
| BISINDO Sign Language Recognition (Wiryawan) | latih / val | 935 | 93% |
| BISINDO DATASET (Arya Raden) | **uji saja** | 8.040 | 75% (kamera fisheye) |

Pencegahan kebocoran data:
- Frame video yang berurutan (blok 150 frame) dan semua turunan augmentasi Roboflow (`*_jpg.rf.<hash>`) dari gambar yang sama ditempatkan dalam satu grup split.
- BISINDO DATASET seluruhnya dijadikan data uji, karena berisi orang dan kamera yang tidak pernah dilihat model.

Sebelum dan sesudah, pada **data uji yang sama** (8.837 foto: grup uji Kawan Tuli + BISINDO DATASET), fusion refusion:

| Run | Data latih | Akurasi | Macro-F1 |
|---|---|---|---|
| A: Kawan Tuli saja | 3.270 | 44,9% | 0,455 |
| **B: + MBC + Wiryawan** | 11.719 | **57,0%** | **0,582** |

Data tambahan menaikkan akurasi lintas sumber sebesar **+12,1 poin**. Angka 57% menunjukkan generalisasi ke kamera yang sangat berbeda (fisheye 180°) masih menjadi keterbatasan, dan ini perlu dilaporkan.

**Model final alfabet (dipakai di web)** dilatih dengan semua sumber (21.681 data latih, 1.823 data val):
- checkpoint terbaik di epoch 34
- akurasi val **90,0%**, Macro-F1 0,892, top-5 98,1%
- paritas ONNX 1,0e-5

Bobot fusion rata-rata saat hanya kamera yang aktif: **citra 64%**, pose/landmark 36%, audio 0%, teks 0%. Ini menunjukkan model menyesuaikan diri dengan modalitas yang tersedia.

### 3.4 Sitasi dataset

- Nur Hayati, L., Handayani, A. N., Irianto, W. S. G., Asmara, R. A., & Indra, D. (2025). *A Multimodal BISINDO Corpus: Annotated Images and Videos for Indonesian Sign Language Hand Gesture Recognition* (V2). Mendeley Data. https://doi.org/10.17632/235c78xbmk.2
- *BISINDO DATASET*. Mendeley Data. https://data.mendeley.com/datasets/4xnkvr88tk/1
- *BISINDO Sign Language Recognition*. Mendeley Data. https://data.mendeley.com/datasets/xh6bmx73n6/1

Lengkapi nama penulis dan tahun dua dataset terakhir dari halaman Mendeley masing-masing (bagian *Cite this dataset*).

## 4. Catatan istilah yang perlu dikonfirmasi ke Dosen

- **"White fusion"**: tidak ada istilah baku dengan nama ini. Kemungkinan maksudnya **weighted fusion** (`weighted`) atau **late fusion** (`late`). Keduanya sudah dimasukkan.
- **"Refusion"**: diterapkan sebagai *re-fusion / progressive fusion* (`refusion`), yaitu hasil fusion diumpankan balik lalu di-fusion ulang.
- **"Fusion retrieval"** (disebut sebagai alternatif encoder citra): belum jelas. Mungkin yang dimaksud backbone ringan lain (EfficientNet, GhostNet, RegNet), atau pendekatan *retrieval*, yaitu mencocokkan embedding dengan galeri prototipe. Model ini sebenarnya sudah punya **head prototipe bersama** (cosine similarity ke prototipe tiap konsep), dan ini bisa dijelaskan sebagai komponen retrieval.

## 5. Kenapa pilihan default-nya begitu (bahan menjawab pertanyaan)

- **Citra – MobileNetV3-Small.** Alasannya bukan sekadar "ringan". Model ini dirancang dengan NAS khusus untuk CPU ponsel, akurasi ImageNet-nya (67,4%) termasuk yang terbaik di kelas sekitar 60 MFLOPs, dan dukungan operatornya di ONNX Runtime Web lengkap. ShuffleNetV2, EfficientNet-B0, dan ResNet-18 sekarang ikut dibandingkan secara terukur. Pilihan akhir mengikuti hasil (F1, ukuran, latensi), bukan asumsi.
- **Audio – log-mel + CNN-Transformer.** Di dalam model, gelombang 16 kHz diubah jadi spektrogram log-mel 64 bin (STFT sebagai Conv1d, jadi ikut ter-ekspor ke ONNX). Lalu Conv1d ×2 untuk subsampling dan pola lokal, dan Transformer untuk konteks waktu. Ini sebenarnya sudah mirip Conformer versi sederhana. Conformer penuh dan ResNet-2D sekarang dibandingkan langsung.
- **Teks – Transformer tingkat karakter.** Kosakatanya kecil (32 kata + 26 huruf) dan input guru bisa salah ketik atau tanpa spasi ("terimakasih"). Model tingkat karakter tahan terhadap hal ini, tidak butuh tokenizer atau kamus, dan kecil (±0,15 jt parameter), jadi bisa jalan di browser. BiLSTM dan TextCNN sekarang ikut dibandingkan. IndoBERT (±110 jt parameter, sekitar 440 MB) terlalu besar untuk browser dan berlebihan untuk 58 konsep. Kalau perlu, bisa diuji sebagai pembanding di server, bukan untuk deploy.
- **Kenapa fusion, bukan model per modalitas?** Satu model yang menerima 4 modalitas sekaligus belajar **ruang konsep bersama**. Isyarat, ucapan, dan teks "TERIMA KASIH" dipetakan ke titik yang sama. Inilah dasar komunikasi dua arah: Tuli→Dengar lewat video+citra, Dengar→Tuli lewat audio/teks.
- **Kejujuran metrik.** Pasangan audio dan teks dibuat di tingkat konsep (rekaman relawan + TTS), bukan direkam bersamaan dengan video isyarat. Karena itu A/T dilaporkan sebagai akurasi pengenalan konsep dari ucapan/teks, **bukan** akurasi pengenalan isyarat.

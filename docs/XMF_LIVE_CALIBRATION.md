# Kalibrasi alur webcam (live) model kata XMF

## Masalah yang ditemukan (6 Des 2026)

Saat diuji langsung di webcam, model kata BISINDO tidak mengenali apa pun. Pemeriksaan bertahap menunjukkan bahwa **modelnya sehat**:
model ONNX yang sama, diberi gerakan asli WL-BISINDO secara utuh, menebak benar **32 dari 32 kata**. Kegagalan terjadi di alur sebelum
dan sesudah model.

| # | Penyebab | Akibat |
|---|---|---|
| 1 | Isyarat dipotong setiap tangan berhenti 0,25 dtk dan dibatasi 2,2 dtk | Model hanya melihat 17–21 dari ±64 frame. TERIMA KASIH terbaca SAYA, LAGI terbaca MAAF |
| 2 | Ambang keyakinan 0,70 & selisih 0,25 diterapkan pada probabilitas fusion, yang selalu lebih datar daripada probabilitas cabang | Kata yang benar pun ditolak (mis. TERIMA KASIH 44%, DIMANA 60%) |
| 3 | Gerbang "cabang video harus sepakat" dan "citra boleh membatalkan" | Penolakan tambahan tanpa dasar data |
| 4 | Tombol demo memakai *override* (hasil 96% palsu) dan titik hilang dikirim sebagai (0,0) | Demo tidak menunjukkan keluaran model sungguhan |

## Perbaikan

1. **Segmentasi "jendela tangan".** Satu kata direkam dari tangan masuk ruang isyarat dan mulai bergerak sampai tangan turun
   (0,25 dtk), atau sampai tahan diam 0,9 dtk, atau maks. 4 dtk. Ini sama dengan klip latih WL-BISINDO: satu kata per klip,
   jeda tahan di tengah ikut terekam.
2. **Fusion pose-dulu.** Jika cabang citra (paling rentan beda kamera/latar/cahaya) tidak sepakat dengan cabang video (landmark
   ternormalisasi bahu), keputusan diambil dari pose saja.
3. **Ambang dikalibrasi lewat simulasi:** keyakinan ≥ 0,45 dan selisih top-1/top-2 ≥ 0,15. Di bawah itu (≥ 0,20) kata tampil
   sebagai kandidat yang bisa diketuk.
4. **Mode Hibrid:** dua huruf ejaan atau lebih dalam satu jendela = pengguna sedang mengeja, sehingga jendela itu tidak diklasifikasi
   sebagai kata.
5. **Tombol demo** menjalankan model sungguhan pada gerakan asli WL-BISINDO (`reference_signs.json`).

## Simulasi (scripts/sim)

Alur browser dijalankan utuh di Node (`onnxruntime-web`, model ONNX dan kode `web/js` yang sama): frame demi frame →
segmentasi → preprocessing → ONNX → gerbang. Inputnya gerakan medoid WL-BISINDO tiap kata, diberi diam sebelum/sesudah dan variasi
acak: skala ±20%, geser ±6%/±5% layar, rotasi ±8°, derau titik, kecepatan ±35%, tracking tangan hilang 4%. Level "berat" = 1,6×.

| Kondisi | Alur lama: diterima benar | **Alur baru: diterima benar** | Salah kata diterima |
|---|---|---|---|
| Gerakan asli tanpa variasi (32) | 17 | **31** | 0 |
| Variasi ringan (96) | 54 | **95** | 0 |
| Variasi sedang (96) | 62 | **95** | 0 |
| Variasi berat (96) | – | **93** | 0 |
| Tombol demo, data asli (32) | hasil palsu 96% | **31** (top-1 32/32) | 0 |

**Gerakan bukan isyarat** (tangan bergerak acak di ruang isyarat dengan bentuk tangan dari isyarat asli, 64 aliran):
12 dari 64 (19%) masih diterima sebagai kata pada ambang 0,45. Menaikkan ambang ke 0,65 hanya menurunkannya ke 8 dari 64,
tetapi ikut menolak isyarat yang benar. Penyebabnya, model klasifikasi 32 kelas tertutup selalu memilih salah satu kata.
Di demo, turunkan tangan saat tidak berisyarat. Kata yang keliru dapat dihapus.

## Keterbatasan

Simulasi memvariasikan posisi, ukuran, kecepatan, dan derau, tetapi **bukan gaya berisyarat orang lain** (bentuk tangan,
amplitudo, tangan dominan). Angka uji penanda baru dari training (SI 84,7%) tetap menjadi acuan untuk orang baru. Uji pengguna
langsung tetap diperlukan.

Menjalankan ulang:

```bash
cd scripts/sim && npm install
node xmf_live_sim.mjs ../.. '{"levels":[{"name":"sedang","jitter":1.0}]}'
node xmf_nonsign_sim.mjs ../..
```

/**
 * spelling.js — Penyangga ejaan jari: kumpulkan huruf menjadi SATU kata, baru diucapkan setelah selesai.
 *
 * Kata dianggap selesai bila salah satu terjadi:
 *   1. Tangan diturunkan / tidak terlihat selama `handDownCommitMs`
 *   2. Tidak ada huruf baru selama `wordPauseMs` (tangan tetap terangkat)
 *   3. Pengguna menekan tombol "Masukkan Ejaan"
 *   4. Isyarat KATA BISINDO diterima (kata ejaan disetor dulu supaya urutan kalimat benar)
 *
 * Murni logika (tanpa DOM) agar bisa diuji di Node.
 */
export class SpellingBuffer {
  constructor({
    wordPauseMs = 2200,
    handDownCommitMs = 700,
    onChange = () => {},
    onCommit = () => {}
  } = {}) {
    this.wordPauseMs = wordPauseMs;
    this.handDownCommitMs = handDownCommitMs;
    this.onChange = onChange;
    this.onCommit = onCommit;
    this.letters = [];
    this.lastLetterAt = 0;
    this.handGoneSince = null;
  }

  get word() { return this.letters.join(""); }
  get pending() { return this.letters.length > 0; }

  /** Sisa waktu (ms) sebelum kata otomatis disetor karena jeda; untuk indikator di UI. */
  remainingMs(now) {
    if (!this.pending) return 0;
    return Math.max(0, this.wordPauseMs - (now - this.lastLetterAt));
  }

  push(letter, now) {
    this.letters.push(String(letter).toUpperCase());
    this.lastLetterAt = now;
    // handGoneSince TIDAK direset di sini: huruf liar saat tangan turun tidak boleh menunda setoran kata
    this.onChange(this.word);
  }

  backspace() {
    this.letters.pop();
    this.onChange(this.word);
  }

  clear() {
    this.letters = [];
    this.handGoneSince = null;
    this.onChange(this.word);
  }

  /** Setor kata sekarang. Mengembalikan kata (atau "" bila kosong). */
  commit(reason = "manual") {
    if (!this.pending) return "";
    const word = this.word;
    this.letters = [];
    this.handGoneSince = null;
    this.onChange("");
    this.onCommit(word, reason);
    return word;
  }

  /** Panggil tiap frame kamera. `handVisible` = ada tangan terangkat di ruang isyarat. */
  tick(now, handVisible) {
    if (!this.pending) {
      this.handGoneSince = null;
      return "";
    }
    if (!handVisible) {
      if (this.handGoneSince === null) this.handGoneSince = now;
      if (now - this.handGoneSince >= this.handDownCommitMs) return this.commit("hand_down");
    } else {
      this.handGoneSince = null;
    }
    if (now - this.lastLetterAt >= this.wordPauseMs) return this.commit("pause");
    return "";
  }
}

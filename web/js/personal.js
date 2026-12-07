/**
 * web/js/personal.js
 * Kalibrasi pribadi (few-shot, tanpa melatih ulang model).
 *
 * Model dilatih dari 5 penanda WL-BISINDO; gaya tangan pengguna baru bisa berbeda sehingga
 * kata tertentu salah terbaca (mis. huruf A -> "Sepeda Motor"). Pengguna merekam 2–3 contoh
 * per kata/huruf; contoh itu disimpan sebagai "sidik" keluaran model (log-probabilitas gabungan
 * + cabang pose). Saat mengenali, sidik isyarat baru dibandingkan (cosine) dengan contoh pengguna
 * dan probabilitas model digeser ke kelas yang paling mirip — prototipe pribadi / kNN.
 *
 * Parameter disetel dengan simulasi (scripts/sim): 2 "pengguna" dengan posisi & bentuk tangan bergeser
 * sistematis per kata, 3 contoh per kata. Kata terkalibrasi: top-1 85% -> 96–99%, salah-diterima 4,3% -> <=2,4%;
 * kata yang BELUM dikalibrasi praktis tidak berubah (85% -> 83–85%) berkat syarat simLow & topK.
 *
 * Kelas khusus "__EJAAN__" (rekaman jendela-kata saat pengguna menahan huruf) dipakai mode Hibrid
 * untuk mengenali "ini mengeja, bukan kata".
 */

const STORE_KEY = "signbridge_personal_v1";
const FLOOR = Math.log(1e-4);
export const SPELL_CLASS = "__EJAAN__";

/** Sidik keluaran model: log-prob gabungan + log-prob cabang pose, lalu dipusatkan & dinormalisasi L2. */
export function fingerprint(probs, poseProbs = null) {
  const parts = [probs, poseProbs || probs];
  const v = [];
  for (const p of parts) for (let i = 0; i < p.length; i++) v.push(Math.max(FLOOR, Math.log(Math.max(p[i], 1e-12))));
  const mean = v.reduce((a, b) => a + b, 0) / v.length;
  let norm = 0;
  for (let i = 0; i < v.length; i++) { v[i] -= mean; norm += v[i] * v[i]; }
  norm = Math.sqrt(norm) || 1;
  return v.map((x) => x / norm);
}

function cosine(a, b) {
  let s = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

export class PersonalAdapter {
  constructor({ storage = typeof localStorage !== "undefined" ? localStorage : null, alpha = 0.75, tau = 0.04, simLow = 0.8, simHigh = 0.95, topK = 5 } = {}) {
    this.storage = storage;
    Object.assign(this, { alpha, tau, simLow, simHigh, topK });
    this.enabled = true;
    this.data = { gloss: {}, alphabet: {} };
    try {
      const raw = this.storage?.getItem(STORE_KEY);
      if (raw) this.data = { gloss: {}, alphabet: {}, ...JSON.parse(raw) };
    } catch (_e) {}
  }

  save() {
    try { this.storage?.setItem(STORE_KEY, JSON.stringify(this.data)); } catch (_e) {}
  }

  add(kind, cls, feat, max = 5) {
    const bank = (this.data[kind][cls] = this.data[kind][cls] || []);
    bank.push(Array.from(feat, (x) => Math.round(x * 1e4) / 1e4));
    if (bank.length > max) bank.shift();
    this.save();
  }

  count(kind, cls) { return (this.data[kind][cls] || []).length; }
  classes(kind) { return Object.keys(this.data[kind]).filter((c) => this.data[kind][c].length); }
  clear(kind = null, cls = null) {
    if (kind && cls) delete this.data[kind][cls];
    else if (kind) this.data[kind] = {};
    else this.data = { gloss: {}, alphabet: {} };
    this.save();
  }
  removeLast(kind, cls) {
    const bank = this.data[kind][cls];
    if (bank?.length) { bank.pop(); this.save(); }
  }

  /** Kemiripan maksimum per kelas terhadap contoh pengguna. */
  similarities(kind, feat) {
    const out = {};
    for (const [cls, bank] of Object.entries(this.data[kind])) {
      if (!bank.length) continue;
      let best = -1;
      for (const t of bank) best = Math.max(best, cosine(feat, t));
      out[cls] = best;
    }
    return out;
  }

  /**
   * Geser probabilitas model ke kelas yang paling mirip dengan contoh pengguna.
   * Bobot geseran naik seiring kemiripan (di bawah simLow: tidak digeser sama sekali),
   * jadi kelas yang belum dikalibrasi tetap bisa menang bila isyaratnya tidak mirip contoh mana pun.
   * Mengembalikan { probs, used, nearest, nearestSim, spelling }.
   */
  adjust(kind, probs, classes, feat) {
    const res = { probs, used: false, nearest: null, nearestSim: 0, spelling: false };
    if (!this.enabled || !feat) return res;
    const sims = this.similarities(kind, feat);
    const names = Object.keys(sims);
    if (!names.length) return res;
    let nearest = names[0];
    for (const c of names) if (sims[c] > sims[nearest]) nearest = c;
    res.nearest = nearest;
    res.nearestSim = sims[nearest];
    if (nearest === SPELL_CLASS) {
      res.spelling = sims[nearest] >= this.simLow;
      return res;
    }
    // Pengaman: kelas terdekat harus masih masuk peringkat atas model sendiri (bila topK > 0),
    // agar kelas yang belum dikalibrasi tidak "ditarik" ke kelas yang sudah dikalibrasi.
    if (this.topK > 0 && names.filter((c) => c !== SPELL_CLASS).length < classes.length) {
      const ni = classes.indexOf(nearest);
      const rank = ni < 0 ? Infinity : probs.reduce((n, p) => n + (p > probs[ni] ? 1 : 0), 0);
      if (rank >= this.topK) return res;
    }
    const gamma = Math.min(1, Math.max(0, (sims[nearest] - this.simLow) / (this.simHigh - this.simLow)));
    if (gamma <= 0) return res;
    const q = new Array(probs.length).fill(0);
    let z = 0;
    classes.forEach((c, i) => {
      if (sims[c] === undefined) return;
      q[i] = Math.exp((sims[c] - sims[nearest]) / this.tau);
      z += q[i];
    });
    if (z <= 0) return res;
    const w = this.alpha * gamma;
    res.probs = Array.from(probs, (p, i) => (1 - w) * p + w * (q[i] / z));
    res.used = true;
    return res;
  }
}

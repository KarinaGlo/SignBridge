import test from "node:test";
import assert from "node:assert/strict";
import { PersonalAdapter, fingerprint, SPELL_CLASS } from "../../web/js/personal.js";

const classes = ["A", "B", "C", "D", "E", "F", "G"];
const dist = (top, p = 0.6) => classes.map((c) => (c === top ? p : (1 - p) / (classes.length - 1)));
const mix = (a, b, w) => a.map((x, i) => (1 - w) * x + w * b[i]);

test("fingerprint ternormalisasi L2", () => {
  const f = fingerprint(dist("A"), dist("B"));
  const n = Math.sqrt(f.reduce((s, x) => s + x * x, 0));
  assert.ok(Math.abs(n - 1) < 1e-9);
});

test("tanpa contoh: probabilitas tidak berubah", () => {
  const ad = new PersonalAdapter({ storage: null });
  const p = dist("A");
  const r = ad.adjust("gloss", p, classes, fingerprint(p));
  assert.equal(r.used, false);
  assert.deepEqual(r.probs, p);
});

test("isyarat pengguna yang konsisten salah terbaca digeser ke kelas yang direkam", () => {
  const ad = new PersonalAdapter({ storage: null });
  // gaya pengguna untuk "C": model membaca B 55%, C 25%
  const userC = mix(dist("B", 0.55), dist("C", 0.9), 0.3);
  for (let k = 0; k < 3; k++) ad.add("gloss", "C", fingerprint(userC));
  const r = ad.adjust("gloss", userC, classes, fingerprint(userC));
  assert.equal(r.used, true);
  const top = classes[r.probs.indexOf(Math.max(...r.probs))];
  assert.equal(top, "C");
});

test("isyarat yang tidak mirip contoh mana pun tidak digeser", () => {
  const ad = new PersonalAdapter({ storage: null });
  for (let k = 0; k < 3; k++) ad.add("gloss", "C", fingerprint(dist("C", 0.9)));
  const p = dist("F", 0.9);
  const r = ad.adjust("gloss", p, classes, fingerprint(p));
  assert.equal(r.used, false);
});

test("kelas khusus mengeja terdeteksi", () => {
  const ad = new PersonalAdapter({ storage: null });
  const hold = dist("E", 0.5);
  ad.add("gloss", SPELL_CLASS, fingerprint(hold));
  const r = ad.adjust("gloss", hold, classes, fingerprint(hold));
  assert.equal(r.spelling, true);
});

test("disimpan & dimuat dari storage", () => {
  const mem = new Map();
  const storage = { getItem: (k) => mem.get(k) ?? null, setItem: (k, v) => mem.set(k, v) };
  const a = new PersonalAdapter({ storage });
  a.add("alphabet", "O", fingerprint(dist("O" === "O" ? "C" : "A")));
  const b = new PersonalAdapter({ storage });
  assert.equal(b.count("alphabet", "O"), 1);
  b.clear();
  assert.equal(new PersonalAdapter({ storage }).count("alphabet", "O"), 0);
});

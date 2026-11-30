// Peraga dari data asli menggantikan kerangka sintetis; tanpa data tetap pakai kerangka lama.
import test from "node:test";
import assert from "node:assert/strict";
import { generateReferenceSignKeypoints, setReferenceSigns, hasRealReference } from "../../web/js/vision.js";

const realFrame = (k) => Array.from({ length: 86 }, (_, i) => (i === 70 ? [0, 0] : [0.3 + k * 0.01, 0.5]));

test("tanpa data asli -> kerangka sintetis lama", () => {
  setReferenceSigns(null);
  const f = generateReferenceSignKeypoints("PAGI", 10);
  assert.equal(f.length, 10);
  assert.equal(f[0].length, 86);
  assert.equal(hasRealReference("PAGI"), false);
});

test("kata: frame asli di-resample ke panjang yang diminta", () => {
  setReferenceSigns({ gloss: { PAGI: { frames: [realFrame(0), realFrame(1), realFrame(2), realFrame(3)] } }, alphabet: {} });
  assert.equal(hasRealReference("pagi"), true);
  const f = generateReferenceSignKeypoints("PAGI", 7);
  assert.equal(f.length, 7);
  assert.deepEqual(f[0][1], [0.3, 0.5, 0]);
  assert.ok(Math.abs(f[6][1][0] - 0.33) < 1e-9 && f[6][1][1] === 0.5);
  assert.deepEqual(f[3][70], [0, 0, 0]);          // titik hilang tetap 0
});

test("huruf: bentuk tangan asli ditempel pada pergelangan kanan", () => {
  const hand = Array.from({ length: 21 }, (_, h) => [h * 0.1, -h * 0.1]);
  setReferenceSigns({ gloss: {}, alphabet: { A: { hand, slot: "right" } } });
  const f = generateReferenceSignKeypoints("A", 3);
  const w = f[0][30];
  assert.ok(Math.abs(f[0][40][0] - (w[0] + 1.0 * 0.085)) < 1e-9);
  assert.ok(Math.abs(f[0][40][1] - (w[1] - 1.0 * 0.085)) < 1e-9);
  // huruf lain tanpa data tetap sintetis
  assert.equal(generateReferenceSignKeypoints("B", 2).length, 2);
});

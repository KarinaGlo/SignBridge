// Segmentasi "jendela tangan" XMF: satu kata = tangan naik -> tangan turun (termasuk jeda tahan di tengah),
// sama dengan klip WL-BISINDO yang dipakai training. classifySequence di-stub supaya tes tidak butuh ONNX.
import test from "node:test";
import assert from "node:assert/strict";

globalThis.window = globalThis.window || {};
const { XmfRecognizer } = await import("../../web/js/xmf.js");
const { APP_CONFIG } = await import("../../web/js/config.js");

const NAN = [NaN, NaN, NaN];
function frame(dx = 0, dy = 0, hands = true) {
  const f = Array.from({ length: 86 }, () => NAN);
  f[0] = [0.5, 0.24, 0]; f[1] = [0.62, 0.44, 0]; f[2] = [0.38, 0.44, 0];
  if (hands) for (let h = 0; h < 21; h++) f[30 + h] = [0.45 + dx + h * 0.003, 0.42 + dy - h * 0.004, 0];
  return f;
}
function makeRec() {
  const r = new XmfRecognizer({ frameStore: null });
  r.engine = "xmf";
  r._applyXmfGates();
  r.calls = [];
  r.classifySequence = async (seq) => { r.calls.push(seq.length); return { success: true }; };
  return r;
}
async function play(r, frames, t0 = 1000) {
  let t = t0;
  for (const f of frames) { await r.pushFrame(f, { hasVisibleHand: Number.isFinite(f[30][0]), timestamp: t }); t += 33.3; }
  return t;
}
const rest = (n) => Array.from({ length: n }, () => frame(0, 0, false));
const move = (n, amp = 0.05) => Array.from({ length: n }, (_, i) => frame(amp * Math.sin(i / 2), 0.02 * Math.cos(i / 3)));
const hold = (n) => Array.from({ length: n }, () => frame(0.01, 0.01));

test("ambang XMF memakai nilai terkalibrasi dari config", () => {
  const r = makeRec();
  assert.equal(r.minConfidence, APP_CONFIG.xmf.autoSpeakConfidence);
  assert.equal(r.autoSpeakMarginThreshold, APP_CONFIG.xmf.autoSpeakMargin);
  assert.equal(r.allowStaticHold, false);
  assert.equal(r.extraRejection(), null);
});

test("jeda tahan singkat di tengah isyarat TIDAK memotong kata", async () => {
  const r = makeRec();
  await play(r, [...rest(10), ...move(20), ...hold(12), ...move(20), ...rest(15)]);   // tahan 0,4 dtk di tengah
  assert.equal(r.calls.length, 1);
  assert.ok(r.calls[0] >= 50, `segmen terlalu pendek: ${r.calls[0]}`);
});

test("tangan turun mengakhiri kata", async () => {
  const r = makeRec();
  await play(r, [...rest(10), ...move(25), ...rest(10)]);
  assert.equal(r.calls.length, 1);
  assert.equal(r.lastSegmentEnd, "tangan turun");
});

test("tahan diam 0,9 dtk mengakhiri kata walau tangan tetap naik; kata berikut butuh tangan turun dulu", async () => {
  const r = makeRec();
  let t = await play(r, [...rest(5), ...move(25), ...hold(35)]);
  assert.equal(r.calls.length, 1);
  assert.equal(r.lastSegmentEnd, "tahan diam");
  t = await play(r, [...move(20), ...rest(10)], t);            // gerak lagi tanpa turun: diabaikan
  assert.equal(r.calls.length, 1);
  await play(r, [...move(25), ...rest(10)], t);                // setelah turun, kata baru terekam
  assert.equal(r.calls.length, 2);
});

test("gerakan terlalu singkat diabaikan", async () => {
  const r = makeRec();
  await play(r, [...rest(5), ...move(5), ...rest(10)]);
  assert.equal(r.calls.length, 0);
});

test("huruf yang terbaca di tengah isyarat tidak membatalkan kata (keputusan ejaan vs kata di app)", async () => {
  const r = makeRec();
  let t = await play(r, [...rest(5), ...move(10)]);
  r.noteAlphabetEmitted(); r.noteAlphabetEmitted();
  await play(r, [...move(10), ...rest(10)], t);
  assert.equal(r.calls.length, 1);
});

test("isyarat pelan (tangan masuk lalu diam, mis. SAYA) tetap terekam sebagai kata", async () => {
  const r = makeRec();
  const slowIn = Array.from({ length: 8 }, (_, i) => frame(0, 0.001 * i));   // gerak sangat kecil, di bawah ambang gerak
  await play(r, [...rest(10), ...slowIn, ...hold(32), ...rest(10)]);
  assert.equal(r.calls.length, 1);
});

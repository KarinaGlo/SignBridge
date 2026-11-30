// Gerbang keputusan demo XMF: penolakan non-isyarat, kesepakatan modalitas, mode Hibrid alfabet.
import test from "node:test";
import assert from "node:assert/strict";

globalThis.window = globalThis.window || {};
const { XmfRecognizer } = await import("../../web/js/xmf.js");
const { APP_CONFIG } = await import("../../web/js/config.js");

function makeRec() {
  const r = new XmfRecognizer({ frameStore: null });
  r.engine = "xmf";
  r._applyXmfGates();
  return r;
}
const fusion = (video, image) => ({
  perModality: [
    video && { modality: "video", label: video[0], confidence: video[1] },
    image && { modality: "image", label: image[0], confidence: image[1] },
  ].filter(Boolean),
});

test("ambang XMF lebih ketat dari M0 dan jalur statis mati", () => {
  const r = makeRec();
  assert.equal(r.allowStaticHold, false);
  assert.equal(r.minConfidence, APP_CONFIG.xmf.autoSpeakConfidence);
  assert.ok(r.minConfidence > APP_CONFIG.autoSpeakConfidenceThreshold);
  assert.ok(r.autoSpeakMarginThreshold > APP_CONFIG.autoSpeakMarginThreshold);
  const fast = r.getDynamicThresholds(30);
  assert.ok(fast.minActive >= Math.round(30 * 0.45));
});

test("ditolak bila cabang video tidak sepakat dengan fusion", () => {
  const r = makeRec();
  r.lastFusion = fusion(["MOTOR", 0.4], ["LAGI", 0.3]);
  assert.equal(r.extraRejection({ gloss: "LAGI" }, new Array(40)), "modality_disagree_video");
});

test("citra yakin & beda label membatalkan; citra ragu tidak", () => {
  const r = makeRec();
  r.lastFusion = fusion(["PAGI", 0.8], ["SORE", 0.9]);
  assert.equal(r.extraRejection({ gloss: "PAGI" }, new Array(40)), "modality_disagree_image");
  r.lastFusion = fusion(["PAGI", 0.8], ["SORE", 0.3]);
  assert.equal(r.extraRejection({ gloss: "PAGI" }, new Array(40)), null);
});

test("lolos bila video dan citra sepakat", () => {
  const r = makeRec();
  r.lastFusion = fusion(["MAKAN", 0.9], ["MAKAN", 0.7]);
  assert.equal(r.extraRejection({ gloss: "MAKAN" }, new Array(40)), null);
});

test("segmen pendek tepat setelah huruf keluar diabaikan", () => {
  const r = makeRec();
  r.lastFusion = fusion(["MAKAN", 0.9], ["MAKAN", 0.7]);
  r.noteAlphabetEmitted(performance.now());
  assert.equal(r.extraRejection({ gloss: "MAKAN" }, new Array(10)), "alphabet_cooldown");
  assert.equal(r.extraRejection({ gloss: "MAKAN" }, new Array(40)), null);
});

test("engine M0 (fallback) tidak terkena gerbang XMF", () => {
  const r = new XmfRecognizer({ frameStore: null });
  r.lastFusion = fusion(["A", 0.9], ["B", 0.9]);
  assert.equal(r.extraRejection({ gloss: "C" }, []), null);
  assert.notEqual(r.allowStaticHold, false);
});

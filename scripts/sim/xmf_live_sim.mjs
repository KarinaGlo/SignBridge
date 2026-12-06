// Simulasi alur browser penuh (segmentasi -> preprocessing -> ONNX XMF -> gerbang) dengan gerakan asli WL-BISINDO
// yang diberi variasi orang/kamera. Pemakaian: node harness.mjs <repoDir> [configJson]
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const ort = require("onnxruntime-web");
ort.env.wasm.numThreads = 1;
ort.env.logLevel = "error";

const repo = process.argv[2];
const override = process.argv[3] ? JSON.parse(process.argv[3]) : {};
const web = path.join(repo, "web");
globalThis.window = { ort };
globalThis.fetch = async (u) => {
  const p = path.join(web, String(u).replace(/^\.\//, ""));
  return { ok: fs.existsSync(p), status: fs.existsSync(p) ? 200 : 404, json: async () => JSON.parse(fs.readFileSync(p, "utf8")) };
};
const origCreate = ort.InferenceSession.create.bind(ort.InferenceSession);
ort.InferenceSession.create = (u, o) => origCreate(path.join(web, String(u).replace(/^\.\//, "")), o);

const { APP_CONFIG } = await import(path.join(web, "js/config.js"));
Object.assign(APP_CONFIG.xmf || (APP_CONFIG.xmf = {}), override.xmf || {});
const { XmfRecognizer } = await import(path.join(web, "js/xmf.js"));
const refs = JSON.parse(fs.readFileSync(path.join(web, "model/reference_signs.json"), "utf8")).gloss;

let seed = 12345;
const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(2 * Math.PI * rnd());

function stream(frames, { scale, dx, dy, rot, noise, speed, drop }) {
  const T = Math.max(12, Math.round(frames.length * 2 / speed));   // 32 frame peraga ~ klip 2 dtk @30fps
  const ca = Math.cos(rot), sa = Math.sin(rot);
  const tf = (p) => {
    if (!p || (p[0] === 0 && p[1] === 0)) return [NaN, NaN, NaN];
    const x = (p[0] - 0.5) * scale, y = (p[1] - 0.44) * scale;
    return [0.5 + dx + x * ca - y * sa + noise * gauss(), 0.44 + dy + x * sa + y * ca + noise * gauss(), 0];
  };
  const body = frames[0].map((p, i) => (i >= 9 && i < 51 ? [NaN, NaN, NaN] : tf(p)));
  const out = [];
  for (let k = 0; k < 18; k++) out.push(body.map((p) => [...p]));                 // diam, tangan turun
  for (let t = 0; t < T; t++) {
    const f = frames[Math.round((t / (T - 1)) * (frames.length - 1))].map(tf);
    if (rnd() < drop) for (let i = 9; i < 51; i++) f[i] = [NaN, NaN, NaN];       // tracking tangan hilang
    out.push(f);
  }
  for (let k = 0; k < 25; k++) out.push(body.map((p) => [...p]));                 // tangan turun lagi
  return out;
}

const rec = new XmfRecognizer({ frameStore: null, baseUrl: "./model", onPrediction: (r) => results.push(r) });
let results = [];
await rec.init();
if (override.gates) Object.assign(rec, override.gates);

const levels = override.levels || [
  { name: "data latih (tanpa variasi)", scale: 1, dx: 0, dy: 0, rot: 0, noise: 0, speed: 1, drop: 0 },
  { name: "webcam ringan", jitter: 0.5 },
  { name: "webcam sedang", jitter: 1.0 },
];
const summary = []; const TRIALS = [];
for (const lv of levels) {
  const c = { accepted: 0, correctAccepted: 0, wrongAccepted: 0, rejected: 0, none: 0, top1: 0, reasons: {} };
  const reps = lv.jitter ? 3 : 1;
  for (const [gloss, ref] of Object.entries(refs)) {
    for (let r = 0; r < reps; r++) {
      const j = lv.jitter || 0;
      const p = lv.jitter
        ? { scale: 1 + 0.2 * j * (rnd() * 2 - 1), dx: 0.06 * j * (rnd() * 2 - 1), dy: 0.05 * j * (rnd() * 2 - 1),
            rot: 0.14 * j * (rnd() * 2 - 1), noise: 0.006 * j, speed: 1 + 0.35 * j * (rnd() * 2 - 1), drop: 0.04 * j }
        : lv;
      results = [];
      rec.reset?.();
      rec.state = "IDLE"; rec.activeBuffer = []; rec.lastInferAt = -1e9; rec.win = null; rec.waitForRest = false; rec.preRoll = []; rec.prevFrame = null;
      let ts = 1e6 + Math.random() * 1e5;
      for (const f of stream(ref.frames, p)) {
        await rec.pushFrame(f, { hasVisibleHand: f.slice(9, 51).some((q) => Number.isFinite(q[0])), timestamp: ts });
        ts += 33.3;
      }
      const res = results.filter((x) => x && (x.top3?.length || x.gloss));
      if (!res.length) { c.none++; continue; }
      const last = res[res.length - 1];
      TRIALS.push({lv: lv.name, ok: last.top3?.[0]?.gloss === gloss, conf: last.confidence, margin: last.margin, vconf: (rec.lastFusion?.perModality||[]).find(m=>m.modality==='video')?.confidence ?? null});
      if (last.top3?.[0]?.gloss === gloss) c.top1++;
      if (last.success) { c.accepted++; last.gloss === gloss ? c.correctAccepted++ : c.wrongAccepted++; }
      else { c.rejected++; c.reasons[last.rejectionReason] = (c.reasons[last.rejectionReason] || 0) + 1; }
    }
  }
  const n = Object.keys(refs).length * (lv.jitter ? 3 : 1);
  summary.push({ level: lv.name, n, top1: c.top1, accepted_correct: c.correctAccepted, accepted_wrong: c.wrongAccepted,
    rejected: c.rejected, no_segment: c.none, reasons: c.reasons });
}
fs.writeFileSync("pos.json", JSON.stringify(TRIALS));
console.log(JSON.stringify({ gates: { minConfidence: rec.minConfidence, margin: rec.autoSpeakMarginThreshold,
  minActiveMs: rec.minActiveDurationMs, poseAgree: rec.requirePoseAgreement }, summary }, null, 1));

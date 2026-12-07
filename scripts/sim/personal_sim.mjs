// Simulasi kalibrasi pribadi: "pengguna" = distorsi sistematis per kelas (posisi & bentuk tangan beda dari penanda data latih)
import fs from "node:fs"; import path from "node:path"; import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const ort = require("onnxruntime-web"); ort.env.wasm.numThreads = 1; ort.env.logLevel = "error";
const repo = process.argv[2]; const web = path.join(repo, "web");
const opts = process.argv[3] ? JSON.parse(process.argv[3]) : {};
globalThis.window = { ort };
globalThis.fetch = async (u) => { const p = path.join(web, String(u).replace(/^\.\//, "")); return { ok: fs.existsSync(p), status: 200, json: async () => JSON.parse(fs.readFileSync(p, "utf8")) }; };
const oc = ort.InferenceSession.create.bind(ort.InferenceSession);
ort.InferenceSession.create = (u, o) => oc(path.join(web, String(u).replace(/^\.\//, "")), o);
const { XmfRecognizer } = await import(path.join(web, "js/xmf.js"));
const { PersonalAdapter } = await import(path.join(web, "js/personal.js"));
const refs = JSON.parse(fs.readFileSync(path.join(web, "model/reference_signs.json"), "utf8")).gloss;
let seed = opts.seed || 7; const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
const g = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(2 * Math.PI * rnd());
const results = []; const rec = new XmfRecognizer({ frameStore: null, onPrediction: (r) => results.push(r) });
await rec.init();
const classes = rec.labels;
const SYS = opts.sys ?? 0.05, SHAPE = opts.shape ?? 0.025;
function makeUser() {
  const u = { scale: 1 + 0.1 * g(), rot: 0.08 * g(), per: {} };
  for (const c of classes) u.per[c] = { hx: SYS * g(), hy: SYS * g(), shape: Array.from({ length: 42 }, () => [SHAPE * g(), SHAPE * g()]), warp: 0.25 * g() };
  return u;
}
function trial(u, c) {
  const fr = refs[c].frames, P = u.per[c]; const T = Math.round(fr.length * (0.8 + 0.5 * rnd()));
  const out = [];
  for (let t = 0; t < T; t++) {
    let x = t / (T - 1); x = Math.min(1, Math.max(0, x + P.warp * x * (1 - x)));
    const f = fr[Math.round(x * (fr.length - 1))];
    out.push(f.map((p, i) => {
      if (!p || (p[0] === 0 && p[1] === 0)) return [NaN, NaN, NaN];
      let px = p[0], py = p[1];
      if (i >= 9 && i < 51) { px += P.hx + P.shape[i - 9][0]; py += P.hy + P.shape[i - 9][1]; }
      px = 0.5 + (px - 0.5) * u.scale; py = 0.45 + (py - 0.45) * u.scale;
      const ca = Math.cos(u.rot), sa = Math.sin(u.rot);
      const X = 0.5 + (px - 0.5) * ca - (py - 0.45) * sa, Y = 0.45 + (px - 0.5) * sa + (py - 0.45) * ca;
      return [X + 0.006 * g(), Y + 0.006 * g(), 0];
    }));
  }
  return out;
}
async function run(seq) { results.length = 0; await rec.classifySequence(seq); return results[results.length - 1]; }
const ENR = opts.enroll ?? 3, TEST = opts.test ?? 5, USERS = opts.users ?? 3, SUBSET = opts.subset ?? classes.length;
const agg = { base: [0, 0, 0], pers: [0, 0, 0], baseNE: [0, 0, 0], persNE: [0, 0, 0] };
for (let k = 0; k < USERS; k++) {
  const u = makeUser(); const ad = new PersonalAdapter({ storage: null, ...(opts.ad || {}) });
  rec.personal = null;
  const enrolled = classes.slice(0, SUBSET);
  for (const c of enrolled) for (let e = 0; e < ENR; e++) { const r = await run(trial(u, c)); ad.add("gloss", c, r.feat); }
  for (const c of classes) for (let t = 0; t < TEST; t++) {
    const seq = trial(u, c);
    for (const mode of ["base", "pers"]) {
      rec.personal = mode === "pers" ? ad : null;
      const r = await run(seq);
      const key = enrolled.includes(c) ? mode : mode + "NE";
      agg[key][0] += 1; agg[key][1] += r.top3[0].gloss === c ? 1 : 0; agg[key][2] += r.canAutoSpeak && r.gloss !== c ? 1 : 0;
    }
  }
}
const f = (a) => a[0] ? `top1 ${(100 * a[1] / a[0]).toFixed(1)}%  salah-diterima ${(100 * a[2] / a[0]).toFixed(1)}%  (n=${a[0]})` : "-";
console.log(JSON.stringify(opts)); for (const k of Object.keys(agg)) console.log(k.padEnd(7), f(agg[k]));

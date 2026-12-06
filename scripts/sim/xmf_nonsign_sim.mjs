// Gerakan BUKAN isyarat (tangan bergerak acak halus di ruang isyarat) -> berapa yang salah diterima sebagai kata
import fs from "node:fs"; import path from "node:path"; import { createRequire } from "node:module";
const require=createRequire(import.meta.url); const ort=require("onnxruntime-web"); ort.env.logLevel="error";
const repo=process.argv[2], web=path.join(repo,"web"); const gates=process.argv[3]?JSON.parse(process.argv[3]):null;
globalThis.window={ort}; globalThis.fetch=async(u)=>{const p=path.join(web,String(u).replace(/^\.\//,""));return{ok:true,status:200,json:async()=>JSON.parse(fs.readFileSync(p,"utf8"))}};
const oc=ort.InferenceSession.create.bind(ort.InferenceSession); ort.InferenceSession.create=(u,o)=>oc(path.join(web,String(u).replace(/^\.\//,"")),o);
const { XmfRecognizer } = await import(path.join(web,"js/xmf.js"));
const refs=Object.values(JSON.parse(fs.readFileSync(path.join(web,"model/reference_signs.json"),"utf8")).gloss);
let results=[]; const rec=new XmfRecognizer({frameStore:null,onPrediction:(r)=>results.push(r)}); await rec.init();
if (gates) Object.assign(rec,gates);
let seed=7; const rnd=()=>((seed=(seed*1103515245+12345)&0x7fffffff)/0x7fffffff); const nan=[NaN,NaN,NaN];
let acc=0, cand=0, n=0; const NEG=[];
for (let k=0;k<64;k++){
  const ref=refs[k%refs.length].frames; const f0=ref[Math.floor(ref.length/2)];
  const tf=(p)=>(!p||(p[0]===0&&p[1]===0))?nan:[p[0],p[1],0];
  const body=f0.map((p,i)=>(i>=9&&i<51?nan:tf(p)));
  // tangan kanan bergerak acak halus (melambai / menggaruk / merapikan rambut), tangan kiri diam di bawah
  const rh=f0.slice(30,51).map(tf); const wx=rh[0][0], wy=rh[0][1];
  const T=40+Math.floor(rnd()*50); let ax=0.3+rnd()*0.4, fx=1+rnd()*3, fy=1+rnd()*3, ph=rnd()*6;
  const seq=[...Array(15).fill(0).map(()=>body)];
  for(let t=0;t<T;t++){ const dx=0.08*Math.sin(fx*t/10+ph)*ax, dy=0.06*Math.cos(fy*t/10)*ax - 0.002*t*(k%2);
    const f=body.map(p=>[...p]); for(let h=0;h<21;h++){ const q=rh[h]; if(Number.isFinite(q[0])) f[30+h]=[q[0]+dx,q[1]+dy,0]; } seq.push(f); }
  for(let t=0;t<25;t++) seq.push(body);
  results=[]; rec.state="IDLE"; rec.win=null; rec.waitForRest=false; rec.preRoll=[]; rec.prevFrame=null; let ts=9e6;
  for(const f of seq){ await rec.pushFrame(f,{hasVisibleHand:f.slice(9,51).some(q=>Number.isFinite(q[0])),timestamp:ts}); ts+=33.3; }
  n++; const r=results.filter(x=>x&&x.top3?.length).pop(); NEG.push({conf:r?.confidence??0, margin:r?.margin??0, vconf:(rec.lastFusion?.perModality||[]).find(m=>m.modality==='video')?.confidence??0}); if(r?.success) acc++; else if(r?.candidateAvailable) cand++;
}
fs.writeFileSync('neg.json',JSON.stringify(NEG));console.log(JSON.stringify({gates:{conf:rec.minConfidence,margin:rec.autoSpeakMarginThreshold},non_sign_streams:n,falsely_accepted:acc,shown_as_candidate_only:cand}));

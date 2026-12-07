/**
 * web/js/simple.js
 * Antarmuka ringkas SignBridge: hanya BISINDO (32 kata) + ejaan jari A–Z.
 *   1. Isyarat -> Teks & Suara (kamera, mode Kata / Ejaan / Hibrid)
 *   2. Teks / Suara -> Isyarat (peraga kerangka dari data asli; kata di luar kosakata dieja)
 *   3. Kamus (peraga tiap kata/huruf + uji model pada peraga itu)
 * Logika pengenalan sama dengan versi lengkap (versi-lengkap.html / app.js).
 */

import { APP_CONFIG, CLASSROOM_CONCEPTS } from "./config.js";
import { speakText, unlockSpeechAudio, SpeechListener } from "./speech.js";
import { VisionManager, drawSkeleton86, generateReferenceSignKeypoints, setReferenceSigns, hasRealReference } from "./vision.js";
import { SIGN_STATE, isInSigningSpace, checkCameraFraming, computeHandMotionEnergy } from "./recognizer.js";
import { FingerspellRecognizer } from "./fingerspell.js";
import { XmfFrameStore, XmfRecognizer, XmfAlphabet } from "./xmf.js";
import { SpellingBuffer } from "./spelling.js";

const $ = (id) => document.getElementById(id);
const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => `${Math.round((x || 0) * 100)}%`;

// Titik (0,0) pada peraga = tidak terdeteksi; untuk model harus NaN (sama seperti MediaPipe live)
const toModelInput = (seq) => seq.map((f) => f.map((p) => (p[0] === 0 && p[1] === 0 ? [NaN, NaN, NaN] : p)));

class SimpleApp {
  constructor() {
    this.mode = "hibrid";            // "kata" | "ejaan" | "hibrid"
    this.autoSpeak = true;
    this.words = [];                 // [{text, kind:"kata"|"ejaan", gloss?}]
    this.heldLetters = [];
    this.lastSpokenAt = 0;
    this.testTarget = null;          // saat uji model di Kamus, hasil diarahkan ke Kamus
    this.concepts = [];              // 32 konsep yang benar-benar dikenali model
    this.anim = { speak: null, dict: null };

    const sp = APP_CONFIG.spelling || {};
    this.spelling = new SpellingBuffer({
      wordPauseMs: sp.wordPauseMs ?? 2200,
      handDownCommitMs: sp.handDownCommitMs ?? 700,
      onChange: () => this.renderSpelling(),
      onCommit: (word) => this.commitSpelled(word)
    });
    this.frames = new XmfFrameStore({ videoEl: () => $("camera-video") });
    this.recognizer = new XmfRecognizer({
      frameStore: this.frames,
      onStateChange: (info) => {
        if (info?.state === SIGN_STATE.IDLE && ["gerakan-terlalu-singkat", "ejaan-jari"].includes(info.reason)) this.flushHeld();
        this.renderState(info);
      },
      onPrediction: (pred) => this.onSign(pred)
    });
    this.alphabet = new XmfAlphabet({ frameStore: this.frames, onPrediction: (p) => this.onLetter(p) });
    this.fallbackSpeller = new FingerspellRecognizer({ onPrediction: (p) => this.onLetter(p) });
    this.mic = new SpeechListener({
      lang: "id-ID",
      onResult: ({ text, isFinal }) => {
        $("speak-input").value = text;
        if (isFinal) this.playSentence();
      },
      onStateChange: (st) => {
        const on = Boolean(st?.listening);
        $("mic-btn").textContent = on ? "⏹ Berhenti" : "🎤 Bicara";
        $("mic-btn").classList.toggle("rec", on);
        this.micOn = on;
      }
    });
  }

  async init() {
    this.bindTabs();
    this.bindSignTab();
    this.bindSpeakTab();
    const refs = fetch("./model/reference_signs.json").then((r) => (r.ok ? r.json() : null)).then(setReferenceSigns).catch(() => {});

    let status;
    try {
      status = await this.recognizer.init();
      await this.fallbackSpeller.init().catch(() => {});
      await this.alphabet.init().catch(() => {});
    } catch (e) {
      status = { ready: false, error: e.message };
    }
    await refs;
    const labels = this.recognizer.labels || [];
    this.concepts = labels.map((g) => CLASSROOM_CONCEPTS.find((c) => c.bisindo === g) || { bisindo: g, id_text: g });
    this.buildDictionary();

    const pill = $("model-status");
    if (this.recognizer.engine === "xmf") {
      pill.textContent = `Model siap · ${labels.length} kata + A–Z`;
      pill.className = "pill pill-ok";
    } else {
      pill.textContent = status?.ready ? "Model cadangan aktif" : "Model gagal dimuat";
      pill.className = "pill pill-warn";
      pill.title = status?.error || "";
    }
  }

  /* ---------------- Navigasi ---------------- */
  bindTabs() {
    document.querySelectorAll(".tab").forEach((btn) =>
      btn.addEventListener("click", () => {
        const name = btn.dataset.tab;
        document.querySelectorAll(".tab").forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", String(b === btn));
        });
        document.querySelectorAll(".panel").forEach((p) => {
          const on = p.id === `tab-${name}`;
          p.classList.toggle("active", on);
          p.hidden = !on;
        });
      })
    );
    $("tts-toggle").addEventListener("change", (e) => { this.autoSpeak = e.target.checked; });
  }

  /* ---------------- 1. Isyarat -> Teks ---------------- */
  bindSignTab() {
    this.vision = new VisionManager({
      videoEl: $("camera-video"),
      canvasEl: $("camera-canvas"),
      onFrameKeypoints: (f) => this.onFrame(f)
    });

    $("cam-btn").addEventListener("click", async () => {
      unlockSpeechAudio();
      const btn = $("cam-btn");
      if (this.camOn) {
        this.vision.stopCamera();
        this.camOn = false;
        btn.textContent = "Mulai Kamera";
        btn.classList.add("primary");
        $("cam-placeholder").hidden = false;
        $("sign-state").textContent = "Kamera mati";
        $("framing-hint").hidden = true;
        this.spelling.commit("manual");
        return;
      }
      btn.disabled = true;
      btn.textContent = "Membuka kamera…";
      try {
        await this.vision.startCamera();
        this.camOn = true;
        btn.textContent = "Hentikan Kamera";
        btn.classList.remove("primary");
        $("cam-placeholder").hidden = true;
        $("sign-state").textContent = "Siap — angkat tangan";
      } catch (e) {
        btn.textContent = "Mulai Kamera";
        $("cam-placeholder").innerHTML = `<span>Kamera tidak bisa dibuka: ${esc(e.message || e)}.<br>Izinkan akses kamera lalu coba lagi.</span>`;
      } finally {
        btn.disabled = false;
      }
    });

    const hints = {
      kata: "Angkat tangan → peragakan satu kata → turunkan tangan.",
      ejaan: "Tahan tiap huruf ±½ detik. Turunkan tangan (atau diam 2 detik) untuk menyelesaikan kata.",
      hibrid: "Angkat tangan → peragakan satu kata → turunkan tangan. Untuk mengeja, tahan tiap huruf ±½ detik lalu turunkan tangan."
    };
    document.querySelectorAll(".seg-btn").forEach((b) =>
      b.addEventListener("click", () => {
        this.mode = b.dataset.mode;
        document.querySelectorAll(".seg-btn").forEach((x) => {
          x.classList.toggle("active", x === b);
          x.setAttribute("aria-pressed", String(x === b));
        });
        $("mode-hint").textContent = hints[this.mode];
        this.spelling.commit("manual");
        this.heldLetters = [];
      })
    );

    $("speak-btn").addEventListener("click", () => {
      unlockSpeechAudio();
      const t = this.sentenceText();
      if (t) speakText(t, "id-ID");
    });
    $("undo-btn").addEventListener("click", () => {
      if (this.spelling.pending) this.spelling.backspace();
      else this.words.pop();
      this.renderSentence();
    });
    $("clear-btn").addEventListener("click", () => {
      if (this.words.length) this.pushHistory(this.sentenceText());
      this.words = [];
      this.heldLetters = [];
      this.spelling.clear();
      this.renderSentence();
      $("candidates").innerHTML = '<span class="muted">–</span>';
    });
  }

  onFrame({ kp86, rightHand21, leftHand21, hasVisibleHand }) {
    if (!kp86) return;
    this.frames.capture(kp86);
    const now = performance.now();
    const inSpace = isInSigningSpace(kp86);

    const framing = checkCameraFraming(kp86);
    const hint = $("framing-hint");
    if (!framing.ok) {
      hint.textContent = framing.code === "TOO_CLOSE" ? "Mundur sedikit" : "Naikkan tangan sedikit";
      hint.hidden = false;
    } else hint.hidden = true;

    this.spelling.tick(now, Boolean(hasVisibleHand && inSpace));
    const activeHand = rightHand21 || leftHand21;
    // Huruf hanya dibaca saat tangan DIAM di ruang isyarat (transisi antar-huruf tidak jadi huruf liar)
    const energy = computeHandMotionEnergy(this._prevKp || null, kp86);
    this._prevKp = kp86;
    const steady = energy < (APP_CONFIG.spelling?.maxLetterMotion ?? 0.012);
    const spell = () => {
      if (!inSpace) return;
      if (!steady) { this.alphabet.noteTransition?.(); return; }
      if (this.alphabet.ready) this.alphabet.push(kp86);
      else this.fallbackSpeller.pushHandFrame(activeHand);
    };

    if (this.mode === "ejaan") spell();
    else if (this.mode === "kata") this.recognizer.pushFrame(kp86, { hasVisibleHand, timestamp: now });
    else {
      this.recognizer.pushFrame(kp86, { hasVisibleHand, timestamp: now });
      if (activeHand && this.recognizer.state !== SIGN_STATE.CLASSIFYING) spell();
    }
  }

  renderState(info = {}) {
    if (!this.camOn) return;
    const el = $("sign-state");
    const map = {
      needs_confirmation: `Kurang yakin: ${info.candidate || "?"} — pilih kandidat`,
      below_confidence: "Kurang jelas — ulangi lebih tegas",
      below_margin: "Mirip kata lain — ulangi",
      "stroke-too-short": "Terlalu singkat — ulangi penuh",
      "hands-resting": "Siap — angkat tangan"
    };
    if (map[info.reason]) { el.textContent = map[info.reason]; return; }
    el.textContent = {
      IDLE: "Siap — angkat tangan",
      RECORDING: "Membaca isyarat…",
      CLASSIFYING: "Mengenali…",
      SENTENCE: "Dikenali",
      SPEAKING: "Mengucapkan…"
    }[info.state] || "Siap";
  }

  onLetter(pred) {
    if (!pred?.letter || this.testTarget) return;
    const letter = String(pred.letter).toUpperCase();
    this.recognizer.noteAlphabetEmitted?.();
    // Hibrid: selama jendela isyarat kata terbuka, huruf ditahan dulu; diputuskan saat jendela selesai
    const holding = this.mode === "hibrid" && this.recognizer.engine === "xmf" && this.recognizer.state === SIGN_STATE.RECORDING;
    if (holding) this.heldLetters.push(letter);
    else this.spelling.push(letter, performance.now());
    this.vision.setHudText(holding ? "ISYARAT…" : `EJAAN: ${this.spelling.word}_`);
    if (Array.isArray(pred.top3)) {
      $("candidates").innerHTML = pred.top3.map((t) => `<span class="chip static">Huruf ${esc(t.letter)} <b>${pct(t.confidence)}</b></span>`).join("");
    }
  }

  flushHeld() {
    const held = this.heldLetters;
    this.heldLetters = [];
    const t = performance.now();
    for (const L of held) this.spelling.push(L, t);
  }

  async onSign(pred) {
    if (this.testTarget) return this.showTestResult(pred);
    if (!pred) return;
    const held = this.heldLetters.length;
    const accepted = Boolean(pred.canAutoSpeak && pred.gloss);
    const spellingLike = held >= 3 && (pred.confidence || 0) < 0.8;  // banyak huruf & kata tidak sangat yakin = mengeja
    if (!accepted || spellingLike) {
      this.flushHeld();
      if (spellingLike) return;
    } else this.heldLetters = [];

    this.renderCandidates(pred);
    if (accepted) {
      const now = performance.now();
      const last = this.words[this.words.length - 1];
      if (last?.gloss === pred.gloss && now - this.lastSpokenAt < (APP_CONFIG.speechCooldownMs || 1200)) return;
      if (this.spelling.pending) await this.spelling.commit("sign_accepted");
      this.addWord(pred.gloss);
      this.lastSpokenAt = now;
    }
  }

  renderCandidates(pred) {
    const box = $("candidates");
    const candMin = this.recognizer.candidateConfidenceThreshold ?? 0.2;
    const autoMin = this.recognizer.minConfidence ?? 0.45;
    const items = (pred.top3 || []).filter((t) => t.gloss && t.confidence >= candMin);
    if (!items.length) { box.innerHTML = '<span class="muted">Tidak ada kandidat yang cukup yakin — ulangi isyarat.</span>'; return; }
    box.innerHTML = items
      .map((t) => `<button class="chip ${t.confidence >= autoMin ? "ok" : "maybe"}" data-gloss="${esc(t.gloss)}">${esc(this.label(t.gloss))} <b>${pct(t.confidence)}</b></button>`)
      .join("");
    box.querySelectorAll("button[data-gloss]").forEach((b) =>
      b.addEventListener("click", () => {
        unlockSpeechAudio();
        this.addWord(b.dataset.gloss);
      })
    );
  }

  label(gloss) {
    const c = this.concepts.find((x) => x.bisindo === gloss) || CLASSROOM_CONCEPTS.find((x) => x.bisindo === gloss);
    return c ? c.id_text : gloss;
  }

  addWord(gloss) {
    const text = this.label(gloss);
    this.words.push({ text, kind: "kata", gloss });
    this.renderSentence();
    if (this.autoSpeak) speakText(text, "id-ID");
  }

  commitSpelled(word) {
    if (!word) return;
    const text = word.charAt(0) + word.slice(1).toLowerCase();
    this.words.push({ text, kind: "ejaan" });
    this.renderSentence();
    if (this.autoSpeak) speakText(text, "id-ID");
  }

  sentenceText() {
    return this.words.map((w) => w.text).join(" ");
  }

  renderSentence() {
    const el = $("sentence");
    if (!this.words.length) {
      el.textContent = "Belum ada isyarat.";
      el.classList.add("empty");
    } else {
      el.classList.remove("empty");
      el.innerHTML = this.words.map((w) => `<span class="w ${w.kind}" title="${w.kind === "kata" ? "isyarat kata" : "ejaan jari"}">${esc(w.text)}</span>`).join(" ");
    }
    this.renderSpelling();
  }

  renderSpelling() {
    const w = this.spelling.word;
    $("spelling").textContent = w ? `${w}_` : "–";
  }

  pushHistory(text) {
    if (!text) return;
    const li = document.createElement("li");
    li.textContent = text;
    $("history").prepend(li);
    while ($("history").children.length > 8) $("history").lastChild.remove();
  }

  /* ---------------- 2. Teks / Suara -> Isyarat ---------------- */
  bindSpeakTab() {
    $("play-btn").addEventListener("click", () => this.playSentence());
    $("speak-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); this.playSentence(); }
    });
    $("mic-btn").addEventListener("click", () => {
      unlockSpeechAudio();
      if (this.micOn) this.mic.stop();
      else this.mic.start().catch((e) => { $("speak-caption").textContent = `Mikrofon tidak tersedia: ${e.message || e}`; });
    });
    this.drawIdle("speak-canvas", "Ketik kalimat lalu tekan Peragakan");
  }

  /** Kalimat -> deret langkah: kata dalam kosakata = isyarat kata, sisanya dieja A–Z. */
  textToSteps(text) {
    const words = String(text || "").toLowerCase().replace(/[^a-z\s]/g, " ").split(/\s+/).filter(Boolean);
    const vocab = this.concepts.map((c) => ({ c, keys: [c.bisindo.toLowerCase().replace(/_/g, " "), ...String(c.id_text).toLowerCase().split("/").map((s) => s.trim())] }));
    const steps = [];
    for (let i = 0; i < words.length; i++) {
      // coba frasa dua kata dulu (mis. "terima kasih")
      const two = i + 1 < words.length ? `${words[i]} ${words[i + 1]}` : null;
      let hit = two && vocab.find((v) => v.keys.includes(two));
      if (hit) { steps.push({ kind: "kata", key: hit.c.bisindo, text: hit.c.id_text }); i++; continue; }
      hit = vocab.find((v) => v.keys.includes(words[i]));
      if (hit) { steps.push({ kind: "kata", key: hit.c.bisindo, text: hit.c.id_text }); continue; }
      steps.push({ kind: "ejaan", key: words[i].toUpperCase(), text: words[i] });
    }
    return steps;
  }

  playSentence() {
    const steps = this.textToSteps($("speak-input").value);
    const chips = $("seq-chips");
    if (!steps.length) {
      chips.innerHTML = '<span class="muted">–</span>';
      this.drawIdle("speak-canvas", "Ketik kalimat lalu tekan Peragakan");
      return;
    }
    chips.innerHTML = steps.map((s, i) => `<span class="chip static ${s.kind}" data-i="${i}">${s.kind === "kata" ? esc(s.text) : `${esc(s.key)} <small>(eja)</small>`}</span>`).join("");
    // Rangkai klip: kata = 48 frame, huruf = 14 frame
    const clips = [];
    steps.forEach((s, i) => {
      if (s.kind === "kata") clips.push({ i, label: s.text, seq: generateReferenceSignKeypoints(s.key, 48) });
      else for (const L of s.key) if (LETTERS.includes(L)) clips.push({ i, label: `${s.key} — huruf ${L}`, seq: generateReferenceSignKeypoints(L, 14) });
    });
    this.playClips("speak", "speak-canvas", "speak-caption", clips, (i) => {
      chips.querySelectorAll(".chip").forEach((c) => c.classList.toggle("now", Number(c.dataset.i) === i));
    });
  }

  /* ---------------- 3. Kamus ---------------- */
  buildDictionary() {
    const wordsEl = $("dict-words");
    wordsEl.innerHTML = this.concepts
      .map((c) => `<button class="chip" data-key="${esc(c.bisindo)}">${esc(c.id_text)}${hasRealReference(c.bisindo) ? "" : " <small>*</small>"}</button>`)
      .join("");
    $("dict-letters").innerHTML = LETTERS.map((L) => `<button class="chip" data-key="${L}">${L}</button>`).join("");
    document.querySelectorAll("#dict-words .chip, #dict-letters .chip").forEach((b) =>
      b.addEventListener("click", () => {
        document.querySelectorAll("#dict-words .chip, #dict-letters .chip").forEach((x) => x.classList.toggle("now", x === b));
        this.showDictItem(b.dataset.key);
      })
    );
    $("dict-test").addEventListener("click", () => this.testDictItem());
    this.drawIdle("dict-canvas", "Pilih kata atau huruf");
  }

  showDictItem(key) {
    this.dictKey = key;
    const isLetter = key.length === 1;
    const name = isLetter ? `Huruf ${key}` : this.label(key);
    const real = hasRealReference(key);
    const src = real ? (isLetter ? "foto alfabet tervalidasi Kawan Tuli" : "klip asli WL-BISINDO") : "ilustrasi (belum ada data asli)";
    const seq = generateReferenceSignKeypoints(key, isLetter ? 24 : 64);
    this.playClips("dict", "dict-canvas", "dict-caption", [{ label: `${name} · ${src}`, seq }], null, true);
    const btn = $("dict-test");
    btn.disabled = isLetter || !real || this.recognizer.engine !== "xmf";
    btn.title = isLetter ? "Uji model tersedia untuk isyarat kata" : "";
    $("dict-result").textContent = "";
  }

  async testDictItem() {
    const key = this.dictKey;
    if (!key || key.length === 1) return;
    $("dict-result").textContent = "Menjalankan model…";
    this.testTarget = key;
    try {
      await this.recognizer.classifySequence(toModelInput(generateReferenceSignKeypoints(key, 64)));
    } catch (e) {
      $("dict-result").textContent = `Gagal: ${e.message || e}`;
    } finally {
      this.testTarget = null;
    }
  }

  showTestResult(pred) {
    const target = this.testTarget;
    const top = (pred?.top3 || []).filter((t) => t.gloss);
    if (!top.length) { $("dict-result").textContent = "Model tidak memberi hasil."; return; }
    const ok = top[0].gloss === target;
    $("dict-result").innerHTML =
      `${ok ? "✅ Benar" : "⚠️ Berbeda"} — model menebak: ` +
      top.map((t) => `<b>${esc(this.label(t.gloss))}</b> ${pct(t.confidence)}`).join(" · ");
  }

  /* ---------------- Animasi peraga ---------------- */
  drawIdle(canvasId, text) {
    const c = $(canvasId);
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "600 20px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(text, c.width / 2, c.height / 2);
  }

  playClips(slot, canvasId, captionId, clips, onClip = null, loop = false) {
    if (this.anim[slot]) cancelAnimationFrame(this.anim[slot]);
    const c = $(canvasId);
    const ctx = c.getContext("2d");
    if (!clips.length) return;
    const fps = 20;
    let ci = 0, fi = 0, last = 0;
    const tick = (t) => {
      if (t - last >= 1000 / fps) {
        last = t;
        const clip = clips[ci];
        if (fi === 0) {
          $(captionId).textContent = clip.label;
          onClip?.(clip.i);
        }
        drawSkeleton86(ctx, clip.seq[fi], c.width, c.height, { clear: true, mirror: false, hudText: `PERAGA: ${clip.label}` });
        fi++;
        if (fi >= clip.seq.length) {
          fi = 0;
          ci++;
          if (ci >= clips.length) {
            if (!loop) { onClip?.(-1); this.anim[slot] = null; return; }
            ci = 0;
          }
        }
      }
      this.anim[slot] = requestAnimationFrame(tick);
    };
    this.anim[slot] = requestAnimationFrame(tick);
  }
}

const app = new SimpleApp();
window.signbridge = app;   // untuk uji di console
app.init();   // skrip modul berjalan setelah DOM selesai diurai
if ("serviceWorker" in navigator && location.protocol !== "file:") navigator.serviceWorker.register("./sw.js").catch(() => {});

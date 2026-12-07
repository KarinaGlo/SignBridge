/**
 * web/js/simple.js
 * Antarmuka ringkas SignBridge: percakapan dua arah Tuli <-> Dengar, hanya BISINDO (32 kata) + ejaan jari A–Z.
 *   - Tuli  -> Dengar: isyarat di kamera -> draf kalimat -> pesan (dibacakan TTS)
 *   - Dengar -> Tuli : suara (Web Speech) / ketik -> pesan + peraga kerangka isyarat
 *   - Kamus: peraga tiap kata/huruf + uji model pada peraga itu
 * Logika pengenalan sama dengan versi lengkap (versi-lengkap.html / app.js).
 */

import { APP_CONFIG, CLASSROOM_CONCEPTS } from "./config.js";
import { speakText, unlockSpeechAudio } from "./speech.js";
import { VisionManager, drawSkeleton86, generateReferenceSignKeypoints, setReferenceSigns, hasRealReference } from "./vision.js";
import { SIGN_STATE, isInSigningSpace, checkCameraFraming, computeHandMotionEnergy } from "./recognizer.js";
import { FingerspellRecognizer } from "./fingerspell.js";
import { XmfFrameStore, XmfRecognizer, XmfAlphabet } from "./xmf.js";
import { SpellingBuffer } from "./spelling.js";
import { PersonalAdapter, SPELL_CLASS } from "./personal.js";

const $ = (id) => document.getElementById(id);
const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => `${Math.round((x || 0) * 100)}%`;
const clock = () => new Date().toLocaleTimeString("id-ID", { hour: "2-digit", minute: "2-digit" });
const AUTO_SEND_MS = 3500;   // draf isyarat terkirim otomatis setelah jeda tanpa kata baru

// Titik (0,0) pada peraga = tidak terdeteksi; untuk model harus NaN (sama seperti MediaPipe live)
const toModelInput = (seq) => seq.map((f) => f.map((p) => (p[0] === 0 && p[1] === 0 ? [NaN, NaN, NaN] : p)));

/* ------------------------------------------------------------------------------------------
 * Pengenal suara pengguna Dengar (Web Speech API), mode kontinu: tetap mendengar sampai dimatikan.
 * Error TIDAK lagi didiamkan — pesannya ditampilkan agar jelas kenapa tidak ada teks.
 * ---------------------------------------------------------------------------------------- */
class ContinuousSpeech {
  constructor({ lang = "id-ID", onInterim, onFinal, onState, onError }) {
    Object.assign(this, { lang, onInterim, onFinal, onState, onError });
    this.Ctor = window.SpeechRecognition || window.webkitSpeechRecognition || null;
    this.on = false;
  }
  get supported() { return Boolean(this.Ctor); }
  start() {
    if (!this.Ctor) {
      this.onError("Browser ini tidak mendukung pengenalan suara. Pakai Google Chrome, atau ketik pesannya.");
      return;
    }
    this.on = true;
    this._spawn();
    this.onState(true);
  }
  stop() {
    this.on = false;
    try { this.rec?.stop(); } catch (_e) {}
    this.onState(false);
  }
  _spawn() {
    const rec = new this.Ctor();
    rec.lang = this.lang;
    rec.continuous = true;
    rec.interimResults = true;
    rec.onresult = (ev) => {
      let interim = "";
      for (let i = ev.resultIndex; i < ev.results.length; i++) {
        const t = ev.results[i][0].transcript.trim();
        if (ev.results[i].isFinal) { if (t) this.onFinal(t); }
        else interim += `${t} `;
      }
      this.onInterim(interim.trim());
    };
    rec.onerror = (ev) => {
      const msg = {
        "not-allowed": "Akses mikrofon ditolak. Klik ikon gembok di address bar → izinkan Mikrofon (di Mac cek juga System Settings → Privacy & Security → Microphone).",
        "service-not-allowed": "Akses mikrofon ditolak. Klik ikon gembok di address bar → izinkan Mikrofon.",
        "audio-capture": "Mikrofon tidak ditemukan. Periksa mikrofon perangkat.",
        network: "Pengenal suara Chrome butuh koneksi internet. Periksa koneksi, atau ketik pesannya."
      }[ev.error];
      if (msg) { this.on = false; this.onState(false); this.onError(msg); }
      // "no-speech" / "aborted": abaikan, dimulai lagi di onend selama masih aktif
    };
    rec.onend = () => {
      if (this.on) setTimeout(() => this.on && this._spawn(), 250);
    };
    this.rec = rec;
    try { rec.start(); } catch (e) { this.onError(`Mikrofon gagal dimulai: ${e.message || e}`); }
  }
}

class SimpleApp {
  constructor() {
    this.mode = "hibrid";            // "kata" | "ejaan" | "hibrid"
    this.autoSpeak = true;
    this.draft = [];                 // kata dalam draf isyarat: [{text, kind:"kata"|"ejaan", gloss?}]
    this.messages = [];              // [{from:"tuli"|"dengar", text, via, steps?}]
    this.heldLetters = [];
    this.lastSpokenAt = 0;
    this.lastTtsText = "";
    this.testTarget = null;          // saat uji model di Kamus, hasil diarahkan ke Kamus
    this.concepts = [];              // 32 konsep yang benar-benar dikenali model
    this.anim = { speak: null, dict: null };
    this.personal = new PersonalAdapter();   // kalibrasi pribadi (contoh rekaman pengguna, di localStorage)
    this.calib = { armed: false, letterFeats: [], spellUntil: 0 };

    const sp = APP_CONFIG.spelling || {};
    this.spelling = new SpellingBuffer({
      wordPauseMs: sp.wordPauseMs ?? 2200,
      handDownCommitMs: sp.handDownCommitMs ?? 700,
      onChange: () => this.renderDraft(),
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
    this.speech = new ContinuousSpeech({
      lang: "id-ID",
      onInterim: (t) => this.showInterim(t),
      onFinal: (t) => this.onHeard(t),
      onState: (on) => this.renderMic(on),
      onError: (msg) => this.micMessage(msg, true)
    });
  }

  async init() {
    this.bindTabs();
    this.bindSignSide();
    this.bindHearingSide();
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
    this.recognizer.personal = this.personal;
    this.alphabet.personal = this.personal;
    this.alphabet.onFeature = (feat) => this.onAlphabetFeature(feat);
    this.bindCalibration();
    this.concepts = labels.map((g) => CLASSROOM_CONCEPTS.find((c) => c.bisindo === g) || { bisindo: g, id_text: g });
    this.buildDictionary();

    const pill = $("model-status");
    if (this.recognizer.engine === "xmf") {
      pill.textContent = `Model siap · ${labels.length} kata + A–Z`;
      this.modelPillBase = pill.textContent;
      this.updateCalibUI();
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
        this.onTabChange(name);
      })
    );
    $("tts-toggle").addEventListener("change", (e) => { this.autoSpeak = e.target.checked; });
  }

  /* =================== Sisi pengguna Tuli: isyarat -> pesan =================== */
  bindSignSide() {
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
        this.syncPracticeCamBtn();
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
        this.syncPracticeCamBtn();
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
      b.addEventListener("click", () => this.setMode(b.dataset.mode))
    );
    this.modeHints = hints;

    $("send-sign-btn").addEventListener("click", () => { unlockSpeechAudio(); this.sendDraft(); });
    $("undo-btn").addEventListener("click", () => {
      if (this.spelling.pending) this.spelling.backspace();
      else this.draft.pop();
      this.renderDraft();
      this.armAutoSend();
    });
    $("clear-btn").addEventListener("click", () => {
      this.draft = [];
      this.heldLetters = [];
      this.spelling.clear();
      clearTimeout(this.autoSendTimer);
      this.renderDraft();
      $("candidates").innerHTML = "";
    });
  }

  setMode(mode) {
    this.mode = mode;
    document.querySelectorAll(".seg-btn").forEach((x) => {
      x.classList.toggle("active", x.dataset.mode === mode);
      x.setAttribute("aria-pressed", String(x.dataset.mode === mode));
    });
    $("mode-hint").textContent = this.modeHints[mode];
    if (!this.practiceOn) this.spelling.commit("manual");
    this.heldLetters = [];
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

    this.signing = Boolean(hasVisibleHand && inSpace);
    this.spelling.tick(now, this.signing);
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

    if (this.mode === "ejaan") {
      spell();
      if (this.practiceOn && (this.calib.armed || now < this.calib.spellUntil || this.recognizer.state === SIGN_STATE.RECORDING)) this.recognizer.pushFrame(kp86, { hasVisibleHand, timestamp: now });
    }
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
    if (this.practiceOn) return this.onPracticeRead({ key: letter, confidence: pred.confidence, top: (pred.top3 || []).map((t) => ({ key: t.letter, confidence: t.confidence })) });
    this.recognizer.noteAlphabetEmitted?.();
    // Hibrid: selama jendela isyarat kata terbuka, huruf ditahan dulu; diputuskan saat jendela selesai
    const holding = this.mode === "hibrid" && this.recognizer.engine === "xmf" && this.recognizer.state === SIGN_STATE.RECORDING;
    if (holding) this.heldLetters.push(letter);
    else this.spelling.push(letter, performance.now());
    clearTimeout(this.autoSendTimer);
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
    if (this.practiceOn) {
      if (this.captureWordSample(pred)) return;
      const top = (pred.top3 || []).filter((t) => t.gloss).map((t) => ({ key: t.gloss, confidence: t.confidence }));
      if (top.length) this.onPracticeRead({ key: pred.canAutoSpeak ? pred.gloss : null, confidence: pred.confidence, top });
      return;
    }
    const held = this.heldLetters.length;
    // Kalibrasi pribadi: jendela ini mirip rekaman "menahan huruf" pengguna -> ini mengeja, bukan kata
    if (held >= 1 && pred.personalSpelling) { this.flushHeld(); return; }
    const accepted = Boolean(pred.canAutoSpeak && pred.gloss);
    const spellingLike = held >= 3 && (pred.confidence || 0) < 0.8;  // banyak huruf & kata tidak sangat yakin = mengeja
    let dropped = [];
    if (!accepted || spellingLike) {
      this.flushHeld();
      if (spellingLike) return;
    } else {
      dropped = this.heldLetters;
      this.heldLetters = [];
    }

    this.renderCandidates(pred, dropped);
    if (accepted) {
      const now = performance.now();
      const last = this.draft[this.draft.length - 1];
      if (last?.gloss === pred.gloss && now - this.lastSpokenAt < (APP_CONFIG.speechCooldownMs || 1200)) return;
      if (this.spelling.pending) await this.spelling.commit("sign_accepted");
      this.addDraftWord(pred.gloss);
      this.lastSpokenAt = now;
    }
  }

  renderCandidates(pred, droppedLetters = []) {
    const box = $("candidates");
    const candMin = this.recognizer.candidateConfidenceThreshold ?? 0.2;
    const autoMin = this.recognizer.minConfidence ?? 0.45;
    const items = (pred.top3 || []).filter((t) => t.gloss && t.confidence >= candMin);
    if (!items.length) { box.innerHTML = '<span class="muted small">Isyarat kurang jelas — ulangi.</span>'; return; }
    box.innerHTML =
      '<span class="muted small">Kandidat:</span> ' +
      items
        .map((t) => `<button class="chip ${t.confidence >= autoMin ? "ok" : "maybe"}" data-gloss="${esc(t.gloss)}">${esc(this.label(t.gloss))} <b>${pct(t.confidence)}</b></button>`)
        .join("");
    box.querySelectorAll("button[data-gloss]").forEach((b) =>
      b.addEventListener("click", () => {
        unlockSpeechAudio();
        this.addDraftWord(b.dataset.gloss);
      })
    );
    // Mode Hibrid: kalau yang dimaksud sebenarnya huruf (mis. "A"), satu ketukan mengganti kata dengan huruf itu
    if (droppedLetters.length && pred.canAutoSpeak) {
      const letters = droppedLetters.join("");
      const alt = document.createElement("button");
      alt.className = "chip ejaan";
      alt.innerHTML = `Bukan kata? Eja <b>${esc(letters)}</b>`;
      alt.addEventListener("click", () => {
        const last = this.draft[this.draft.length - 1];
        if (last?.gloss === pred.gloss) this.draft.pop();
        const t = performance.now();
        for (const L of letters) this.spelling.push(L, t);
        this.renderDraft();
        box.innerHTML = "";
      });
      box.appendChild(alt);
    }
  }

  label(gloss) {
    const c = this.concepts.find((x) => x.bisindo === gloss) || CLASSROOM_CONCEPTS.find((x) => x.bisindo === gloss);
    return c ? c.id_text.split("/")[0].trim() : gloss;
  }

  addDraftWord(gloss) {
    this.draft.push({ text: this.label(gloss), kind: "kata", gloss });
    this.renderDraft();
    this.armAutoSend();
  }

  commitSpelled(word) {
    if (!word) return;
    this.draft.push({ text: word.charAt(0) + word.slice(1).toLowerCase(), kind: "ejaan" });
    this.renderDraft();
    this.armAutoSend();
  }

  /** Draf terkirim sendiri setelah jeda — kecuali tangan masih berisyarat atau ejaan belum selesai. */
  armAutoSend() {
    clearTimeout(this.autoSendTimer);
    if (!this.draft.length) return;
    this.autoSendTimer = setTimeout(() => {
      if (this.signing || this.spelling.pending || this.recognizer.state === SIGN_STATE.RECORDING) return this.armAutoSend();
      this.sendDraft();
    }, AUTO_SEND_MS);
  }

  sendDraft() {
    clearTimeout(this.autoSendTimer);
    if (this.spelling.pending) this.spelling.commit("manual");   // memanggil commitSpelled -> masuk draf
    clearTimeout(this.autoSendTimer);
    if (!this.draft.length) return;
    const text = this.draft.map((w) => w.text).join(" ");
    const parts = this.draft.slice();
    this.draft = [];
    this.renderDraft();
    $("candidates").innerHTML = "";
    this.addMessage({ from: "tuli", text, parts });
    this.say(text);
  }

  say(text) {
    if (!this.autoSpeak || !text) return;
    this.lastTtsText = text.toLowerCase();
    this.ttsUntil = performance.now() + 600 + text.length * 90;   // abaikan mic selama TTS (cegah gema jadi pesan)
    speakText(text, "id-ID");
  }

  renderDraft() {
    const el = $("draft");
    const sp = this.spelling.word;
    if (!this.draft.length && !sp) {
      el.textContent = "–";
      el.classList.add("empty");
    } else {
      el.classList.remove("empty");
      el.innerHTML =
        this.draft.map((w) => `<span class="w ${w.kind}">${esc(w.text)}</span>`).join(" ") +
        (sp ? ` <span class="w typing">${esc(sp)}_</span>` : "");
    }
    $("send-sign-btn").disabled = !this.draft.length && !sp;
  }

  /* =================== Sisi pengguna Dengar: suara/ketik -> pesan + peraga =================== */
  bindHearingSide() {
    $("composer").addEventListener("submit", (e) => {
      e.preventDefault();
      unlockSpeechAudio();
      const t = $("chat-input").value.trim();
      if (!t) return;
      $("chat-input").value = "";
      this.addHearingMessage(t, "ketik");
    });
    $("mic-btn").addEventListener("click", () => {
      unlockSpeechAudio();
      if (this.speech.on) this.speech.stop();
      else {
        this.micMessage("");
        this.speech.start();
      }
    });
    $("chat-clear").addEventListener("click", () => {
      this.messages = [];
      $("chat-log").innerHTML = '<li class="chat-empty">Percakapan dibersihkan.</li>';
      $("stage-wrap").hidden = true;
      if (this.anim.speak) cancelAnimationFrame(this.anim.speak);
    });
    if (!this.speech.supported) {
      $("mic-btn").disabled = true;
      $("mic-btn").title = "Pengenalan suara tidak didukung browser ini — pakai Chrome";
    }
  }

  renderMic(on) {
    $("mic-btn").classList.toggle("rec", on);
    $("mic-btn").textContent = on ? "⏹" : "🎤";
    $("mic-btn").setAttribute("aria-label", on ? "Berhenti mendengar" : "Bicara");
    if (on) this.micMessage("Mendengarkan… silakan bicara (bahasa Indonesia).");
    else if (!$("mic-status").classList.contains("err")) this.micMessage("");
    if (!on) $("chat-input").placeholder = "Pengguna Dengar: ketik atau tekan 🎤 lalu bicara…";
  }

  micMessage(text, isError = false) {
    const el = $("mic-status");
    el.textContent = text;
    el.hidden = !text;
    el.classList.toggle("err", isError);
  }

  showInterim(t) {
    if (this.speech.on) $("chat-input").placeholder = t ? `“${t}…”` : "Mendengarkan…";
  }

  onHeard(text) {
    // Suara TTS dari pesan Tuli bisa tertangkap mic sendiri — abaikan
    if (performance.now() < (this.ttsUntil || 0) || text.toLowerCase() === this.lastTtsText) return;
    this.addHearingMessage(text, "suara");
  }

  addHearingMessage(text, via) {
    const steps = this.textToSteps(text);
    this.addMessage({ from: "dengar", text, via, steps });
    this.playSteps(steps);
  }

  /** Kalimat -> deret langkah: kata dalam kosakata = isyarat kata, sisanya dieja A–Z. */
  textToSteps(text) {
    const words = String(text || "").toLowerCase().replace(/[^a-z\s]/g, " ").split(/\s+/).filter(Boolean);
    const vocab = this.concepts.map((c) => ({
      c,
      keys: [c.bisindo.toLowerCase().replace(/_/g, " "), ...String(c.id_text).toLowerCase().split("/").map((s) => s.trim())]
    }));
    const steps = [];
    for (let i = 0; i < words.length; i++) {
      const two = i + 1 < words.length ? `${words[i]} ${words[i + 1]}` : null;   // frasa dua kata, mis. "terima kasih"
      let hit = two && vocab.find((v) => v.keys.includes(two));
      if (hit) { steps.push({ kind: "kata", key: hit.c.bisindo, text: this.label(hit.c.bisindo) }); i++; continue; }
      hit = vocab.find((v) => v.keys.includes(words[i]));
      if (hit) { steps.push({ kind: "kata", key: hit.c.bisindo, text: this.label(hit.c.bisindo) }); continue; }
      steps.push({ kind: "ejaan", key: words[i].toUpperCase(), text: words[i] });
    }
    return steps;
  }

  playSteps(steps) {
    if (!steps?.length) return;
    $("stage-wrap").hidden = false;
    const chips = $("seq-chips");
    chips.innerHTML = steps
      .map((s, i) => `<span class="chip static ${s.kind}" data-i="${i}">${s.kind === "kata" ? esc(s.text) : `${esc(s.key)} <small>(eja)</small>`}</span>`)
      .join("");
    const clips = [];
    steps.forEach((s, i) => {
      if (s.kind === "kata") clips.push({ i, label: s.text, seq: generateReferenceSignKeypoints(s.key, 48) });
      else for (const L of s.key) if (LETTERS.includes(L)) clips.push({ i, label: `${s.key} — huruf ${L}`, seq: generateReferenceSignKeypoints(L, 14) });
    });
    this.playClips("speak", "speak-canvas", "speak-caption", clips, (i) => {
      chips.querySelectorAll(".chip").forEach((c) => c.classList.toggle("now", Number(c.dataset.i) === i));
    });
  }

  /* =================== Log percakapan =================== */
  addMessage(msg) {
    msg.time = clock();
    this.messages.push(msg);
    const log = $("chat-log");
    log.querySelector(".chat-empty")?.remove();
    const li = document.createElement("li");
    li.className = `msg ${msg.from}`;
    const who = msg.from === "tuli" ? "Tuli · isyarat" : `Dengar · ${msg.via}`;
    const body =
      msg.from === "tuli"
        ? msg.parts.map((w) => `<span class="w ${w.kind}">${esc(w.text)}</span>`).join(" ")
        : esc(msg.text);
    const action = msg.from === "tuli" ? "🔊 Ucapkan lagi" : "▶ Isyarat lagi";
    li.innerHTML = `<div class="meta">${who} · ${msg.time}</div><div class="bubble">${body}</div><button class="link replay">${action}</button>`;
    li.querySelector(".replay").addEventListener("click", () => {
      unlockSpeechAudio();
      if (msg.from === "tuli") speakText(msg.text, "id-ID");
      else this.playSteps(msg.steps);
    });
    log.appendChild(li);
    log.scrollTop = log.scrollHeight;
  }

  /* =================== Contoh peragaan & latihan =================== */
  onTabChange(name) {
    const box = $("cam-box");
    if (!this.camHome) this.camHome = { parent: box.parentNode, next: box.nextSibling };
    if (name === "dict") {
      // kamera dipindah ke tab latihan (satu kamera, satu pengenal)
      $("practice-cam-slot").appendChild(box);
      this.practiceOn = true;
      this.modeBeforePractice = this.mode;
      if (this.dictKey) this.applyPracticeMode(this.dictKey);
      this.syncPracticeCamBtn();
    } else if (this.practiceOn) {
      this.camHome.parent.insertBefore(box, this.camHome.next);
      this.practiceOn = false;
      this.setMode(this.modeBeforePractice || "hibrid");
    }
  }

  syncPracticeCamBtn() {
    const b = $("practice-cam-btn");
    b.textContent = this.camOn ? "Hentikan Kamera" : "Mulai Kamera";
    b.classList.toggle("primary", !this.camOn);
  }

  /** Huruf -> mode Ejaan, kata -> mode Kata, supaya latihan tidak tercampur. */
  applyPracticeMode(key) {
    const isLetter = key.length === 1;
    this.setMode(isLetter ? "ejaan" : "kata");
    $("practice-mode-note").textContent = isLetter ? "mode Ejaan A–Z" : "mode Kata";
  }

  buildDictionary() {
    $("dict-words").innerHTML = this.concepts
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
    $("dict-slow").addEventListener("click", () => {
      this.slowDemo = !this.slowDemo;
      $("dict-slow").textContent = this.slowDemo ? "🐇 Normal" : "🐢 Lambat";
      if (this.dictKey) this.showDictItem(this.dictKey);
    });
    $("practice-cam-btn").addEventListener("click", async () => {
      $("cam-btn").click();   // tombol kamera utama yang sama; status disinkronkan dari sana
    });
    this.drawIdle("dict-canvas", "Pilih kata atau huruf");
  }

  showDictItem(key) {
    this.dictKey = key;
    const isLetter = key.length === 1;
    const name = isLetter ? `Huruf ${key}` : this.label(key);
    const real = hasRealReference(key);
    $("dict-source").textContent = real
      ? (isLetter ? "dari foto alfabet tervalidasi Kawan Tuli" : "dari klip asli WL-BISINDO")
      : "ilustrasi (belum ada data asli)";
    const concept = CLASSROOM_CONCEPTS.find((c) => c.bisindo === key);
    const guide = !isLetter && concept?.guide ? concept.guide : "";
    $("dict-guide").textContent = guide ? `Petunjuk: ${guide}` : "";
    $("dict-guide").hidden = !guide;

    // Huruf adalah pose diam: ditahan lama agar mudah ditiru. Kata diputar penuh (lambat = 2x lebih lama).
    const n = isLetter ? 24 : this.slowDemo ? 128 : 64;
    const seq = generateReferenceSignKeypoints(key, n);
    this.playClips("dict", "dict-canvas", "dict-caption", [{ label: name, seq }], null, true, this.slowDemo ? 12 : 20);
    $("dict-slow").disabled = isLetter;
    const btn = $("dict-test");
    btn.disabled = isLetter || !real || this.recognizer.engine !== "xmf";
    btn.title = isLetter ? "Uji model tersedia untuk isyarat kata" : "";
    $("dict-result").textContent = "";

    $("practice-target").textContent = name;
    $("practice-read").textContent = "–";
    $("practice-verdict").textContent = this.camOn ? "Silakan peragakan…" : "Tekan Mulai Kamera lalu peragakan.";
    $("practice-verdict").className = "practice-verdict";
    if (this.practiceOn) this.applyPracticeMode(key);
    this.disarmCalib();
    this.updateCalibUI();
  }

  onPracticeRead({ key, confidence, top }) {
    const target = this.dictKey;
    const name = (k) => (k.length === 1 ? `Huruf ${k}` : this.label(k));
    $("practice-read").innerHTML = top.slice(0, 3).map((t) => `<span class="chip static ${t.key === target ? "ok" : ""}">${esc(name(t.key))} <b>${pct(t.confidence)}</b></span>`).join(" ");
    const v = $("practice-verdict");
    if (!target) { v.textContent = "Pilih target dulu di sebelah kiri."; v.className = "practice-verdict"; return; }
    if (key === target) {
      v.textContent = `✅ Tepat! ${name(target)} terbaca (${pct(confidence)}).`;
      v.className = "practice-verdict good";
    } else if (top.some((t) => t.key === target)) {
      v.textContent = `Hampir — ${name(target)} masuk kandidat. Ulangi lebih jelas, ikuti contoh.`;
      v.className = "practice-verdict near";
    } else {
      v.textContent = `Belum — terbaca ${key ? name(key) : "kurang jelas"}. Bandingkan bentuk tangan dengan contoh.`;
      v.className = "practice-verdict bad";
    }
  }

  /* ---------- Kalibrasi pribadi ---------- */
  bindCalibration() {
    $("calib-toggle").addEventListener("change", (e) => {
      this.personal.enabled = e.target.checked;
      this.updateCalibUI();
    });
    $("calib-rec").addEventListener("click", () => {
      if (this.calib.armed) return this.disarmCalib("Dibatalkan.");
      if (!this.camOn) { $("calib-status").textContent = "Nyalakan kamera dulu (tombol Mulai Kamera)."; return; }
      this.calib.armed = true;
      this.calib.letterFeats = [];
      $("calib-rec").classList.add("armed");
      $("calib-rec").textContent = "● Merekam… peragakan sekarang";
      const isLetter = this.dictKey.length === 1;
      $("calib-status").textContent = isLetter
        ? `Bentuk huruf ${this.dictKey} dan tahan diam ±1 detik, lalu turunkan tangan.`
        : `Angkat tangan → peragakan "${this.label(this.dictKey)}" → turunkan tangan.`;
    });
    $("calib-undo").addEventListener("click", () => {
      const kind = this.dictKey.length === 1 ? "alphabet" : "gloss";
      this.personal.clear(kind, this.dictKey);
      $("calib-status").textContent = "Contoh untuk target ini dihapus.";
      this.updateCalibUI();
    });
    $("calib-reset").addEventListener("click", () => {
      const b = $("calib-reset");
      if (!b.dataset.confirm) {
        b.dataset.confirm = "1";
        b.textContent = "Klik sekali lagi untuk menghapus SEMUA kalibrasi";
        setTimeout(() => { delete b.dataset.confirm; b.textContent = "Hapus semua kalibrasi"; }, 4000);
        return;
      }
      delete b.dataset.confirm;
      b.textContent = "Hapus semua kalibrasi";
      this.personal.clear();
      $("calib-status").textContent = "Semua kalibrasi dihapus.";
      this.updateCalibUI();
    });
  }

  disarmCalib(msg = null) {
    this.calib.armed = false;
    $("calib-rec").classList.remove("armed");
    if (msg !== null) $("calib-status").textContent = msg;
    this.updateCalibUI();
  }

  /** Rekam satu contoh KATA dari jendela isyarat yang baru selesai (sidik keluaran model mentah). */
  captureWordSample(pred) {
    if (!pred?.feat) return false;
    const key = this.dictKey;
    if (!key) return false;
    if (key.length === 1) {
      // jendela-kata saat pengguna menahan huruf -> contoh kelas khusus "mengeja" untuk mode Hibrid
      if (performance.now() < this.calib.spellUntil + 2500 || this.calib.armed) this.personal.add("gloss", SPELL_CLASS, pred.feat, 26 * 3);
      return true;   // target huruf: hasil pengenal kata tidak ditampilkan
    }
    if (!this.calib.armed) return false;
    this.personal.add("gloss", key, pred.feat);
    const n = this.personal.count("gloss", key);
    this.disarmCalib(`✅ Contoh ${n} untuk "${this.label(key)}" tersimpan.${n < 3 ? " Rekam lagi." : " Cukup — coba peragakan lagi untuk menguji."}`);
    return true;
  }

  /** Sidik model huruf dari tiap frame tangan diam; contoh disimpan setelah beberapa frame stabil. */
  onAlphabetFeature(feat) {
    const key = this.dictKey;
    if (!this.practiceOn || !this.calib.armed || !key || key.length !== 1) return;
    this.calib.letterFeats.push(feat);
    if (this.calib.letterFeats.length < 4) return;
    const f = this.calib.letterFeats[2];   // ambil frame tengah saat tangan sudah diam
    this.personal.add("alphabet", key, f);
    this.calib.spellUntil = performance.now() + 3000;   // jendela-kata yang sedang terbuka ikut direkam sebagai "mengeja"
    const n = this.personal.count("alphabet", key);
    this.disarmCalib(`✅ Contoh ${n} untuk huruf ${key} tersimpan.${n < 3 ? " Turunkan tangan, lalu rekam lagi." : " Cukup — coba peragakan lagi untuk menguji."}`);
  }

  updateCalibUI() {
    const key = this.dictKey;
    const rec = $("calib-rec"), undo = $("calib-undo");
    if (key) {
      const kind = key.length === 1 ? "alphabet" : "gloss";
      const n = this.personal.count(kind, key);
      if (!this.calib.armed) rec.textContent = `⏺ Rekam contoh (${Math.min(n, 3)}/3)`;
      rec.disabled = !this.personal.enabled || this.recognizer.engine !== "xmf";
      undo.disabled = n === 0;
    }
    const words = this.personal.classes("gloss").filter((c) => c !== SPELL_CLASS);
    const letters = this.personal.classes("alphabet");
    $("calib-summary").textContent = words.length || letters.length
      ? `Terkalibrasi: ${words.length} kata, ${letters.length} huruf${this.personal.enabled ? "" : " (sedang tidak dipakai)"}.`
      : "Belum ada kalibrasi.";
    document.querySelectorAll("#dict-words .chip, #dict-letters .chip").forEach((b) => {
      const k = b.dataset.key;
      const has = this.personal.count(k.length === 1 ? "alphabet" : "gloss", k) > 0;
      b.querySelector(".dot")?.remove();
      if (has) b.insertAdjacentHTML("beforeend", '<span class="dot" title="sudah dikalibrasi"></span>');
    });
    const pill = $("model-status");
    if (this.modelPillBase) {
      const on = this.personal.enabled && (words.length || letters.length);
      pill.textContent = on ? `${this.modelPillBase} · kalibrasi pribadi` : this.modelPillBase;
    }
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

  /* =================== Animasi peraga =================== */
  drawIdle(canvasId, text) {
    const c = $(canvasId);
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.fillStyle = "#8a9aa8";
    ctx.font = "600 20px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(text, c.width / 2, c.height / 2);
  }

  playClips(slot, canvasId, captionId, clips, onClip = null, loop = false, fps = 20) {
    if (this.anim[slot]) cancelAnimationFrame(this.anim[slot]);
    const c = $(canvasId);
    const ctx = c.getContext("2d");
    if (!clips.length) return;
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

/**
 * static/js/app.js  v3
 * Matches new large-camera layout.
 * - Detected signs displayed as chips in horizontal strip below camera
 * - Sign text shown as big overlay on the camera itself
 * - Right panel handles speech transcript + TTS
 */

// ── Sign data for the reference modal ─────────────────────────────────────
const ASL_ALPHABET = "abcdefghijklmnopqrstuvwxyz".split("");
const ASL_NUMBERS  = ["0","1","2","3","4","5","6","7","8","9"];

const ALPHABET_HINTS = {
  a:"Fist, thumb to side",          b:"4 fingers up, thumb tucked",
  c:"Open C-curve",                  d:"Index up, thumb+middle touch",
  e:"All tips bent, thumb under",    f:"Index+thumb circle, 3 up",
  g:"Index sideways + thumb out",    h:"Index+middle pointing sideways",
  i:"Pinky only up",                 j:"Pinky up + traces J (motion)",
  k:"V-hand, thumb between fingers", l:"Index up + thumb = L shape",
  m:"3 fingers over thumb",          n:"2 fingers over thumb",
  o:"All curve to thumb (O)",        p:"K shape pointing down",
  q:"G shape pointing down",         r:"Index + middle crossed",
  s:"Fist, thumb over fingers",      t:"Thumb between index+middle",
  u:"Index+middle up, together",     v:"Peace sign, spread fingers",
  w:"Ring+middle+index up",          x:"Index hooked/bent",
  y:"Thumb + pinky out (shaka)",     z:"Index traces Z (motion)",
};

const INTERVIEW_HINTS = {
  hello:"Open hand all 5 up",              goodbye:"Wave open hand",
  thank_you:"Flat hand, fingers together", please:"Flat hand circular on chest",
  sorry:"Fist on chest",                   welcome:"Beckoning flat hand",
  yes:"Nodding fist",                      no:"Index+middle tap together",
  maybe:"Flat hand rocks side-to-side",    not_sure:"Chin scratch",
  experience:"O-hand pulled from chin",    skills:"Pinched fingers rub",
  work:"S-hand taps wrist",               job:"Work sign",
  help:"Thumbs-up on open palm",          question:"Index traces ? shape",
  answer:"Index flicks forward",           understand:"Index flicks forehead",
  explain:"F-hands alternately move",     more:"Pinched hands tap",
  finish:"5-hands shake outward",         name:"H-hand taps H-hand",
  ready:"R-hands move to sides",          good:"Flat hand chin→forward",
  bad:"Hand flips downward",              great:"Open hands push forward",
  problem:"Bent index knuckles twist",    team:"C-hands arc to circle",
  learn:"Fingers scoop to head",          know:"Flat hand taps forehead",
  interview:"I-hands alternate",          company:"C-hand circles",
  money:"Bundle taps palm",               time:"Index taps wrist",
  agree:"Index fingers align",            disagree:"Index fingers cross apart",
};

// ── Socket ─────────────────────────────────────────────────────────────────
const socket = io({ transports: ["websocket", "polling"] });

// ── DOM refs ───────────────────────────────────────────────────────────────
const modelBadge    = document.getElementById("modelBadge");
const labelBadge    = document.getElementById("labelBadge");
const speechBadge   = document.getElementById("speechBadge");
const ttsBadge      = document.getElementById("ttsBadge");

// Camera overlay elements
const camSignText   = document.getElementById("camSignText");
const camConfPill   = document.getElementById("camConfPill");
const confBarFill   = document.getElementById("confBarFill");

// Logs
const signLog       = document.getElementById("signLog");
const signCount     = document.getElementById("signCount");
const transcriptLog = document.getElementById("transcriptLog");
const transcriptCount = document.getElementById("transcriptCount");
const partialLine   = document.getElementById("partialLine");

// Other
const ttsInput      = document.getElementById("ttsInput");
const quickButtons  = document.getElementById("quickButtons");
const toastContainer= document.getElementById("toastContainer");
const refModal      = document.getElementById("refModal");

let signTotal = 0, transTotal = 0;

// ── SocketIO events ────────────────────────────────────────────────────────
socket.on("connect", () => {
  socket.emit("request_status");
  toast("Connected", "success");
});

socket.on("disconnect", () => {
  toast("Connection lost — reconnecting…", "warn");
  setTimeout(() => location.reload(), 3500);
});

socket.on("status", data => {
  applyStatus(data);
  if (data.labels) populateQuickButtons(data.labels);
});

socket.on("new_sign", ({ sign, confidence, timestamp }) => {
  // ── Update big camera overlay ────────────────────────────────────────────
  const display = sign.replace(/_/g, " ");
  camSignText.textContent = display;
  camSignText.classList.add("detected");
  camConfPill.textContent = `${(confidence * 100).toFixed(0)}%`;
  confBarFill.style.width = `${Math.round(confidence * 100)}%`;

  // Fade overlay back to neutral after 2.5s
  clearTimeout(window._signTimer);
  window._signTimer = setTimeout(() => {
    camSignText.classList.remove("detected");
    camSignText.textContent = "Waiting for sign…";
    camConfPill.textContent = "";
    confBarFill.style.width = "0%";
  }, 2500);

  // ── Add chip to horizontal sign log ─────────────────────────────────────
  addSignChip(sign, confidence, timestamp);
  signCount.textContent = ++signTotal;
});

socket.on("new_transcript", ({ text, timestamp }) => {
  partialLine.textContent = "";
  partialLine.classList.remove("active");
  addTranscriptEntry(text, timestamp);
  transcriptCount.textContent = ++transTotal;
});

socket.on("partial_transcript", ({ text }) => {
  if (text && text.trim()) {
    partialLine.textContent = text;
    partialLine.classList.add("active");
  } else {
    partialLine.textContent = "Listening for speech…";
    partialLine.classList.remove("active");
  }
});

// ── Status helpers ─────────────────────────────────────────────────────────
function applyStatus(d) {
  modelBadge.textContent = d.model_mode === "LSTM" ? "🧠 LSTM" : "🔵 Rule-based";
  modelBadge.className   = d.model_mode === "LSTM" ? "badge badge-on" : "badge badge-info";

  if (d.label_count) {
    labelBadge.textContent = `${d.label_count} signs`;
    labelBadge.className   = "badge badge-info";
  }

  speechBadge.textContent = d.speech_available ? "🎙 Speech ON" : "🎙 Speech OFF";
  speechBadge.className   = d.speech_available ? "badge badge-on" : "badge badge-off";

  ttsBadge.textContent = d.tts_available ? "🔊 TTS ON" : "🔊 TTS OFF";
  ttsBadge.className   = d.tts_available ? "badge badge-on" : "badge badge-off";
}

// ── Sign chip (horizontal strip) ───────────────────────────────────────────
function addSignChip(sign, conf, ts) {
  // Remove placeholder
  const empty = signLog.querySelector(".log-empty-inline");
  if (empty) empty.remove();

  const chip = document.createElement("div");
  chip.className = "sign-chip";
  chip.innerHTML = `
    <span class="chip-word">${esc(sign.replace(/_/g," "))}</span>
    <span class="chip-meta">${(conf*100).toFixed(0)}% · ${esc(ts||hms())}</span>
  `;
  // Prepend = newest on left
  signLog.insertBefore(chip, signLog.firstChild);

  // Cap at 60 chips
  const chips = signLog.querySelectorAll(".sign-chip");
  if (chips.length > 60) chips[chips.length - 1].remove();

  // Auto-scroll to left (newest)
  signLog.scrollLeft = 0;
}

// ── Transcript entry ───────────────────────────────────────────────────────
function addTranscriptEntry(text, ts) {
  const empty = transcriptLog.querySelector(".log-empty");
  if (empty) empty.remove();

  const d = document.createElement("div");
  d.className = "transcript-entry";
  d.innerHTML = `
    <span class="t-text">${esc(text)}</span>
    <span class="t-time">${esc(ts||hms())}</span>
  `;
  transcriptLog.prepend(d);

  const entries = transcriptLog.querySelectorAll(".transcript-entry");
  if (entries.length > 80) entries[entries.length-1].remove();
}

// ── Quick-phrase buttons ───────────────────────────────────────────────────
const QUICK_SIGNS = [
  "hello","thank_you","yes","no","please","sorry",
  "help","question","answer","understand","experience","skills",
  "work","good","bad","ready","finish","more","name","agree",
];

function populateQuickButtons(labels) {
  quickButtons.innerHTML = "";
  QUICK_SIGNS.forEach(s => {
    if (!labels.includes(s)) return;
    const b = document.createElement("button");
    b.className   = "quick-btn";
    b.textContent = s.replace(/_/g, " ");
    b.onclick     = () => speakLabel(s);
    quickButtons.appendChild(b);
  });
}

// ── Actions ───────────────────────────────────────────────────────────────
function speakLabel(label) {
  const text = label.replace(/_/g, " ");
  socket.emit("speak_text", { text });
  toast(`Speaking: "${text}"`, "info");
}

function speakCustom() {
  const text = (ttsInput.value || "").trim();
  if (!text) { toast("Type something first.", "warn"); return; }
  socket.emit("speak_text", { text });
  toast("Speaking…", "info");
}

function clearAll() {
  // Reset camera overlay
  camSignText.textContent = "Waiting for sign…";
  camSignText.classList.remove("detected");
  camConfPill.textContent = "";
  confBarFill.style.width = "0%";

  // Clear sign log
  signLog.innerHTML = `<span class="log-empty-inline">No signs yet — show a hand gesture</span>`;
  signCount.textContent = "0";
  signTotal = 0;

  // Clear transcript
  transcriptLog.innerHTML = `<p class="log-empty">No speech detected yet.<br/>Speak into the microphone.</p>`;
  transcriptCount.textContent = "0";
  transTotal = 0;

  partialLine.textContent = "Listening for speech…";
  partialLine.classList.remove("active");

  fetch("/api/clear", { method: "POST" }).catch(() => {});
  toast("Logs cleared", "success");
}

function handleCameraError() {
  document.getElementById("videoFeed").style.display = "none";
  document.getElementById("cameraError").style.display = "flex";
  toast("Camera unavailable — check permissions", "warn");
}

// ── Sign Reference Modal ───────────────────────────────────────────────────
function showRef() {
  buildRefModal();
  refModal.classList.add("open");
}

function closeRef(e) {
  if (!e || e.target === refModal) refModal.classList.remove("open");
}

let _refBuilt = false;
function buildRefModal() {
  if (_refBuilt) return;
  _refBuilt = true;

  const ag = document.getElementById("alphaGrid");
  ASL_ALPHABET.forEach(l => ag.appendChild(makeChip(l.toUpperCase(), ALPHABET_HINTS[l]||l, l)));

  const ng = document.getElementById("numGrid");
  ASL_NUMBERS.forEach(n => ng.appendChild(makeChip(n, `Number ${n}`, n)));

  const ig = document.getElementById("interviewGrid");
  Object.entries(INTERVIEW_HINTS).forEach(([s, h]) =>
    ig.appendChild(makeChip(s.replace(/_/g," "), h, s)));
}

function makeChip(label, hint, speakKey) {
  const d = document.createElement("div");
  d.className = "ref-chip";
  d.title     = hint;
  d.innerHTML = `<span class="chip-sign">${esc(label)}</span>
                 <span class="chip-label">${esc(hint)}</span>`;
  d.onclick   = () => speakLabel(speakKey);
  return d;
}

// ── Keyboard shortcuts ─────────────────────────────────────────────────────
ttsInput.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); speakCustom(); }
});
document.addEventListener("keydown", e => {
  if (e.key === "Escape") refModal.classList.remove("open");
});

// ── Toasts ────────────────────────────────────────────────────────────────
const _shownToasts = new Set();
function toast(msg, type = "info", ms = 3000) {
  const k = `${type}:${msg}`;
  if (_shownToasts.has(k)) return;
  _shownToasts.add(k); setTimeout(() => _shownToasts.delete(k), ms + 500);
  const el = document.createElement("div");
  el.className = `toast toast-${type}`;
  el.textContent = msg;
  toastContainer.appendChild(el);
  setTimeout(() => { el.style.opacity = "0"; el.style.transition = "opacity .3s"; }, ms - 300);
  setTimeout(() => el.remove(), ms);
}

// ── Utils ──────────────────────────────────────────────────────────────────
function esc(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;")
                  .replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}
function hms() {
  return new Date().toTimeString().slice(0, 8);
}

// ── Init: fetch status ─────────────────────────────────────────────────────
fetch("/api/status")
  .then(r => r.json())
  .then(d => { applyStatus(d); if (d.labels) populateQuickButtons(d.labels); })
  .catch(() => toast("Server not reachable — is app.py running?", "warn"));

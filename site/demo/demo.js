import { load, decode } from "../engine/index.js";
import { draw, peaks } from "../assets/clip.js";

const $ = (s) => document.querySelector(s), all = (s) => [...document.querySelectorAll(s)];
const stage = $(".stage"), lane = $(".lane"), foot = $(".foot"), drop = $(".drop"), note = $("#note"), say = $("#say"), meter = $(".meter"), audio = $("audio");
const go = $("#go"), live = $("#live"), other = $("#other"), text = $("#text"), lang = $("#lang"), what = $("#what");
const HEAR = "Click a word to hear it alone.";

let engine = null, busy = false, recorder = null, asking = false;
let now = 0; // counts what was picked, so that a late answer for something else is dropped
let clip = null; // the recording on the stage: { name, blob or url, peaks, duration, and once decoded samples and rate }
let shown = null; // the result on the page: { words, files }
let kind = "words";

/** A message on the stage. While it has no recording, the line under its buttons. */
const tell = (message, bad = false) => {
  const here = foot.hidden ? what : note;
  say.textContent = note.textContent = "";
  here.textContent = message;
  here.classList.toggle("bad", bad);
};
const ready = () => { go.disabled = live.disabled = busy || !clip || !text.value.trim(); };
const own = () => pressed() === "own";
const pressed = () => $("[data-name][aria-pressed=true]").dataset.name;
const inView = () => {
  const top = stage.getBoundingClientRect().top, under = $("header").offsetHeight;
  if (top < under) scrollTo({ top: scrollY + top - under - 20 });
};

/** The recording in one piece, before it is aligned. */
function plain() {
  audio.pause();
  draw(lane, $(".play"), audio, { duration: clip.duration, words: [], peaks: clip.peaks }, { trim: false });
}

function output() {
  all("[data-kind]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.kind === kind));
  $("#none").hidden = !!shown;
  $("#words").hidden = !shown || kind !== "words";
  $("#file-text").hidden = !shown || kind === "words";
  $(".save").hidden = !shown || kind === "words";
  if (!shown || kind === "words") return;
  $("#file-text").textContent = shown.files[kind];
  $("#file-text").scrollTop = 0;
  const a = $("#save");
  URL.revokeObjectURL(a.href);
  a.href = URL.createObjectURL(new Blob([shown.files[kind]], { type: "text/plain;charset=utf-8" }));
  a.download = clip.name.replace(/\.\w+$/, "").replace(/\s+/g, "-").toLowerCase() + (kind === ".textgrid" ? ".TextGrid" : kind);
}

function show(result, message) {
  shown = result;
  tell(message);
  if (result) draw(lane, $(".play"), audio, { duration: clip.duration, words: result.words, peaks: clip.peaks }, { tell: note });
  const body = $("tbody");
  body.textContent = "";
  let k = 0;
  for (const w of result ? result.words : []) {
    const row = body.insertRow(), said = w.start != null;
    const cells = said ? [w.text, w.start.toFixed(3), w.end.toFixed(3), `± ${Math.round(1000 * w.margin)} ms`, w.sounds.map((s) => s[0]).join(" ")] : [w.text, "", "", "", "not said"];
    cells.forEach((c, i) => { const td = row.insertCell(); td.textContent = c; if (i > 0 && i < 4) td.className = "n"; });
    if (said) { const at = k++; row.onclick = () => lane.querySelectorAll(".word")[at].dispatchEvent(new MouseEvent("click")); }
  }
  $("#words").scrollTop = 0;
  output();
  ready();
}

/** What the page shows for a recording: the stage, or the place to add one. */
function layout() {
  const empty = own() && !clip;
  drop.hidden = !empty;
  lane.hidden = foot.hidden = empty;
  live.hidden = own();
  other.hidden = !own();
}

async function sample(name) {
  const mine = ++now, button = $(`[data-name="${name}"]`);
  choose(name);
  const saved = await fetch(`../samples/${name}.json`).then((r) => r.json());
  if (mine !== now) return;
  audio.pause();
  audio.src = `../samples/${name}.mp3`;
  clip = { name: button.textContent, url: audio.src, peaks: saved.peaks, duration: saved.duration };
  text.value = saved.text;
  lang.value = saved.language;
  layout();
  live.textContent = "Align it live";
  show(saved, `Saved result. ${HEAR}`);
}

function choose(name) {
  all("[data-name]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.name === name));
  history.replaceState(null, "", name === "en" ? location.pathname : `#${name}`);
  meter.hidden = true;
}

/** The place for a recording of one's own, with an empty transcript. */
function blank() {
  now++;
  audio.pause();
  if (!own()) text.value = "";
  choose("own");
  clip = null;
  layout();
  show(null, "or drop one here");
  say.textContent = "Add a recording and its transcript.";
}

async function take(blob, name) {
  if (!own()) blank();
  const mine = ++now;
  try {
    const got = await decode(blob);
    if (mine !== now) return;
    const duration = got.samples.length / got.rate;
    clip = { name, blob, ...got, duration, peaks: peaks(got.samples, Math.max(420, Math.round(duration * 70))) };
    URL.revokeObjectURL(audio.src);
    audio.src = URL.createObjectURL(blob);
    layout();
    plain();
    show(null, text.value.trim() ? `${name}, ${duration.toFixed(1)} s. Ready to align.` : `${name}, ${duration.toFixed(1)} s. Add its transcript below.`);
    if (!text.value.trim() && matchMedia("(hover:hover)").matches) text.focus({ preventScroll: true });
  } catch {
    if (mine === now) tell("The browser could not read that file. WAV, MP3, M4A and OGG usually work.", true);
  }
}

async function align() {
  if (busy || !clip || !text.value.trim()) return;
  const mine = now, it = clip, words = text.value, code = lang.value;
  busy = true;
  ready();
  inView();
  plain();
  try {
    if (!engine) {
      meter.hidden = false;
      tell("Downloading Ciada. This happens once.");
      engine = await load({ progress: (p) => { meter.firstElementChild.style.width = `${Math.round(100 * p)}%`; } });
      meter.hidden = true;
    }
    if (mine === now) {
      tell("Aligning");
      if (!it.samples) Object.assign(it, await decode(it.url));
      const t = performance.now();
      const { result, files } = await engine.align({ samples: it.samples, rate: it.rate }, words, code, { check: false });
      const took = (performance.now() - t) / 1000;
      if (mine === now) {
        live.textContent = "Align again";
        show({ files, words: result.words.map((w) => ({ text: w.text, start: w.start, end: w.end, margin: Math.max(w.start_margin || 0, w.end_margin || 0), sounds: w.sounds.map((s) => [s.ipa, s.start, s.end]) })) },
          result.warning ? result.warning[0].toUpperCase() + result.warning.slice(1) + "." : `${it.duration.toFixed(1)} s of audio aligned in ${took.toFixed(2)} s on this device. ${HEAR}`);
      }
    }
  } catch (e) {
    meter.hidden = true;
    if (mine === now) tell(e.message, true);
  }
  busy = false;
  ready();
}

all("[data-name]").forEach((b) => (b.onclick = () => (b.dataset.name === "own" ? own() || blank() : sample(b.dataset.name))));
all("[data-kind]").forEach((b) => (b.onclick = () => { kind = b.dataset.kind; output(); }));
go.onclick = live.onclick = align;
other.onclick = blank;
text.oninput = ready;
$("#copy").onclick = async (e) => {
  const b = e.currentTarget;
  try { await navigator.clipboard.writeText(shown.files[kind]); b.textContent = "Copied"; } catch { b.textContent = "Not copied"; }
  setTimeout(() => (b.textContent = "Copy"), 1500);
};

$("#pick").onclick = () => $("#file").click();
$("#file").onchange = (e) => { const f = e.target.files[0]; if (f) take(f, f.name); e.target.value = ""; };
for (const k of ["dragenter", "dragover"]) addEventListener(k, (e) => { e.preventDefault(); stage.classList.add("over"); });
for (const k of ["dragleave", "drop"]) addEventListener(k, (e) => { e.preventDefault(); if (k === "drop" || !e.relatedTarget) stage.classList.remove("over"); });
addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) take(f, f.name); });

$("#mic").onclick = async () => {
  if (recorder) return recorder.stop();
  if (asking) return; // the browser is still asking for the microphone
  asking = true;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const parts = [];
    recorder = new MediaRecorder(stream);
    recorder.ondataavailable = (e) => parts.push(e.data);
    recorder.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      const blob = new Blob(parts, { type: recorder.mimeType });
      recorder = null;
      $("#mic").textContent = "Record";
      take(blob, "Your recording");
    };
    recorder.start();
    $("#mic").textContent = "Stop";
    tell("Recording");
  } catch {
    tell("The microphone is not available. Allow it in the browser, or choose a file.", true);
  }
  asking = false;
};

/** #es opens the Spanish sample, #own the place for a recording. */
function open() {
  const name = location.hash.slice(1);
  if (name === "own") blank();
  else sample(all("[data-name]").some((b) => b.dataset.name === name) ? name : "en");
}
addEventListener("hashchange", open);
open();

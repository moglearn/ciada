import { load, decode } from "../engine/index.js";
import { draw, peaks } from "../assets/clip.js";

const $ = (s) => document.querySelector(s);
const go = $("#go"), say = $("#say"), text = $("#text"), lang = $("#lang"), what = $("#what"), meter = $(".meter"), audio = $("audio");
let engine = null, sound = null, busy = false, recorder = null, asking = false, picked = 0;

const tell = (message, bad = false) => { say.textContent = message; say.classList.toggle("bad", bad); };
const ready = () => { go.disabled = busy || !sound || !text.value.trim(); if (!busy && !go.disabled) tell(""); };

async function take(blob, name, mine = ++picked) {
  $(".result").hidden = true;
  what.innerHTML = "<strong></strong>";
  what.firstChild.textContent = name;
  try {
    const got = await decode(blob);
    if (mine !== picked) return; // another recording was picked meanwhile
    sound = { blob, name, ...got };
    what.firstChild.textContent = `${name}, ${(got.samples.length / got.rate).toFixed(1)} s`;
  } catch {
    if (mine !== picked) return;
    sound = null;
    tell("The browser could not read that file. WAV, MP3, M4A and OGG usually work.", true);
  }
  ready();
}

$("#pick").onclick = () => $("#file").click();
$("#file").onchange = (e) => e.target.files[0] && take(e.target.files[0], e.target.files[0].name);
const drop = $(".drop");
for (const k of ["dragenter", "dragover"]) drop.addEventListener(k, (e) => { e.preventDefault(); drop.classList.add("over"); });
for (const k of ["dragleave", "drop"]) drop.addEventListener(k, (e) => { e.preventDefault(); drop.classList.remove("over"); });
drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && take(e.dataTransfer.files[0], e.dataTransfer.files[0].name));
text.oninput = ready;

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
    what.textContent = "Recording";
  } catch {
    tell("The microphone is not available. Allow it in the browser, or choose a file.", true);
  }
  asking = false;
};

document.querySelectorAll(".samples button").forEach((b) => (b.onclick = async () => {
  const code = b.dataset.code, mine = ++picked;
  const [clip, blob] = await Promise.all([fetch(`../samples/${code}.json`).then((r) => r.json()), fetch(`../samples/${code}.mp3`).then((r) => r.blob())]);
  if (mine !== picked) return;
  text.value = clip.text;
  lang.value = code;
  await take(blob, `${b.textContent} example`, mine);
  if (!busy && mine === picked) align();
}));

async function align() {
  if (busy || !sound || !text.value.trim()) return;
  busy = true;
  ready();
  try {
    if (!engine) {
      meter.hidden = false;
      tell("Downloading Ciada. This happens once.");
      engine = await load({ progress: (p) => { meter.firstElementChild.style.width = `${Math.round(100 * p)}%`; } });
      meter.hidden = true;
    }
    tell("Aligning");
    const clip = sound; // another recording may be picked while this one is worked on
    const long = clip.samples.length / clip.rate, t = performance.now();
    const { result, files } = await engine.align({ samples: clip.samples, rate: clip.rate }, text.value, lang.value, { check: false });
    const took = (performance.now() - t) / 1000;
    tell(""); // before the result: the line it empties would move the page after the scroll
    show(clip, result, files, long, took);
  } catch (e) {
    meter.hidden = true;
    tell(e.message, true);
  }
  busy = false;
  go.disabled = !sound;
}
go.onclick = align;

const KINDS = { ".srt": "SRT", ".vtt": "WebVTT", ".textgrid": "TextGrid", ".json": "JSON", ".csv": "CSV", ".txt": "Audacity" };
let addresses = [];
const address = (blob) => { addresses.push(URL.createObjectURL(blob)); return addresses[addresses.length - 1]; };
function show(clip, result, files, long, took) {
  const box = $(".result");
  box.hidden = false;
  addresses.forEach((a) => URL.revokeObjectURL(a));
  addresses = [];
  audio.src = address(clip.blob);
  const words = result.words.map((w) => ({ text: w.text, start: w.start, end: w.end, sounds: w.sounds.map((s) => [s.ipa, s.start, s.end]) }));
  $("#note").textContent = result.warning ? result.warning[0].toUpperCase() + result.warning.slice(1) + "." : `${long.toFixed(1)} s of audio aligned in ${took.toFixed(2)} s on this device. Click a word to hear it alone.`;
  draw($(".lane"), $(".play"), audio, { duration: result.duration, words, peaks: peaks(clip.samples, Math.max(420, Math.round(long * 70))) }, { tell: $("#note") });
  const list = $(".files"), stem = clip.name.replace(/\.\w+$/, "").replace(/\s+/g, "-").toLowerCase();
  list.textContent = "";
  for (const kind in KINDS) {
    const a = document.createElement("a");
    a.className = "pill small light";
    a.textContent = KINDS[kind];
    a.download = stem + (kind === ".textgrid" ? ".TextGrid" : kind);
    a.href = address(new Blob([files[kind]], { type: "text/plain;charset=utf-8" }));
    list.append(a);
  }
  const body = $("tbody");
  body.textContent = "";
  for (const w of result.words) {
    const row = body.insertRow();
    const cells = w.said ? [w.text, w.start.toFixed(3), w.end.toFixed(3), `± ${Math.round(1000 * Math.max(w.start_margin || 0, w.end_margin || 0))} ms`, w.sounds.map((s) => s.ipa).join(" ")] : [w.text, "", "", "", "not said"];
    cells.forEach((c, i) => { const td = row.insertCell(); td.textContent = c; if (i > 0 && i < 4) td.className = "n"; });
  }
  // the waveform goes just under the menu, which stays on screen
  scrollTo({ top: scrollY + box.getBoundingClientRect().top - document.querySelector("header").offsetHeight - 24, behavior: "smooth" });
}

// A recording with its words under it: play it, and each word lights up when it is said.
const NS = "http://www.w3.org/2000/svg";
const el = (name, set, parent, text) => {
  const e = document.createElementNS(NS, name);
  for (const k in set) e.setAttribute(k, set[k]);
  if (text != null) e.textContent = text;
  if (parent) parent.append(e);
  return e;
};
const PLAY = '<svg width="15" height="16" viewBox="0 0 15 16" aria-hidden="true"><path d="M2 .8v14.4c0 .5.6.8 1 .5l11-7.2c.4-.3.4-.8 0-1L3 .3c-.4-.3-1 0-1 .5z"/></svg>';
const STOP = '<svg width="14" height="16" viewBox="0 0 14 16" aria-hidden="true"><path d="M1 1h4v14H1zM9 1h4v14H9z"/></svg>';

const ruler = document.createElement("canvas").getContext("2d");
const widthOf = (text, font) => { ruler.font = font; return ruler.measureText(text).width; };

/** Heights for a waveform from raw samples. */
export function peaks(samples, n) {
  const out = [];
  for (let i = 0; i < n; i++) {
    const a = Math.floor((i * samples.length) / n), b = Math.max(a + 1, Math.floor(((i + 1) * samples.length) / n));
    let s = 0;
    for (let k = a; k < b; k++) s += samples[k] * samples[k];
    out.push(Math.sqrt(s / (b - a)));
  }
  const top = Math.max(...out, 1e-9);
  return out.map((v) => (v / top) ** 0.8);
}

/** clip: { peaks, words: [{ text, start, end, sounds: [[ipa, start, end]] }], duration }, audio: an <audio> element. */
export function draw(lane, button, audio, clip, { trim = true } = {}) {
  const said = clip.words.filter((w) => w.start != null);
  const from = trim && said.length ? Math.max(0, said[0].start - 0.18) : 0;
  const to = trim && said.length ? Math.min(clip.duration, said[said.length - 1].end + 0.18) : clip.duration;
  const long = to - from;
  // wide enough for every word to stand under its own stretch
  const size = 21, small = 13.5, face = getComputedStyle(document.body).getPropertyValue("--display");
  let W = 1048;
  for (const w of said) {
    const need = widthOf(w.text, `500 12px ${face}`) + 3;
    W = Math.max(W, Math.min((need * long) / Math.max(w.end - w.start, 0.05), long > 9 ? 1500 : 1100));
  }
  if (long > 9) W = Math.max(W, long * 165);
  const H = 268, mid = 92, tall = 82, x = (t) => ((t - from) / long) * W;
  lane.textContent = "";
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Waveform with the start and end of each word" }, lane);
  if (W > 1100) svg.style.width = `${W}px`;
  const first = (from / clip.duration) * clip.peaks.length, last = (to / clip.duration) * clip.peaks.length;
  const step = 5, bars = [];
  for (let px = 0; px < W; px += step) {
    const p = clip.peaks[Math.min(clip.peaks.length - 1, Math.floor(first + ((last - first) * px) / W))], h = Math.max(1.5, p * tall);
    bars.push([from + (px / W) * long, el("rect", { class: "bar", x: px, y: mid - h, width: 2, height: 2 * h }, svg)]);
  }
  const marks = [];
  let edge = -1;
  for (const w of said) {
    for (const t of w.start - edge < 0.012 ? [w.end] : [w.start, w.end]) el("line", { class: "edge", x1: x(t), x2: x(t), y1: 0, y2: 222 }, svg);
    edge = w.end;
    const wide = x(w.end) - x(w.start), middle = x(w.start) + wide / 2;
    const s = Math.min(size, (size * (wide - 5)) / widthOf(w.text, `500 ${size}px ${face}`));
    const word = el("text", { class: "word", x: middle, y: 212, "text-anchor": "middle", "font-size": Math.max(s, 12).toFixed(1) }, svg, w.text);
    for (const [ipa, a, b] of w.sounds) if (x(b) - x(a) > 6.5) el("text", { class: "ipa", x: (x(a) + x(b)) / 2, y: 250, "text-anchor": "middle", "font-size": small }, svg, ipa);
    const hit = el("rect", { class: "hit", x: x(w.start), y: 0, width: Math.max(wide, 1), height: H }, svg);
    hit.addEventListener("click", () => { audio.currentTime = w.start; stopAt = w.end; audio.play(); });
    marks.push([w, word]);
  }
  const head = el("line", { class: "head", x1: 0, x2: 0, y1: 0, y2: 222, visibility: "hidden" }, svg);
  let stopAt = null, frame = 0;
  const show = () => {
    const t = audio.currentTime, on = !audio.paused;
    if (on && stopAt != null && t >= stopAt) audio.pause();
    if (on && t >= to) audio.pause();
    const moving = on || (t > from && t < to);
    head.setAttribute("visibility", moving ? "visible" : "hidden");
    head.setAttribute("x1", x(t)); head.setAttribute("x2", x(t));
    for (const [at, bar] of bars) bar.classList.toggle("past", moving && at <= t);
    for (const [w, word] of marks) word.classList.toggle("on", moving && t >= w.start && t < w.end);
    if (on) frame = requestAnimationFrame(show);
  };
  button.innerHTML = PLAY;
  button.setAttribute("aria-label", "Play");
  button.onclick = () => {
    stopAt = null;
    if (!audio.paused) return audio.pause();
    if (audio.currentTime < from || audio.currentTime >= to - 0.05) audio.currentTime = from;
    audio.play();
  };
  audio.onplay = () => { button.innerHTML = STOP; button.setAttribute("aria-label", "Pause"); cancelAnimationFrame(frame); show(); };
  audio.onpause = () => { button.innerHTML = PLAY; button.setAttribute("aria-label", "Play"); if (audio.currentTime >= to - 0.05) audio.currentTime = 0; show(); };
  audio.onended = audio.onpause;
}

/** The card on the home page: one tab per language. */
export async function gallery(card, folder) {
  const tabs = card.querySelectorAll(".tabs button"), lane = card.querySelector(".lane"), button = card.querySelector(".play"), audio = card.querySelector("audio");
  const open = async (tab) => {
    tabs.forEach((t) => t.setAttribute("aria-pressed", t === tab));
    audio.pause();
    const clip = await (await fetch(`${folder}${tab.dataset.code}.json`)).json();
    await document.fonts.ready;
    audio.src = `${folder}${tab.dataset.code}.mp3`;
    draw(lane, button, audio, clip);
    lane.scrollLeft = 0;
  };
  tabs.forEach((t) => t.addEventListener("click", () => open(t)));
  await open(tabs[0]);
}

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
  const top = out.reduce((a, v) => Math.max(a, v), 1e-9); // not Math.max(...out): too many arguments for half an hour of them
  return out.map((v) => (v / top) ** 0.8);
}

const clock = (t) => t.toFixed(2);

/** One smooth outline over some heights, mirrored under the middle line. */
function outline(heights, x0, x1, mid) {
  const n = heights.length, at = (i) => x0 + ((x1 - x0) * i) / (n - 1);
  const side = (sign, order) => {
    let d = "";
    for (let k = 1; k < n; k++) {
      const i = order(k - 1), j = order(k);
      d += `Q${at(i).toFixed(1)} ${(mid + sign * heights[i]).toFixed(1)} ${((at(i) + at(j)) / 2).toFixed(1)} ${(mid + (sign * (heights[i] + heights[j])) / 2).toFixed(1)}`;
    }
    return d + `L${at(order(n - 1)).toFixed(1)} ${(mid + sign * heights[order(n - 1)]).toFixed(1)}`;
  };
  return `M${x0.toFixed(1)} ${(mid - heights[0]).toFixed(1)}${side(-1, (k) => k)}L${x1.toFixed(1)} ${(mid + heights[n - 1]).toFixed(1)}${side(1, (k) => n - 1 - k)}z`;
}

/**
 * clip: { peaks, words: [{ text, start, end, sounds: [[ipa, start, end]] }], duration }, audio: an <audio> element.
 * The loudness of the voice, cut at the word edges.
 * tell: an element that names the word being heard, with its times and sounds.
 */
export function draw(lane, button, audio, clip, { trim = true, tell = null } = {}) {
  const said = clip.words.filter((w) => w.start != null);
  const from = trim && said.length ? Math.max(0, said[0].start - 0.02) : 0;
  const to = trim && said.length ? Math.min(clip.duration, said[said.length - 1].end + 0.02) : clip.duration;
  const long = to - from;
  // wide enough for every word to stand under its own stretch
  const size = 22, face = getComputedStyle(document.body).getPropertyValue("--display");
  let W = 1200;
  for (const w of said) {
    const need = widthOf(w.text, `500 12px ${face}`) + 3;
    W = Math.max(W, Math.min((need * long) / Math.max(w.end - w.start, 0.05), long > 9 ? 1700 : 1260));
  }
  if (said.length && long > 9) W = Math.max(W, long * 165);
  const x = (t) => ((t - from) / long) * W, wide = (w) => Math.max(x(w.end) - x(w.start), 1);
  const mid = 110, H = 272;
  lane.textContent = "";
  const svg = el("svg", { viewBox: `0 0 ${W.toFixed(0)} ${H.toFixed(0)}`, role: "img", "aria-label": "The words of the recording, each as wide as the time it took to say" }, lane);
  if (W > 1260) svg.style.width = `${W}px`;
  const rest = tell ? tell.innerHTML : "", marks = [];
  const name = (w) => {
    if (!tell) return;
    if (!w) return void (tell.innerHTML = rest);
    tell.textContent = "";
    for (const [tag, text] of [["b", w.text.replace(/[.,!?。]+$/, "")], ["span", `${clock(w.start)} to ${clock(w.end)} s`], ["i", w.sounds.map((s) => s[0]).join(" ")]]) tell.append(Object.assign(document.createElement(tag), { textContent: text }));
  };
  const tall = (t) => clip.peaks[Math.min(clip.peaks.length - 1, Math.max(0, Math.floor((t / clip.duration) * clip.peaks.length)))];
  if (!said.length) { // not aligned yet: the whole recording in one piece
    const n = Math.min(clip.peaks.length, 240), step = clip.peaks.length / n;
    el("path", { class: "shape", d: outline(Array.from({ length: n }, (_, k) => Math.max(3, clip.peaks[Math.floor(k * step)] * 104)), 0, W, mid) }, svg);
  }
  said.forEach((w) => {
    const x0 = x(w.start), r = wide(w) / 2, g = el("g", { class: "word" }, svg);
    const n = Math.max(4, Math.round(r / 5)), gap = Math.min(1.5, r / 4);
    const h = Array.from({ length: n }, (_, k) => { const t = w.start + ((w.end - w.start) * k) / (n - 1); return Math.max(3, ((tall(t - 0.015) + 2 * tall(t) + tall(t + 0.015)) / 4) * 104); });
    el("path", { class: "shape", d: outline(h, x0 + gap, x0 + 2 * r - gap, mid) }, g);
    const s = Math.min(size, (size * (2 * r - 5)) / widthOf(w.text, `500 ${size}px ${face}`));
    el("text", { x: x0 + r, y: H - 14, "text-anchor": "middle", "font-size": Math.max(s, 12).toFixed(1) }, g, w.text);
    el("rect", { class: "hit", x: x0, y: 0, width: 2 * r, height: H }, g);
    g.addEventListener("click", () => { audio.currentTime = w.start; stopAt = w.end; audio.play(); });
    g.addEventListener("pointerenter", (e) => { if (e.pointerType === "mouse" && audio.paused) name(w); });
    g.addEventListener("pointerleave", () => { if (audio.paused) name(null); });
    marks.push([w, g]);
  });
  let stopAt = null, frame = 0, last = null;
  const show = () => {
    const t = audio.currentTime, on = !audio.paused;
    if (on && ((stopAt != null && t >= stopAt) || t >= to)) audio.pause();
    let now = null;
    for (const [w, g] of marks) {
      const here = on && t >= w.start && t < w.end;
      g.classList.toggle("on", here);
      if (here) now = w;
    }
    if (now && now !== last) name((last = now));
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

// Ciada in the browser: const ciada = await load(); const { result } = await ciada.align(file, "what was said", "es");
const RATE = 16000;

/** Mono samples from a File, a Blob, an ArrayBuffer or an address. */
export async function decode(source) {
  let data = source;
  if (typeof source === "string" || source instanceof URL) {
    const r = await fetch(source);
    if (!r.ok) throw new Error(`could not load ${source} (${r.status})`);
    data = await r.arrayBuffer();
  }
  else if (source instanceof Blob) data = await source.arrayBuffer();
  const context = new OfflineAudioContext(1, 1, RATE);
  const audio = await context.decodeAudioData(data.slice(0));
  const out = new Float32Array(audio.length);
  for (let c = 0; c < audio.numberOfChannels; c++) audio.getChannelData(c).forEach((v, i) => { out[i] += v / audio.numberOfChannels; });
  return { samples: out, rate: audio.sampleRate };
}

/** options: wheel, the address of the Ciada package; progress, called with 0 to 1 while it loads. */
export async function load({ wheel = new URL("./ciada-0.1.0-py3-none-any.whl", import.meta.url).href, progress = () => {} } = {}) {
  if (!self.crossOriginIsolated) throw new Error("Ciada needs a page served with Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp");
  const python = new Worker(new URL("./python.js", import.meta.url), { type: "module" });
  const models = new Worker(new URL("./models.js", import.meta.url), { type: "module" });
  const { port1, port2 } = new MessageChannel();
  models.postMessage(null, [port1]);
  const waiting = new Map();
  let next = 0, dead = null;
  const stop = (e) => {
    dead ||= new Error(e.message || "a worker could not start");
    python.terminate();
    models.terminate();
    for (const w of waiting.values()) w.no(dead);
    waiting.clear();
  };
  python.onerror = models.onerror = stop;
  python.onmessage = ({ data }) => {
    if ("loading" in data) return progress(data.loading);
    const w = waiting.get(data.id);
    waiting.delete(data.id);
    if (w) "error" in data ? w.no(new Error(data.error)) : w.yes(data.value);
  };
  const send = (message, transfer) => new Promise((yes, no) => {
    if (dead) return no(dead);
    const id = next++;
    waiting.set(id, { yes, no });
    python.postMessage({ id, ...message }, transfer || []);
  });
  const languages = await send({ start: { wheel } }, [port2]).catch((e) => { stop(e); throw e; });
  return {
    languages,
    /** source: a File, Blob, ArrayBuffer, address, or { samples, rate }. */
    async align(source, text, language, { check = false } = {}) {
      const { samples, rate } = source && source.samples ? source : await decode(source);
      return send({ job: { samples, rate, text, language, check } });
    },
    /** Stops the workers. Work that is still waiting is refused. */
    close() { stop(new Error("Ciada was closed")); },
  };
}

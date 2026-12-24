// Runs the networks. It has a thread of its own because the Python side calls them the way it does on a
// computer, waiting for each answer, and a browser only lets a worker wait on another thread.
const FROM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
let ort = null;

async function runtime() {
  const got = await import(/* @vite-ignore */ /* webpackIgnore: true */ FROM + "ort.wasm.min.mjs"); // by its address, which a bundler would refuse to resolve
  got.env.wasm.wasmPaths = FROM;
  got.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, navigator.hardwareConcurrency >> 1)) : 1;
  return got;
}

const ARRAYS = { float32: Float32Array, float16: Uint16Array, int64: BigInt64Array, int32: Int32Array, int8: Int8Array, uint8: Uint8Array, bool: Uint8Array };
const sessions = [];
let answer = null; // bytes waiting to be fetched

function pack(value) {
  // [length of the description][description as JSON][padding to 8][the arrays, each padded to 8]
  const { head, parts } = value;
  let at = 0;
  for (const h of head.arrays || []) { h.at = at; at += (h.bytes + 7) & ~7; }
  const text = new TextEncoder().encode(JSON.stringify(head));
  const start = (4 + text.length + 7) & ~7;
  const out = new Uint8Array(start + at);
  new DataView(out.buffer).setUint32(0, text.length, true);
  out.set(text, 4);
  (parts || []).forEach((p, i) => out.set(new Uint8Array(p.buffer, p.byteOffset, p.byteLength), start + head.arrays[i].at));
  return out;
}

async function open(bytes) {
  ort ||= await runtime();
  const s = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], enableCpuMemArena: false, enableMemPattern: false });
  sessions.push(s);
  return { head: { id: sessions.length - 1, inputs: s.inputNames, outputs: s.outputNames } };
}

async function run(id, feeds, names) {
  const feed = {};
  for (const f of feeds) {
    const whole = f.data.slice().buffer;
    feed[f.name] = new ort.Tensor(f.type, new ARRAYS[f.type](whole), f.shape);
  }
  const s = sessions[id];
  const got = await s.run(feed, names || s.outputNames);
  const outs = (names || s.outputNames).map((n) => got[n]);
  return { head: { arrays: outs.map((t) => ({ type: t.type, shape: t.dims, bytes: t.data.byteLength })) }, parts: outs.map((t) => t.data) };
}

self.onmessage = (first) => {
  const port = first.ports[0];
  port.onmessage = async ({ data }) => {
    const flag = new Int32Array(data.flag); // [0]: 0 waiting, 1 ready, [1]: size
    if (data.do === "fetch") {
      new Uint8Array(data.into).set(answer);
      answer = null;
    } else {
      try {
        answer = pack(data.do === "open" ? await open(data.bytes) : await run(data.id, data.feeds, data.names));
      } catch (e) {
        answer = pack({ head: { error: String((e && e.message) || e) } });
      }
      flag[1] = answer.length;
    }
    Atomics.store(flag, 0, 1);
    Atomics.notify(flag, 0);
  };
};

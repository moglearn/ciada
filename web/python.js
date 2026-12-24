// The Ciada Python package itself, running in the browser. Nothing is sent anywhere: the page downloads the package
// once and the audio stays in this tab.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

let py, models, align, known;
const EXTRA = { zh: ["pypinyin"] }; // fetched only for the language that needs them

function ask(message, transfer) {
  // send, then sleep until the model thread has answered
  const flag = new SharedArrayBuffer(8);
  const view = new Int32Array(flag);
  models.postMessage({ ...message, flag }, transfer || []);
  Atomics.wait(view, 0, 0);
  const into = new SharedArrayBuffer(view[1]);
  const size = view[1];
  Atomics.store(view, 0, 0);
  models.postMessage({ do: "fetch", into, flag });
  Atomics.wait(view, 0, 0);
  const all = new Uint8Array(size);
  all.set(new Uint8Array(into));
  const n = new DataView(all.buffer).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(all.subarray(4, 4 + n)));
  if (head.error) throw new Error(head.error);
  const start = (4 + n + 7) & ~7;
  return { head, arrays: (head.arrays || []).map((h) => ({ type: h.type, shape: h.shape, data: all.slice(start + h.at, start + h.at + h.bytes) })) };
}

const host = {
  open: (bytes) => { const b = bytes.toJs(); return JSON.stringify(ask({ do: "open", bytes: b }).head); },
  run: (id, names, types, shapes, datas, wanted) => {
    const n = names.toJs(), t = types.toJs(), s = shapes.toJs(), d = datas.toJs(), w = wanted ? wanted.toJs() : null;
    const got = ask({ do: "run", id, names: w, feeds: n.map((name, i) => ({ name, type: t[i], shape: Array.from(s[i], Number), data: d[i] })) });
    return got.arrays.map((a) => [a.type, a.shape, a.data]);
  },
};

const SETUP = `
import sys, types, json
import concurrent.futures as cf

class Serial:  # no threads here
    def __init__(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def map(self, f, *rows, **k): return [f(*r) for r in zip(*rows)]
    def submit(self, f, *a, **k):
        out = cf.Future()
        try: out.set_result(f(*a, **k))
        except BaseException as e: out.set_exception(e)
        return out
    def shutdown(self, *a, **k): pass
cf.ThreadPoolExecutor = Serial

import numpy as np
import ciada_host

class Session:
    def __init__(self, model, *a, **k):
        data = model if isinstance(model, (bytes, bytearray)) else open(model, "rb").read()
        d = json.loads(ciada_host.open(data)); self.id = d["id"]
        self.inputs = [types.SimpleNamespace(name=n) for n in d["inputs"]]
    def get_inputs(self): return self.inputs
    def run(self, names, feed):
        rows = [(n, np.ascontiguousarray(v)) for n, v in feed.items()]
        got = ciada_host.run(self.id, [n for n, _ in rows], [str(v.dtype) for _, v in rows], [list(v.shape) for _, v in rows], [v.tobytes() for _, v in rows], names)
        return [np.frombuffer(g[2].to_py(), dtype=g[0]).reshape([int(x) for x in g[1]]) for g in got]

class Options:
    def add_session_config_entry(self, *a): pass

ort = types.ModuleType("onnxruntime"); ort.InferenceSession = Session; ort.SessionOptions = Options
sys.modules["onnxruntime"] = ort

import ciada
from ciada import formats, network, speech
from ciada.codes import known

speech.default(); network.default()  # opened now, so that a failed download refuses load(), which can be tried again, and not every align() after it

def align(samples, rate, text, language, check):
    a = ciada.align((np.asarray(samples.to_py(), np.float32), int(rate)), text, language, check=check)
    files = {k: w(a) for k, w in formats.WRITERS.items()}
    return json.dumps({"result": a.to_dict(), "files": files}, ensure_ascii=False)
`;

async function bytesOf(url, tell) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`could not load ${url} (${r.status})`);
  const size = +r.headers.get("content-length") || 0, reader = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    if (size) tell(got / size);
  }
  const out = new Uint8Array(got);
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
}

async function start({ wheel }) {
  const tell = (part) => postMessage({ loading: part });
  const { loadPyodide } = await import(/* @vite-ignore */ /* webpackIgnore: true */ PYODIDE); // by its address, which a bundler would refuse to resolve
  const [p, file] = await Promise.all([loadPyodide(), bytesOf(wheel, (x) => tell(0.8 * x))]);
  py = p;
  await py.loadPackage("numpy", { messageCallback: () => {} });
  tell(0.9);
  py.unpackArchive(file.buffer, "wheel");
  py.registerJsModule("ciada_host", host);
  py.runPython(SETUP);
  align = py.globals.get("align");
  known = py.globals.get("known");
  const codes = py.runPython("import json; json.dumps(list(ciada.languages()))");
  tell(1);
  return JSON.parse(codes);
}

async function work(job) {
  const code = job.language ? known(job.language) : null; // "zh-CN" and "Chinese" are "zh"
  if (EXTRA[code]) {
    await py.loadPackage("micropip", { messageCallback: () => {} });
    await py.pyimport("micropip").install(EXTRA[code]);
    delete EXTRA[code];
  }
  const t = performance.now();
  const out = JSON.parse(align(job.samples, job.rate, job.text, job.language, !!job.check));
  out.seconds = (performance.now() - t) / 1000;
  return out;
}

let queue = Promise.resolve();
self.onmessage = ({ data, ports }) => {
  queue = queue.then(async () => {
    try {
      if (data.start) { models = ports[0]; postMessage({ id: data.id, value: await start(data.start) }); }
      else postMessage({ id: data.id, value: await work(data.job) });
    } catch (e) {
      const lines = String((e && e.message) || e).trim().split("\n"); // Python puts the reason on the last line
      postMessage({ id: data.id, error: lines[lines.length - 1].replace(/^[\w.]*(Error|Exception): /, "") });
    }
  });
};

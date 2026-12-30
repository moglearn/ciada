# Ciada in the browser

[Ciada](https://github.com/moglearn/ciada) finds when each word and each sound of a text was said in a recording. This package runs it in a web page. The recording stays in the page.

```js
import { load } from "@moglearn/ciada";

const ciada = await load({ progress: (part) => console.log(part) });
const { result, files } = await ciada.align(file, "¿Dónde está la biblioteca?", "es");

result.words[0];   // { text: "¿Dónde", start: 0.41, end: 0.68, sounds: [...] }
files[".srt"];     // the same as subtitles
```

`align` takes a `File`, a `Blob`, an `ArrayBuffer`, an address, or `{ samples, rate }`. It returns times in seconds. Words of a passage that was not read have `start` and `end` set to `null`. `ciada.languages` lists the language codes.

Pass `{ check: true }` as a fourth argument to look for words that were never said. `ciada.close()` stops the workers.

The page has to be served with these two headers:

```text
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

This is the Python package running in [Pyodide](https://pyodide.org), with the models in [ONNX Runtime Web](https://onnxruntime.ai). Both are fetched from jsDelivr, and the first load is about 27 MB. After that a five-second clip takes well under a second on a laptop.

Japanese, Thai and Cantonese do not work here, because the packages that read them do not run in a browser. The same goes for languages without a reader of their own that are not written in Latin, Arabic or Hebrew letters. Use the Python version for those.

Vite prepares packages in a way that loses the workers, so leave this one out in `vite.config.js`:

```js
export default { optimizeDeps: { exclude: ["@moglearn/ciada"] } };
```

With any other bundler, keep the files of this package together: it starts two workers and loads the `.whl` file by their address. If yours moves them, serve the folder as static files and pass the address of the `.whl` as `load({ wheel })`.

License: Apache-2.0.

# Ciada model files

The four files the `ciada` package loads, 21 MB together. The layout is the one it expects in `~/.cache/ciada`, or in the folder `CIADA_CACHE` names, so a checkout of this branch works as that folder.

| File | What it does |
|---|---|
| `small-1/speech.onnx` | the speech model, cut down from ZIPA small (CC BY 4.0) |
| `small-1/listen.onnx` | the aligner, reads the audio |
| `small-1/pairs.onnx` | the aligner, scores the text against it |
| `letters.onnx` | reads English spelling |

    git clone --branch models --single-branch https://github.com/moglearn/ciada.git ciada-models
    export CIADA_CACHE="$PWD/ciada-models"

The package on `main` holds the SHA-256 of each file in `ciada/models.py`.

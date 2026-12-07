# Parallax: cross-lingual feel

Parallax asks whether a translated sentence still "feels" the same. It places a sentence and its translation in a shared
meaning space and shows how far apart they land, pair by pair and word by word, for English to Chinese and English to Hindi.
This repository holds the code for the analysis pipeline and the interactive site.

**Live site:** https://timforcejr.github.io/Parallax/

This is a class project; the site credits are in its footer.

## The in-browser scorer

The site's "Live model" switch scores your own sentence pairs in the browser. The model is LaBSE with a pruned vocabulary
and int8 weights, exported to ONNX and run by transformers.js with onnxruntime-web in a Web Worker. It runs
single-threaded (GitHub Pages cannot send the cross-origin isolation headers that multi-threaded WebAssembly needs), and the
first load downloads about 350 MB, which the browser then caches. Typed text stays in the browser. How closely it matches the
full model is recorded in `outputs/eval/scorer_wint8_fidelity.json`.

## Run the site locally

Python 3.11, standard library only:

```bash
python src/export_static_site.py --out _site      # site without the scorer
python -m http.server -d _site 8000               # open http://localhost:8000/
```

With the scorer, exactly as the Pages workflow builds it:

```bash
make site                                         # assemble the model, then export with --publish-scorer
python -m http.server -d _site 8000
```

## Run the tests

```bash
python -m pip install -r requirements.txt
python -m pytest -q src/tests
python -m pytest -q tests
make scan                                         # public-safety scan of the repository
```

The tests need only the packages in `requirements.txt`. They use no network, no corpora and no trained models, and they
write only to temporary folders. Tests that need the contextual stack (`requirements-ctx.txt`: torch, tokenizers), a
download, or local corpora and models are not included. Corpora and models are not included either; the pipeline code in
`src/` expects you to download your own Wikipedia, Bible and dictionary sources.

## How the model shards work

GitHub refuses files over 100 MiB, so `scorer/onnx/model_quantized.onnx` is stored as four parts,
`scorer/onnx/model_quantized.onnx.part0` to `part3`, each under 100 MiB. `scorer/shards.json` lists the whole file's size and
sha256 and each part's name, size and sha256.

`scripts/assemble_scorer.py` (standard library only) checks each part, joins them in order, and checks the result against
`shards.json` and against the pins in `outputs/eval/scorer_wint8_fidelity.json`. It then writes the scorer files in the layout
that `src/export_static_site.py --publish-scorer DIR` reads. It refuses missing or extra parts, unknown files, symlinks and
unsafe names. `make shards-check` verifies the shards without writing anything.

The joined 348 MB file never enters git. It exists only inside the Pages build artifact, so the site that is deployed is the
same code as the site you build locally.

## Deploying (maintainer notes)

- Set Settings > Pages > Source to "GitHub Actions". `.github/workflows/pages.yml` assembles the scorer, exports the site,
  runs the scan and deploys. `.github/workflows/tests.yml` runs the tests on every push. No secrets are used.
- **Unknown: per-file size limit on Pages.** GitHub documents a 1 GB site limit and a soft 100 GB/month bandwidth limit
  (about 290 first-time scorer loads), but no per-file limit. The model is one 348 MB file in the site. After the first
  deploy, check that it and the WebAssembly runtime are served:

  ```bash
  curl -I https://timforcejr.github.io/Parallax/scorer/onnx/model_quantized.onnx
  curl -I https://timforcejr.github.io/Parallax/scorer/ort-wasm-simd-threaded.jsep.wasm
  ```

  Expect `200` for both, and `content-type: application/wasm` for the `.wasm`. Then switch the Live model on in Chrome and
  Firefox once each and score one pair.

## Licences

Our code is under the MIT licence (`LICENSE`). Third-party code, the scorer model and some data files keep their own
licences, listed in `THIRD_PARTY_NOTICES.md`. In particular, the MUSE-derived files are CC BY-NC 4.0 and may be used for
non-commercial purposes only.

How AI tools were used to build this project: `AI_USAGE.md`.

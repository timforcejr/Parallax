# Third-party notices

The project's own code is under the MIT licence in `LICENSE`. The components and data below keep their own licences. Paths
under `demo/designs/main/` are the site source; the built site (`_site/`) carries copies of the same files.

## Data

**MUSE-derived maps and dictionary links: CC BY-NC 4.0, non-commercial use only.**
The Chinese and Hindi word spaces were mapped onto English with rotations fit on the MUSE bilingual dictionaries
(https://github.com/facebookresearch/MUSE, licence https://creativecommons.org/licenses/by-nc/4.0/). The 3-D word layouts,
word positions and dictionary links derived from them are in:

- `demo/designs/main/examples_view/examples_en_zh.json`
- `demo/designs/main/examples_view/examples_en_hi.json`
- `demo/designs/main/examples_view/feel3d_zh.json`
- `demo/designs/main/examples_view/feel3d_hi.json`

These files may be used for non-commercial purposes only, with credit to MUSE and a link to the licence. Changes: the
dictionaries were used to fit orthogonal maps; the files hold word positions computed with those maps, not the dictionaries
themselves. The MIT licence in `LICENSE` does not apply to them.

**Cross-language neighbours: CC BY-NC 4.0 and CC BY-SA.** The site shows each word's nearest neighbours across languages.
They come from word spaces trained on Wikipedia text (CC BY-SA, licence https://creativecommons.org/licenses/by-sa/4.0/;
credit: Wikipedia contributors) and aligned with the MUSE maps above (CC BY-NC 4.0, licence
https://creativecommons.org/licenses/by-nc/4.0/; credit: MUSE). Both notices apply to them together: non-commercial use
only, with credit to both sources and links to both licences.

The About page (`demo/designs/main/about.html`) states the same licences, with the licence addresses as plain text.

## Acknowledgements

Named as on the About page:

- **Wikipedia**: the word maps were learned from Wikipedia in each language (text under CC BY-SA, see above).
- **IndicCorp**: a large collection of Hindi text, also used for the Hindi word map.
- **the World English Bible** and **the Chinese Union Version**: the English and Chinese Bible texts used to compare real
  translations, with the Hindi edition below.

**Hindi Bible text: CC BY-SA 4.0.** Verse comparisons used the Indian Revised Version (IRV) Hindi, 2019 edition, licensed
CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Any Hindi verse text in this repository is from that edition,
is attributed here, and is shared under the same licence.

## Licence review of the in-browser components

- Redistributing the pruned int8 LaBSE ONNX model, jieba-wasm and opencc-js for in-browser use is permitted under their
  licences. No hosted inference backend is used; all scoring runs in the visitor's browser.
- Showing cross-language neighbours is permitted with the CC BY-NC 4.0 / CC BY-SA notice above.

## Scorer model and runtime (`scorer/`)

- **LaBSE** (Language-agnostic BERT Sentence Embedding; weights from `sentence-transformers/LaBSE`): Apache License 2.0
  (Apache 2.0; full text: `scorer/LICENSE-transformers.txt`). **Changed:** this copy is a derivative, not the original model. The
  vocabulary was pruned (501,153 to 114,620 tokens), 48 of the 72 MatMul weight matrices were quantised to int8, and the
  model was exported to ONNX (`scorer/onnx/model_quantized.onnx`, stored as parts; `scorer/tokenizer.json`,
  `scorer/tokenizer_config.json`, `scorer/special_tokens_map.json`, `scorer/config.json`). Its fidelity to the full model is
  recorded in `outputs/eval/scorer_wint8_fidelity.json`.
- **Transformers.js** (`@huggingface/transformers` 3.8.1, `scorer/transformers.min.js`): Apache License 2.0
  (`scorer/LICENSE-transformers.txt`). Unmodified.
- **ONNX Runtime Web** (onnxruntime-web, bundled with Transformers.js; `scorer/ort-wasm-simd-threaded.jsep.wasm` and
  `scorer/ort-wasm-simd-threaded.jsep.mjs`): MIT, Copyright (c) Microsoft Corporation. Unmodified. The full licence text is
  in the `scorer/NOTICE.txt` that the exporter writes into the built site. ONNX Runtime's own third-party notices are
  published upstream at https://github.com/microsoft/onnxruntime/blob/main/ThirdPartyNotices.txt

## Site code

- **three.js** 0.187.0 and OrbitControls (`demo/designs/main/vendor/three/`): MIT, licence text in
  `demo/designs/main/vendor/three/LICENSE`, provenance in `demo/designs/main/vendor/three/VENDOR.json`.
- **Lost in Space**: the point shader, 3-D navigation and theme handling (`demo/designs/main/js/langmap.js`,
  `demo/designs/main/js/theme.js`) are adapted from the MIT-licensed Lost in Space project. The adapted parts keep its MIT
  licence, whose terms are the same as `LICENSE`.
- **jieba-wasm** and **opencc-js**: cleared for in-browser use (see the licence review above) but not shipped in this
  repository or in the current site build. If added, they keep their own upstream licences.

Parallax is not related to the 2019 Parallax embedding-visualization tool.

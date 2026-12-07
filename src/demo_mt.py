"""Drift Lens offline machine translation worker (EN<->ZH/ES/HI), CPU only, never touches the network.

Runs as a lazily started subprocess of src/demo_server.py (NLPctx python, plus models/hf/pylib for
sentencepiece). Protocol: one JSON object per line on stdin, one JSON reply per line on stdout:

    {"op": "ping"}                              -> {"ok": true, "result": {models, revisions}}
    {"op": "translate", "src": "en"|"zh"|"es"|"hi", "tgt"?: str, "text": str} -> {"ok": true, "result": str}
        (src en needs tgt zh|es|hi, default zh; any other src translates to en)
    anything else / a refusal                   -> {"ok": false, "code": str}

Models: Helsinki-NLP/opus-mt-en-zh (Apache-2.0), opus-mt-zh-en (CC-BY-4.0) and opus-mt-en-es,
opus-mt-es-en, opus-mt-en-hi, opus-mt-hi-en (Apache-2.0), pinned revisions below, loaded from
models/hf/cache/hub only (HF offline). One direction is resident at a time (memory).
Privacy: text is never logged, echoed or written; failures report a code only.

    demo_mt.py --fetch    # one-time public download of the model snapshots (no typed text involved)
"""
import json
import os
import sys
import unicodedata
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')

REPO_ROOT = Path(__file__).resolve().parents[1]
HUB = REPO_ROOT / 'models/hf/cache/hub'
MODELS = {  # direction 'src-tgt' -> (repo id, pinned revision, licence)
    'en-zh': ('Helsinki-NLP/opus-mt-en-zh', '408d9bc410a388e1d9aef112a2daba955b945255', 'Apache-2.0'),
    'zh-en': ('Helsinki-NLP/opus-mt-zh-en', 'cf109095479db38d6df799875e34039d4938aaa6', 'CC-BY-4.0'),
    'en-es': ('Helsinki-NLP/opus-mt-en-es', '5bc4493d463cf000c1f0b50f8d56886a392ed4ab', 'Apache-2.0'),
    'es-en': ('Helsinki-NLP/opus-mt-es-en', 'c96e2c5399ebfae4fc43d9669556b9afa74bb69d', 'Apache-2.0'),
    'en-hi': ('Helsinki-NLP/opus-mt-en-hi', '75d7f7c9232b2891c7d65fe4ef635616c72be867', 'Apache-2.0'),
    'hi-en': ('Helsinki-NLP/opus-mt-hi-en', 'a7d96a16729f812578bd55e7366147beda625d86', 'Apache-2.0'),
}
PAIRS = ('zh', 'es', 'hi')
MAX_CHARS = 1000        # == demo_server.MAX_ZH_CHARS
MAX_LINE = 16 * 1024
MAX_NEW_TOKENS = 200
THREADS = 4
_PUNCT = str.maketrans({'‘': "'", '’': "'", '“': '"', '”': '"', '–': '-', '—': '-', '…': '...'})
_state = {'lang': None, 'tok': None, 'model': None}     # 'lang' holds the resident direction key


def direction(src, tgt=None):
    """-> 'src-tgt' key, or None when the pair is not offered (fail closed)."""
    if src == 'en':
        tgt = 'zh' if tgt is None else tgt
        return 'en-' + tgt if tgt in PAIRS else None
    return src + '-en' if src in PAIRS and tgt in (None, 'en') else None


def snapshot(key):
    repo, rev, _ = MODELS[key]
    return HUB / ('models--' + repo.replace('/', '--')) / 'snapshots' / rev


def fetch(keys=None):
    from huggingface_hub import snapshot_download
    for key, (repo, rev, _) in MODELS.items():
        if keys and key not in keys:
            continue
        print(snapshot_download(repo, revision=rev, cache_dir=str(HUB), allow_patterns=['*.json', '*.spm', 'pytorch_model.bin', 'README.md']))


def _load(lang):
    if _state['lang'] == lang:
        return
    _state.update(lang=None, tok=None, model=None)
    import gc
    gc.collect()
    import torch
    from transformers import MarianMTModel, MarianTokenizer
    torch.set_num_threads(THREADS)
    path = str(snapshot(lang))
    _state['tok'] = MarianTokenizer.from_pretrained(path, local_files_only=True)
    _state['model'] = MarianMTModel.from_pretrained(path, local_files_only=True).eval()
    _state['lang'] = lang


def clean_output(text, tgt):
    """English output feeds the ASCII-only English box: fold typographic punctuation, drop the rest."""
    if tgt != 'en':
        return text.strip()
    text = text.translate(_PUNCT)
    return unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii').strip()


def translate(src, text, tgt=None):
    import torch
    key = direction(src, tgt)
    _load(key)
    tok, model = _state['tok'], _state['model']
    batch = tok([text], return_tensors='pt', truncation=True, max_length=256)
    with torch.inference_mode():
        out = model.generate(**batch, num_beams=2, max_new_tokens=MAX_NEW_TOKENS)
    res = clean_output(tok.batch_decode(out, skip_special_tokens=True)[0], key.split('-')[1])
    if key == 'en-zh':
        res = res.replace(' ', '')          # the model may space Chinese tokens
    return res


def _handle(req):
    if not isinstance(req, dict) or not isinstance(req.get('op'), str):
        return {'ok': False, 'code': 'invalid_input'}
    if req['op'] == 'ping' and set(req) == {'op'}:
        return {'ok': True, 'result': {'models': {k: {'id': v[0], 'revision': v[1], 'licence': v[2], 'present': snapshot(k).is_dir()} for k, v in MODELS.items()}, 'pid': os.getpid()}}
    if (req['op'] == 'translate' and set(req) in ({'op', 'src', 'text'}, {'op', 'src', 'tgt', 'text'}) and isinstance(req['src'], str)
            and isinstance(req.get('tgt', ''), str) and direction(req['src'], req.get('tgt')) is not None and isinstance(req['text'], str)):
        if len(req['text']) > MAX_CHARS:
            return {'ok': False, 'code': 'too_long'}
        if not req['text'].strip():
            return {'ok': False, 'code': 'empty'}
        if not snapshot(direction(req['src'], req.get('tgt'))).is_dir():
            return {'ok': False, 'code': 'mt_unavailable'}
        return {'ok': True, 'result': translate(req['src'], req['text'], req.get('tgt'))}
    return {'ok': False, 'code': 'invalid_input'}


def serve(stdin, stdout):
    real = stdout
    sys.stdout = sys.stderr
    for line in stdin:
        if len(line) > MAX_LINE:
            reply = {'ok': False, 'code': 'too_long'}
        else:
            try:
                reply = _handle(json.loads(line))
            except ValueError:
                reply = {'ok': False, 'code': 'invalid_input'}
            except Exception as exc:    # never echo the message: it could hold request text
                reply = {'ok': False, 'code': 'internal', 'type': type(exc).__name__}
        real.write(json.dumps(reply, ensure_ascii=True, allow_nan=False) + '\n')
        real.flush()


if __name__ == '__main__':
    if sys.argv[1:2] == ['--fetch'] and all(k in MODELS for k in sys.argv[2:]):
        os.environ.pop('HF_HUB_OFFLINE', None)
        import huggingface_hub.constants as c
        c.HF_HUB_OFFLINE = False
        fetch(sys.argv[2:])
    else:
        import logging
        logging.disable(logging.INFO)
        serve(sys.stdin, sys.stdout)

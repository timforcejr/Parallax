"""persistent NLP-env worker for src/demo_server.py.

Runs in the NLP env (jieba/OpenCC/gensim live there, not in NLPctx). Protocol: one JSON
object per line on stdin, one JSON reply per line on stdout:

    {"op": "ping"}                              -> {"ok": true, "result": {...versions}}
    {"op": "segment", "zh": str}                -> {"ok": true, "result": [segments]}
    {"op": "word", "w": str, "lang": "en"|"zh"|"es"|"hi"} -> {"ok": true, "result": static_lens.neighbours(...)}
    {"op": "screen", "text": str, "lang": "en"|"es"|"zh"|"hi"} -> {"ok": true, "result": bool} 
    {"op": "screen_spans", "text": str, "lang": ...}            -> {"ok": true, "result": [[a, b], ...]} 
    {"op": "screen_words", "words": [str], "lang": ...}         -> {"ok": true, "result": [bool]} 
    {"op": "points", "en": str, "zh": str}      -> {"ok": true, "result": demo3d.points(...)} 
    {"op": "layout3d"}                          -> {"ok": true, "result": demo3d.layout_info()}
    {"op": "points", "pair": "es"|"hi", "en": str, "es"|"hi": str} / {"op": "layout3d", "pair": "es"|"hi"} 
    anything else / a refusal                   -> {"ok": false, "code": str}

Privacy: request text is never logged, echoed to stderr or written to disk; failures
report a code only. stdout carries protocol lines only (imports print to stderr).
"""
import json
import os
import sys

MAX_LINE = 16 * 1024
MAX_ZH_CHARS = 1000      # == demo_explain.MAX_CHARS


def _handle(req, segment, lens):
    if not isinstance(req, dict) or not isinstance(req.get('op'), str):
        return {'ok': False, 'code': 'invalid_input'}
    op = req['op']
    if op == 'ping' and set(req) == {'op'}:
        import jieba, opencc  # noqa: F401  (import check)
        models = {lang: {k: spec[k] for k in ('cell', 'kv', 'kv_sha256', 'vectors_sha256', 'n')} for lang, spec in lens.MODELS.items()}
        return {'ok': True, 'result': {'python': sys.version.split()[0], 'jieba': getattr(jieba, '__version__', None), 'pid': os.getpid(),
                                       'static_lens_schema': lens.SCHEMA_VERSION, 'screen_sha256': lens.SCREEN_SHA256, 'models': models}}
    if op == 'segment' and set(req) == {'op', 'zh'} and isinstance(req['zh'], str):
        if len(req['zh']) > MAX_ZH_CHARS:
            return {'ok': False, 'code': 'too_long'}
        return {'ok': True, 'result': segment(req['zh'])}
    if op == 'word' and set(req) == {'op', 'w', 'lang'} and isinstance(req['w'], str) and isinstance(req['lang'], str):
        try:
            return {'ok': True, 'result': lens.neighbours(req['w'], req['lang'], k=10)}
        except lens.LensError as exc:
            return {'ok': False, 'code': exc.code}
    if op == 'screen' and set(req) == {'op', 'text', 'lang'} and isinstance(req['text'], str) and req['lang'] in ('en', 'es', 'zh', 'hi'):
        return {'ok': True, 'result': bool(lens.screened_text(req['text'], req['lang']))}
    if op == 'screen_spans' and set(req) == {'op', 'text', 'lang'} and isinstance(req['text'], str) and req['lang'] in ('en', 'es', 'zh', 'hi'):
        return {'ok': True, 'result': lens.screen_spans(req['text'], req['lang'])}      # character spans of every hit (no term echoed)
    if (op == 'screen_words' and set(req) == {'op', 'words', 'lang'} and req['lang'] in ('en', 'es', 'zh', 'hi') and isinstance(req['words'], list)
            and len(req['words']) <= 64 and all(isinstance(w, str) for w in req['words'])):
        return {'ok': True, 'result': [bool(lens.screened(w, req['lang'])) for w in req['words']]}
    if op == 'points' and set(req) == {'op', 'en', 'zh'} and isinstance(req['en'], str) and isinstance(req['zh'], str):
        import demo3d
        try:
            return {'ok': True, 'result': demo3d.points(req['en'], req['zh'])}
        except demo3d.Demo3DError as exc:
            return {'ok': False, 'code': exc.code}
    if (op == 'points' and req.get('pair') in ('es', 'hi') and set(req) == {'op', 'pair', 'en', req['pair']}
            and isinstance(req['en'], str) and isinstance(req[req['pair']], str)):     # 4es, hi
        import demo3d
        try:
            fn = demo3d.points_es if req['pair'] == 'es' else demo3d.points_hi
            return {'ok': True, 'result': fn(req['en'], req[req['pair']])}
        except demo3d.Demo3DError as exc:
            return {'ok': False, 'code': exc.code}
    if op == 'layout3d' and set(req) == {'op', 'pair'} and req['pair'] in ('es', 'hi'):
        import demo3d
        try:
            return {'ok': True, 'result': demo3d.layout_info_es() if req['pair'] == 'es' else demo3d.layout_info_hi()}
        except demo3d.Demo3DError as exc:
            return {'ok': False, 'code': exc.code}
    if op == 'layout3d' and set(req) == {'op'}:
        import demo3d
        try:
            return {'ok': True, 'result': demo3d.layout_info()}
        except demo3d.Demo3DError as exc:
            return {'ok': False, 'code': exc.code}
    if op == 'warm' and set(req) == {'op'}:
        for lang in ('en', 'zh'):
            lens._load(lang)
        segment('\u4e2d\u6587')
        try:
            import demo3d
            demo3d.points('river', '\u6cb3')       # validate the pinned 3D inputs and warm the layout (fail closed)
        except Exception as exc:
            print('3d layout unavailable: ' + type(exc).__name__, file=sys.stderr)
        return {'ok': True, 'result': 'warm'}
    return {'ok': False, 'code': 'invalid_input'}


def serve(stdin, stdout):
    real_stdout = stdout
    sys.stdout = sys.stderr          # keep stray prints (jieba, gensim) off the protocol stream
    import demo_segment
    import static_lens
    for line in stdin:
        if len(line) > MAX_LINE:
            reply = {'ok': False, 'code': 'too_long'}
        else:
            try:
                reply = _handle(json.loads(line), demo_segment.segment, static_lens)
            except ValueError:
                reply = {'ok': False, 'code': 'invalid_input'}
            except Exception as exc:  # never echo the message: it could hold request text
                reply = {'ok': False, 'code': 'internal', 'type': type(exc).__name__}
        real_stdout.write(json.dumps(reply, ensure_ascii=True, allow_nan=False) + '\n')
        real_stdout.flush()


if __name__ == '__main__':
    import logging
    logging.disable(logging.INFO)    # jieba logs at DEBUG/INFO; nothing here may log request text
    serve(sys.stdin, sys.stdout)

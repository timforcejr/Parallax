"""Drift Lens curated EN/ES examples (NLPctx env, CPU): author-written, machine-assisted, not native-verified.

Mirrors the nine zh categories (same English sentences). Writes demo/site/examples/es-NN-<name>.json with the
demo_explain result (pair es: no swaps, no percentile, highlights unvalidated). Deterministic; no network.

    PYTHONPATH=src <NLPctx python> src/demo_examples_es.py [--check]   # --check: recompute and compare, write nothing
"""
import argparse
import json
import sys

from paths import REPO_ROOT

OUT = REPO_ROOT / 'demo/site/examples'
# (id, name, en, es, intended)
PAIRS = [
    ('es-01-negation', 'negation', 'The lantern is lit tonight.', 'La linterna no está encendida esta noche.', 'no'),
    ('es-02-entity', 'entity', 'Mira sent the parcel to Jonah.', 'Mira envió el paquete a Elena.', 'Elena'),
    ('es-03-near-synonym', 'near-synonym', 'The narrow path winds through the garden.', 'El sendero angosto serpentea por el jardín.', 'angosto'),
    ('es-04-literal', 'literal', 'The old clock is sleeping on the shelf.', 'El viejo reloj está durmiendo en el estante.', 'durmiendo'),
    ('es-05-paraphrase', 'paraphrase', 'The old clock is sleeping on the shelf.', 'El viejo reloj del estante ya se paró.', 'paró'),
    ('es-06-faithful', 'faithful', 'A small bird landed beside the window.', 'Un pajarito se posó junto a la ventana.', 'pajarito'),
    ('es-07-negation-two', 'negation-two', 'The baker opened the shop early.', 'El panadero no abrió la tienda temprano.', 'no'),
    ('es-08-entity-two', 'entity-two', 'The red boat passed the bridge.', 'El barco azul pasó bajo el puente.', 'azul'),
    ('es-09-near-synonym-miss', 'near-synonym-miss', 'The narrow path curves through the garden.', 'El sendero se curva por el jardín.', 'sendero'),
]


def build(entry):
    import demo_explain as d
    ex_id, name, en, es, intended = entry
    segs = d.segment(es, 'es')
    assert intended in segs, ex_id
    result = d.explain(en, segs, zh_raw=es, pair='es')
    return {'pair': 'es', 'name': name, 'en': en, 'es': es, 'intended': intended, 'segments': segs, 'result': result,
            'provenance': 'author-written, machine-assisted, not native-verified; built by src/demo_examples_es.py'}


def encode(obj):
    return json.dumps(obj, ensure_ascii=True, sort_keys=True, allow_nan=False) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args(argv)
    bad = []
    for entry in PAIRS:
        path = OUT / (entry[0] + '.json')
        text = encode(build(entry))
        if a.check:
            old = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None
            new = json.loads(text)
            if old is None or {k: v for k, v in old.items() if k != 'result'} != {k: v for k, v in new.items() if k != 'result'} \
                    or abs(old['result']['score']['cosine'] - new['result']['score']['cosine']) > 1e-5:
                bad.append(entry[0])
        else:
            path.write_text(text, encoding='utf-8')
    print(json.dumps({'examples': len(PAIRS), 'mismatch': bad}))
    return int(bool(bad))


if __name__ == '__main__':
    sys.exit(main())

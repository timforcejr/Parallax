"""-- Chinese corpus preprocessing: NFKC -> OpenCC t2s -> jieba -> tokenizer.

Same CLI/manifest contract as `preprocess.py` (which stays untouched: the frozen
HI gate pins its sha256), but only `--lang zh` is accepted. The conversion runs
through preprocess's `--normalizer` hook (`preprocess_zh:normalize`), and the
cleaning/tokenizer/stats code is reused by import. The manifest gains `zh_tools`
(OpenCC config, package, opencc and jieba versions).

Known limitation: OpenCC t2s here is character-level, so some traditional forms
are left unconverted, e.g. 睡著 (stays 著, not 着). Documented, not fixed.

    python -u src/preprocess_zh.py --format wiki --lang zh \
        --input data/raw/wiki/zh/zhwiki-...-pages-articles.xml.bz2 \
        --output data/clean/zhwiki.txt
"""
from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess as _pp  # noqa: E402

OPENCC_CONFIG = "t2s"
_CONV = None


def zh_tool_versions(config: str = OPENCC_CONFIG) -> dict:
    from importlib import metadata
    import jieba
    return {"opencc_config": config,
            "opencc_package": "opencc-python-reimplemented",
            "opencc_version": metadata.version("opencc-python-reimplemented"),
            "jieba_version": jieba.__version__}


def make_segmenter(config: str = OPENCC_CONFIG):
    """text -> space-joined simplified words. Raises now on an unusable config."""
    import jieba
    import opencc
    jieba.setLogLevel(60)
    conv = opencc.OpenCC(config)
    conv.convert("测")
    return lambda text: " ".join(jieba.lcut(conv.convert(unicodedata.normalize("NFKC", text))))


def normalize(text: str) -> str:
    """Normalizer hook for preprocess: NFKC, OpenCC, jieba (lazy, per process)."""
    global _CONV
    if _CONV is None:
        _CONV = make_segmenter(OPENCC_CONFIG)
    return _CONV(text)


def run(args) -> dict:
    global OPENCC_CONFIG, _CONV
    if args.lang != "zh":
        raise SystemExit(f"FATAL: preprocess_zh accepts only --lang zh, got {args.lang!r}")
    if args.normalizer:
        raise SystemExit("FATAL: preprocess_zh sets its own normalizer; drop --normalizer")
    try:   # fail closed before any output is written
        _CONV = make_segmenter(args.opencc_config)
        tools = zh_tool_versions(args.opencc_config)
    except Exception as e:
        raise SystemExit(f"FATAL: zh mode needs opencc+jieba and a valid "
                         f"--opencc-config ({args.opencc_config!r}): {e!r}")
    OPENCC_CONFIG = args.opencc_config
    args.normalizer = "preprocess_zh:normalize"
    stats = _pp.run(args)
    out = Path(args.output)
    if not out.is_absolute():
        out = _pp.REPO_ROOT / out
    stats_path = out.with_suffix(".stats.json") if out.suffix else Path(str(out) + ".stats.json")
    stats["zh_tools"] = tools
    stats["generated_by"] = "src/preprocess_zh.py via src/preprocess.py"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def build_parser():
    p = _pp.build_parser()
    p.set_defaults(lang="zh")
    p.add_argument("--opencc-config", default=OPENCC_CONFIG, choices=("t2s",),
                   help="OpenCC config; only t2s is supported (the --normalizer "
                        "hook re-imports this module and always applies t2s)")
    return p


if __name__ == "__main__":
    run(build_parser().parse_args())

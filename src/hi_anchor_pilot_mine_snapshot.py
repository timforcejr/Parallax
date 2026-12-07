"""Bounded Hindi/English contextual anchor pilot.

The English reference is frozen XLM-R; the Hindi encoder is a separate,
fully trainable MuRIL. Bible links mined with XLM-R are pseudo-labels, not
human translation judgments. Commands write only the pilot namespace.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from paths import REPO_ROOT

TAG = "hi_anchor_pilot_20261024"
RAW = REPO_ROOT / "data/raw/hi_anchor_v1pilot"
DATA = REPO_ROOT / "data/bible" / TAG
MODEL = REPO_ROOT / "models" / TAG
EVAL = REPO_ROOT / "outputs/eval" / f"{TAG}.csv"
HF_MANIFEST = REPO_ROOT / "models/hf/manifest.json"
SEED = 241024
TRAIN_N, DEV_N, TEST_N = 512, 64, 64
EN_WORD = re.compile(r"[A-Za-z]+(?:[’'][A-Za-z]+)?")
HI_WORD = re.compile(r"[\u0904-\u0939\u093c-\u094f\u0958-\u0961\u0970-\u097f]+")
VERSE = re.compile(r"^([A-Z0-9]{3}) (\d+):(\d+) (.*)$")
EN_STOP = set("a an and are as at be been but by for from had has have he her him his i in is it its of on or our she that the their them there these they this to was were what when which who will with you your".split())
HI_STOP = set("और का की के को है हैं था थी थे में से पर यह वह जो भी ने तथा एक इस उस लिए तो ही नहीं अपने अपनी अपने उनको उनको".split())


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def model_spec(model_id: str) -> dict:
    record = next(m for m in read_json(HF_MANIFEST)["models"] if m["id"] == model_id)
    local = REPO_ROOT / "models/hf/cache/hub" / ("models--" + model_id.replace("/", "--")) / "snapshots" / record["revision"]
    if not local.is_dir() or not (local / "config.json").exists():
        raise FileNotFoundError(f"Missing pinned offline model: {local}")
    return {"id": model_id, "revision": record["revision"], "licence": record["licence"], "path": str(local.relative_to(REPO_ROOT)), "config_sha256": sha(local / "config.json")}


def parse_vpl(archive: Path, member: str) -> tuple[dict, dict]:
    rows = {}
    duplicate = []
    malformed = []
    with zipfile.ZipFile(archive) as z:
        for n, raw in enumerate(z.read(member).decode("utf-8-sig").splitlines(), 1):
            m = VERSE.match(raw)
            if not m:
                malformed.append(n)
                continue
            book, chapter, verse, txt = m.groups()
            key = f"{book} {int(chapter)}:{int(verse)}"
            txt = unicodedata.normalize("NFC", txt.strip())
            if key in rows:
                duplicate.append(key)
            else:
                rows[key] = txt
    if duplicate or malformed:
        raise ValueError(f"{archive.name}: duplicate keys {duplicate[:5]}, malformed lines {malformed[:5]}")
    return rows, {"rows": len(rows), "duplicates": len(duplicate), "malformed": len(malformed), "empty": sum(not x for x in rows.values())}


def corpus() -> None:
    if (DATA / "splits.json").exists():
        raise FileExistsError("Frozen split exists; use its existing manifest")
    en_archive, hi_archive = RAW / "eng-web_vpl.zip", RAW / "hin2017_vpl.zip"
    en, en_stats = parse_vpl(en_archive, "eng-web_vpl.txt")
    hi, hi_stats = parse_vpl(hi_archive, "hin2017_vpl.txt")
    common = [k for k in en.keys() & hi.keys() if en[k] and hi[k]]
    # Identical bilingual strings would leak across verse splits.
    seen, eligible = set(), []
    for key in sorted(common, key=lambda k: digest([SEED, k])):
        signature = digest([en[key], hi[key]])
        if signature not in seen:
            eligible.append(key)
            seen.add(signature)
    if len(eligible) < TRAIN_N + DEV_N + TEST_N:
        raise ValueError(f"Only {len(eligible)} unique common nonempty verses")
    selected = eligible[: TRAIN_N + DEV_N + TEST_N]
    splits = {"train": selected[:TRAIN_N], "dev": selected[TRAIN_N:TRAIN_N + DEV_N], "test": selected[TRAIN_N + DEV_N:]}
    assert all(set(splits[a]).isdisjoint(splits[b]) for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")))
    records = {k: {"en": en[k], "hi": hi[k]} for k in selected}
    write_json(DATA / "verses.json", records)
    write_json(DATA / "splits.json", {"seed": SEED, "algorithm": "sort SHA256 JSON([seed, canonical book chapter:verse]); unique bilingual text; first 512/64/64", "keys": splits, "hashes": {s: digest(v) for s, v in splits.items()}})
    write_json(DATA / "source_manifest.json", {
        "source": "eBible.org VPL+SQL downloads, exact common book/chapter/verse keys; text NFC and outer whitespace stripped",
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "hindi": {"edition": "Indian Revised Version Hindi 2019 (hin2017)", "copyright": "© 2017, 2018, 2019 Bridge Connectivity Solutions", "licence": "CC BY-SA 4.0", "attribution": "Bridge Connectivity Solutions; https://ebible.org/hin2017/copyright.htm", "url": "https://ebible.org/Scriptures/hin2017_vpl.zip", "archive_sha256": sha(hi_archive), **hi_stats},
        "english": {"edition": "World English Bible Classic (eng-web), 2020 stable text with later corrections", "licence": "public domain", "url": "https://ebible.org/Scriptures/eng-web_vpl.zip", "archive_sha256": sha(en_archive), **en_stats},
        "common_nonempty": len(common), "unique_bilingual_text": len(eligible), "selected": len(selected),
        "verses_sha256": sha(DATA / "verses.json"), "splits_sha256": sha(DATA / "splits.json"),
        "edition_deviation": "Uses licensed IRV Hindi 2019 and WEB Classic, not the uncertain Wordproject-derived R6 demonstration fixture. This is a parallel translated Bible, not Hindi-original literature.",
    })
    print(json.dumps({"common_nonempty": len(common), "selected": len(selected), "source_sha": sha(DATA / "source_manifest.json"), "split_sha": sha(DATA / "splits.json")}))


def words(text: str, lang: str) -> list[dict]:
    pattern = EN_WORD if lang == "en" else HI_WORD
    return [{"word": m.group(), "start": m.start(), "end": m.end()} for m in pattern.finditer(text)]


def en_lemma(word: str) -> str:
    w = word.lower().replace("’", "'")
    # Conservative surface normalisation; ambiguous irregular forms remain distinct.
    if len(w) > 5 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def pair_id(en: str, hi: str) -> str:
    return en_lemma(en) + "\t" + hi


def content(en: str, hi: str) -> bool:
    e = en_lemma(en)
    return len(e) >= 3 and len(hi) >= 2 and e not in EN_STOP and hi not in HI_STOP


def mine(max_verses: int | None = None) -> None:
    """Mine independent bidirectional SimAlign intersection pseudo-links on CPU."""
    import torch
    from simalign import SentenceAligner

    if max_verses is None and (DATA / "anchors.json").exists():
        raise FileExistsError("Frozen anchors exist; do not remine into this namespace")
    torch.set_num_threads(2)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    spec = model_spec("xlm-roberta-base")
    aligner = SentenceAligner(model=str(REPO_ROOT / spec["path"]), token_type="bpe", matching_methods="a", device="cpu", layer=8)
    verses, split = read_json(DATA / "verses.json"), read_json(DATA / "splits.json")["keys"]
    all_keys = [(s, k) for s in ("train", "dev", "test") for k in split[s]]
    if max_verses is not None:
        all_keys = all_keys[:max_verses]
    links, failures = [], []
    t0 = time.monotonic()
    for s, key in all_keys:
        ew, hw = words(verses[key]["en"], "en"), words(verses[key]["hi"], "hi")
        if not ew or not hw:
            continue
        try:
            ix = aligner.get_word_aligns([x["word"] for x in hw], [x["word"] for x in ew])["inter"]
        except Exception as exc:
            failures.append([key, str(exc)])
            continue
        for hi_i, en_i in ix:
            if hi_i >= len(hw) or en_i >= len(ew):
                raise ValueError("Aligner link beyond token bounds")
            h, e = hw[hi_i], ew[en_i]
            if content(e["word"], h["word"]):
                links.append({"split": s, "verse": key, "pair": pair_id(e["word"], h["word"]), "en": e, "hi": h})
    if max_verses is not None:
        print(json.dumps({"probe_verses": len(all_keys), "links": len(links), "failures": failures[:3], "seconds": round(time.monotonic() - t0, 2)}))
        return
    if failures:
        raise ValueError(f"Aligner failures (no silent missing labels): {failures[:5]}")
    # Eligibility uses training counts only. The lexical holdout is assigned by
    # a fixed pair hash independently of any model score or eval observation.
    train_counts = collections.defaultdict(set)
    ambiguity = collections.defaultdict(set)
    for link in links:
        if link["split"] == "train":
            train_counts[link["pair"]].add(link["verse"])
            ambiguity[link["pair"].split("\t")[0]].add(link["hi"]["word"])
    def eligible(support):
        return {p for p, vs in train_counts.items() if len(vs) >= support and len(ambiguity[p.split("\t")[0]]) <= 3}
    chosen, support = eligible(5), 5
    if len(chosen) < 32:
        chosen, support = eligible(3), 3
    if len(chosen) < 16:
        raise ValueError(f"No viable pilot: {len(chosen)} pair types at fallback support 3")
    lexical = {p for p in set(train_counts) | {x["pair"] for x in links} if int(hashlib.sha256((str(SEED) + p).encode()).hexdigest(), 16) % 5 == 0}
    train_pairs = chosen - lexical
    if len(train_pairs) < 16:
        raise ValueError(f"No viable pilot after lexical holdout: {len(train_pairs)} train types")
    # A fixed, small audit sample is visible before training; it is not gold.
    train_links = [x for x in links if x["split"] == "train" and x["pair"] in train_pairs]
    dev_links = [x for x in links if x["split"] == "dev"]
    test_links = [x for x in links if x["split"] == "test"]
    audit = sorted(train_links, key=lambda x: digest([SEED, x["verse"], x["pair"]]))[:30]
    candidates = {}
    for name, pool in (("dev_verse", [x for x in dev_links if x["pair"] not in lexical]), ("test_verse", [x for x in test_links if x["pair"] not in lexical]), ("test_lexical", [x for x in test_links if x["pair"] in lexical])):
        unique, used_en, used_hi = {}, set(), set()
        for x in sorted(pool, key=lambda r: digest([SEED, r["verse"], r["pair"]])):
            en_key, hi_key = x["pair"].split("\t", 1)
            if en_key not in used_en and hi_key not in used_hi:
                unique[x["pair"]] = x
                used_en.add(en_key)
                used_hi.add(hi_key)
        candidates[name] = list(unique.values())[:64]
    if min(len(candidates["test_verse"]), len(candidates["test_lexical"])) < 2:
        raise ValueError("Held-out candidate pool too small")
    # Limit training to one positive per verse, with distinct pair identities per
    # batch handled in the trainer. This bounds a full pass to <=512 verses.
    by_verse = {}
    for x in sorted(train_links, key=lambda r: digest([SEED, r["verse"], r["pair"]])):
        by_verse.setdefault(x["verse"], x)
    train_rows = list(by_verse.values())
    if len(train_rows) < 16:
        raise ValueError(f"Only {len(train_rows)} train verses contain eligible links")
    record = {"schema": 1, "source": "SimAlign bidirectional argmax intersection, XLM-R layer 8; bilingual XLM-R aligner shares teacher family and can bias pseudo-label readout", "aligner": spec, "support": support, "ambiguity_cap": 3, "english_lemma": "conservative lowercase suffix heuristic", "seed": SEED, "split_sha256": sha(DATA / "splits.json"), "verses_sha256": sha(DATA / "verses.json"), "link_counts": dict(collections.Counter(x["split"] for x in links)), "train_pair_types": len(train_pairs), "train_verses": len(train_rows), "lexical_holdout_pair_types": len(lexical), "train_rows": train_rows, "candidates": candidates, "audit_30": audit, "candidate_hashes": {k: digest([x["verse"] + ":" + x["pair"] for x in v]) for k, v in candidates.items()}, "lexical_holdout_hash": digest(sorted(lexical)), "elapsed_s": round(time.monotonic() - t0, 2)}
    write_json(DATA / "anchors.json", record)
    print(json.dumps({"support": support, "train_types": len(train_pairs), "train_verses": len(train_rows), "pools": {k: len(v) for k, v in candidates.items()}, "anchor_sha": sha(DATA / "anchors.json")}))


def load_models(device):
    import torch
    from transformers import AutoModel, AutoTokenizer
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    teacher_spec, student_spec = model_spec("xlm-roberta-base"), model_spec("google/muril-base-cased")
    teacher_path, student_path = REPO_ROOT / teacher_spec["path"], REPO_ROOT / student_spec["path"]
    teacher = AutoModel.from_pretrained(teacher_path, local_files_only=True).to(device).eval()
    student = AutoModel.from_pretrained(student_path, local_files_only=True).to(device)
    teacher_tok = AutoTokenizer.from_pretrained(teacher_path, local_files_only=True, use_fast=True)
    student_tok = AutoTokenizer.from_pretrained(student_path, local_files_only=True, use_fast=True)
    if not teacher_tok.is_fast or not student_tok.is_fast:
        raise ValueError("Fast offset tokenizer required for verified word pooling")
    if teacher.config.hidden_size != 768 or student.config.hidden_size != 768:
        raise ValueError("Fixed 768-dimensional teacher/student contract not met")
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, teacher_tok, student, student_tok, teacher_spec, student_spec


def encode_rows(model, tokenizer, rows, verses, side, device, grad=False):
    import torch
    import torch.nn.functional as F
    vectors, verse_vectors = [], []
    for start in range(0, len(rows), 8):
        part = rows[start:start + 8]
        token = tokenizer([verses[row["verse"]][side] for row in part], padding=True,
                          return_offsets_mapping=True, truncation=True, max_length=192,
                          return_tensors="pt")
        offsets = token.pop("offset_mapping").tolist()
        token = {k: v.to(device) for k, v in token.items()}
        with torch.set_grad_enabled(grad):
            hidden = model(**token).last_hidden_state
            for j, row in enumerate(part):
                span = row[side]
                idx = [i for i, (a, b) in enumerate(offsets[j])
                       if b > a and a < span["end"] and b > span["start"]]
                if not idx:
                    raise ValueError(f"No subwords for {side} {row['verse']} {span}")
                real = [i for i, (a, b) in enumerate(offsets[j]) if b > a]
                vectors.append(F.normalize(hidden[j, idx].mean(0), dim=0))
                verse_vectors.append(F.normalize(hidden[j, real].mean(0), dim=0))
    if not vectors:
        raise ValueError("No valid pairs")
    return torch.stack(vectors), torch.stack(verse_vectors)


def symmetric_loss(student, teacher, pair_ids, temp=0.07):
    """Equal positive weight per distinct pair identity in both directions."""
    import torch
    import torch.nn.functional as F
    if len(set(pair_ids)) != len(pair_ids) or len(pair_ids) < 2:
        raise ValueError("Batch needs at least two distinct pair identities")
    logits = student @ teacher.T / temp
    labels = torch.arange(len(pair_ids), device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def metrics(student, teacher, student_verse, teacher_verse) -> dict:
    import torch
    import torch.nn.functional as F
    n = len(student)
    if n < 2:
        raise ValueError("Candidate pool must have >=2 distinct pairs")
    sims = student @ teacher.T
    positive = sims.diag()
    wrong = sims.masked_fill(torch.eye(n, dtype=torch.bool, device=sims.device), float("-inf"))
    hard = wrong.max(dim=1).values
    vs = student_verse @ teacher_verse.T
    v_wrong = vs.masked_fill(torch.eye(n, dtype=torch.bool, device=sims.device), float("-inf"))
    centered = student - student.mean(0, keepdim=True)
    singular = torch.linalg.svdvals(centered.float())
    eig = singular.square().clamp_min(0)
    prob = eig / eig.sum().clamp_min(1e-12)
    rank = torch.exp(-(prob * prob.clamp_min(1e-12).log()).sum())
    offdiag = sims[~torch.eye(n, dtype=torch.bool, device=sims.device)]
    out = {"n": n, "chance_at_1": 1/n, "retrieval_at_1": (sims.argmax(1) == torch.arange(n, device=sims.device)).float().mean().item(), "positive_minus_hardnegative_cosine": (positive - hard).mean().item(), "matched_minus_mismatched_verse_cosine": (vs.diag() - v_wrong.max(1).values).mean().item(), "offdiag_cosine_mean": offdiag.mean().item(), "vector_component_variance": centered.var(dim=0, unbiased=False).mean().item(), "effective_rank": rank.item()}
    if not all(math.isfinite(v) for v in out.values()):
        raise FloatingPointError("Nonfinite evaluation metric")
    return out


def git_state():
    import subprocess
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip())
    return head, dirty


def run(args):
    import resource
    import torch
    torch.set_num_threads(2)
    random.seed(SEED)
    torch.manual_seed(SEED)
    if args.command == "train" and not torch.cuda.is_available():
        raise RuntimeError("Real pilot requires a pinned CUDA device")
    device = torch.device("cuda" if args.command == "train" else "cpu")
    verses, split, anchors = read_json(DATA / "verses.json"), read_json(DATA / "splits.json"), read_json(DATA / "anchors.json")
    if anchors["split_sha256"] != sha(DATA / "splits.json") or anchors["verses_sha256"] != sha(DATA / "verses.json"):
        raise ValueError("Frozen data contract changed")
    rows = anchors["train_rows"][:2] if args.command == "probe" else anchors["train_rows"]
    teacher, ttok, student, stok, tspec, sspec = load_models(device)
    teacher_before = [p.detach().clone() for p in teacher.parameters()] if args.command == "probe" else [sha(REPO_ROOT / tspec["path"] / "config.json")]
    # Cache English occurrence targets before any optimizer step; no test text
    # participates in target construction or training centering.
    t0 = time.monotonic()
    student.train()
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-5)
    if args.command == "probe":
        chosen = rows
        if len({x["pair"] for x in chosen}) < 2:
            chosen = list({x["pair"]: x for x in anchors["train_rows"]}.values())[:2]
        with torch.no_grad():
            targets, _ = encode_rows(teacher, ttok, chosen, verses, "en", device)
        before = next(student.parameters()).detach().clone()
        sources, _ = encode_rows(student, stok, chosen, verses, "hi", device, grad=True)
        loss = symmetric_loss(sources, targets, [x["pair"] for x in chosen])
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite probe loss")
        loss.backward()
        optimizer.step()
        assert not torch.equal(before, next(student.parameters()).detach())
        assert all(torch.equal(a, b.detach()) for a, b in zip(teacher_before, teacher.parameters()))
        print(json.dumps({"probe_pairs": len(chosen), "loss": loss.item(), "student_changed": True, "teacher_unchanged": True, "seconds": round(time.monotonic()-t0, 2)}))
        return
    MODEL.mkdir(parents=True, exist_ok=True)
    teacher_targets = []
    with torch.no_grad():
        for row in rows:
            t, _ = encode_rows(teacher, ttok, [row], verses, "en", device)
            teacher_targets.append(t[0].cpu())
    targets = torch.stack(teacher_targets)
    torch.save({"vectors": targets, "pairs": [x["pair"] for x in rows], "verses": [x["verse"] for x in rows]}, MODEL / "teacher_targets.pt")
    target_hash = sha(MODEL / "teacher_targets.pt")
    write_json(MODEL / "teacher.json", {"model": tspec, "frozen": True, "english_only": True, "source_anchors_sha256": sha(DATA / "anchors.json"), "targets_sha256": target_hash, "preprocessing": "full verse; NFC source; max 192 subwords; mean overlapping word subwords; L2 normalize"})
    config = {"tag": TAG, "seed": SEED, "teacher": tspec, "student": sspec, "student_initialization": "full MuRIL warm start with its cached tokenizer; all backbone parameters trainable", "method_deviation": "English reference is multilingual XLM-R English-only, not monolingual RoBERTa; Hindi student is MuRIL warm start, not a new tokenizer/scratch model", "max_train_verses": TRAIN_N, "max_epochs": 1, "max_wall_s": 1800, "batch_pair_types": 8, "learning_rate": 1e-5, "temperature": 0.07, "split_sha256": sha(DATA / "splits.json"), "anchors_sha256": sha(DATA / "anchors.json"), "source_sha256": sha(DATA / "source_manifest.json"), "candidate_hashes": anchors["candidate_hashes"]}
    write_json(MODEL / "config.json", config)
    student.eval()
    baseline = {}
    with torch.no_grad():
        for pool, candidates in anchors["candidates"].items():
            e, ev = encode_rows(teacher, ttok, candidates, verses, "en", device)
            h, hv = encode_rows(student, stok, candidates, verses, "hi", device)
            baseline[pool] = metrics(h, e, hv, ev)
    student.train()
    loss_log, steps, tokens = [], 0, 0
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    batches, batch, identities = [], [], set()
    for i in order:
        p = rows[i]["pair"]
        if p in identities or len(batch) == 8:
            if len(batch) >= 2:
                batches.append(batch)
            batch, identities = [], set()
        batch.append(i)
        identities.add(p)
    if len(batch) >= 2:
        batches.append(batch)
    if not batches:
        raise ValueError("No valid distinct-identity batches")
    initial_weight = next(student.parameters()).detach().clone()
    for batch in batches:
        if time.monotonic() - t0 > 1750:
            print("Pilot stopped at wall guard before 1800 s", file=sys.stderr)
            break
        chosen = [rows[i] for i in batch]
        tgt = targets[batch].to(device)
        src, _ = encode_rows(student, stok, chosen, verses, "hi", device, grad=True)
        loss = symmetric_loss(src, tgt, [x["pair"] for x in chosen])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {steps}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        steps += 1
        tokens += sum(len(stok(verses[r["verse"]]["hi"], truncation=True, max_length=192)["input_ids"]) for r in chosen)
        loss_log.append({"step": steps, "loss": loss.item(), "pairs": len(chosen), "elapsed_s": round(time.monotonic()-t0, 2)})
        print(json.dumps(loss_log[-1]), flush=True)
    if steps == 0 or torch.equal(initial_weight, next(student.parameters()).detach()):
        raise ValueError("No student update")
    student.eval()
    after = {}
    with torch.no_grad():
        for pool, candidates in anchors["candidates"].items():
            e, ev = encode_rows(teacher, ttok, candidates, verses, "en", device)
            h, hv = encode_rows(student, stok, candidates, verses, "hi", device)
            after[pool] = metrics(h, e, hv, ev)
    checkpoint = MODEL / "student_checkpoint.pt"
    torch.save({"state_dict": student.cpu().state_dict(), "optimizer": optimizer.state_dict(), "steps": steps, "config_sha256": sha(MODEL / "config.json"), "anchors_sha256": sha(DATA / "anchors.json")}, checkpoint)
    assert sha(REPO_ROOT / tspec["path"] / "config.json") == teacher_before[0]
    elapsed = time.monotonic() - t0
    peak_vram = torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    write_json(MODEL / "student.json", {"model": sspec, "checkpoint_sha256": sha(checkpoint), "config_sha256": sha(MODEL / "config.json"), "full_backbone_updated": True, "teacher_config_unchanged": True, "steps": steps, "loss_log": loss_log, "elapsed_s": elapsed, "samples_per_s": sum(x["pairs"] for x in loss_log)/elapsed, "tokens_per_s": tokens/elapsed, "peak_vram_bytes": peak_vram, "peak_rss_bytes": peak_rss})
    EVAL.parent.mkdir(parents=True, exist_ok=True)
    with EVAL.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["phase", "pool", *next(iter(baseline.values())).keys()])
        writer.writeheader()
        for phase, values in (("baseline", baseline), ("trained", after)):
            for pool, result in values.items():
                writer.writerow({"phase": phase, "pool": pool, **result})
    head, dirty = git_state()
    import transformers
    import gensim
    try:
        import faiss
        faiss_version = faiss.__version__
    except ImportError:
        faiss_version = None
    write_json(EVAL.with_suffix(".provenance.json"), {"embeddings": [{"path": str(checkpoint.relative_to(REPO_ROOT)), "mtime": checkpoint.stat().st_mtime, "sha256": sha(checkpoint)}, {"path": tspec["path"], "mtime": (REPO_ROOT / tspec["path"] / "config.json").stat().st_mtime, "sha256": tspec["config_sha256"]}], "corpus": {"root": str(DATA.relative_to(REPO_ROOT)), "split": "verse and lexical-identity holdout", "split_sha256": sha(DATA / "splits.json"), "anchors_sha256": sha(DATA / "anchors.json"), "source_sha256": sha(DATA / "source_manifest.json"), "mtime": (DATA / "verses.json").stat().st_mtime}, "seed_dictionary_version": "SimAlign pseudo-links, support " + str(anchors["support"]), "git_hash": head, "git_dirty": dirty, "eval_script": "src/hi_anchor_pilot.py", "argv": sys.argv, "interpreter": sys.executable, "torch_version": torch.__version__, "transformers_version": transformers.__version__, "gensim_version": gensim.__version__, "faiss_version": faiss_version, "timestamp": datetime.now(timezone.utc).isoformat(), "extra": {"variant_tag": TAG, "candidate_hashes": anchors["candidate_hashes"], "pseudo_label_not_human_gold": True, "pretrained_bible_exposure_unknown": True}})
    print(json.dumps({"steps": steps, "elapsed_s": round(elapsed, 2), "checkpoint_sha256": sha(checkpoint), "eval_sha256": sha(EVAL), "peak_vram_bytes": peak_vram, "peak_rss_bytes": peak_rss}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("corpus")
    m = sub.add_parser("mine")
    m.add_argument("--max-verses", type=int, default=None, help="CPU-only no-write alignment probe")
    sub.add_parser("probe")
    sub.add_parser("train")
    args = p.parse_args()
    if args.command == "corpus":
        corpus()
    elif args.command == "mine":
        mine(args.max_verses)
    else:
        run(args)


if __name__ == "__main__":
    main()

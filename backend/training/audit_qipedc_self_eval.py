"""Closed-loop self-evaluation and confusable-pair separation audit for QIPEDC dictionary videos.

Feeds prepared 75-joint QIPEDC sequences into the motion gate and completed-gesture
template matcher. The audit starts after landmark extraction and ends at template selection.
The audit checks:
  1. Closed-loop template recognition (> 95% target across extracted QIPEDC videos).
  2. Practice mode (`compare_recording`) self-match rate (> 98% target).
  3. Clear pairwise separation on visually similar / confusable VSL actions (e.g., 'chào' vs 'tuân lệnh',
     'chúng tôi' 1-5 người, 'khả năng' vs 'kỹ năng', 'năn nỉ' vs 'cầu nguyện' vs 'vái lạy' vs 'xin lỗi',
     'mấy giờ?', 'em gái', 'chỉ') with zero per-sign hardcoded rules.

Usage:
    python -m backend.training.audit_qipedc_self_eval --scope all
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np

from backend.models import video_cache
from backend.models.lexicon import load_lexicon, motion_clip
from backend.training.build_qipedc_live_index import _existing_npy, select_entries
from backend.vision import qipedc_live, qipedc_practice
from backend.vision.word_scope import approved_live_word_ids

CONFUSABLE_GROUPS = [
    ("Chào vs Tuân lệnh", ["q-chao", "q-tuan-lenh", "q-chao-2"]),
    (
        "Đại từ Chúng tôi (1–5 người)",
        [
            "q-chung-toi-dai-tu",
            "q-chung-toi-2-nguoi-dai-tu",
            "q-chung-toi-3-nguoi-dai-tu",
            "q-chung-toi-4-nguoi-dai-tu",
            "q-chung-toi-5-nguoi-dai-tu",
        ],
    ),
    ("Khả năng vs Kỹ năng", ["q-kha-nang", "q-ky-nang"]),
    ("Chắp tay: Năn nỉ / Cầu nguyện / Vái lạy / Xin lỗi", ["q-nan-ni", "q-cau-nguyen", "q-vai-lay", "q-xin-loi"]),
    ("Hỏi giờ & Chỉ hướng & Gia đình", ["q-may-gio", "q-chi", "q-em-gai"]),
]


def evaluate_confusable_groups(by_id, vid_of):
    reports = []
    for title, group_ids in CONFUSABLE_GROUPS:
        avail = []
        for eid in group_ids:
            vid = vid_of.get(eid)
            npy = _existing_npy(vid) if vid else None
            if npy is not None and eid in by_id:
                avail.append((eid, by_id[eid]["word"], vid, npy))
        if len(avail) < 2:
            continue

        group_pass = 0
        rows = []
        for eid, word, vid, npy in avail:
            arr = np.load(npy, allow_pickle=False)
            trace = {}
            res = qipedc_live.match_live_words(arr, 1.0, [], vocab_scope="all", trace=trace)
            pred_id = res.get("entry_id") if res and res.get("status") == "word_matched" else None
            ok = pred_id == eid or (pred_id is not None and vid_of.get(pred_id) == vid)
            if ok:
                group_pass += 1
            cands = trace.get("top_candidates") or []
            top1_d = cands[0]["distance"] if cands else None
            # Find closest rival inside the confusable group
            rec = qipedc_live._variants(arr, 1.0)
            rival_best = None
            rival_word = None
            if rec is not None:
                for r_eid, r_word, r_vid, r_npy in avail:
                    if r_eid == eid or r_vid == vid:
                        continue
                    r_ref = qipedc_live._variants(np.load(r_npy, allow_pickle=False), 1.0, reference=True)
                    if r_ref is not None and r_ref[0].shape[2] == rec[0].shape[2]:
                        d = float(qipedc_live._variant_distances(rec, r_ref).min())
                        if rival_best is None or d < rival_best:
                            rival_best = d
                            rival_word = r_word
            rows.append({
                "entry_id": eid,
                "word": word,
                "video_id": vid,
                "predicted_id": pred_id,
                "predicted_word": by_id[pred_id]["word"] if pred_id in by_id else None,
                "matched": ok,
                "self_distance": top1_d,
                "closest_group_rival": rival_word,
                "rival_distance": round(rival_best, 4) if rival_best is not None else None,
                "margin_vs_group_rival": (
                    round(rival_best - (top1_d or 0.0), 4) if rival_best is not None else "different_hand_count"
                ),
            })
        reports.append({
            "group": title,
            "passed": group_pass,
            "total": len(avail),
            "accuracy_pct": round(100.0 * group_pass / len(avail), 2),
            "items": rows,
        })
    return reports


_allowed_ids = None


def _init_audit_worker():
    global _allowed_ids
    _allowed_ids = approved_live_word_ids(
        indexed_ids=qipedc_live.indexed_entry_ids(), builtin_ids=qipedc_live.BUILTIN_WORDS,
    )


def _eval_single_item(task):
    eid, vid, word, npy_str, vocab_mode, decode = task
    if decode:
        from backend.training.ingest_videos import extract_video_to_75_joints

        try:
            arr = extract_video_to_75_joints(
                Path(video_cache.cache_path("videos", vid)), target_len=None,
                active_window=motion_clip(vid), webcam_profile=True,
            )
        except (ValueError, RuntimeError, OSError) as exc:
            return eid, vid, word, False, "decode_failed", None, [], str(exc), False, None, None
    else:
        arr = np.load(npy_str, allow_pickle=False)
    prac = qipedc_practice.compare_recording(vid, arr, aspect_ratio=1.0)
    prac_matched = bool(prac.get("matched"))
    motion = qipedc_practice.analyze_live_words(arr, 1.0)
    if not motion["motion_detected"]:
        return eid, vid, word, prac_matched, "unmatched", None, [], motion["status"], False, prac.get("similarity"), None
    trace = {}
    res = qipedc_live.match_live_words(
        arr, 1.0, [], allowed_ids=_allowed_ids, vocab_scope=vocab_mode, trace=trace, completed=True,
    )
    st = res["status"] if res else "unmatched"
    pred = res.get("entry_id") if res and res.get("status") == "word_matched" else None
    top2 = [(c["entry_id"], c["distance"]) for c in (trace.get("top_candidates") or [])[:2]]
    verdict = trace.get("variants_reject_reason") or (st if res else trace.get("verdict", "unmatched"))
    return (eid, vid, word, prac_matched, st, pred, top2, verdict, bool(res and res.get("requires_user_confirmation")),
            prac.get("similarity"), res.get("similarity") if pred else None)


def run_audit(scope="all", output_json: Path | None = None, workers: int = 0, *, decode: bool = False, sample: int = 0):
    t0 = time.perf_counter()
    lex = load_lexicon()
    by_id = lex["by_id"]
    idx = qipedc_live._active_index()
    indexed_set = idx["id_set"] if idx is not None else frozenset()

    entries = select_entries(scope)
    vid_of = {eid: vid for eid, vid, _ in select_entries("all")}

    vid_to_eids = defaultdict(set)
    for eid, vid, _ in select_entries("all"):
        vid_to_eids[vid].add(eid)

    vocab_mode = "common" if scope == "common" else "all"
    tasks = []
    for eid, vid, word in entries:
        if eid not in indexed_set:
            continue
        npy = _existing_npy(vid)
        if npy is not None:
            tasks.append((eid, vid, word, str(npy), vocab_mode, decode))
    if 0 < sample < len(tasks):
        # Spread the sample through the ordered vocabulary independently of scores and labels.
        tasks = [tasks[i] for i in np.linspace(0, len(tasks) - 1, sample, dtype=int)]

    live_exact = 0
    live_video_equiv = 0
    manual_confirmation = 0
    practice_ok = 0
    status_breakdown = Counter()
    failure_breakdown = Counter()
    sample_mismatches = []
    below_target = []
    practice_at_target = live_at_target = 0

    if workers and workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_audit_worker) as pool:
            results = list(pool.map(_eval_single_item, tasks, chunksize=1 if decode else 16))
    else:
        _init_audit_worker()
        results = [_eval_single_item(t) for t in tasks]

    for eid, vid, word, prac_matched, st, pred, top2, verdict, needs_confirmation, practice_score, live_score in results:
        practice_pass = prac_matched and practice_score is not None and practice_score >= 0.95
        live_pass = pred in vid_to_eids[vid] and live_score is not None and live_score >= 0.95
        practice_at_target += int(practice_pass)
        live_at_target += int(live_pass)
        if not practice_pass or not live_pass:
            below_target.append({
                "entry_id": eid, "video_id": vid, "word": word, "practice_similarity": practice_score,
                "live_similarity": live_score, "predicted": pred, "live_status": st, "reason": verdict,
            })
        if prac_matched:
            practice_ok += 1
        status_breakdown[st] += 1
        manual_confirmation += int(needs_confirmation)

        if pred is not None:
            if pred == eid:
                live_exact += 1
            if pred in vid_to_eids[vid]:
                live_video_equiv += 1
                continue
            verdict = "wrong_word"

        failure_breakdown[verdict] += 1
        if len(sample_mismatches) < 20:
            if pred is not None:
                sample_mismatches.append({
                    "entry_id": eid,
                    "word": word,
                    "video_id": vid,
                    "status": verdict,
                    "predicted": pred,
                    "predicted_word": by_id.get(pred, {}).get("word"),
                })
            elif st == "ambiguous_word":
                sample_mismatches.append({
                    "entry_id": eid,
                    "word": word,
                    "video_id": vid,
                    "status": "ambiguous_word",
                    "top2": top2,
                })
            else:
                sample_mismatches.append({
                    "entry_id": eid,
                    "word": word,
                    "video_id": vid,
                    "status": verdict,
                })

    total = max(1, len(tasks))
    confusable_report = evaluate_confusable_groups(by_id, vid_of)
    elapsed = round(time.perf_counter() - t0, 2)

    summary = {
        "scope": scope,
        "indexed_total": len(indexed_set),
        "measurement_input": (
            "fresh decode of original MP4, native Holistic and dictionary active window" if decode
            else "cached 75-joint arrays, without browser tracking or segmentation"
        ),
        "evaluated_ids": [t[1] for t in tasks] if sample else None,
        "selected_entries": len(entries),
        "distinct_evaluated_video_ids": len({t[1] for t in tasks}),
        "practice_correct_at_95": practice_at_target,
        "live_correct_at_95": live_at_target,
        "below_95_or_incorrect": below_target,
        "evaluated_videos": len(tasks),
        "elapsed_sec": elapsed,
        "practice_self_match_count": practice_ok,
        "practice_self_match_pct": round(100.0 * practice_ok / total, 2),
        "live_exact_entry_count": live_exact,
        "live_exact_entry_pct": round(100.0 * live_exact / total, 2),
        "live_action_match_count": live_video_equiv,
        "live_action_match_pct": round(100.0 * live_video_equiv / total, 2),
        "live_manual_confirmation_count": manual_confirmation,
        "status_breakdown": dict(status_breakdown),
        "failure_breakdown": dict(failure_breakdown),
        "confusable_groups": confusable_report,
        "sample_mismatches": sample_mismatches,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["common", "all"], default="all")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) // 2)))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "diagnostics" / "qipedc_self_eval_report.json",
    )
    parser.add_argument("--decode-videos", action="store_true", help="Re-extract each query from its original MP4")
    parser.add_argument("--sample", type=int, default=0, help="Evaluate evenly spaced entries; 0 evaluates all")
    args = parser.parse_args()
    summary = run_audit(scope=args.scope, output_json=args.output, workers=args.workers, decode=args.decode_videos, sample=args.sample)
    print(
        f"[audit] Evaluated {summary['evaluated_videos']} videos (scope={args.scope}) in {summary['elapsed_sec']}s:\n"
        f"  - Practice self-match: {summary['practice_self_match_count']}/{summary['evaluated_videos']} "
        f"({summary['practice_self_match_pct']}%)\n"
        f"  - Open-vocab action match: {summary['live_action_match_count']}/{summary['evaluated_videos']} "
        f"({summary['live_action_match_pct']}%) [exact entry: {summary['live_exact_entry_pct']}%]\n"
        f"  - Template matches requiring manual confirmation: {summary['live_manual_confirmation_count']}\n"
        f"  - Status breakdown: {summary['status_breakdown']}\n"
        f"  - Failure breakdown: {summary['failure_breakdown']}",
        flush=True,
    )
    for grp in summary["confusable_groups"]:
        print(f"  - Group [{grp['group']}]: {grp['passed']}/{grp['total']} ({grp['accuracy_pct']}%)", flush=True)


if __name__ == "__main__":
    main()

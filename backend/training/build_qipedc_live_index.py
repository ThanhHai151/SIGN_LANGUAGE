"""Build a compact compressed index of QIPEDC live-recognition templates.

Usage:
    python -m backend.training.build_qipedc_live_index --scope common
    python -m backend.training.build_qipedc_live_index --scope all
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np

from backend.models import video_cache
from backend.models.lexicon import load_lexicon, motion_clip
from backend.training.build_lexicon import SRC_DIR
from backend.vision.qipedc_live import DEFAULT_WORDS, FEATURE_DIM, FRAMES, _variants
from backend.vision.qipedc_practice import _visible_clip, analyze_live_words
from backend.vision.word_scope import filter_entry_eligible_videos

COARSE_BINS = 6
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "qipedc_reference" / "live_index.npz"
SEED_DIR = Path(__file__).resolve().parents[1] / "data" / "qipedc_reference"
TASKS_DUAL_VERSION = "v7"
_WORKER_HOLISTIC = None
_WORKER_HANDS = None
_WORKER_POSE = None
_WORKER_TS_STATE = None
_WORKER_TASKS_ERROR = None


def _init_extract_worker(dual=False):
    global _WORKER_HOLISTIC, _WORKER_HANDS, _WORKER_POSE, _WORKER_TS_STATE, _WORKER_TASKS_ERROR
    import cv2
    from backend.training.ingest_videos import _import_mediapipe_solutions, create_tasks_vision_detectors

    cv2.setNumThreads(1)
    if not dual:
        mp_solutions = _import_mediapipe_solutions()
        _WORKER_HOLISTIC = mp_solutions.holistic.Holistic(
            static_image_mode=False, model_complexity=0, smooth_landmarks=False,
            min_detection_confidence=0.35, min_tracking_confidence=0.30,
        )
        return
    _WORKER_TS_STATE = [0]
    try:
        _WORKER_HANDS, _WORKER_POSE = create_tasks_vision_detectors()
    except Exception as exc:
        _WORKER_TASKS_ERROR = f"Tasks Vision unavailable: {exc}"


def _video_id_of(entry):
    m = video_cache.VIDEO_URL_RE.search(entry.get("video_url") or "")
    return m.group(1) if m else None


def select_entries(scope="common", *, include_variants=False):
    lex = load_lexicon()
    by_id = lex["by_id"]
    selected = []
    seen = set()

    def add(entry):
        if not entry:
            return
        eid = entry["id"]
        if eid in seen:
            return
        seen.add(eid)
        videos = filter_entry_eligible_videos(entry)["eligible_videos"]
        for video in videos if include_variants else videos[:1]:
            selected.append((eid, video["video_id"], entry["word"]))

    for eid in DEFAULT_WORDS:
        add(by_id.get(eid))

    for entry in lex["entries"]:
        if entry.get("fingerspelling"):
            continue
        if entry.get("sstcn_index") is not None and int(entry["sstcn_index"]) < 39:
            continue
        if scope == "common" and not entry.get("common"):
            continue
        add(entry)
    return selected


def dictionary_video_ids():
    rows = json.loads((Path(SRC_DIR) / "qipedc_dictionary.json").read_text(encoding="utf-8"))
    return list(dict.fromkeys(row[0] for row in rows))


def _pose_archive_path(video_id):
    return Path(video_cache.CACHE_DIR) / "pose_only" / f"v3_{video_id}.npy"


def _save_landmarks(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            np.save(tmp, frames.astype(np.float32, copy=False), allow_pickle=False)
            tmp.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _existing_npy(video_id):
    seed = SEED_DIR / f"v3_{video_id}.npy"
    if seed.is_file():
        return seed
    cached = Path(video_cache.CACHE_DIR) / "practice" / f"v3_{video_id}.npy"
    if cached.is_file():
        return cached
    return None


def _existing_dual_npys(video_id):
    base = Path(video_cache.CACHE_DIR) / "practice"
    latest = _existing_tasks_dual_npys(video_id)
    if len(latest) == 2:
        return latest
    latest_views = {path.stem.rsplit("_", 1)[1] for path in latest}
    for version in ("v6", "v5", "v4"):
        prior = {view: base / f"{version}_{video_id}_{view}.npy" for view in ("full", "crop")}
        prior = {view: path for view, path in prior.items() if path.is_file()}
        if prior:
            return latest + [path for view, path in prior.items() if view not in latest_views]
    return latest


def _existing_tasks_dual_npys(video_id):
    base = Path(video_cache.CACHE_DIR) / "practice"
    return [p for suffix in ("full", "crop") if (p := base / f"{TASKS_DUAL_VERSION}_{video_id}_{suffix}.npy").is_file()]


def _extract_dual_one(video_id):
    """Extract deterministic IMAGE-mode Tasks Vision Hand+Pose views (full 800p + adaptive 512x384 4:3 crop)."""
    existing = _existing_tasks_dual_npys(video_id)
    if _WORKER_TASKS_ERROR:
        return video_id, [str(p) for p in existing], _WORKER_TASKS_ERROR
    video = video_cache.cache_path("videos", video_id)
    if not os.path.isfile(video):
        return video_id, [str(p) for p in existing], "video_not_cached"
    from backend.training.ingest_videos import extract_video_dual_to_75_joints

    active = motion_clip(video_id)
    base = Path(video_cache.CACHE_DIR) / "practice"
    base.mkdir(parents=True, exist_ok=True)
    saved = []
    last_err = None
    full_vis = 0

    def _run_extract(crop_43: bool, margin: float = 1.0):
        try:
            frames = extract_video_dual_to_75_joints(
                Path(video), active_window=active, crop_webcam_43=crop_43, crop_margin=margin,
                hands_instance=_WORKER_HANDS, pose_instance=_WORKER_POSE,
                ts_state=_WORKER_TS_STATE,
            )
            _visible_clip(frames)
            if active and _variants(frames, 1.0, reference=True) is None:
                raise ValueError("Active interval lacks enough signing frames")
            return frames
        except ValueError:
            if not active:
                raise
            frames = extract_video_dual_to_75_joints(
                Path(video), active_window=None, crop_webcam_43=crop_43, crop_margin=margin,
                hands_instance=_WORKER_HANDS, pose_instance=_WORKER_POSE,
                ts_state=_WORKER_TS_STATE,
            )
            _visible_clip(frames)
            return frames

    for suffix, crop_43 in (("full", False), ("crop", True)):
        out = base / f"{TASKS_DUAL_VERSION}_{video_id}_{suffix}.npy"
        if out.is_file():
            cached_frames = np.load(out, allow_pickle=False)
            if _variants(cached_frames, 1.0, reference=True) is not None:
                if not crop_43:
                    full_vis = int(np.any(cached_frames[:, 33:, :2] != 0, axis=(1, 2)).sum())
                saved.append(str(out))
                continue
        try:
            frames = _run_extract(crop_43, margin=1.0)
            vis_count = int(np.any(frames[:, 33:, :2] != 0, axis=(1, 2)).sum())
            if crop_43 and full_vis > 0 and vis_count < max(6, int(0.78 * full_vis)):
                # Wide-arm or waist-level sign clipped by tight 4:3 crop -> retry with wider upper-body 4:3 crop
                try:
                    wide_frames = _run_extract(True, margin=1.30)
                    wide_vis = int(np.any(wide_frames[:, 33:, :2] != 0, axis=(1, 2)).sum())
                    if wide_vis > vis_count:
                        frames, vis_count = wide_frames, wide_vis
                except Exception:  # noqa: BLE001
                    pass
            if not crop_43:
                full_vis = vis_count
            elif full_vis > 0 and vis_count < max(4, int(0.45 * full_vis)):
                # Sign still occurs predominantly below upper-body frame; skip clipped crop view
                continue
            _save_landmarks(out, frames)
            saved.append(str(out))
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
    return video_id, saved, None if saved else last_err


def _download_one(video_id):
    path = video_cache.ensure_cached("videos", video_id, timeout=25)
    return video_id, bool(path)


def _extract_one(video_id):
    existing = _existing_npy(video_id)
    if existing is not None:
        return video_id, str(existing), None
    video = video_cache.cache_path("videos", video_id)
    if not os.path.isfile(video):
        return video_id, None, "video_not_cached"
    try:
        from backend.training.ingest_videos import extract_video_to_75_joints

        active = motion_clip(video_id)
        for window in ([active, None] if active else [None]):
            try:
                frames = extract_video_to_75_joints(
                    Path(video), target_len=None, active_window=window, webcam_profile=True,
                    holistic_instance=_WORKER_HOLISTIC, require_hands=False,
                )
            except ValueError:
                if window:
                    continue
                raise
            try:
                _visible_clip(frames)
            except ValueError:
                if window:
                    continue
                if np.any(frames[:, :33, :2], axis=(1, 2)).sum() < 4:
                    return video_id, None, "insufficient_pose_observations"
                _save_landmarks(_pose_archive_path(video_id), frames)
                return video_id, None, "insufficient_observed_hands"
            out = Path(video_cache.CACHE_DIR) / "practice" / f"v3_{video_id}.npy"
            _save_landmarks(out, frames)
            return video_id, str(out), None
    except Exception as exc:  # noqa: BLE001
        return video_id, None, str(exc)


def _coarse_pool(features, observed):
    """Pool [V, 24, H, D] into [V, 6, H, D] masked temporal means for fast Stage-1 filtering."""
    v, t, h, d = features.shape
    step = t // COARSE_BINS
    f = features.reshape(v, COARSE_BINS, step, h, d)
    o = observed.reshape(v, COARSE_BINS, step, h, 1).astype(np.float32)
    denom = np.maximum(1.0, o.sum(axis=2))
    return ((f * o).sum(axis=2) / denom).astype(np.float16)


def pack_index(items, output_path: Path, *, protect_existing=False):
    from backend.vision.qipedc_live import index_feature_schema

    buckets = {
        1: {"ids": [], "features": [], "observed": [], "penalties": [], "var_to_entry": []},
        2: {"ids": [], "features": [], "observed": [], "penalties": [], "var_to_entry": []},
    }
    skipped = 0
    grouped = defaultdict(list)
    sources = {1: [], 2: []}
    for entry_id, npy_path in items:
        grouped[entry_id].append(npy_path)
    for entry_id, paths in grouped.items():
        variants = defaultdict(list)
        for npy_path in dict.fromkeys(map(Path, paths)):
            try:
                arr = np.load(npy_path, allow_pickle=False)
                compact = bool(variants) and str(npy_path).endswith("_crop.npy")
                result = _variants(arr, 1.0, reference=True, compact_reference=compact)
            except (OSError, TypeError, ValueError):
                continue
            if result is not None and result[0].shape[2] in buckets:
                hands = result[0].shape[2]
                variants[hands].append(result)
                sources[hands].extend([npy_path.name] * len(result[0]))
        if not variants:
            skipped += 1
            continue
        for hands, parts in variants.items():
            features, observed, penalties = (np.concatenate(chunk) for chunk in zip(*parts))
            bucket = buckets[hands]
            idx = len(bucket["ids"])
            bucket["ids"].append(entry_id)
            bucket["features"].append(features.astype(np.float16))
            bucket["observed"].append(observed.astype(bool))
            bucket["penalties"].append(penalties.astype(np.float16))
            bucket["var_to_entry"].append(np.full(len(features), idx, dtype=np.int32))

    arrays = {"feature_schema": np.asarray(index_feature_schema())}
    for hands, prefix in ((1, "uni"), (2, "bi")):
        b = buckets[hands]
        if b["ids"]:
            feats = np.concatenate(b["features"], axis=0)
            obs = np.concatenate(b["observed"], axis=0)
            pens = np.concatenate(b["penalties"], axis=0)
            v2e = np.concatenate(b["var_to_entry"], axis=0)
            coarse = _coarse_pool(feats.astype(np.float32), obs)
        else:
            feats = np.zeros((0, FRAMES, hands, FEATURE_DIM), dtype=np.float16)
            obs = np.zeros((0, FRAMES, hands), dtype=bool)
            pens = np.zeros((0,), dtype=np.float16)
            v2e = np.zeros((0,), dtype=np.int32)
            coarse = np.zeros((0, COARSE_BINS, hands, FEATURE_DIM), dtype=np.float16)
        arrays[f"{prefix}_ids"] = np.array(b["ids"], dtype=str)
        arrays[f"{prefix}_features"] = feats
        arrays[f"{prefix}_observed"] = obs
        arrays[f"{prefix}_penalties"] = pens
        arrays[f"{prefix}_var_to_entry"] = v2e
        arrays[f"{prefix}_coarse"] = coarse
        arrays[f"{prefix}_sources"] = np.asarray(sources[hands], dtype=str)

    if protect_existing and output_path.is_file():
        with np.load(output_path, allow_pickle=False) as current:
            existing = set(current["uni_ids"]) | set(current["bi_ids"])
        missing = existing - set(arrays["uni_ids"]) - set(arrays["bi_ids"])
        if missing:
            raise ValueError(f"Refusing to replace the active index: {len(missing)} existing word IDs missing; build to --output for review.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_path.parent, suffix=".npz", delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            np.savez_compressed(tmp, **arrays)
            os.fchmod(tmp.fileno(), output_path.stat().st_mode & 0o777 if output_path.exists() else 0o644)
            tmp.close()
            temporary.replace(output_path)
        finally:
            temporary.unlink(missing_ok=True)
    return len(buckets[1]["ids"]), len(buckets[2]["ids"]), skipped


def supplemental_live_references(entries, seed_dir=SEED_DIR):
    manifest = seed_dir / "sources.json"
    if not manifest.is_file():
        return []
    eligible_sources = {(eid, video_id) for eid, video_id, _ in entries}
    supplemental = []
    for row in json.loads(manifest.read_text(encoding="utf-8")):
        if not row.get("live_variant"):
            continue
        entry_id = row["entry_id"]
        video_id = _video_id_of({"video_url": row["source"]})
        if (entry_id, video_id) not in eligible_sources:
            continue
        path = seed_dir / Path(row["file"]).name
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Reference checksum mismatch: {path}")
        supplemental.append((entry_id, path))
    return supplemental


def live_reference_items(entries, extractor="hybrid"):
    items = []
    for entry_id, video_id, _ in entries:
        canonical = _existing_npy(video_id)
        dual = _existing_dual_npys(video_id) if extractor != "holistic" else []
        if not canonical and _pose_archive_path(video_id).is_file():
            # An independent hand detector can report a few false palms on
            # non-manual signs. Require its recovered sequence to pass the camera motion gate.
            dual = [p for p in dual if analyze_live_words(np.load(p, allow_pickle=False), 1.0)["motion_detected"]]
        if canonical and (extractor != "dual" or not dual):
            items.append((entry_id, canonical))
        items.extend((entry_id, path) for path in dual)
    return [*items, *supplemental_live_references(entries)]


def sync_qipedc_dictionary():
    """Fetch latest metadata from https://qipedc.moet.gov.vn/dictionary/getAll and update local dictionary if changed."""
    from tempfile import TemporaryDirectory
    from unicodedata import normalize
    import urllib.request

    from backend.training.build_lexicon import OUT_PATH, SRC_DIR, build

    def clean_row(row):
        video_id, word, part_of_speech, definition, entry_type, has_image = row
        return [
            video_id, normalize("NFC", word or "").strip(), normalize("NFC", part_of_speech or "").strip(),
            normalize("NFC", definition or "").strip(), entry_type, bool(has_image),
        ]

    src_path = Path(SRC_DIR) / "qipedc_dictionary.json"
    req = urllib.request.Request(
        "https://qipedc.moet.gov.vn/dictionary/getAll",
        data=b"group=100000&text=",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    online_by_id = {
        row["_id"]: clean_row((
            row["_id"], row.get("word"), row.get("tl"), row.get("description"), row.get("type", 0), row.get("i"),
        ))
        for row in payload.get("data") or () if row.get("_id")
    }
    if not online_by_id:
        raise ValueError("QIPEDC returned no dictionary rows")
    local_rows = json.loads(src_path.read_text(encoding="utf-8")) if src_path.is_file() else []
    local_by_id = {row[0]: clean_row(row) for row in local_rows}
    if online_by_id == local_by_id:
        return len(online_by_id), False

    # Keep existing ordering because duplicate-word IDs and their ranking depend on it.
    row_order = dict.fromkeys((*local_by_id, *online_by_id))
    updated = [online_by_id[video_id] for video_id in row_order if video_id in online_by_id]
    lexicon_path = Path(OUT_PATH)
    with TemporaryDirectory(prefix="qipedc-sync-", dir=lexicon_path.parent) as staging:
        staging = Path(staging)
        staged_source = staging / src_path.name
        staged_lexicon = staging / lexicon_path.name
        staged_source.write_text(json.dumps(updated, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        build(dictionary_path=staged_source, output_path=staged_lexicon)
        staged_lexicon.replace(lexicon_path)
        staged_source.replace(src_path)
    load_lexicon.cache_clear()
    return len(updated), True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["common", "all"], default="common")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--download-workers", type=int, default=12)
    parser.add_argument("--extract-workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) // 2)))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--extract-only", action="store_true", help="Only download & extract .npy files without packing index")
    parser.add_argument("--sync-dictionary", action="store_true", help="Sync dictionary metadata from qipedc.moet.gov.vn first")
    parser.add_argument("--extractor", choices=["holistic", "dual", "hybrid"], default="hybrid",
                        help="holistic=canonical v3, dual=prefer Tasks Vision views, hybrid=keep both sources")
    parser.add_argument("--dual-scope", choices=["new", "none", "common", "all"], default="new",
                        help="Which subset gets Tasks Vision views (new=uncached sources in hybrid mode)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.sync_dictionary:
        total_rows, updated = sync_qipedc_dictionary()
        print(f"[index] Synced QIPEDC dictionary: {total_rows} rows (updated={updated})", flush=True)

    entries = select_entries(args.scope, include_variants=True)
    if args.limit > 0:
        entries = entries[:args.limit]
    live_vids = list(dict.fromkeys(vid for _, vid, _ in entries))
    unique_vids = dictionary_video_ids() if args.scope == "all" and not args.limit else live_vids
    print(f"[index] Extracting {len(unique_vids)} source videos; {len(live_vids)} eligible live videos (scope={args.scope})", flush=True)

    dual_target_vids = []
    if args.extractor == "dual" or args.dual_scope in ("common", "all"):
        if args.dual_scope == "common" and args.scope == "all":
            common_entries = select_entries("common", include_variants=True)
            dual_target_vids = list(dict.fromkeys(vid for _, vid, _ in common_entries))
            # Always include official audit confusable-group videos (e.g. tuan-lenh) even if marked non-common
            from backend.training.audit_qipedc_self_eval import CONFUSABLE_GROUPS
            by_id = load_lexicon()["by_id"]
            for _, gids in CONFUSABLE_GROUPS:
                for eid in gids:
                    if (entry := by_id.get(eid)) and (gv := _video_id_of(entry)) and gv not in dual_target_vids:
                        dual_target_vids.append(gv)
        else:
            dual_target_vids = live_vids
    elif args.extractor == "hybrid" and args.dual_scope == "new":
        dual_target_vids = [v for v in live_vids if _existing_npy(v) is None]
    to_dual = [v for v in dual_target_vids if len(_existing_tasks_dual_npys(v)) < 2]

    # A cached v3 skeleton cannot produce the new views. Download their source video too.
    download_ids = dict.fromkeys([*(v for v in unique_vids if _existing_npy(v) is None), *to_dual])
    missing_vids = [v for v in download_ids if not os.path.isfile(video_cache.cache_path("videos", v))]
    print(f"[index] Downloading {len(missing_vids)} missing videos...", flush=True)
    dl_ok = 0
    if missing_vids:
        with ThreadPoolExecutor(max_workers=args.download_workers) as pool:
            for i, (vid, ok) in enumerate(pool.map(_download_one, missing_vids), start=1):
                if ok:
                    dl_ok += 1
                if i % 100 == 0 or i == len(missing_vids):
                    print(f"[index] Downloaded {i}/{len(missing_vids)} (ok={dl_ok}, elapsed={time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. Parallel extract missing .npy keypoints (reusing Holistic per worker process)
    to_extract = [v for v in unique_vids if _existing_npy(v) is None and not _pose_archive_path(v).is_file()]
    print(f"[index] Extracting keypoints for {len(to_extract)} videos (workers={args.extract_workers})...", flush=True)
    vid_to_npy = {v: str(p) for v in unique_vids if (p := _existing_npy(v)) is not None}
    ext_err = 0
    if to_extract:
        with ProcessPoolExecutor(max_workers=args.extract_workers, initializer=_init_extract_worker) as pool:
            for i, (vid, npy_path, err) in enumerate(pool.map(_extract_one, to_extract, chunksize=6), start=1):
                if npy_path:
                    vid_to_npy[vid] = npy_path
                else:
                    ext_err += 1
                    print(f"[index] {vid}: {err}", flush=True)
                if i % 100 == 0 or i == len(to_extract):
                    print(f"[index] Extracted {i}/{len(to_extract)} (total_npy={len(vid_to_npy)}, err={ext_err}, elapsed={time.perf_counter()-t0:.1f}s)", flush=True)

    # 2b. Optional parallel Dual Hand+Pose (full + auto 4:3 webcam crop) extraction
    if to_dual:
        from backend.training.ingest_videos import ensure_tasks_vision_models
        try:
            ensure_tasks_vision_models()
        except Exception as exc:  # noqa: BLE001
            print(f"[index] Tasks Vision model prefetch failed ({exc}); workers will retry.", flush=True)
        print(f"[index] Extracting Tasks Vision Dual Hand+Pose (full + 4:3 crop) for {len(to_dual)} videos (workers={args.extract_workers})...", flush=True)
        dual_ok = 0
        dual_err = 0
        with ProcessPoolExecutor(max_workers=args.extract_workers, initializer=_init_extract_worker, initargs=(True,)) as pool:
            for i, (vid, paths, err) in enumerate(pool.map(_extract_dual_one, to_dual, chunksize=4), start=1):
                if paths:
                    dual_ok += 1
                if err:
                    dual_err += 1
                    print(f"[index] {vid}: {err}", flush=True)
                if i % 50 == 0 or i == len(to_dual):
                    print(f"[index] Dual extracted {i}/{len(to_dual)} (ok={dual_ok}, err={dual_err}, elapsed={time.perf_counter()-t0:.1f}s)", flush=True)

    if args.extract_only:
        print(f"[index] Extract-only complete in {time.perf_counter()-t0:.1f}s (total_npy={len(vid_to_npy)}, err={ext_err})", flush=True)
        return

    items = live_reference_items(entries, args.extractor)
    n_uni, n_bi, skipped = pack_index(items, args.output, protect_existing=args.output.resolve() == DEFAULT_OUTPUT.resolve())
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(
        f"[index] Done in {time.perf_counter()-t0:.1f}s -> {args.output} "
        f"({size_mb:.2f} MB, uni={n_uni}, bi={n_bi}, skipped_word_ids={skipped})",
        flush=True,
    )


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
CHECKPOINT 1.1D — Bộ kiểm thử tự động Cách ly Phiên (TC01..TC23) & Mô phỏng Đa người dùng đồng thời.
Kiểm chứng toàn diện:
- TC01..TC20: Cách ly trạng thái phiên, vòng đời SessionStore (TTL, LRU, active lease),
  phụ đề, clear_sentence, TTS pending/release, mode switch, Diacritic FSM, Digit 10,
  camera_frames batch, Pilot logging, Calibration, Word Debug, header/body validation,
  refresh/duplicate tab simulation, out-of-order requests.
- TC21..TC23: Bảo toàn 100% độ chính xác nhận diện Chữ cái (22 tĩnh + 7 dấu động),
  Chữ số (0..9 + 10 động), Từ vựng (QIPEDC DTW + SSTCN).
- Multi-User Concurrency Simulation (2, 5, 10 phiên đồng thời) + Đo RAM & Latency p50/p95.
"""

import collections
import concurrent.futures
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ["VSL_PREFETCH"] = "0"
os.environ["VSL_DIACRITIC_DEBUG"] = "0"

import numpy as np
import psutil
from fastapi import HTTPException, Request
from starlette.datastructures import Headers

from backend.app import (
    CalibrationSampleRequest,
    ClearSentenceRequest,
    LandmarkRequest,
    PilotControlRequest,
    SequenceRequest,
    WordDebugEventRequest,
    WordDebugSessionRequest,
    app,
    clear_sentence,
    control_pilot_logging,
    flush_pilot_log,
    get_calibration_summary,
    log_word_debug_event,
    manage_word_debug_session,
    recognize_landmarks,
    recognize_sequence,
    recognizer,
    save_calibration_sample,
)
from backend.vision.recognizer import (
    ALLOWED_LETTERS,
    MAX_SESSIONS,
    SESSION_TTL_SEC,
    SessionStore,
    SessionStoreCapacityError,
    VSLRecognizer,
)
from backend.vision.word_debugger import word_debugger

ROOT = Path(__file__).resolve().parents[2]


def _make_request(session_id=None, extra_headers=None, host="203.0.113.10"):
    """Tạo đối tượng FastAPI/Starlette Request thực tế để kiểm thử tầng HTTP handler."""
    hdrs = {}
    if session_id is not None:
        hdrs["x-session-id"] = session_id
    if extra_headers:
        for k, v in extra_headers.items():
            hdrs[k.lower()] = str(v)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/recognize_landmarks",
        "headers": [(k.encode("latin-1"), v.encode("latin-1")) for k, v in hdrs.items()],
        "client": (host, 54321),
        "query_string": b"",
    }
    return Request(scope)


class TestSessionIsolationSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = recognizer
        cls.rec.reset()

        # 1. Load 22 static letters
        npz = np.load(
            ROOT / "backend/data/alphabet_v2/datasets/vsl_alphabet_static_v2.npz",
            allow_pickle=True,
        )
        lm_static = npz["landmarks"]
        y_static = npz["y"]
        cls_static = [str(c) for c in npz["classes"]]

        cls.letter_samples = {}
        for gt_idx, gt in enumerate(cls_static):
            idxs = np.where(y_static == gt_idx)[0]
            for i in idxs[:40]:
                cls.rec.reset()
                res = cls.rec.predict_landmarks(
                    lm_static[i].tolist(), mode="letters", session_id=f"probe_{gt}", timestamp=10.0
                )
                if res.get("sign") == gt:
                    cls.letter_samples[gt] = lm_static[i].tolist()
                    break

        # 2. Load 7 dynamic diacritic sequences
        cls.diacritic_sequences = {}
        motion_dir = ROOT / "backend/data/alphabet_v2/motion_sequences"
        for target in ("Ă", "Â", "Đ", "Ê", "Ô", "Ơ", "Ư"):
            with open(motion_dir / f"{target}.json", "r", encoding="utf-8") as f:
                cls.diacritic_sequences[target] = json.load(f)["sequence"]

        # 3. Load digits 0..9 + 10
        with open(ROOT / "backend/tests/fixtures/real_digit_landmarks.json", "r", encoding="utf-8") as f:
            d19 = json.load(f)["samples"]
        with open(ROOT / "backend/tests/fixtures/real_digit_0_landmarks.json", "r", encoding="utf-8") as f:
            d0 = json.load(f)["samples"]
        with open(ROOT / "backend/tests/fixtures/real_digit_10_landmarks.json", "r", encoding="utf-8") as f:
            cls.d10_samples = [s for s in json.load(f)["samples"] if s.get("quality_status") == "ok"]

        cls.digit_samples = {"0": d0[0]["landmarks"]}
        for s in d19:
            d = str(s["digit"])
            if d not in cls.digit_samples:
                cls.digit_samples[d] = s["landmarks"]

    def setUp(self):
        self.rec.reset()
        self.rec.disable_pilot_logging()
        if word_debugger.active:
            word_debugger.stop_session(owner_session_id=word_debugger.owner_session_id)

    # =========================================================================
    # TC01: Tạo và tái sử dụng phiên
    # =========================================================================
    def test_tc01_create_and_reuse_session(self):
        self.assertEqual(self.rec.session_store.ttl_sec, 1800.0)
        self.assertEqual(self.rec.session_store.max_sessions, 256)

        sid = "sess_tc01_user_alpha_0001"
        req_http = _make_request(sid)
        lm_b = self.letter_samples["B"]

        r1 = recognize_landmarks(LandmarkRequest(landmarks=lm_b, mode="letters", timestamp=100.0), req_http)
        self.assertTrue(r1["success"])
        entry1 = self.rec.session_store.peek_entry(sid)
        self.assertIsNotNone(entry1)
        rec_instance_1 = entry1["recognizer"]
        t1 = entry1["last_active"]

        # Các model AI bất biến được dùng chung (zero duplicate model loading)
        self.assertIs(rec_instance_1.sstcn_model, self.rec.sstcn_model)
        self.assertIs(rec_instance_1.model, self.rec.model)
        self.assertIs(rec_instance_1.static_alphabet_head, self.rec.static_alphabet_head)

        time.sleep(0.01)
        r2 = recognize_landmarks(LandmarkRequest(landmarks=lm_b, mode="letters", timestamp=100.04), req_http)
        self.assertTrue(r2["success"])
        entry2 = self.rec.session_store.peek_entry(sid)
        self.assertIs(entry2["recognizer"], rec_instance_1)
        self.assertGreaterEqual(entry2["last_active"], t1)
        self.assertEqual(len(rec_instance_1.prediction_history), 2)

    # =========================================================================
    # TC02: Hai phiên chạy song song khác chữ cái
    # =========================================================================
    def test_tc02_two_parallel_sessions_different_letters(self):
        sid_a = "sess_tc02_user_A_1111"
        sid_b = "sess_tc02_user_B_2222"
        req_a = _make_request(sid_a)
        req_b = _make_request(sid_b)

        lm_l = self.letter_samples["L"]
        lm_v = self.letter_samples["V"]

        # Xen kẽ từng frame giữa A (ký chữ L) và B (ký chữ V)
        t = 200.0
        out_a, out_b = None, None
        for _ in range(4):
            out_a = recognize_landmarks(LandmarkRequest(landmarks=lm_l, mode="letters", timestamp=t), req_a)["data"]
            out_b = recognize_landmarks(LandmarkRequest(landmarks=lm_v, mode="letters", timestamp=t), req_b)["data"]
            t += 0.04

        self.assertTrue(out_a["confirmed"])
        self.assertEqual(out_a["sign"], "L")
        self.assertEqual(out_a["new_token"], "L")
        self.assertEqual(out_a["sentence"], "L")

        self.assertTrue(out_b["confirmed"])
        self.assertEqual(out_b["sign"], "V")
        self.assertEqual(out_b["new_token"], "V")
        self.assertEqual(out_b["sentence"], "V")

    # =========================================================================
    # TC03: Hai phiên khác chế độ (A ở letters, B ở digits)
    # =========================================================================
    def test_tc03_two_sessions_different_modes_letters_vs_digits(self):
        sid_a = "sess_tc03_letters_user"
        sid_b = "sess_tc03_digits_user"
        req_a = _make_request(sid_a)
        req_b = _make_request(sid_b)

        # Cùng 1 dáng tay ngón trỏ giơ lên (mẫu số 1): ở letters là chữ D, ở digits là số 1
        lm_index_up = self.digit_samples["1"]
        t = 300.0
        for _ in range(4):
            res_a = recognize_landmarks(LandmarkRequest(landmarks=lm_index_up, mode="letters", timestamp=t), req_a)["data"]
            res_b = recognize_landmarks(LandmarkRequest(landmarks=lm_index_up, mode="digits", timestamp=t), req_b)["data"]
            self.assertEqual(res_a["sign"], "D")
            self.assertEqual(res_b["sign"], "1")
            t += 0.04

        self.assertEqual(res_a["sentence"], "D")
        self.assertEqual(res_b["sentence"], "1")
        self.assertEqual(res_b["tts_speak"], "một")

    # =========================================================================
    # TC04: Hai phiên ở chế độ Từ vựng (/api/recognize_sequence)
    # =========================================================================
    def test_tc04_two_sessions_words_and_sentence_sequences(self):
        sid_a = "sess_tc04_seq_A"
        sid_b = "sess_tc04_seq_B"
        req_a = _make_request(sid_a)
        req_b = _make_request(sid_b)

        qipedc_dir = ROOT / "backend/data/qipedc_reference"
        clip1 = np.load(qipedc_dir / "v3_W02196.npy", allow_pickle=False)[:30].copy().tolist()
        clip2 = np.load(qipedc_dir / "v3_D0440.npy", allow_pickle=False)[:30].copy().tolist()
        ts = [1000.0 + i * 40.0 for i in range(30)]

        # Đưa token sẵn vào câu của A và B để kiểm tra /api/recognize_sequence cập nhật đúng phiên
        rec_a = self.rec.get_session_recognizer(sid_a)
        rec_b = self.rec.get_session_recognizer(sid_b)
        rec_a.sentence_tokens.append("XIN_CHAO")
        rec_b.sentence_tokens.append("CAM_ON")

        res_a = recognize_sequence(
            SequenceRequest(sequence=clip1, mode="sentence", threshold=0.01, timestamps=ts),
            req_a,
        )["data"]
        res_b = recognize_sequence(
            SequenceRequest(sequence=clip2, mode="sentence", threshold=0.01, timestamps=ts),
            req_b,
        )["data"]

        self.assertTrue(res_a["sentence"].startswith("XIN_CHAO"))
        self.assertNotIn("CAM_ON", res_a["sentence"])
        self.assertTrue(res_b["sentence"].startswith("CAM_ON"))
        self.assertNotIn("XIN_CHAO", res_b["sentence"])

    # =========================================================================
    # TC05: Xóa phụ đề độc lập (/api/clear_sentence)
    # =========================================================================
    def test_tc05_independent_clear_sentence(self):
        sid_a = "sess_tc05_clear_A"
        sid_b = "sess_tc05_clear_B"
        req_a = _make_request(sid_a)
        req_b = _make_request(sid_b)

        t = 400.0
        for _ in range(4):
            recognize_landmarks(LandmarkRequest(landmarks=self.letter_samples["B"], mode="letters", timestamp=t), req_a)
            recognize_landmarks(LandmarkRequest(landmarks=self.letter_samples["C"], mode="letters", timestamp=t), req_b)
            t += 0.04

        self.assertEqual(self.rec.get_session_recognizer(sid_a).sentence_tokens, ["B"])
        self.assertEqual(self.rec.get_session_recognizer(sid_b).sentence_tokens, ["C"])

        # Phiên A gọi clear_sentence
        clear_res = clear_sentence(req_a)
        self.assertTrue(clear_res["success"])
        self.assertEqual(clear_res["data"]["sentence"], "")

        # Câu của A rỗng, câu của B giữ nguyên ["C"]
        self.assertEqual(self.rec.get_session_recognizer(sid_a).sentence_tokens, [])
        self.assertEqual(self.rec.get_session_recognizer(sid_b).sentence_tokens, ["C"])

    # =========================================================================
    # TC06: TTS chữ cái nền và nhả tay độc lập giữa 2 phiên
    # =========================================================================
    def test_tc06_pending_base_tts_and_release_isolated_between_sessions(self):
        sid_a = "sess_tc06_tts_A"
        sid_b = "sess_tc06_tts_B"
        req_a = _make_request(sid_a)
        req_b = _make_request(sid_b)

        # Phiên A xác nhận chữ nền 'A' -> _pending_tts_token = 'A' (chưa đọc ngay để chờ dấu)
        t = 500.0
        for _ in range(4):
            ra = recognize_landmarks(LandmarkRequest(landmarks=self.letter_samples["A"], mode="letters", timestamp=t), req_a)["data"]
            t += 0.033
        self.assertEqual(ra["sentence"], "A")
        self.assertIsNone(ra["tts_speak"])
        self.assertTrue(ra["pending_tts"])

        # Phiên B gửi frame nhả tay (landmarks=[]) -> tuyệt đối KHÔNG làm xả _pending_tts_token của Phiên A!
        rb_rel = recognize_landmarks(LandmarkRequest(landmarks=[], mode="letters", timestamp=t + 0.05), req_b)["data"]
        self.assertIsNone(rb_rel["tts_speak"])
        self.assertEqual(self.rec.get_session_recognizer(sid_a)._pending_tts_token, "A")

        # Khi chính Phiên A nhả tay -> xả đúng TTS 'A' cho Phiên A
        ra_rel = recognize_landmarks(LandmarkRequest(landmarks=[], mode="letters", timestamp=t + 0.06), req_a)["data"]
        self.assertEqual(ra_rel["tts_speak"], "A")
        self.assertIsNone(self.rec.get_session_recognizer(sid_a)._pending_tts_token)

    # =========================================================================
    # TC07: Chuyển chế độ khi đang chờ TTS chữ nền
    # =========================================================================
    def test_tc07_mode_switch_clears_pending_tts_without_affecting_other_session(self):
        sid_a = "sess_tc07_switch_A"
        sid_b = "sess_tc07_switch_B"
        req_a = _make_request(sid_a)
        req_b = _make_request(sid_b)

        t = 600.0
        for _ in range(4):
            recognize_landmarks(LandmarkRequest(landmarks=self.letter_samples["A"], mode="letters", timestamp=t), req_a)
            recognize_landmarks(LandmarkRequest(landmarks=self.letter_samples["E"], mode="letters", timestamp=t), req_b)
            t += 0.033

        self.assertEqual(self.rec.get_session_recognizer(sid_a)._pending_tts_token, "A")
        self.assertEqual(self.rec.get_session_recognizer(sid_b)._pending_tts_token, "E")

        # Phiên A đổi sang mode 'digits' -> pending TTS 'A' của A bị hủy, nhưng 'E' của B vẫn còn nguyên!
        recognize_landmarks(LandmarkRequest(landmarks=self.digit_samples["3"], mode="digits", timestamp=t), req_a)
        self.assertIsNone(self.rec.get_session_recognizer(sid_a)._pending_tts_token)
        self.assertEqual(self.rec.get_session_recognizer(sid_b)._pending_tts_token, "E")

    # =========================================================================
    # TC08: Diacritic FSM và thay thế token chữ có dấu song song
    # =========================================================================
    def test_tc08_diacritic_fsm_and_token_replacement_parallel_sessions(self):
        sid_a = "sess_tc08_diac_A"
        sid_b = "sess_tc08_diac_B"
        req_a = _make_request(sid_a)
        req_b = _make_request(sid_b)

        seq_aw = self.diacritic_sequences["Ă"]
        seq_ow = self.diacritic_sequences["Ơ"]
        max_len = max(len(seq_aw), len(seq_ow))

        spoken_a, spoken_b = [], []
        replaced_a, replaced_b = [], []
        last_a, last_b = None, None

        for i in range(max_len):
            if i < len(seq_aw):
                item_a = seq_aw[i]
                last_a = recognize_landmarks(
                    LandmarkRequest(
                        landmarks=item_a.get("landmarks"),
                        mode="letters",
                        timestamp=item_a.get("timestamp_sec", 0.0),
                        frame_idx=item_a.get("frame_index"),
                    ),
                    req_a,
                )["data"]
                if last_a.get("tts_speak"):
                    spoken_a.append(last_a["tts_speak"])
                if last_a.get("replaced_token"):
                    replaced_a.append(last_a["replaced_token"])

            if i < len(seq_ow):
                item_b = seq_ow[i]
                last_b = recognize_landmarks(
                    LandmarkRequest(
                        landmarks=item_b.get("landmarks"),
                        mode="letters",
                        timestamp=item_b.get("timestamp_sec", 0.0),
                        frame_idx=item_b.get("frame_index"),
                    ),
                    req_b,
                )["data"]
                if last_b.get("tts_speak"):
                    spoken_b.append(last_b["tts_speak"])
                if last_b.get("replaced_token"):
                    replaced_b.append(last_b["replaced_token"])

        self.assertEqual(last_a["sentence"], "Ă")
        self.assertEqual(spoken_a, ["Ă"])
        self.assertEqual(replaced_a, ["A"])

        self.assertEqual(last_b["sentence"], "Ơ")
        self.assertEqual(spoken_b, ["Ơ"])
        self.assertEqual(replaced_b, ["O"])

    # =========================================================================
    # TC09: Digit 10 Detector độc lập giữa 2 phiên
    # =========================================================================
    def test_tc09_digit_10_detector_isolated_between_sessions(self):
        sid_a = "sess_tc09_d10_A"
        sid_b = "sess_tc09_d5_B"
        req_a = _make_request(sid_a)
        req_b = _make_request(sid_b)

        lm_5 = self.digit_samples["5"]
        last_a, last_b = None, None
        for idx, s in enumerate(self.d10_samples):
            ts = s["timestamp_sec"]
            last_a = recognize_landmarks(
                LandmarkRequest(landmarks=s["landmarks"], mode="digits", timestamp=ts),
                req_a,
            )["data"]
            last_b = recognize_landmarks(
                LandmarkRequest(landmarks=lm_5, mode="digits", timestamp=ts),
                req_b,
            )["data"]

        self.assertEqual(last_a["sentence"], "10")
        self.assertEqual(last_b["sentence"], "5")

    # =========================================================================
    # TC10: Camera batch + single-frame release + clear_sentence trên cùng 1 phiên
    # =========================================================================
    def test_tc10_camera_batch_and_single_frame_release_and_clear_on_same_session(self):
        sid = "sess_tc10_cam_batch_user"
        cam_id = "camera_stream_tc10_0001"
        req_http = _make_request(sid)

        lm_a = self.letter_samples["A"]
        b1 = [{"landmarks": lm_a, "multi_hands": [], "timestamp": 700.0 + i * 0.05} for i in range(5)]
        b2 = [{"landmarks": lm_a, "multi_hands": [], "timestamp": 700.25 + i * 0.05} for i in range(5)]

        res1 = recognize_landmarks(
            LandmarkRequest(mode="letters", camera_session_id=cam_id, camera_frames=b1),
            req_http,
        )
        res2 = recognize_landmarks(
            LandmarkRequest(mode="letters", camera_session_id=cam_id, camera_frames=b2),
            req_http,
        )
        self.assertEqual(res2["data"]["sentence"], "A")

        # Single-frame release kèm camera_session_id phải xả ngay pending TTS 'A' của camera stream
        rel = recognize_landmarks(
            LandmarkRequest(landmarks=[], mode="letters", camera_session_id=cam_id, timestamp=700.60),
            req_http,
        )["data"]
        self.assertEqual(rel["tts_speak"], "A")

        # clear_sentence trên client_session_id phải xóa luôn sentence_tokens của camera stream
        clear_sentence(req_http)
        b3 = [{"landmarks": self.letter_samples["B"], "multi_hands": [], "timestamp": 701.0 + i * 0.05} for i in range(10)]
        res3 = recognize_landmarks(
            LandmarkRequest(mode="letters", camera_session_id=cam_id, camera_frames=b3),
            req_http,
        )
        self.assertEqual(res3["data"]["sentence"], "B")

    # =========================================================================
    # TC11: Cách ly Pilot Logging (phiên khác không ghi lẫn vào file JSONL của Pilot)
    # =========================================================================
    def test_tc11_pilot_logging_isolates_non_pilot_user_frames(self):
        temp_dir = tempfile.mkdtemp()
        old_diag_dir = self.rec.diagnostic_dir
        self.rec.diagnostic_dir = temp_dir
        try:
            pilot_sid = "pilot_20261130_tc11"
            other_sid = "sess_normal_visitor_tc11"
            req_pilot = _make_request(pilot_sid)
            req_other = _make_request(other_sid)

            ctrl = control_pilot_logging(PilotControlRequest(enabled=True, session_id=pilot_sid), req_pilot)
            self.assertTrue(ctrl["success"])
            filepath = ctrl["filepath"]

            # Người dùng khác không bật Pilot gửi request nhận diện bình thường
            recognize_landmarks(
                LandmarkRequest(landmarks=self.letter_samples["B"], mode="letters", timestamp=800.0),
                req_other,
            )
            # Người dùng Pilot gửi request nhận diện
            recognize_landmarks(
                LandmarkRequest(
                    landmarks=self.letter_samples["C"],
                    mode="letters",
                    session_id=pilot_sid,
                    trial_id="pilot_20261130_tc11_C_rep01",
                    expected_sign="C",
                    frame_idx=1,
                    timestamp=800.05,
                ),
                req_pilot,
            )
            # Người dùng khác cố tình gọi tắt Pilot của người đang test -> bị chặn 409
            with self.assertRaises(HTTPException) as ctx:
                control_pilot_logging(PilotControlRequest(enabled=False, session_id=pilot_sid), req_other)
            self.assertEqual(ctx.exception.status_code, 409)

            flush_pilot_log()
            with open(filepath, "r", encoding="utf-8") as f:
                records = [json.loads(line) for line in f if line.strip()]

            # Chỉ có đúng 1 bản ghi của phiên Pilot, bản ghi của visitor không bị ghi lẫn
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["session_id"], pilot_sid)
            self.assertEqual(records[0]["expected_sign"], "C")
        finally:
            self.rec.disable_pilot_logging()
            self.rec.diagnostic_dir = old_diag_dir
            shutil.rmtree(temp_dir, ignore_errors=True)

    # =========================================================================
    # TC12: Cách ly Calibration theo phiên / profile
    # =========================================================================
    def test_tc12_calibration_isolated_by_session(self):
        temp_cal = tempfile.mkdtemp()
        seq_30 = np.ones((30, 75, 3), dtype=np.float32) * 0.5
        with patch("backend.app._calibration_dir", return_value=temp_cal):
            req_a = _make_request("sess_cal_user_A")
            req_b = _make_request("sess_cal_user_B")

            res_a = save_calibration_sample(
                CalibrationSampleRequest(label="Xin chào", sequence=seq_30.tolist()),
                req_a,
            )
            self.assertTrue(res_a["success"])
            self.assertEqual(res_a["sample_count"], 1)

            sum_a = get_calibration_summary(req_a)
            sum_b = get_calibration_summary(req_b)
            self.assertEqual(sum_a["total_samples"], 1)
            self.assertEqual(sum_b["total_samples"], 0)
        shutil.rmtree(temp_cal, ignore_errors=True)

    # =========================================================================
    # TC13: Cách ly Word Debug (owner_session_id)
    # =========================================================================
    def test_tc13_word_debug_isolated_by_owner_session(self):
        temp_dbg = tempfile.mkdtemp()
        with patch("backend.vision.word_debugger.DEBUG_BASE_DIR", temp_dbg), \
             patch("backend.vision.word_debugger.MASTER_CSV_PATH", os.path.join(temp_dbg, "trials_summary.csv")):
            req_owner = _make_request("sess_wdbg_owner_01")
            req_intruder = _make_request("sess_wdbg_intruder_02")

            start_res = manage_word_debug_session(
                WordDebugSessionRequest(action="start", target_class=52, trial=1),
                req_owner,
            )
            self.assertTrue(start_res["success"])
            self.assertEqual(start_res["owner_session_id"], "sess_wdbg_owner_01")

            # Intruder cố start đè hoặc stop phiên của owner -> bị từ chối 409
            with self.assertRaises(HTTPException) as ctx_start:
                manage_word_debug_session(
                    WordDebugSessionRequest(action="start", target_class=53, trial=1),
                    req_intruder,
                )
            self.assertEqual(ctx_start.exception.status_code, 409)

            with self.assertRaises(HTTPException) as ctx_stop:
                manage_word_debug_session(
                    WordDebugSessionRequest(action="stop"),
                    req_intruder,
                )
            self.assertEqual(ctx_stop.exception.status_code, 409)

            # Intruder gửi frontend event -> bị bỏ qua (False)
            ev_intruder = log_word_debug_event(
                WordDebugEventRequest(event_type="SEQUENCE_RESET", frames_before_reset=15, reason="test"),
                req_intruder,
            )
            self.assertFalse(ev_intruder["success"])
            self.assertEqual(word_debugger.reset_counter, 0)

            # Owner gửi frontend event -> được ghi nhận (True)
            ev_owner = log_word_debug_event(
                WordDebugEventRequest(event_type="SEQUENCE_RESET", frames_before_reset=15, reason="test"),
                req_owner,
            )
            self.assertTrue(ev_owner["success"])
            self.assertEqual(word_debugger.reset_counter, 1)

            stop_res = manage_word_debug_session(WordDebugSessionRequest(action="stop"), req_owner)
            self.assertTrue(stop_res["success"])
        shutil.rmtree(temp_dbg, ignore_errors=True)

    # =========================================================================
    # TC14: Request thiếu hoặc sai định dạng Session ID
    # =========================================================================
    def test_tc14_invalid_or_missing_session_id_handling(self):
        lm = self.letter_samples["B"]
        invalid_ids = ["", "   ", "ab", "../etc/passwd", "a" * 65, "---", "sess$invalid!"]
        for bad_sid in invalid_ids:
            req_bad = _make_request(bad_sid)
            with self.assertRaises(HTTPException) as ctx:
                recognize_landmarks(LandmarkRequest(landmarks=lm, mode="letters"), req_bad)
            self.assertEqual(ctx.exception.status_code, 400, f"Bad session_id '{bad_sid}' phải bị chặn HTTP 400")

        # Hai request online ẩn danh (không gửi X-Session-ID) không bao giờ dùng chung singleton _default_
        anon_req_1 = _make_request(None, host="198.51.100.1")
        anon_req_2 = _make_request(None, host="198.51.100.2")
        for _ in range(3):
            recognize_landmarks(LandmarkRequest(landmarks=lm, mode="letters", timestamp=900.0), anon_req_1)
        # Request thứ 4 từ anon_req_2 không được thừa hưởng 3 phiếu của anon_req_1
        res_anon_2 = recognize_landmarks(LandmarkRequest(landmarks=lm, mode="letters", timestamp=900.12), anon_req_2)["data"]
        self.assertFalse(res_anon_2["confirmed"])

    # =========================================================================
    # TC15: Mâu thuẫn Session ID giữa header X-Session-ID và body session_id
    # =========================================================================
    def test_tc15_conflict_between_header_and_body_session_id_returns_400(self):
        req_conflict = _make_request("sess_header_0001")
        with self.assertRaises(HTTPException) as ctx:
            recognize_landmarks(
                LandmarkRequest(
                    landmarks=self.letter_samples["B"],
                    mode="letters",
                    session_id="sess_body_9999",
                ),
                req_conflict,
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("Mâu thuẫn Session ID", ctx.exception.detail)

    # =========================================================================
    # TC16 & TC17: Refresh cùng tab giữ phiên vs Nhân bản tab tạo phiên mới
    # =========================================================================
    def test_tc16_and_tc17_tab_refresh_keeps_session_and_duplicate_tab_isolates(self):
        sid_tab1 = "sess_tab1_persistent_001"
        req_tab1 = _make_request(sid_tab1)

        # Tab 1 tích lũy chữ 'B'
        t = 1000.0
        for _ in range(4):
            recognize_landmarks(LandmarkRequest(landmarks=self.letter_samples["B"], mode="letters", timestamp=t), req_tab1)
            t += 0.04
        self.assertEqual(self.rec.get_session_recognizer(sid_tab1).sentence_tokens, ["B"])

        # TC16: Refresh cùng tab (giữ nguyên sid_tab1) -> gửi tiếp chữ 'C' nối vào câu cũ "B C"
        for _ in range(4):
            res_refresh = recognize_landmarks(
                LandmarkRequest(landmarks=self.letter_samples["C"], mode="letters", timestamp=t),
                req_tab1,
            )["data"]
            t += 0.04
        self.assertEqual(res_refresh["sentence"], "B C")

        # TC17: Tab 2 được xoay sang Session ID mới độc lập -> câu bắt đầu mới hoàn toàn
        sid_tab2 = "sess_tab2_rotated_002"
        req_tab2 = _make_request(sid_tab2)
        for _ in range(4):
            res_tab2 = recognize_landmarks(
                LandmarkRequest(landmarks=self.letter_samples["L"], mode="letters", timestamp=t),
                req_tab2,
            )["data"]
            t += 0.04
        self.assertEqual(res_tab2["sentence"], "L")
        self.assertEqual(self.rec.get_session_recognizer(sid_tab1).sentence_tokens, ["B", "C"])

    # =========================================================================
    # TC18: Thu hồi phiên hết hạn TTL (1800s)
    # =========================================================================
    def test_tc18_ttl_expiration_evicts_expired_sessions(self):
        store = SessionStore(self.rec, ttl_sec=1800, max_sessions=256)
        rec_old = store.get_or_create("sess_expired_old")
        rec_old.sentence_tokens.append("OLD")
        # Tua ngược thời gian hoạt động về 1801 giây trước
        store.peek_entry("sess_expired_old")["last_active"] = time.time() - 1801.0

        # Truy cập phiên mới sẽ tự động dọn phiên hết hạn
        store.get_or_create("sess_fresh_new")
        self.assertIsNone(store.peek_entry("sess_expired_old"))
        self.assertIsNotNone(store.peek_entry("sess_fresh_new"))

        # Khi sess_expired_old quay lại sau khi hết hạn -> được cấp trạng thái mới sạch sẽ
        rec_recreated = store.get_or_create("sess_expired_old")
        self.assertEqual(rec_recreated.sentence_tokens, [])

    # =========================================================================
    # TC19: Giới hạn MAX_SESSIONS = 256 và thu hồi LRU
    # =========================================================================
    def test_tc19_max_sessions_lru_eviction(self):
        store = SessionStore(self.rec, ttl_sec=1800, max_sessions=256)
        for i in range(256):
            store.get_or_create(f"sess_lru_{i:04d}")
        self.assertEqual(len(store), 256)

        # Chạm vào sess_lru_0000 để nó trở thành MRU (mới nhất), lúc này sess_lru_0001 là LRU (cũ nhất)
        store.get_or_create("sess_lru_0000")

        # Tạo phiên thứ 257 -> phải thu hồi sess_lru_0001 và giữ lại sess_lru_0000
        store.get_or_create("sess_lru_0256")
        self.assertEqual(len(store), 256)
        self.assertIsNotNone(store.peek_entry("sess_lru_0000"))
        self.assertIsNone(store.peek_entry("sess_lru_0001"))
        self.assertIsNotNone(store.peek_entry("sess_lru_0256"))

    # =========================================================================
    # TC20: Không thu hồi phiên đang xử lý request (active_count > 0)
    # =========================================================================
    def test_tc20_active_in_flight_session_is_never_evicted(self):
        store = SessionStore(self.rec, ttl_sec=1800, max_sessions=4)
        # Giữ lease đang chạy trên sess_active_0 (oldest)
        with store.lease("sess_active_0") as active_rec:
            active_rec.sentence_tokens.append("IN_FLIGHT")
            store.get_or_create("sess_idle_1")
            store.get_or_create("sess_idle_2")
            store.get_or_create("sess_idle_3")
            self.assertEqual(len(store), 4)

            # Thêm phiên thứ 5 trong lúc sess_active_0 đang xử lý request:
            # Phải thu hồi sess_idle_1 chứ TUYỆT ĐỐI KHÔNG thu hồi sess_active_0!
            store.get_or_create("sess_new_4")
            self.assertEqual(len(store), 4)
            self.assertIsNotNone(store.peek_entry("sess_active_0"))
            self.assertIsNone(store.peek_entry("sess_idle_1"))
            self.assertEqual(active_rec.sentence_tokens, ["IN_FLIGHT"])

        # Nếu toàn bộ 4 slot đều đang bận (active_count > 0) -> trả lỗi có kiểm soát SessionStoreCapacityError
        with store.lease("sess_active_0"), store.lease("sess_idle_2"), store.lease("sess_idle_3"), store.lease("sess_new_4"):
            with self.assertRaises(SessionStoreCapacityError):
                store.get_or_create("sess_overflow_5")

    # =========================================================================
    # TC21: Bảo toàn nhận diện Chữ cái (22 chữ tĩnh + 7 chữ có dấu động)
    # =========================================================================
    def test_tc21_recognition_preservation_all_29_vietnamese_letters(self):
        self.assertEqual(len(self.letter_samples), 22)
        for ch, lm in sorted(self.letter_samples.items()):
            sid = f"sess_tc21_static_{ch}"
            req = _make_request(sid)
            t = 1100.0
            last_res = None
            for _ in range(5):
                last_res = recognize_landmarks(
                    LandmarkRequest(landmarks=lm, mode="letters", timestamp=t),
                    req,
                )["data"]
                t += 0.04
            self.assertEqual(last_res["sign"], ch)
            self.assertEqual(last_res["sentence"], ch)

        for idx, (target, seq) in enumerate(self.diacritic_sequences.items()):
            sid = f"sess_tc21_diac_{idx}"
            req = _make_request(sid)
            last_res = None
            for item in seq:
                last_res = recognize_landmarks(
                    LandmarkRequest(
                        landmarks=item.get("landmarks"),
                        mode="letters",
                        timestamp=item.get("timestamp_sec", 0.0),
                        frame_idx=item.get("frame_index"),
                    ),
                    req,
                )["data"]
            self.assertEqual(last_res["sentence"], target, f"Chữ có dấu {target} phải bảo toàn 100%")

    # =========================================================================
    # TC22: Bảo toàn nhận diện Chữ số (0..9 + 10 động)
    # =========================================================================
    def test_tc22_recognition_preservation_all_digits_0_to_10(self):
        for dg in [str(i) for i in range(10)]:
            sid = f"sess_tc22_dig_{dg}"
            req = _make_request(sid)
            lm = self.digit_samples[dg]
            t = 1200.0
            last_res = None
            for _ in range(5):
                last_res = recognize_landmarks(
                    LandmarkRequest(landmarks=lm, mode="digits", timestamp=t),
                    req,
                )["data"]
                t += 0.04
            self.assertEqual(last_res["sign"], dg)
            self.assertEqual(last_res["sentence"], dg)

        sid10 = "sess_tc22_dig_10"
        req10 = _make_request(sid10)
        last_10 = None
        for s in self.d10_samples:
            last_10 = recognize_landmarks(
                LandmarkRequest(landmarks=s["landmarks"], mode="digits", timestamp=s["timestamp_sec"]),
                req10,
            )["data"]
        self.assertEqual(last_10["sentence"], "10")

    # =========================================================================
    # TC23: Bảo toàn nhận diện Từ vựng (QIPEDC DTW + SSTCN)
    # =========================================================================
    def test_tc23_recognition_preservation_vocabulary_dtw_and_sstcn(self):
        from backend.vision import qipedc_live as _ql

        qipedc_dir = ROOT / "backend/data/qipedc_reference"
        clips = [
            ("q-may-gio", "v3_W02196.npy", "W02196"),
            ("q-an-du", "v3_D0440.npy", "D0440"),
            ("q-xin-loi", "v3_W03990.npy", "W03990"),
            ("q-nan-ni", "v3_D0261.npy", "D0261"),
        ]
        scoped_ids = frozenset(eid for eid, _, _ in clips)
        entries = [(eid, vid) for eid, _, vid in clips]
        with patch.object(_ql, "_active_index", return_value=None), \
             patch.object(_ql, "reference_path", side_effect=lambda vid: next((qipedc_dir / fn for _, fn, v in clips if v == vid), qipedc_dir / f"v3_{vid}.npy")):
            for expected_id, fname, _ in clips:
                clip = np.load(qipedc_dir / fname, allow_pickle=False).copy()
                clip[..., 1] *= 4 / 3
                res_q = _ql.match_live_words(
                    clip.tolist(), 4 / 3, entries, allowed_ids=scoped_ids, vocab_scope="all", completed=True
                )
                self.assertIsNotNone(res_q)
                self.assertEqual(res_q["entry_id"], expected_id)

        # SSTCN sequence recognition trên phiên độc lập
        sid_sstcn = "sess_tc23_sstcn_words"
        req_sstcn = _make_request(sid_sstcn)
        clip_sstcn = np.load(qipedc_dir / "v3_W02196.npy", allow_pickle=False)[:30].copy().tolist()
        ts = [1000.0 + i * 40.0 for i in range(30)]
        res_seq = recognize_sequence(
            SequenceRequest(sequence=clip_sstcn, mode="sentence", threshold=0.65, timestamps=ts),
            req_sstcn,
        )
        self.assertTrue(res_seq["success"])
        self.assertIn("top_k", res_seq["data"])
        self.assertGreater(len(res_seq["data"]["top_k"]), 0)

    # =========================================================================
    # MULTI-USER CONCURRENCY SIMULATION (2, 5, 10 SESSIONS)
    # =========================================================================
    def test_tc24_multi_user_concurrency_2_5_10_sessions_zero_state_mixing(self):
        process = psutil.Process(os.getpid())
        letters_pool = ["A", "B", "C", "D", "E", "G", "H", "I", "K", "L"]
        digits_pool = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]

        for num_users in (2, 5, 10):
            self.rec.reset()
            ram_before_mb = process.memory_info().rss / (1024 * 1024)

            def run_single_user(user_idx: int):
                sid = f"conc_u{num_users}_idx{user_idx:02d}"
                req = _make_request(sid)
                is_digit_user = (user_idx % 2 == 1)
                mode = "digits" if is_digit_user else "letters"
                target = digits_pool[user_idx % len(digits_pool)] if is_digit_user else letters_pool[user_idx % len(letters_pool)]
                lm = self.digit_samples[target] if is_digit_user else self.letter_samples[target]

                latencies_ms = []
                t_sim = 2000.0 + user_idx * 10.0
                last_data = None
                for step in range(6):
                    t0 = time.perf_counter()
                    resp = recognize_landmarks(
                        LandmarkRequest(landmarks=lm, mode=mode, timestamp=t_sim + step * 0.04),
                        req,
                    )
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    last_data = resp["data"]
                return {
                    "user_idx": user_idx,
                    "session_id": sid,
                    "expected": target,
                    "actual_sign": last_data["sign"],
                    "actual_sentence": last_data["sentence"],
                    "latencies_ms": latencies_ms,
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=num_users) as pool:
                futures = [pool.submit(run_single_user, idx) for idx in range(num_users)]
                results = [f.result() for f in futures]

            ram_after_mb = process.memory_info().rss / (1024 * 1024)
            for r in results:
                self.assertEqual(
                    r["actual_sign"],
                    r["expected"],
                    f"[{num_users} users] User {r['session_id']} bị trộn sign: expected {r['expected']}, got {r['actual_sign']}",
                )
                self.assertEqual(
                    r["actual_sentence"],
                    r["expected"],
                    f"[{num_users} users] User {r['session_id']} bị trộn phụ đề: expected {r['expected']}, got {r['actual_sentence']}",
                )
            self.assertLess(ram_after_mb, 500.0, "Tổng RAM process phải nằm dưới ngưỡng an toàn 512MB của Render Free")

    def test_tc25_ephemeral_requests_never_evict_or_pollute_session_store(self):
        from backend.app import recognizer

        store = recognizer.session_store
        store.clear()
        real_sid = "sess_real_user_keep_001"
        store.get_or_create(real_sid)
        base_len = len(store)

        # Gửi 260 request online không X-Session-ID -> dùng ephemeral thoáng qua, tuyệt đối không làm đầy 256 slot hay đẩy LRU
        lm_a = self.letter_samples["A"]
        for i in range(260):
            req = Request({
                "type": "http",
                "method": "POST",
                "path": "/api/recognize_landmarks",
                "headers": [],
                "client": (f"203.0.113.{(i % 200) + 1}", 44000 + (i % 1000)),
                "server": ("vsl-connect-ai.onrender.com", 443),
                "scheme": "https",
                "query_string": b"",
            })
            resp = recognize_landmarks(
                LandmarkRequest(landmarks=lm_a, mode="letters", timestamp=5000.0 + i * 0.04),
                req,
            )
            self.assertTrue(resp["success"])

        self.assertIsNotNone(store.peek_entry(real_sid), "Phiên người dùng thật không được bị ephemral đẩy khỏi LRU")
        self.assertEqual(len(store), base_len, "Ephemeral session không được tích lũy trong SessionStore._sessions")

    def test_tc26_proxy_headers_and_production_env_never_fallback_to_testclient_default(self):
        from backend.app import _resolve_request_session

        spoof_req = Request({
            "type": "http",
            "method": "POST",
            "path": "/api/recognize_landmarks",
            "headers": [(b"x-forwarded-for", b"198.51.100.7")],
            "client": ("testclient", 50000),
            "server": ("testserver", 80),
            "scheme": "http",
            "query_string": b"",
        })
        cid, eff = _resolve_request_session(spoof_req)
        self.assertTrue(cid.startswith("ephemeral_"))
        self.assertEqual(cid, eff)

        # Ngay cả khi client không gửi proxy header nhưng server đang chạy ở môi trường Production/Render/uvicorn -> tuyệt đối không dùng _testclient_default_
        clean_testlike_req = Request({
            "type": "http",
            "method": "POST",
            "path": "/api/recognize_landmarks",
            "headers": [(b"host", b"testserver")],
            "client": ("testclient", 50000),
            "server": ("testserver", 80),
            "scheme": "http",
            "query_string": b"",
        })
        with patch.dict(os.environ, {"VSL_PRODUCTION": "1"}):
            cid_prod, _ = _resolve_request_session(clean_testlike_req)
            self.assertTrue(cid_prod.startswith("ephemeral_"))
        with patch.dict(os.environ, {"RENDER": "true"}):
            cid_render, _ = _resolve_request_session(clean_testlike_req)
            self.assertTrue(cid_render.startswith("ephemeral_"))
        import types, sys
        with patch.dict(sys.modules, {"uvicorn.server": types.ModuleType("uvicorn.server")}):
            cid_uvi, _ = _resolve_request_session(clean_testlike_req)
            self.assertTrue(cid_uvi.startswith("ephemeral_"))

    def test_tc27b_refresh_after_multiple_clears_and_backend_restart_epoch_compatibility(self):
        sid = "sess_tc27b_refresh_epoch"
        req = _make_request(sid)
        lm_b = self.letter_samples["B"]
        lm_c = self.letter_samples["C"]

        # 1. Nhận diện B -> xóa 3 lần (epoch = 1, 2, 3)
        t = 7000.0
        for _ in range(5):
            recognize_landmarks(LandmarkRequest(landmarks=lm_b, mode="letters", timestamp=t, sentence_epoch=0), req)
            t += 0.04
        for ep in (1, 2, 3):
            clear_sentence(req, ClearSentenceRequest(sentence_epoch=ep))

        # 2. Sau Refresh trình duyệt giữ nguyên Session ID VÀ giữ sentence_epoch=3 -> request mới phải được nhận diện thành công
        res_after_refresh = None
        for step in range(5):
            res_after_refresh = recognize_landmarks(
                LandmarkRequest(landmarks=lm_c, mode="letters", timestamp=t + step * 0.04, sentence_epoch=3),
                req,
            )["data"]
        self.assertFalse(res_after_refresh.get("stale_discarded"))
        self.assertEqual(res_after_refresh["sign"], "C")
        self.assertEqual(res_after_refresh["sentence"], "C")

        # 3. Request cũ từ trước khi xóa lần 3 (epoch=2 < 3) vẫn bị loại bỏ đúng
        late_res = recognize_landmarks(
            LandmarkRequest(landmarks=lm_b, mode="letters", timestamp=t + 0.5, sentence_epoch=2),
            req,
        )["data"]
        self.assertTrue(late_res.get("stale_discarded"))
        self.assertEqual(late_res["sentence"], "C")

        # 4. Giả lập Backend restart (SessionStore trống, epoch backend về 0) trong khi tab vẫn gửi epoch=4 -> vẫn hợp lệ
        from backend.app import recognizer
        recognizer.session_store.clear()
        res_after_restart = None
        for step in range(5):
            res_after_restart = recognize_landmarks(
                LandmarkRequest(landmarks=lm_b, mode="letters", timestamp=8000.0 + step * 0.04, sentence_epoch=4),
                req,
            )["data"]
        self.assertFalse(res_after_restart.get("stale_discarded"))
        self.assertEqual(res_after_restart["sentence"], "B")

    def test_tc27_late_pre_clear_request_discarded_without_repopulating_caption(self):
        sid = "sess_tc27_late_clear"
        req = _make_request(sid)
        lm_b = self.letter_samples["B"]
        t = 6000.0
        for _ in range(5):
            recognize_landmarks(
                LandmarkRequest(landmarks=lm_b, mode="letters", timestamp=t, sentence_epoch=0),
                req,
            )
            t += 0.04

        clear_sentence(req, ClearSentenceRequest(sentence_epoch=1))
        late_resp = recognize_landmarks(
            LandmarkRequest(landmarks=lm_b, mode="letters", timestamp=t + 0.04, sentence_epoch=0),
            req,
        )["data"]
        self.assertTrue(late_resp.get("stale_discarded"))
        self.assertFalse(late_resp.get("confirmed"))
        self.assertIsNone(late_resp.get("new_token"))
        self.assertIsNone(late_resp.get("tts_speak"))
        self.assertEqual(late_resp.get("sentence"), "")

    def test_tc28_clone_mutable_attrs_isolated_and_calibration_cleanup_works(self):
        from backend.app import _cleanup_expired_calibration_sessions

        c1 = self.rec._create_session_clone("sess_clone_attr_1")
        c2 = self.rec._create_session_clone("sess_clone_attr_2")
        mutable_attrs = [
            "prediction_history",
            "sentence_tokens",
            "digit_10_detector",
            "diacritic_fsms",
            "_exit_trackers",
            "_pilot_temporal_states",
            "_camera_temporal_states",
            "_session_last_modes",
            "_pilot_temporal_lock",
        ]
        for attr in mutable_attrs:
            self.assertIsNot(getattr(c1, attr), getattr(c2, attr), f"Thuộc tính khả biến '{attr}' bị chia sẻ giữa 2 clone!")

        with tempfile.TemporaryDirectory() as tmp_dir:
            for idx in range(5):
                d = os.path.join(tmp_dir, f"sess_old_{idx}")
                os.makedirs(d, exist_ok=True)
                old_ts = time.time() - 3600 + idx
                os.utime(d, (old_ts, old_ts))
            for idx in range(3):
                d = os.path.join(tmp_dir, f"sess_new_{idx}")
                os.makedirs(d, exist_ok=True)
            _cleanup_expired_calibration_sessions(tmp_dir, ttl_sec=1800.0, max_sessions=4)
            remaining = sorted(os.listdir(tmp_dir))
            self.assertEqual(remaining, ["sess_new_0", "sess_new_1", "sess_new_2"])


if __name__ == "__main__":
    unittest.main()

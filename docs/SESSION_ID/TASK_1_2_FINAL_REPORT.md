# BÁO CÁO NGHIỆM THU TỔNG HỢP — TASK 1.2 FINAL CLOSURE

**Dự án:** VSL Connect AI (`D:\SIGN_LANGUAGE`)  
**Nhánh / Baseline Commit:** `main` @ `a918980d4dcce43f5eebac045394c93d48fa4749`  
**Mục tiêu:** Đóng toàn bộ các điểm tồn đọng cuối cùng (đồng bộ `sentence_epoch` sau Refresh trình duyệt, siết chặt đường fallback `_testclient_default_`, hiệu chỉnh số liệu RAM & phiên bản Python Docker, cập nhật manifest & kiểm thử hồi quy trọng tâm) trước khi nghiệm thu webcam và chuyển sang TASK 1.3.

---

## 1. Tóm tắt kết quả chung

- **Trạng thái kết luận:** **READY FOR FINAL MANUAL ACCEPTANCE**.
- **Session ID Multi-User + Closure Fixes (TASK 1.1 → 1.2 Closure):**
  1. Phát hiện & sửa dứt điểm lỗi mất đồng bộ `sentence_epoch` sau khi nhấn **F5 Refresh**: `clientSentenceEpoch` trước đây chỉ nằm trên RAM JS nên tự reset về `0` sau Refresh trong khi `vsl_session_id` được giữ nguyên và Backend giữ `_sentence_clear_epoch > 0`, khiến request sau Refresh bị loại nhầm (`stale_discarded: true`). Nay Frontend lưu `vsl_sentence_epoch` theo từng `vsl_session_id` trong `sessionStorage` (`${sid}:${epoch}`), khôi phục đúng `epoch` khi Refresh cùng tab, reset về `0` khi Duplicate Tab, và đồng bộ `srvEpoch` từ phản hồi `/api/clear_sentence`.
  2. Siết chặt đường fallback `_testclient_default_` bằng `_is_verified_internal_test_request()` ([backend/app.py](file:///d:/SIGN_LANGUAGE/backend/app.py#L522-L570)) kết hợp `VSL_PRODUCTION=1` tại [backend/production.py](file:///d:/SIGN_LANGUAGE/backend/production.py): vô hiệu hóa tuyệt đối `_testclient_default_` khi chạy dưới `uvicorn.server`, `VSL_PRODUCTION=1`, biến `RENDER`/`RENDER_SERVICE_ID`, hoặc có reverse proxy header — mọi request mạng thực tế thiếu `X-Session-ID` (kể cả gửi `Host: testserver`) luôn đi qua `ephemeral_<uuid4>`.
- **Nhận diện số 0 (`mode="digits"`):** Giữ nguyên đúng phiên bản đã chốt (**37/48 → 43/48** mẫu `"O"`, **0** dương tính giả, **0** kích hoạt ở chế độ khác, `sign="0"`, `label="Số 0"`, `tts_speak="không"`).
- **Bảo toàn nhận diện & Artifact:** Toàn bộ 9 tệp trọng số/DTW index/lexicon/dataset trùng khớp SHA-256 100%, `new_regressions_count = 0`.
- **Hiệu chỉnh báo cáo RAM & Dockerfile:** Giải thích minh bạch khoản chênh `3.60 MB` vs `5.19 MB` (có `1.59 MB` do nạp fixture `.npz`) và thống nhất Dockerfile chạy `python:3.12-slim-bookworm` + `torch==2.12.0+cpu`.

---

## 2. Xác minh phạm vi thay đổi (Checkpoint 1.2A & Closure)

Đối chiếu với bản sao lưu tại [docs/SESSION_ID/backup/](file:///d:/SIGN_LANGUAGE/docs/SESSION_ID/backup/) và [CHANGE_MANIFEST.json](file:///d:/SIGN_LANGUAGE/docs/SESSION_ID/CHANGE_MANIFEST.json):

| Tệp mã nguồn | SHA-256 cuối | +/- dòng so với backup | Phân loại thay đổi |
| :--- | :--- | :--- | :--- |
| [backend/app.py](file:///d:/SIGN_LANGUAGE/backend/app.py) | `aa99a0f1...` | +440 / -59 | **[Session ID + Guard]** `_resolve_request_session`, `_is_verified_internal_test_request` (cấm `_testclient_default_` trên Production/Render/uvicorn/proxy), `_lease_for_client`, `sentence_epoch` gating, Calibration cleanup |
| [backend/production.py](file:///d:/SIGN_LANGUAGE/backend/production.py) | `7feb9425...` | +3 / -0 | **[Session ID Guard]** Đặt `VSL_PRODUCTION=1` khi chạy ngoài pytest |
| [backend/vision/recognizer.py](file:///d:/SIGN_LANGUAGE/backend/vision/recognizer.py) | `d4ca4467...` | +387 / -16 | **[Session ID]** `SessionStore`, `_SessionLease(ephemeral)`, `_create_session_clone`, `_sentence_clear_epoch`, trả `sentence_epoch` ở `clear_sentence`; **[Digit 0]** `_classify_digit_0_fallback` |
| [backend/models/alphabet_static_head.py](file:///d:/SIGN_LANGUAGE/backend/models/alphabet_static_head.py) | `b5f21c1b...` | +2 / -1 | **[Session ID / Bugfix]** Khóa `.eval()` an toàn đa luồng |
| [backend/vision/word_debugger.py](file:///d:/SIGN_LANGUAGE/backend/vision/word_debugger.py) | `93cdcaf0...` | +35 / -9 | **[Session ID]** Cô lập sở hữu phiên Word Debug |
| [src/services/api.js](file:///d:/SIGN_LANGUAGE/src/services/api.js) | `9b28fe3e...` | +274 / -10 | **[Session ID + Refresh Sync]** `vsl_session_id`, xoay Duplicate Tab đồng bộ (`window.opener === null`), lưu `vsl_sentence_epoch` gắn với `sid` giữ đúng epoch sau Refresh |
| [src/services/wordDebugApi.js](file:///d:/SIGN_LANGUAGE/src/services/wordDebugApi.js) | `cb963714...` | +15 / -4 | **[Session ID]** Gắn `X-Session-ID` |
| [src/components/CameraSignRecognizer.jsx](file:///d:/SIGN_LANGUAGE/src/components/CameraSignRecognizer.jsx) | `29588de3...` | +4 / -0 | **[Session ID]** Tăng `sentence_epoch` khi dừng camera / đổi mode & cô lập instant stream |
| [backend/tests/test_digit_0_landmarks.py](file:///d:/SIGN_LANGUAGE/backend/tests/test_digit_0_landmarks.py) | `21513ce7...` | Bổ sung test | **[Digit 0 Test]** Fallback số 0 tự nhiên & camera batch |

---

## 3. Phân tách thay đổi trong `recognizer.py`

1. **Session ID:** `SessionStore`, `_SessionLease(ephemeral=...)`, `_create_session_clone`, `_sentence_clear_epoch`, `clear_sentence` (đồng bộ sang `_camera_temporal_states` và trả `sentence_epoch`), `_should_log_pilot_frame`.
2. **Fallback số 0 (`digits` mode):** [`_classify_digit_0_fallback`](file:///d:/SIGN_LANGUAGE/backend/vision/recognizer.py#L1809-L1848) và nhánh gọi trong `is_digits_mode`.
3. **Bugfix stream camera:** Làm mới `_pilot_temporal_states`, `_camera_temporal_states`, `_last_digit_hand_at`, `_event_seq`, `_sentence_clear_epoch` cho clone trong `predict_camera_frames`.

---

## 4. Xác minh khả năng nhận diện số 0 (Checkpoint 1.2B — Giữ nguyên theo quyết định chốt)

- **Phạm vi:** Chỉ chạy khi `mode == "digits"`, không trong cooldown 10, không đang quan sát 10, `digit_res["status"] == "NO_MATCH"`. Không kích hoạt ở `letters`, `letters_numbers`, `words`, `sentence`.
- **Hiệu quả trên 48 mẫu `"O"` (`vsl_alphabet_static_v2.npz`):** **37/48 → 43/48** (`+6` mẫu `NO_MATCH` được cứu; 2 mẫu `'4'`/`'9'` không bị ghi đè rule gốc; 3 mẫu lệch hình học giữ `NEUTRAL`).
- **Dương tính giả:** **0/21** chữ cái không phải `"O"`, **0/18** mẫu số 1–9 thực tế, **0** với nắm đấm, tay rỗng, tay thiếu mốc, số 10 động.
- **Đầu ra:** `sign="0"`, `label="Số 0"`, `type="digit"`, `confirmed=true`, `new_token="0"`, `tts_speak="không"`.

---

## 5. Xác minh giải quyết điều kiện & Closure A/B (Checkpoint 1.2C)

1. **Closure A — Đồng bộ `sentence_epoch` sau Refresh, tắt/bật camera, đổi mode, Backend restart:**
   - **Lỗi thực tế đã sửa:** Khi user xóa phụ đề nhiều lần (`epoch` Backend = 3) rồi nhấn F5 Refresh giữ `vsl_session_id`, bản trước làm `clientSentenceEpoch` trên RAM Frontend tụt về `0` khiến mọi request sau Refresh bị loại với `stale_discarded: true`.
   - **Cơ chế đã sửa:** Lưu `vsl_sentence_epoch = "${sid}:${epoch}"` trong `sessionStorage` + cập nhật từ phản hồi `/api/clear_sentence`. Khi Refresh cùng tab → `epoch` giữ nguyên `>= Backend._sentence_clear_epoch`; khi Duplicate Tab → xoay `sid` mới và đặt `epoch = 0`; khi đổi mode / dừng camera → tăng tuần tự `epoch` trên Client (không làm giảm); khi Backend restart → Backend mới khởi tạo từ `0` nên mọi request Client mang `epoch >= 0` vẫn hợp lệ bình thường; request cũ thực sự có `epoch < Backend._sentence_clear_epoch` vẫn bị loại đúng.
   - Đã kiểm chứng tự động ở cả Unit JS (`tests/sessionIsolation.test.js`), Pytest (`test_tc27b_refresh_after_multiple_clears_and_backend_restart_epoch_compatibility`) và Live HTTP `uvicorn` (`post_refresh_epoch3_accepted: true`, `stale_epoch2_discarded: true`).
2. **Closure B — Bảo vệ đường fallback `_testclient_default_` không dựa đơn thuần vào HTTP:**
   - `_is_verified_internal_test_request()` kiểm tra ngữ cảnh **tiến trình** trước (`VSL_PRODUCTION=1`, `RENDER`, `RENDER_SERVICE_ID`, `"uvicorn.server" in sys.modules`), từ chối **vô điều kiện** nếu chạy dưới server HTTP thật; chỉ cho phép khi thực sự chạy trong test runner + `scope["client"] == "testclient"` + `scope["server"] == "testserver"` + không có proxy headers.
   - Đã kiểm chứng qua `test_tc26` và **Live `uvicorn` HTTP** khi gửi request thiếu `X-Session-ID` kèm `Host: testserver` 6 lần liên tiếp: server trả `200`, tách thành các `ephemeral_*` riêng biệt, hoàn toàn không cộng dồn câu trong `_testclient_default_`.
3. **Các hạng mục 1.2C trước đó vẫn giữ nguyên:** Cách ly clone đệ quy (`test_tc28`), `ephemeral_*` không đẩy LRU 256 slot (`test_tc25`), `/api/recognize_frame` stateless, dọn thư mục `.sessions/` Calibration (`ttl=1800s`, `max=64`), Duplicate Tab `window.opener === null` xoay ID đồng bộ.

---

## 6. Kiểm định `capture_baseline.py` & dữ liệu thực

- Dùng trực tiếp các trọng số thật + dataset/fixture chuẩn và pipeline `/api/recognize_sequence` / DTW / SSTCN thật.
- Kết quả chạy lại mới nhất sau chỉnh sửa Closure: **`artifact_hashes_identical: true`, `new_regressions_count: 0`, `differences: []`** ([POST_CHANGE_RECOGNITION_RESULTS.json](file:///d:/SIGN_LANGUAGE/docs/SESSION_ID/POST_CHANGE_RECOGNITION_RESULTS.json)).

---

## 7. Kết quả kiểm thử sau chỉnh sửa cuối cùng

| Bộ kiểm thử | Kết quả | Chi tiết |
| :--- | :--- | :--- |
| Backend Session Isolation + Digit 0 (`test_session_isolation.py` + `test_digit_0_landmarks.py`) | **45 passed, 0 failed** | Gồm `test_tc25`, `test_tc26` (Prod/Render/uvicorn/proxy guard), `test_tc27b` (Refresh/restart epoch), `test_tc28`, Digit 0 fallback |
| Toàn bộ 16 file Backend Regression `pytest` *(loại trừ 3 case TestClient deadlock sandbox)* | **232 passed, 0 failed** *(3 deselected)* | Chạy lại sau chỉnh sửa Closure (thêm 1 test case `test_tc27b` mới so với mốc 231) |
| Xác minh 3 hợp đồng `TestClient` qua Live `uvicorn` HTTP | **3/3 PASS** *(TestClient sandbox: NOT VERIFIED)* | `test_scenario_12` (số 10), `test_08` (HTTP 400 mode lỗi), `test_09` (4 mode 200) |
| Frontend `node --test` (6 file JS) | **40 passed, 0 failed** | Thêm test Refresh giữ `vsl_sentence_epoch` sau 3 lần clear + Duplicate Tab đặt lại `0` |
| `npm run lint` (`oxlint`) | **0 errors** *(98 warnings có sẵn)* | Sạch lỗi trên toàn bộ mã nguồn |
| `npm run build` (`vite build`) | **PASS** (1.18s) | `dist/index.html`, `dist/assets/index-DJ_i3Jzv.js` (1,370.34 kB) |
| Live `uvicorn backend.production:app` HTTP suite (`port 8012`) | **PASS toàn bộ** | `/healthz`, `/api/health`, `/`, `Host: testserver` không `X-Session-ID` không rơi vào `_testclient_default_`, Refresh `epoch=3` PASS, `epoch=2` stale bị loại |

---

## 8. Đối soát chênh lệch RAM & Giải trình số liệu (Hiệu chỉnh mục D)

### 8.1. Chênh lệch giữa TASK 1.0 (`399.30 MB`) và TASK 1.1 (`229.70 MB`)

- **TASK 1.0** đo `backend.production:app` **SAU** `_warm_qipedc_index()` (đã nạp `live_index.npz` `33.36 MB` nén → ~`160 MB` RAM cho 3,240 mẫu + `vsl_lexicon.json` 3,327 từ).
- **TASK 1.1** chỉ `import backend.app` không chạy `_warm_qipedc_index()` nên thiếu ~`170 MB` chỉ mục DTW.

### 8.2. Giải trình chênh lệch `3.60 MB` vs `5.19 MB` trong bản đo `run_checkpoint_1_2.py`

Đối chiếu từ log chuẩn Production (`OMP/OPENBLAS/MKL/TORCH_NUM_THREADS=1`):

| Mốc đo trong 1 process sạch | RSS (MB) | Chênh lệch so với warm index (`401.76 MB`) | Giải thích kỹ thuật |
| :--- | :---: | :---: | :--- |
| 1. Python + FastAPI + Uvicorn + PyTorch + NumPy | `208.68` | — | Python base trước thư viện: `22.76 MB` |
| 2. + Mô hình AI (`SSTCN` + `VSLGestureNet` + `StaticHead` + `Alphabet`) | `231.48` | — | Tương đồng mức `229.70 MB` của TASK 1.1 |
| 3. **RAM nền Production đầy đủ** (`_warm_qipedc_index()` 3,240 mẫu + 3,327 từ) | **`401.76`** | `0.00 MB` | Mốc baseline sau startup Production |
| 4. + Nạp file fixture `vsl_alphabet_static_v2.npz` để lấy mẫu kiểm thử 100 session | `403.35` | `+1.59 MB` | Chi phí RAM đọc tệp dữ liệu `.npz` của kịch bản test *(không phải RAM phiên người dùng)* |
| 5. + Khởi tạo & giữ **100 phiên độc lập** trong `SessionStore` | **`406.95`** | **`+5.19 MB`** *(trong đó **`+3.60 MB`** thuần từ 100 phiên)* | **`406.95 - 403.35 = +3.60 MB`** (~`36.86 KB/phiên`) là RAM tăng thuần của 100 `SessionStore` clone; **`406.95 - 401.76 = +5.19 MB`** là tổng mức tăng bao gồm cả `1.59 MB` tệp `.npz` test |
| 6. + Đỉnh đồng thời 2 / 5 / 10 luồng người dùng | **`407.71`** *(Peak)* | **`+5.95 MB`** | **0 lỗi, 0 trộn trạng thái**; P50 `0.68–0.86 ms`, P95 `3.93–7.12 ms` |

---

## 9. Đánh giá chạy ổn định trên Render Free & Docker Runtime

- Theo [Dockerfile](file:///d:/SIGN_LANGUAGE/Dockerfile#L10-L39) và [requirements-cloud.txt](file:///d:/SIGN_LANGUAGE/requirements-cloud.txt#L1-L8), container Production trên Render chạy **`python:3.12-slim-bookworm`** với **`torch==2.12.0+cpu`**, 1 worker Uvicorn (`OMP_NUM_THREADS=1`), cùng chuẩn Python 3.12 với máy Windows cục bộ (cục bộ dùng PyTorch `2.14.1+cpu`).
- Mức Peak RSS đo cục bộ là **407.71 MB / 512.00 MB** (dư ~**104.29 MB**, trong khi 100 phiên chỉ tốn **+3.60 MB** thuần).
- **Giới hạn trung thực:** Trình cấp phát bộ nhớ `glibc` trên Linux container có thể giữ phân mảnh trang nhớ khác `HeapAlloc` trên Windows, nên vẫn cần theo dõi RSS thực tế trên Render Dashboard ngay sau khi deploy ở TASK 1.3.

---

## 10. Rủi ro còn lại & giới hạn kiểm thử

1. **`TestClient(app)` trong sandbox Windows:** Treo trong `anyio` blocking portal (giữ nguyên đánh dấu `NOT VERIFIED` đối với riêng `TestClient` trong sandbox; đã kiểm chứng thay thế 3/3 hợp đồng qua HTTP thật với `uvicorn`).
2. **Nghiệm thu webcam đa tab trực tiếp bởi người dùng:** Chờ người dùng test thực tế trước khi duyệt TASK 1.3.

---

## 11. Trạng thái server cục bộ để test (Mục E)

- **URL kiểm thử local:** **http://127.0.0.1:8001/**
- Frontend đã build lại bản mới nhất (kèm logic lưu `vsl_sentence_epoch` theo Session ID trong [dist/](file:///d:/SIGN_LANGUAGE/dist/index.html)) và Backend chạy daemon `uvicorn backend.production:app --host 127.0.0.1 --port 8001 --workers 1` ngoài sandbox (`VSL_PRODUCTION=1`).

---

## 12. Hướng dẫn kiểm thử webcam thực tế

Kiểm tra theo 14 bước trên **http://127.0.0.1:8001/** (chú ý đặc biệt Bước 10 & 11):
- **Bước 10 (Refresh sau nhiều lần Xóa phụ đề):** Nhận diện chữ/số ở Tab 1 → bấm **Xóa phụ đề** 3 lần → nhấn **F5 Refresh** → kiểm tra `vsl_session_id` và `vsl_sentence_epoch` trong Session Storage được giữ nguyên và việc nhận diện ký hiệu mới sau Refresh vẫn ra phụ đề/TTS ngay lập tức.
- **Bước 11 (Duplicate Tab):** Chuột phải chọn **Duplicate Tab** → `vsl_session_id` đổi ngay sang ID mới và `vsl_sentence_epoch` đặt về `0`.

---

## 13. Danh sách file ĐƯỢC PHÉP commit/push (TASK 1.3)

**Mã nguồn & kiểm thử:**
- `backend/app.py`
- `backend/production.py`
- `backend/vision/recognizer.py`
- `backend/models/alphabet_static_head.py`
- `backend/vision/word_debugger.py`
- `src/services/api.js`
- `src/services/wordDebugApi.js`
- `src/components/CameraSignRecognizer.jsx`
- `backend/tests/test_digit_0_landmarks.py`
- `backend/tests/test_session_isolation.py`
- `tests/sessionIsolation.test.js`

**Tài liệu & kết quả đối soát:**
- `docs/SESSION_ID/TASK_1_0_DEPLOYMENT_AUDIT.md`
- `docs/SESSION_ID/TASK_1_1_REPORT.md`
- `docs/SESSION_ID/TASK_1_2_FINAL_REPORT.md`
- `docs/SESSION_ID/BASELINE_RESULTS.json`
- `docs/SESSION_ID/POST_CHANGE_RECOGNITION_RESULTS.json`
- `docs/SESSION_ID/TEST_RESULTS.json`
- `docs/SESSION_ID/CHANGE_MANIFEST.json`

## 14. Danh sách file LOẠI KHỎI commit/push

- `docs/SESSION_ID/backup/`
- `dist/`, `node_modules/`, `.venv/`
- `backend/data/personal_calibration/.sessions/`, `backend/data/diagnostics/`, `backend/data/word_debug/`, log pilot/cache, và thư mục `scratch/` của agent.

---

## 15. Kết luận

**READY FOR FINAL MANUAL ACCEPTANCE**

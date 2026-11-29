# BÁO CÁO NGHIỆM THU TASK 1.1 — SESSION ID IMPLEMENTATION & REGRESSION TESTING

- **Dự án:** VSL Connect AI (`D:\SIGN_LANGUAGE`)
- **Nhánh:** `main`
- **Baseline Commit:** `a918980d4dcce43f5eebac045394c93d48fa4749` (Giữ nguyên 100%, không thực hiện bất kỳ thao tác ghi Git nào)
- **Production URL:** `https://vsl-connect-ai.onrender.com/` (Không can thiệp, không redeploy, không chạy load test lên Production)
- **Trạng thái tổng thể:** **PASS (100% — 24/24 Test Cases TC01..TC24, 69/69 Backend Pytest, 37/37 Frontend Node Tests, 0 Regressions)**

---

## 1. Tóm tắt kiến trúc Session ID đã triển khai

### 1.1. Frontend (`src/services/api.js`, `src/services/wordDebugApi.js`, `src/components/CameraSignRecognizer.jsx`)
- **Sinh và lưu trữ Session ID (`getClientSessionId`):**
  - Sinh mã định danh ngẫu nhiên entropy cao `sess_<32_hex_chars>` (128-bit từ `crypto.getRandomValues`, có fallback an toàn) khớp biểu thức chính quy `^[A-Za-z0-9_-]{3,64}$`.
  - Lưu trữ trong `sessionStorage` dưới khóa `vsl_session_id`, kèm biến dự phòng trong RAM (`inMemorySessionId`) khi trình duyệt chặn `sessionStorage` (`SecurityError` / WebView private mode).
- **Bảo toàn phiên khi Refresh cùng tab (`TC16`) & Cách ly khi Nhân bản / Mở tab mới từ tab cũ (`TC17`):**
  - Đăng ký sự kiện `beforeunload` và `pagehide` để ghi dấu mốc `vsl_session_reloading_at` vào `sessionStorage` và kết hợp `performance.getEntriesByType('navigation')` (`type === 'reload'`). Khi người dùng F5 / Refresh cùng một tab, Session ID hiện tại được giữ nguyên.
  - Khi mở tab mới từ tab cũ (`window.opener != null` mà không phải reload) hoặc nhân bản tab (Duplicate Tab) khiến `sessionStorage` bị sao chép, cơ chế phát hiện qua `window.opener` và `BroadcastChannel('vsl_session_tab_channel')` (`CLAIM_SESSION` / `SESSION_CONFLICT`) tự động xoay sang Session ID mới độc lập cho tab nhân bản mà không ảnh hưởng đến tab gốc.
- **Đính kèm Header `X-Session-ID` thống nhất:**
  - Tự động gắn header `X-Session-ID: getClientSessionId()` vào toàn bộ các hàm gọi API có trạng thái:
    - `sendLandmarksForRecognition` (`POST /api/recognize_landmarks` — cả chế độ lô `camera_frames` và đơn khung)
    - `sendSequenceForRecognition` (`POST /api/recognize_sequence`)
    - `clearCurrentSentence` (`POST /api/clear_sentence`)
    - `setPilotLogging` (`POST /api/pilot/control`)
    - `saveCalibrationSample` (`POST /api/calibration/save_sample`)
    - `fetchCalibrationSummary` (`GET /api/calibration/summary`)
    - `wordDebugApi.js` (`POST /api/debug/word/session`, `POST /api/debug/word/event`, `GET /api/debug/word/targets`)
- **Đồng bộ luồng nhả tay (Instant Hand-Drop Release) với Camera Batch (`TC10`):**
  - Trong `src/components/CameraSignRecognizer.jsx`, hàm `dispatchInstantRelease()` gửi kèm `camera_session_id: instantCameraSessionRef.current` để frame nhả tay định tuyến chính xác vào trạng thái luồng camera hiện tại của phiên, giúp xả tức thì âm thanh TTS chữ cái nền (`_pending_tts_token`) ngay khi người dùng hạ tay.

### 1.2. Backend (`backend/vision/recognizer.py`, `backend/app.py`, `backend/vision/word_debugger.py`, `backend/models/alphabet_static_head.py`)
- **`SessionStore` trong RAM (`SESSION_TTL_SEC = 1800`, `MAX_SESSIONS = 256`):**
  - Quản lý bởi `OrderedDict` kết hợp TTL 1800 giây (30 phút) và cơ chế thu hồi LRU khi chạm ngưỡng 256 phiên.
  - Mỗi phiên được bọc trong `SessionEntry` có khóa đồng bộ riêng (`entry.lock = threading.RLock()`) và bộ đếm `in_flight` (số request đang thực thi trên phiên đó).
  - **Không giữ khóa toàn cục trong lúc suy luận AI:** Khóa `SessionStore._lock` chỉ giữ trong vài micro-giây để tra cứu/cấp phát phiên và tăng `in_flight`; quá trình suy luận chạy dưới khóa riêng `entry.lock` của từng phiên.
  - **Bảo vệ phiên đang xử lý (`TC20`):** Các phiên có `in_flight > 0` tuyệt đối không bị thu hồi bởi TTL hay LRU. Nếu toàn bộ 256 phiên đều đang `in_flight > 0` cùng lúc, hệ thống ném `SessionStoreCapacityError` và trả về HTTP `503 Service Unavailable` có kiểm soát, không bao giờ ghi đè hay dùng nhầm trạng thái của phiên khác.
- **Tách biệt hoàn toàn trạng thái khả biến & Chia sẻ tài nguyên AI bất biến:**
  - `VSLRecognizer._create_session_clone(client_session_id)` tạo bản sao nhẹ (`copy(self)`) chia sẻ tham chiếu tới các mô hình và chỉ mục bất biến đã nạp sẵn một lần (`sstcn_model`, `model`, `static_alphabet_head`, `alphabet_classifier`, `live_index.npz`), tiêu tốn chỉ **~30 KB RAM/phiên** (**+3.07 MB cho 100 phiên**).
  - Khởi tạo mới hoàn toàn mọi thuộc tính trạng thái theo từng phiên: `prediction_history`, `sentence_tokens`, `last_confirmed_sign`, `last_confirmed_time`, `_session_last_modes`, `_camera_shape`, `_camera_shape_since`, `_is_camera_stream`, `diacritic_fsms`, `_exit_trackers`, `_last_confirmed_diacritic`, `_seen_neutral_release`, `_neutral_release_count`, `_neutral_since`, `_last_base_token_time`, `_uncommitted_base_time`, `_pending_tts_token`, `_replaceable_base_token`, `digit_10_detector`, `_last_digit_hand_at`, `_digit_seen_release`, `_digit_neutral_count`, `_pilot_temporal_states`, `_camera_temporal_states`.
  - Đồng bộ danh sách `sentence_tokens` giữa recognizer của phiên và các recognizer con trong `_camera_temporal_states` để thao tác `POST /api/clear_sentence` và frame nhả tay đơn lẻ hoạt động đồng nhất với các lô `camera_frames` (`TC10`).
- **Xác thực `X-Session-ID` và chống rò rỉ giữa các request không header (`TC14`, `TC15`):**
  - `validate_client_session_id` kiểm tra định dạng `^[A-Za-z0-9_-]{3,64}$` (bắt buộc có ít nhất 1 ký tự chữ hoặc số). Header hoặc `session_id` sai định dạng trả về HTTP `400 Bad Request`.
  - Nếu một request gửi đồng thời `X-Session-ID` ở header và `session_id` trong body nhưng hai giá trị khác nhau (và không phải trường hợp Pilot trial riêng biệt), backend trả về HTTP `400 Bad Request` (`TC15`).
  - Nếu request online từ mạng thực tế không gửi `X-Session-ID`, backend tự cấp phát một phiên tạm thời dùng một lần (`ephemeral_<uuid4>`) thay vì dùng chung `_default_`, đảm bảo hai client ẩn danh không bao giờ trộn trạng thái với nhau.

---

## 2. Danh sách toàn bộ File đã sửa và File mới tạo

Chi tiết mã băm SHA-256 trước và sau khi sửa được lưu đầy đủ trong [CHANGE_MANIFEST.json](file:///d:/SIGN_LANGUAGE/docs/SESSION_ID/CHANGE_MANIFEST.json).

### 2.1. Các file mã nguồn đã chỉnh sửa (7 file — đều có bản sao lưu nguyên gốc tại `docs/SESSION_ID/backup/`)
1. [backend/app.py](file:///d:/SIGN_LANGUAGE/backend/app.py#L510-L795)
   - Bổ sung `validate_client_session_id`, `_resolve_request_session`, định tuyến theo phiên cho `/api/recognize_landmarks`, `/api/recognize_sequence`, `/api/clear_sentence`, `/api/pilot/control`, `/api/calibration/save_sample`, `/api/calibration/summary`, `/api/debug/word/session`, `/api/debug/word/event`.
2. [backend/vision/recognizer.py](file:///d:/SIGN_LANGUAGE/backend/vision/recognizer.py#L90-L505)
   - Bổ sung `SessionStore` (`SESSION_TTL_SEC = 1800`, `MAX_SESSIONS = 256`), `_SessionLease`, `SessionStoreCapacityError`, `_create_session_clone`, `lease_session`, `get_session_recognizer`, `_should_log_pilot_frame`, và chia sẻ tham chiếu `sentence_tokens` cho `_camera_temporal_states`.
3. [backend/models/alphabet_static_head.py](file:///d:/SIGN_LANGUAGE/backend/models/alphabet_static_head.py#L140-L152)
   - Bọc `if self.training: self.eval()` trong `predict_feature()` để tránh ghi đè trạng thái `self.training` của `nn.Module` từ nhiều luồng đồng thời.
4. [backend/vision/word_debugger.py](file:///d:/SIGN_LANGUAGE/backend/vision/word_debugger.py#L85-L215)
   - Bổ sung `owner_session_id` và kiểm tra quyền sở hữu phiên trên `start_session`, `stop_session`, `log_frontend_event`, `record_blocked_sequence`, `record_prediction` (trả về xung đột HTTP `409` nếu phiên khác cố ghi đè hoặc đóng phiên Word Debug đang chạy).
5. [src/services/api.js](file:///d:/SIGN_LANGUAGE/src/services/api.js#L8-L195)
   - Triển khai `getClientSessionId`, `generateClientSessionId`, `isValidClientSessionId`, `markClientSessionReloading`, `resetClientSessionForTesting`, cơ chế giữ phiên khi Refresh tab, xoay phiên khi mở/nhân bản tab qua `window.opener` & `BroadcastChannel`, và đính kèm header `X-Session-ID`.
6. [src/services/wordDebugApi.js](file:///d:/SIGN_LANGUAGE/src/services/wordDebugApi.js#L6-L36)
   - Đính kèm header `X-Session-ID: getClientSessionId()` vào toàn bộ các hàm gọi Word Debug API.
7. [src/components/CameraSignRecognizer.jsx](file:///d:/SIGN_LANGUAGE/src/components/CameraSignRecognizer.jsx#L1185-L1200)
   - Truyền `camera_session_id: instantCameraSessionRef.current` trong `dispatchInstantRelease()` để đồng bộ frame nhả tay với phiên camera batch hiện hành.

### 2.2. Các file kiểm thử và tài liệu nghiệm thu mới tạo
- [backend/tests/test_session_isolation.py](file:///d:/SIGN_LANGUAGE/backend/tests/test_session_isolation.py) (Bộ kiểm thử tự động Backend bao phủ đầy đủ `TC01`–`TC24`)
- [tests/sessionIsolation.test.js](file:///d:/SIGN_LANGUAGE/tests/sessionIsolation.test.js) (Bộ kiểm thử tự động Frontend cho vòng đời Session ID trên tab trình duyệt)
- [docs/SESSION_ID/TASK_1_0_DEPLOYMENT_AUDIT.md](file:///d:/SIGN_LANGUAGE/docs/SESSION_ID/TASK_1_0_DEPLOYMENT_AUDIT.md)
- [docs/SESSION_ID/BASELINE_RESULTS.json](file:///d:/SIGN_LANGUAGE/docs/SESSION_ID/BASELINE_RESULTS.json)
- [docs/SESSION_ID/TEST_RESULTS.json](file:///d:/SIGN_ID/TEST_RESULTS.json) -> [docs/SESSION_ID/TEST_RESULTS.json](file:///d:/SIGN_LANGUAGE/docs/SESSION_ID/TEST_RESULTS.json)
- [docs/SESSION_ID/CHANGE_MANIFEST.json](file:///d:/SIGN_LANGUAGE/docs/SESSION_ID/CHANGE_MANIFEST.json)
- [docs/SESSION_ID/TASK_1_1_REPORT.md](file:///d:/SIGN_LANGUAGE/docs/SESSION_ID/TASK_1_1_REPORT.md)

---

## 3. Bảng đối chiếu Trạng thái Nhận diện Trước và Sau khi Tách Phiên

| Thuộc tính / Thành phần trạng thái | Trước TASK 1.1 | Sau TASK 1.1 | Cơ chế bảo vệ & Cách ly |
| :--- | :--- | :--- | :--- |
| `prediction_history` (Cửa sổ bỏ phiếu 7 / 10 frame) | Dùng chung trên `recognizer` singleton cho request đơn khung | Cô lập riêng cho từng `client_session_id` và từng `camera_session_id` | `SessionEntry.lock` (`RLock`) theo từng phiên |
| `sentence_tokens` (Dòng phụ đề đang ghép) | **Dùng chung toàn cục** — mọi người dùng nhìn thấy và xóa nhầm câu của nhau | Cô lập riêng trên từng `session_rec` (đồng bộ với `_camera_temporal_states` của chính phiên đó) | `SessionEntry.lock` theo từng phiên |
| `last_confirmed_sign`, `last_confirmed_time` | Dùng chung trên singleton | Cô lập riêng trên từng `session_rec` | `SessionEntry.lock` theo từng phiên |
| `_pending_tts_token`, `_last_base_token_time`, `_uncommitted_base_time` | Dùng chung trên singleton / `camera_session_id` | Cô lập riêng trên từng `session_rec` — nhả tay hoặc đổi mode ở phiên B không kích hoạt/xóa TTS của phiên A | `SessionEntry.lock` theo từng phiên |
| `_replaceable_base_token`, `diacritic_fsms`, `_exit_trackers`, `_last_confirmed_diacritic` | Dictionary toàn cục trên singleton | Cô lập riêng trong `session_rec` của từng phiên | `SessionEntry.lock` + `_pilot_temporal_lock` riêng theo phiên |
| `_seen_neutral_release`, `_neutral_release_count`, `_neutral_since` | Dùng chung trên singleton | Cô lập riêng trên từng `session_rec` | `SessionEntry.lock` theo từng phiên |
| `digit_10_detector`, `_last_digit_hand_at`, `_digit_seen_release`, `_digit_neutral_count` | Dùng chung trên singleton | Mỗi phiên khởi tạo instance `Digit10RotationDetector()` độc lập | `SessionEntry.lock` theo từng phiên |
| `_session_last_modes`, `_camera_shape`, `_camera_shape_since`, `_is_camera_stream` | Dùng chung trên singleton | Cô lập riêng trên từng `session_rec` | `SessionEntry.lock` theo từng phiên |
| `pilot_logger` / `active_pilot_session_id` | Ghi mọi frame của mọi người dùng đang truy cập vào file JSONL của phiên Pilot | Kiểm tra `_should_log_pilot_frame()` theo `active_pilot_owner_session_id` và `active_pilot_session_id` (`TC11`) | `_pilot_lock` + kiểm tra quyền sở hữu phiên |
| `word_debugger` (`WordDebugSessionManager`) | Mọi người dùng có thể ghi đè hoặc dừng phiên Word Debug của người khác | Gắn `owner_session_id`; từ chối truy cập trái phép bằng HTTP `409 Conflict` (`TC13`) | `word_debugger._lock` + `_is_owner()` |
| Personal Calibration (`backend/data/personal_calibration`) | Lưu chung vào thư mục gốc khi không có `calibration_profile` | Tự động cô lập vào `.sessions/<X-Session-ID>/` (`TC12`) | Tách biệt đường dẫn thư mục theo phiên |
| Tài nguyên AI bất biến (`sstcn_model`, `VSLGestureNet`, `VSLStaticAlphabetHead`, `AlphabetRuleClassifier`, `live_index.npz`) | Nạp 1 lần khi khởi động | **Giữ nguyên nạp 1 lần duy nhất**, chia sẻ chỉ đọc giữa mọi phiên | `torch.no_grad()` + `if self.training: self.eval()` |

---

## 4. Kết quả Kiểm thử Tự động (`TC01` – `TC24`)

Toàn bộ kết quả định lượng được lưu tại [TEST_RESULTS.json](file:///d:/SIGN_LANGUAGE/docs/SESSION_ID/TEST_RESULTS.json).

| Mã TC | Mô tả kịch bản kiểm thử | Kết quả |
| :--- | :--- | :---: |
| **TC01** | Tạo và tái sử dụng phiên (`X-Session-ID`) qua nhiều request liên tiếp | **PASS** |
| **TC02** | Hai phiên song song nhận diện 2 chữ cái tĩnh khác nhau (`A` vs `B`) không trộn phụ đề hoặc phiếu bầu | **PASS** |
| **TC03** | Hai phiên song song ở 2 chế độ khác nhau (`letters` chữ `C` vs `digits` số `5`) | **PASS** |
| **TC04** | Hai phiên song song ở chế độ Từ vựng (`words`) và Câu (`sentence`) qua `/api/recognize_sequence` | **PASS** |
| **TC05** | Xóa câu độc lập (`POST /api/clear_sentence` trên phiên A không ảnh hưởng câu của phiên B) | **PASS** |
| **TC06** | TTS chữ cái nền (`_pending_tts_token`) và frame nhả tay độc lập tuyệt đối giữa 2 phiên | **PASS** |
| **TC07** | Chuyển chế độ (`letters` → `digits`) trên phiên B chỉ hủy pending TTS của phiên B, giữ nguyên phiên A | **PASS** |
| **TC08** | Máy trạng thái hữu hạn chữ có dấu (`DiacriticPolledFSM`: `A + mũ -> Â`, `D + gạch -> Đ`) chạy song song 2 phiên | **PASS** |
| **TC09** | Nhận diện số 10 động (`Digit10RotationDetector`) cô lập hoàn toàn với phiên đang giữ số tĩnh `1` | **PASS** |
| **TC10** | Luồng `camera_frames` batch + frame nhả tay đơn lẻ + `clear_sentence` đồng bộ trên cùng một phiên | **PASS** |
| **TC11** | Cách ly Pilot Logging: frame của người dùng thường không bị ghi lẫn vào file JSONL của phiên Pilot | **PASS** |
| **TC12** | Cách ly dữ liệu Personal Calibration theo `X-Session-ID` (`/api/calibration/save_sample` & `/summary`) | **PASS** |
| **TC13** | Cách ly Word Debug theo `owner_session_id` (chặn ghi đè/dừng phiên của người khác bằng HTTP `409`) | **PASS** |
| **TC14** | Xử lý `X-Session-ID` sai định dạng (HTTP `400`) và request ẩn danh không header (cấp phiên `ephemeral_*`) | **PASS** |
| **TC15** | Phát hiện và từ chối mâu thuẫn giữa header `X-Session-ID` và body `session_id` bằng HTTP `400` | **PASS** |
| **TC16** | Frontend: Refresh cùng một tab trình duyệt giữ nguyên Session ID từ `sessionStorage` | **PASS** |
| **TC17** | Frontend: Mở tab mới từ tab cũ (`window.opener`) hoặc nhân bản tab (`BroadcastChannel`) tự xoay sang Session ID mới | **PASS** |
| **TC18** | Tự động thu hồi phiên hết hạn khi vượt quá `SESSION_TTL_SEC` | **PASS** |
| **TC19** | Thu hồi phiên cũ nhất theo thuật toán LRU khi chạm ngưỡng `MAX_SESSIONS` | **PASS** |
| **TC20** | Bảo vệ phiên đang có request xử lý (`in_flight > 0`) không bị thu hồi; trả HTTP `503` khi toàn bộ pool đều bận | **PASS** |
| **TC21** | Bảo toàn 100% độ chính xác nhận diện 29 chữ cái tiếng Việt (22 chữ tĩnh + 7 chữ có dấu động `Ă, Â, Đ, Ê, Ô, Ơ, Ư`) | **PASS** |
| **TC22** | Bảo toàn 100% độ chính xác nhận diện chữ số (`0`–`9` tĩnh + `10` động lắc cổ tay) | **PASS** |
| **TC23** | Bảo toàn 100% nhận diện Từ vựng QIPEDC Live DTW (8 từ chuẩn) và SSTCN Attention (3 chuỗi 30 khung) | **PASS** |
| **TC24** | Chịu tải đa luồng 2, 5, 10 phiên nhận diện đồng thời: 100% thành công, 0 lỗi trộn trạng thái | **PASS** |

---

## 5. Kết quả Kiểm thử Hồi quy Nhận diện & Bảo toàn Artifact AI

Đối chiếu trực tiếp bằng kịch bản `capture_baseline.py --mode compare` với dữ liệu [BASELINE_RESULTS.json](file:///d:/SIGN_LANGUAGE/docs/SESSION_ID/BASELINE_RESULTS.json):

- **Số lượng sai lệch nhận diện mới (`new_regressions_count`):** **`0`**
- **22 Chữ cái tĩnh (Single-frame & Camera Batch):** Khớp 100% từng frame (`sign`, `confidence`, `confirmed`, `new_token`, `tts_speak`, `sentence`).
- **7 Chữ cái có dấu động (`Ă`, `Â`, `Đ`, `Ê`, `Ô`, `Ơ`, `Ư`):** Khớp 100% kết quả gộp dấu (`replaced_token`, `new_token`, `tts_speak`, `sentence`).
- **11 Chữ số (`0`–`9` tĩnh & `10` động):** Khớp 100% trên cả luồng đơn khung và lô camera.
- **8 Từ vựng QIPEDC Live DTW (`mấy giờ?`, `ăn đủ`, `ăn vừa`, `xin lỗi`, `năn nỉ`, `khả năng`, `kỹ năng`, `vái lạy`) & 3 Chuỗi SSTCN (`W02196`, `W03990`, `D0440`):** Khớp 100% nhãn từ, điểm tương đồng / độ tự tin, danh sách Top-K ứng viên và khoảng cách DTW tới 4 chữ số thập phân.
- **Kiểm tra tính bất biến SHA-256 của toàn bộ trọng số AI & DTW Index (`all_ai_artifacts_untouched: true`):**
  - `backend/models/weights/sign_sstcn_attention_model.pth`: `2a8ddcc4d06c4f23aa7910caf77371848034dcdf8f4749d134c5894764cf9697` (Khớp 100%)
  - `backend/models/weights.pt`: `6965b4ffd9eed45c10317f0cc4eff453470ea4552c081f18ea997d74365907be` (Khớp 100%)
  - `backend/models/alphabet_static_head_v1.pt`: `cab8123e23ed41a6088ba1c6e80a8aaaa9a382663418cc669eacff834795c254` (Khớp 100%)
  - `backend/data/qipedc_reference/live_index.npz`: `c85ad330d3ecf5350d9b9ac888539bfc0b2cb474821e1b22b0f26cf9b40d3d89` (Khớp 100%)

---

## 6. Kết quả Kiểm thử Đa phiên Đồng thời, Độ trễ và Bộ nhớ RAM

### 6.1. Thử nghiệm đồng thời (2, 5, 10 phiên song song)
| Số phiên đồng thời | Tổng số Request | Thành công | Lỗi (5xx/4xx) | Số sự cố trộn trạng thái | Độ trễ P50 (ms) | Độ trễ P95 (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2 phiên** | 14 | 14 (100%) | 0 | **0** | `0.726 ms` | `3.185 ms` |
| **5 phiên** | 35 | 35 (100%) | 0 | **0** | `1.030 ms` | `5.136 ms` |
| **10 phiên** | 70 | 70 (100%) | 0 | **0** | `0.741 ms` | `8.594 ms` |

### 6.2. Đo lường Bộ nhớ RAM (Giới hạn Render Free = 512 MB)
- **RAM nền sau khi nạp toàn bộ Model AI & DTW Index:** `229.70 MB`
- **RAM sau khi khởi tạo 100 phiên hoạt động trong `SessionStore`:** `232.77 MB` (Tăng thêm chỉ **`+3.07 MB`** cho 100 phiên, tương đương ~31 KB/phiên)
- **RAM đỉnh (Peak RSS) trong suốt quá trình suy luận đa luồng:** `232.94 MB` (Chỉ chiếm **45.5%** giới hạn 512 MB của Render Free, còn dư hơn 279 MB an toàn).

---

## 7. Hướng dẫn Rollback về Baseline bằng Bản sao lưu Local

Nếu cần khôi phục nguyên trạng 100% mã nguồn trước TASK 1.1 mà không dùng Git, chạy lệnh PowerShell sau tại thư mục `D:\SIGN_LANGUAGE`:

```powershell
$files = @(
  "backend/app.py",
  "backend/vision/recognizer.py",
  "backend/models/alphabet_static_head.py",
  "backend/vision/word_debugger.py",
  "src/services/api.js",
  "src/services/wordDebugApi.js",
  "src/components/CameraSignRecognizer.jsx"
)
foreach ($f in $files) {
  Copy-Item -Path "docs/SESSION_ID/backup/$f" -Destination $f -Force
}
Remove-Item -Path "backend/tests/test_session_isolation.py", "tests/sessionIsolation.test.js" -Force -ErrorAction SilentlyContinue
```

---

## 8. Đánh giá Rủi ro Còn lại

1. **Giới hạn phần cứng của gói Render Free (0.1 vCPU, 512 MB RAM, 1 Worker):**
   - `MAX_SESSIONS = 256` đảm bảo `SessionStore` lưu giữ an toàn trạng thái của tối đa 256 tab người dùng đang mở (chỉ tốn ~8 MB RAM cho 256 phiên).
   - Tuy nhiên do Render Free chỉ cấp 0.1 vCPU, số lượng người dùng bật camera gửi khung hình suy luận liên tục tại đúng cùng một mili-giây trên Production thực tế vẫn phụ thuộc vào băng thông CPU của gói Free (khoảng 3–8 luồng camera liên tục cùng lúc). Khi cần mở rộng quy mô sự kiện lớn, chỉ cần nâng gói Render lên Starter (0.5–1 vCPU) mà không cần sửa đổi kiến trúc Session ID này.

---

## 9. Hướng dẫn Kiểm thử Thủ công trên Webcam Local cho TASK 1.2

Hệ thống đã sẵn sàng để bước sang **TASK 1.2 (Local Webcam Acceptance Test)**. Các bước kiểm tra nhanh trên máy local:

1. **Khởi động hệ thống Local:**
   ```powershell
   npm run build
   .\.venv\Scripts\python.exe -m uvicorn backend.production:app --host 127.0.0.1 --port 8000
   ```
2. **Mở 2 tab trình duyệt độc lập** cùng truy cập `http://127.0.0.1:8000`:
   - Mở DevTools (`F12` → tab **Application** → **Session Storage**): xác nhận khóa `vsl_session_id` trên Tab 1 và Tab 2 có 2 mã `sess_...` hoàn toàn khác nhau (kể cả khi chuột phải chọn **Duplicate Tab** trên Tab 1).
   - Mở DevTools → tab **Network**: xác nhận mọi request gửi tới `/api/recognize_landmarks`, `/api/recognize_sequence`, `/api/clear_sentence` đều đính kèm header `X-Session-ID`.
3. **Kiểm tra cách ly nhận diện và phụ đề:**
   - Trên Tab 1 chọn chế độ **Chữ cái**, ra ký hiệu chữ `A`, `B`, `C`.
   - Trên Tab 2 chọn chế độ **Chữ số**, ra ký hiệu số `1`, `2`, `5`.
   - Nhấn nút **Xóa câu** trên Tab 1: xác nhận phụ đề trên Tab 1 được xóa sạch trong khi phụ đề trên Tab 2 vẫn giữ nguyên.
   - Nhấn `F5` (Refresh) trên Tab 1: xác nhận `vsl_session_id` trong `sessionStorage` của Tab 1 được giữ nguyên.

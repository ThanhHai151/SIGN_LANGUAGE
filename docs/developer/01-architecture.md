# 01 — System Architecture

Trạng thái: **APPROVED** · Task: **DEV-DOC-02** · Đối chiếu: **2026-12-04 (Asia/Saigon)**.

Rà soát nội bộ: **DEV-DOC-08** · [coverage/review dispositions](DOCUMENTATION_STATUS.md#final-audit-dev-doc-08) · Owner APPROVED ngày **2026-12-05 (Asia/Saigon)** trong phạm vi tài liệu.

Căn cứ là gói Local App tại gốc workspace và [Source Baseline](00-source-baseline.md). Các đường dẫn code span tính từ gốc gói. `VERIFIED` dưới đây là xác minh tĩnh từ source/artifact; không chạy App. `ACTIVE` chỉ reachability hiện hành; một nhánh được gọi vẫn có thể mang tính chất `LEGACY`. Quy chuẩn: [DOCUMENTATION_SPEC.md](DOCUMENTATION_SPEC.md).

Bổ sung DEV-DOC-04: Git source được dùng hỗ trợ các frontend branches BEHAVIOR_MATCHED theo [Source Compatibility Reference](00-source-baseline.md#source-compatibility-reference); Local vẫn là đối tượng chính. [Camera & Landmarks](05-camera-and-landmarks.md) và [Recognition Pipelines](06-recognition-pipelines.md) chi tiết các flow dưới đây. Không cập nhật kiến trúc theo Web deployment hoặc reconstructed checkpoint.

## 1. System Overview

VSL Connect AI cung cấp giao tiếp hai chiều giữa ký hiệu và văn bản. Browser thực hiện capture, tracking và hiển thị; Python cung cấp local HTTP API, recognition và truy cập tài nguyên. Các chức năng có điều kiện riêng:

| Phạm vi | Hành vi có bằng chứng | Điều kiện / giới hạn |
| --- | --- | --- |
| Sign-to-Text | Landmarks/sequence từ browser được phân loại theo mode và chuyển thành kết quả ứng viên/token | Camera, tracker, backend và validation phải đáp ứng; prediction chưa đồng nghĩa chốt phụ đề |
| Text-to-Sign | Văn bản được phân giải thành sequence từ/cụm từ hoặc đánh vần | Theo lexicon, motion/pose được phép và fallback; không phải model dịch ngôn ngữ tổng quát đã được đánh giá |
| Dictionary/media | Tra cứu lexicon, video/ảnh tham chiếu qua media service | Cache hoặc nguồn mạng; catalog không đồng nghĩa video đã nằm local |
| Avatar 3D | Frontend có robot và avatar Mixamo, điều khiển playback | Hai renderer có cách dùng motion/symbol riêng; không mặc định coverage ngang nhau |
| Calibration | Lưu mẫu có nhãn và personal reference theo profile | Tính năng OPTIONAL; không thấy cập nhật model weights trong API lưu mẫu |
| Diagnostics | Pilot logging, WordDebugger và dữ liệu evaluation do frontend gửi | Tính năng OPTIONAL, có owner/session control; không thay benchmark/test suite |
| Desktop runtime | Python local server, static frontend, guard và shutdown endpoint | Launcher lifecycle chưa đầy đủ source; backend source không tự chứng minh đóng browser sẽ dừng process |

Bằng chứng: A01–A14 tại mục 11. Các con số model/resource và checksum giữ tại baseline, không lặp lại thành yêu cầu hiệu năng hoặc accuracy.

## 2. Architectural Style

| Khía cạnh | Kết luận và bằng chứng | Mức xác minh |
| --- | --- | --- |
| Client–Server | Browser `fetch()` tới FastAPI; dữ liệu JSON và media response đi qua HTTP boundary | VERIFIED — A01, A04, A05 |
| Local HTTP service | `main()` cấu hình Uvicorn trên loopback, một worker; frontend và API dùng cùng server trong desktop path | VERIFIED — A02, A03; trạng thái browser khi chạy chưa kiểm thử |
| Phân lớp trách nhiệm | Có API orchestration, recognition/NLP services và resource/model helpers | INFERRED là cách mô tả tổ chức code; `app.py` còn xử lý I/O/decision và gọi utilities trực tiếp, chưa có bằng chứng về ranh giới lớp được cưỡng chế |
| Processing pipeline | Tracking → chuẩn bị landmarks → API → gate/classifier/matcher → validation → frontend acceptance | VERIFIED — call sites A01, A04, A06, A08; mỗi mode có nhánh khác nhau |
| Hybrid recognition | Kết hợp luật hình học, static head, SSTCN và DTW, sử dụng theo mode/điều kiện | VERIFIED — A01, A06–A08; không coi mọi request đều chạy tất cả model |

Backend chính trong desktop path là một tiến trình Python với model/state trong RAM. Browser là boundary xử lý riêng. Model/service ở đây là thành phần trong source/process, không có bằng chứng chúng được triển khai thành các dịch vụ mạng độc lập.

## 3. System Context & Component Architecture

### 3.1. Sơ đồ tổng thể

```mermaid
flowchart LR
    L["Launcher executable"] -. "INFERRED: gọi interpreter / mở shell" .-> P["Desktop entry + Uvicorn"]
    L -. "INFERRED: browser App Mode" .-> B["Browser frontend"]
    P --> S["StaticFiles: app/dist"]
    S --> B
    B --> T["MediaPipe web: tracking"]
    T --> B
    B <-->|"HTTP JSON / media"| API["FastAPI app"]
    P --> API
    API --> R["Recognition + SessionStore"]
    R --> AI["Classifiers / SSTCN / DTW"]
    API --> N["NLP + lexicon"]
    API --> M["Dictionary / media / motion"]
    AI --> RES["Bundled AI resources"]
    N --> RES
    M --> RES
    API --> U["User storage: optional writes"]
    M --> U
    M -->|"cache miss / feature request"| Q["External QIPEDC media"]
    B --> V["Robot / Mixamo rendering + speech"]
```

Chú thích: sơ đồ gộp production layer vào Python local server để dễ đọc; không biểu diễn thứ tự startup. Cạnh chấm từ launcher là suy luận từ binary strings, không xác minh lifecycle. Các cạnh service là quan hệ gọi/đọc tài nguyên trong process; ghi user storage và tải media chỉ xảy ra theo tính năng. Căn cứ A01–A10, A14. Mermaid được biên soạn và rà cấu trúc, **chưa kiểm tra render**.

### 3.2. Trách nhiệm, boundary và dependencies

Các path trong bảng là từ gốc gói; entry/call sites tương ứng được liên kết tại mục 11. Mức VERIFIED áp dụng cho source/static artifact, không phải kết quả runtime.

| Thành phần | Vị trí / entry | Caller | Dependencies và dữ liệu giao tiếp | Trách nhiệm | Sử dụng / mức |
| --- | --- | --- | --- | --- | --- |
| Launcher | `VSL_Connect_AI.exe` | Người khởi chạy gói | Embedded Python, browser; binary strings có env/URL/command | Điều phối portable shell | UNKNOWN về lifecycle đầy đủ; INFERRED về lệnh gọi (A14) |
| Browser frontend | `app/dist/index.html`; `app/dist/assets/index-Dm3ci2eu.js` | StaticFiles / browser | MediaPipe, API, browser storage, WebGL/speech; JSON/media | UI, capture, windowing, acceptance, playback | ACTIVE; VERIFIED artifact (A04) |
| Desktop entry | `app/desktop/server_entry.py`, `main()` | Python module entry; launcher suy luận | Env, production app, Uvicorn; HTTP headers/meta | Loopback config, guard, desktop routes, static remount | ACTIVE; VERIFIED source (A02) |
| Production layer | `app/backend/production.py`, module import/startup | Desktop import hoặc ASGI entry | `backend.app`, QIPEDC index, StaticFiles | Warm background, health, mount frontend | ACTIVE theo desktop path; self-ping OPTIONAL theo env (A03) |
| FastAPI app | `app/backend/app.py`, `app` và routes | Production / Uvicorn | Recognizer, scope, NLP, resources; request/response models | Validation và orchestration | ACTIVE; VERIFIED source (A01) |
| Recognition engine | `app/backend/vision/recognizer.py`, `VSLRecognizer` | Recognition routes | Models, classifiers, preprocessing, session; landmarks/sequence → result | Suy luận theo mode, temporal state, token events | ACTIVE; nhánh compatibility mang tính LEGACY (A06) |
| AI models / matching | `app/backend/models/sstcn_model.py`, `app/backend/models/alphabet_static_head.py`, `app/backend/models/sign_model.py`; `app/backend/vision/qipedc_live.py` | Recognizer / sequence orchestration | Weights, mapping, reference index; tensor/features/scores | SSTCN/static classification, template matching | ACTIVE hoặc OPTIONAL theo nhánh; VERIFIED (A07, A08) |
| NLP | `app/backend/nlp/text_to_vsl.py`, `text_to_vsl_glosses()` | `convert_text_to_sign()` | Lexicon, compounds, motion IDs, letter clips; text → sequence | Phrase resolution và spelling fallback | ACTIVE; VERIFIED (A05) |
| Dictionary/media | `app/backend/models/lexicon.py`, `video_cache.py` | API, NLP, word scope/matching | Bundled JSON, cache, QIPEDC HTTP; entries/media bytes | Lookup, eligibility/resource resolution, cached media | ACTIVE; tải mạng OPTIONAL theo cache miss (A09) |
| Avatar/motion | Bundle renderers; `app/backend/models/motion_learn.py`, `learn()` | Text-to-Sign UI, motion routes | GLB, keyframes, pose/symbol, raw landmarks | Browser render; Python retarget/lưu motion khi học | Renderer ACTIVE theo lựa chọn; learn OPTIONAL (A04, A10) |
| Resources | `app/backend/data/`, `app/backend/models/`, `app/dist/vendor/` | Loaders, services, browser | Weights/JSON/NPY/NPZ/JS/WASM/models | Tài nguyên đọc và contract tương ứng | ACTIVE theo lookup; file có mặt không chứng minh mọi entry được dùng (A07–A10) |
| User data | Được backend dẫn xuất từ `VSL_DATA_DIR` hoặc fallback source-relative | Cache/calibration/diagnostics/motion writers | File media, samples, references, logs, learned motion | Persistence theo tính năng | OPTIONAL writes; VERIFIED source; không đọc nội dung cá nhân (A09–A12) |
| Session management | `app/backend/vision/recognizer.py`, `SessionStore`, `_SessionLease` | API `_lease_for_client()` | Root models, session clone, locks/counters | Isolate trạng thái nhận diện theo client | ACTIVE; VERIFIED (A01, A06) |
| Calibration | `app/backend/app.py`, `save_calibration_sample()`; `app/backend/vision/personal_words.py` | API/frontend calibration | Labeled sequence/profile → NPY/NPZ/JSON | Lưu samples hoặc matching references | OPTIONAL; VERIFIED (A11) |
| Diagnostics | `app/backend/vision/pilot_logger.py`, `word_debugger.py` | Recognition flags/API/debug UI | Events, sequences, manifest/evaluation → files | Quan sát và thu thập dữ liệu chẩn đoán | OPTIONAL; VERIFIED; không coi là automated evaluation đầy đủ (A12) |

## 4. Application Startup Flow

### 4.1. Thứ tự và các pha

| Pha | Thứ tự có bằng chứng | Điểm cần giữ đúng |
| --- | --- | --- |
| Launcher | Binary có `python.exe`, `-m desktop.server_entry`, App Mode/browser và env names | INFERRED; chưa biết đầy đủ working directory, port probing, instance reuse và timing mở browser |
| Python/module entry | Interpreter dùng `_pth`; module desktop import FastAPI/Uvicorn rồi gọi `main()` | Dependency import có thể lỗi trước khi vào `main()`; không có kiểm thử import App trong task |
| Environment trong `main()` | Bổ sung `app` vào `sys.path`; đọc port/token; đặt desktop/production mode, thread defaults, prefetch default; seed reference, optional data dir và frontend dir | Đặt trước import backend; `VSL_DATA_DIR` rỗng không tự chọn `user_data/` trong Python entry |
| Import-time backend | Import `backend.production` → `backend.app`; `recognizer = VSLRecognizer()` gọi loader SSTCN, MLP, static head | Nạp model xảy ra trước `server.run()` và startup events, không đợi request đầu tiên |
| Import-time registration | `backend.app` đăng ký routes/startup; production đăng ký handler, health và mount `app/dist` | Production mount được thực hiện ngay khi import |
| Desktop registration | `main()` thêm loopback guard, meta/shutdown; gỡ mount tên `frontend` và mount lại sau desktop routes nếu frontend dir tồn tại | Thứ tự này tránh static catch-all đứng trước desktop routes |
| ASGI startup | Uvicorn chạy handler `app.warm_common_videos()`, sau đó production startup handler đã đăng ký | Handler đầu gọi `_active_index()` đồng bộ; không phải chỉ có warm background |
| Background startup | `start_production_background_tasks()` tạo daemon `_warm_qipedc_index()`; self-ping chỉ nếu có external URL và enabled | Thread cập nhật indexed count; callback không đợi thread xong |
| Request-time | Static frontend/assets, API health, tracking và recognition theo request | Readiness server/model không chứng minh camera/renderer hoặc mọi tính năng hoạt động |

Mặc định desktop `VSL_PREFETCH=0` chỉ bỏ **video prefetch**, không bỏ bước `_active_index()` phía trước trong `warm_common_videos()`. Warm index nền ở production là cơ chế bổ sung; index còn được lookup/load theo request qua helper cache. Hai handler bỏ qua trong các điều kiện test được source ghi rõ (A01, A03, A08).

```mermaid
sequenceDiagram
    participant L as Launcher
    participant D as Python desktop.main
    participant P as backend.production
    participant A as backend.app
    participant R as Recognizer / loaders
    participant U as Uvicorn
    participant Q as QIPEDC index
    L-->>D: INFERRED: embedded Python -m desktop.server_entry
    D->>D: Configure env, paths and optional data directory
    D->>P: Import module
    P->>A: Import app, recognizer
    A->>R: VSLRecognizer(): load models at import time
    R-->>A: Return models/state or raise startup error
    A-->>P: App + registered routes/startup handler
    P-->>D: Production routes/startup + static mount
    D->>D: Register desktop guard/routes; remount static last
    D->>U: server.run()
    U->>A: Startup: warm_common_videos()
    A->>Q: _active_index() synchronously
    Q-->>A: Index / unavailable / handled error
    U->>P: Startup: start_production_background_tasks()
    P->>Q: Start daemon: indexed_entry_ids()
    Note over U,Q: Background count may still be pending
    U->>U: Serve static and API requests after startup
```

Sơ đồ là thứ tự source registration/call ở desktop path, A01–A03, A06–A08. Cạnh launcher là suy luận; không biểu diễn browser đã mở hoặc daemon đã kết thúc. Chưa render Mermaid, chưa đo startup runtime.

### 4.2. Nhánh lỗi và readiness

| Tình huống | Hành vi source / giới hạn |
| --- | --- |
| `VSL_PORT` không chuyển được sang integer, data dir không tạo được, dependency import lỗi | Có thể dừng trước khi server phục vụ; chưa xác minh UI thông báo launcher |
| SSTCN weights không hợp lệ/không nạp được | `load_sstcn_model(..., allow_untrained=False)` raise `RuntimeError`; khởi tạo App có thể thất bại (A07) |
| MLP weights hoặc static head lỗi | MLP loader để `has_weights=False`; recognizer bắt lỗi static head và ghi trạng thái; các nhánh fallback còn tùy mode (A06, A07) |
| `app/dist` thiếu/không hợp lệ | Production gọi `StaticFiles` ngay khi import; không suy ra `VSL_FRONTEND_DIR` override có thể cứu lỗi trước desktop remount |
| DTW warm-up không có index/lỗi | Handler có đường bắt lỗi hoặc trả unavailable; không ép health fail chỉ vì DTW thiếu |
| Bind port hoặc browser permission/render lỗi | Chưa runtime test; không khẳng định launcher tự phục hồi |

`/healthz` tính HTTP 200/503 từ `recognizer.sstcn_model.has_weights`. Nó trả thêm index availability/count nhưng không dùng chúng làm cùng điều kiện `ready`. `/api/desktop/meta` cũng dùng SSTCN flag; `/api/health` trả metadata hệ thống. Chưa có bằng chứng health này kiểm tra toàn bộ pipeline, camera, WebGL, TTS hoặc tài nguyên media. Endpoint shutdown yêu cầu instance header phù hợp và đặt `server.should_exit`; không đủ chứng minh mọi cách đóng browser đều gọi endpoint (A01–A03).

## 5. Sign-to-Text Data Flow

### 5.1. Phân công frontend/backend

Browser lấy webcam qua `getUserMedia()`, chạy MediaPipe web, làm mượt/bridge tracking, gom landmarks và timestamps. Tracker Tasks Vision có nhánh GPU → CPU và fallback legacy. Trong mode words, frontend cần pose và hai hand streams để đóng gói 75 joints; khi không có tracker phù hợp có nhánh dừng dự đoán. Dữ liệu nhận diện chính gửi qua HTTP là **tọa độ, timestamps và metadata**, không phải luồng webcam video liên tục (A04).

API `/api/recognize_landmarks` nhận một frame hoặc batch có thứ tự cho camera letters/digits; `/api/recognize_sequence` nhận sequence cho recognition động. Endpoint ảnh Base64 `/api/recognize_frame` có riêng nhưng chỉ phát hiện tay sơ bộ bằng OpenCV; chưa thấy nó là đường camera recognition của bundle hiện tại (A01).

| Mode / đường gọi | Backend processing | Frontend acceptance | Sử dụng |
| --- | --- | --- | --- |
| `letters` → landmark API | Alphabet geometry, static head theo gating, dấu động/FSM, temporal voting và token events | Hiển thị prediction; cập nhật subtitle/speech theo confirmation/event | ACTIVE theo UI; VERIFIED static |
| `digits` → landmark API | Digit classifier, các nhánh số 0/số 10, temporal state | Dùng result/token events; không trộn state camera letters/digits | ACTIVE theo UI; VERIFIED static |
| `words`, `live_words=true` → sequence API | Motion/quality gate → QIPEDC/DTW theo scope → SSTCN fallback/tie-break có điều kiện → scope/corroboration | Consensus, release/flush, chống lặp; một số candidate cần người dùng chọn | ACTIVE theo UI; VERIFIED static |
| Sequence không live | Gate khi words; gọi `predict_sequence()` theo điều kiện; backend có thể confirm | UI vẫn kiểm tra response và state hiện tại | Reachable; điều kiện caller cần giữ trong contract |
| `letters_numbers`, `sentence` hoặc nhánh mặc định tổng quát | Recognizer còn geometry/MLP/dual-hand và mode filters | Không đồng nhất với các mode UI chuyên biệt | Nhánh compatibility mang tính LEGACY nhưng vẫn reachable trong source; UI exposure đầy đủ UNVERIFIED |

Phạm vi bảng là architecture (A01, A04, A06, A08). Công thức, feature vector và threshold tại [Recognition Pipelines](06-recognition-pipelines.md); model/resources tại [chương07](07-models-and-ai-resources.md), data/training tại [chương09](09-data-preparation-and-training.md).

**REV-02 — lease scope:** `_lease_for_client()` chỉ bao các đường landmark/camera và nhánh SSTCN/tie-break tương ứng. Sequence minimum-length/motion rejection và QIPEDC accepted/scope-rejected early returns có thể xảy ra trước lease/epoch check. Không mô tả mọi recognition request đều giữ session lease hoặc có global stale-response filter; sơ đồ dưới gộp branch, không là guarantee toàn request.

```mermaid
flowchart TD
    C["Webcam in browser"] --> T["MediaPipe web tracker"]
    T --> F["Frontend smoothing / window / timestamps"]
    F --> K{"Recognition mode"}
    K -->|"letters / digits: landmarks JSON"| A["Landmark API + session lease"]
    A --> CL["Mode classifiers + temporal confirmation"]
    K -->|"words: sequence JSON"| W["Sequence API: quality / motion gate"]
    W --> D["QIPEDC DTW matching, if eligible"]
    D -->|"conditional fallback / tie-break"| S["SSTCN"]
    D --> V["Scope / tracking / result validation"]
    S --> V
    CL --> R["Prediction / candidate / token response"]
    V --> R
    R --> E["Frontend epoch / generation checks and acceptance"]
    E --> O["Accepted subtitles / optional speech"]
```

Sơ đồ gộp các đường trả `NEUTRAL`/lỗi để giữ ngắn; DTW không luôn gọi SSTCN, gate có thể trả sớm. Nhánh SSTCN live còn phải được QIPEDC corroboration khi source yêu cầu. Căn cứ `recognize_landmarks()`, `recognize_sequence()`, `predict_sequence()` và bundle markers `/api/recognize_*`, `gesture_complete`, `requires_user_confirmation` (A01, A04, A06, A08). Chưa render Mermaid.

### 5.2. Prediction, confirmation và error boundary

Một `sign` hoặc confidence cao chưa chứng minh frontend đã chấp nhận token. Live QIPEDC result có thể trả `confirmed=False`, `new_token=None`; frontend xử lý consensus, manual suggestion và cooldown trước khi ghi subtitle. SSTCN không được corroborate có thể bị đổi thành `NEUTRAL`. Letters/digits còn có confirmation/event IDs và TTS deduplication (A01, A04, A06).

Wrapper landmark trong bundle có nhánh lỗi trả `backend_error=true` cùng fallback data và `success=true`; không chỉ kiểm tra trường `success` để suy ra nhận diện backend thành công. Wrapper text-to-sign cũng có fallback tokenizer phía client khi API lỗi. Toàn bộ hành vi UI trong lỗi mạng cần runtime test và contract review ở DEV-DOC-03; fallback không phải bằng chứng model đã chạy (A04, markers `backend_error`, `Fallback to client-side text tokenizer`).

## 6. Text-to-Sign Data Flow

1. UI nhận text gõ hoặc transcript từ browser Speech Recognition. API backend nhận text, không nhận raw microphone audio trong đường này.
2. Bundle gọi `/api/text_to_sign`; `convert_text_to_sign()` gọi `text_to_vsl_glosses()` và trả sequence cùng tổng duration/token count.
3. NLP chuẩn hóa text, tra phrase theo lexicon, ưu tiên cụm phù hợp, xử lý compound/stopword và số. Các nhánh không có ký hiệu dùng `_spell_items()`; spelling hiện bỏ dấu thanh theo implementation, không mặc định mọi dấu thanh được phát trong câu.
4. `_vocab_item()` / `_letter_item()` tạo các trường motion, pose, symbol, video và spelling phục vụ frontend. `robot_pose_key()`/motion eligibility giới hạn việc dùng tài nguyên; có entry không đồng nghĩa có pose đã xác minh.
5. Robot dùng `motion_id` để lấy `/api/motion/{motion_id}`; `resolve_motion_path()` ưu tiên learned user motion rồi bundled; `frames_to_keyframes()` chuyển format trả về.
6. Browser chọn robot hoặc Mixamo. Bundle có robot keyframe playback/spelling fallback; Mixamo nạp `app/dist/models/avatar.glb` và dùng symbol/pose adapter (`avatar_symbol`, `gloss`, `token`). Không khẳng định Mixamo phát mọi motion của robot tương đương.

```mermaid
flowchart TD
    I["Text / browser transcript"] --> API["POST text_to_sign"]
    API --> N["NLP: phrase and word resolution"]
    N --> L["Lexicon + permitted motion / pose lookup"]
    L -->|"unresolved or unusable branch"| SP["Spelling items"]
    L --> SQ["Sequence items"]
    SP --> SQ
    SQ --> UI["Frontend playback selection"]
    UI -->|"robot + motion_id"| M["Motion API: user then bundled resource"]
    M -->|"usable keyframes"| R["Robot keyframes"]
    M -->|"fetch failure: per-step fallback"| RP["Hand pose or REST; no automatic spelling"]
    UI -->|"no motion_id: pose or temp-spell predicate"| RF["Conditional pose / spelling / REST"]
    UI -->|"avatar mode"| AV["Mixamo GLB + symbol adapter"]
    SQ -->|"media available, optional"| V["Reference video / dictionary display"]
```

Căn cứ A01, A04, A05, A09, A10. Sơ đồ mô tả lựa chọn theo dữ liệu, không bảo đảm mọi item có tất cả nhánh. Motion fetch fail khi step vẫn có motion_id không tự thỏa isTempSpell; chi tiết tại [chương08](08-text-to-sign-and-3d.md#43-static-poses-và-missing-resource). Chưa render Mermaid.

Nhánh học motion là OPTIONAL: khi ở **robot mode**, bundle có logic tìm item có `video_id` nhưng chưa có `motion_id`, trích landmarks từ video trong browser và POST `/api/motion/learn`. `motion_learn.learn()` ghi raw motion, retarget, lưu motion và thử tạo descriptions; mô tả lỗi không nhất thiết chặn motion thành công. Nếu chưa học được, frontend có thể đánh vần; video là tham chiếu/media bổ trợ, không mặc định tự thay thế mọi lỗi render. Backend cũng có bulk import endpoint, không coi đó là workflow build hoặc training đã kiểm chứng (A01, A04, A10).

## 7. Communication & State Management

| Boundary / state | Cơ chế có bằng chứng | Giới hạn |
| --- | --- | --- |
| HTTP | Bundle dùng relative API base và JSON `fetch`; static/API cùng origin ở desktop; media trả binary/Range | Chi tiết schemas/status codes thuộc DEV-DOC-03 |
| Desktop access | Loopback bind, Host/Origin/Referer middleware; shutdown có instance header | Không coi guard là user authentication hoặc đầy đủ audit bảo mật |
| Client identity | `_resolve_request_session()` đọc header/body, kiểm tra xung đột; camera fallback; ephemeral session khi thiếu identity theo điều kiện | Không phải mọi request thiếu session đều bị reject; enforced header và internal-test branch khác nhau |
| Shared resources | Root recognizer nạp model; `_create_session_clone()` chia sẻ SSTCN/MLP/static head/alphabet classifier | Sharing model không có nghĩa chia sẻ toàn bộ temporal state |
| Session state | Clone reset histories, FSM, digit detector, tokens/epoch; `_SessionLease` giữ active count và per-session lock | Process-local, không có persistence hay multi-worker coordination được chứng minh |
| Lifecycle | `SessionStore` có TTL/LRU, không evict active entry; capacity error khi không còn idle slot; ephemeral clone dùng một lần | Cleanup theo call path, không mặc định có timer nền; không suy ra hỗ trợ vô hạn client |
| Camera state | `predict_camera_frames()` giữ camera temporal state riêng bên trong client recognizer | Camera ID và client session ID là hai lớp; không dùng thay nhau một cách mặc định |
| Browser state | Bundle dùng `sessionStorage` cho session/epoch, `localStorage` cho calibration profile; có `BroadcastChannel` conflict handling | Không đọc storage/profile thực; origin/port thay đổi có thể cần kiểm thử hành vi storage |
| Stale response | Backend so `sentence_epoch` với clear epoch; frontend còn generation/mode/topic/window checks | Epoch bảo vệ clear/reset theo phạm vi source; không mô tả như global ordering mọi API |

Request recognition đi qua resolve identity → validation → lease → xử lý → result → release lease. Một số gate/template branch trả kết quả trước khi cần gọi session model; vì vậy không nói mọi DTW request đều lấy model lease. `clear_sentence()` tăng/điều chỉnh epoch theo implementation; frontend bỏ kết quả thuộc state cũ trước khi chốt subtitle (A01, A04, A06).

Calibration profile khác recognition session: nhánh có profile lưu reference qua `personal_words.save_reference()` rồi có thể bổ sung `match_live_words()` cho completed gesture; nhánh khác lưu NPY/metadata theo label/session. Endpoint không gọi optimizer hoặc cập nhật checkpoint. Diagnostics có các trạng thái logger/root owner riêng; không mặc định chúng là state riêng biệt hoàn toàn cho mọi client (A01, A06, A11, A12).

## 8. Storage & Resource Architecture

| Loại | Reader / writer | Vị trí và điều kiện |
| --- | --- | --- |
| Bundled weights/mapping | Model loaders, recognizer | `app/backend/models/`; đường mặc định và override SSTCN; không được xem user samples là weights mới |
| Lexicon/quality/letter clips | Lexicon/NLP/scope readers | `app/backend/data/`; lexicon chính luôn bundled theo `_DATA_ROOT`, không tự chuyển theo `VSL_DATA_DIR` |
| Bundled reference/index | QIPEDC readers | `app/backend/data/qipedc_reference/`; desktop đặt seed env; compatibility/schema checks trước khi dùng |
| Frontend runtime resources | Browser via StaticFiles | `app/dist/vendor/`, `app/dist/models/`, assets; WASM/task files ở browser khác Python MediaPipe |
| Media cache | `video_cache.ensure_cached()` ghi, media API đọc | Dưới `VSL_DATA_DIR/media_cache` nếu có env, nếu không fallback `app/backend/data/media_cache` (thư mục phát sinh, có thể chưa tồn tại); tải mạng theo cache miss |
| Learned motion/descriptions | `motion_learn.learn()` ghi; lexicon/motion API đọc | `motions`, `raw_motion`, `sign_descriptions.json` dưới data root đã chọn; reader ưu tiên user motion, merge descriptions với bundled |
| Personal calibration | API/personal_words ghi; matcher đọc | Dưới `personal_calibration`, phân biệt live profile refs và NPY samples; không kiểm tra nội dung cá nhân |
| Diagnostics/evaluation | PilotLogger, WordDebugger, API ghi | Đường dẫn dưới data root tương ứng; OPTIONAL khi bật tính năng/flags hoặc gọi endpoint |
| In-memory | SessionStore, model/index/lookup caches, frontend playback state | Mất khi process/tab kết thúc; không phải database |
| Browser storage/profile | Browser và launcher theo điều kiện | Storage keys xác minh từ bundle; profile filesystem/lifecycle launcher chưa xác minh đầy đủ |
| External resources | Media service/browser features, optional production self-ping | QIPEDC khi chưa cache; Speech Recognition phụ thuộc browser/network; self-ping chỉ khi env bật và URL có mặt |

`VSL_DATA_DIR` được nhiều module chụp vào constant **khi import**. Desktop cấu hình trước import backend; đổi env sau import không tự cập nhật những constant đó. Python entry không tự triển khai đầy đủ logic chọn local `user_data/` rồi fallback theo hướng dẫn; phần chọn thư mục của launcher còn INFERRED/UNVERIFIED. Path do người cấu hình chỉ định cần quyền ghi; không kiểm thử fallback trong task (A02, A09–A12).

## 9. Dependency & Modification Impact

Các hàng là phạm vi cần đánh giá khi có task sửa trong tương lai, không phải thay đổi đã thực hiện.

| Thay đổi | Phụ thuộc đã truy vết / tác động | Phần cần kiểm chứng sau sửa |
| --- | --- | --- |
| SSTCN checkpoint | Loader đọc state/config/mapping/preprocessing; recognizer topic/scope/result resolution và readiness dùng model metadata | Load contract, mapping, preprocessing, output labels và health; không chỉ đổi file (A06–A08) |
| Preprocessing | `predict_sequence()`, skeleton normalization/resampling và reference/matcher preprocessing | Tương thích training/checkpoint, tracker input và schema; không ép SSTCN legacy sang v2 (A06–A08) |
| DTW index | `index_feature_schema()`, compatibility gate, cached loader, indexed IDs và allowed word scope | Feature 24×H×28 tại chương 06; generation/schema tại chương 09 (A08) |
| API response schema | Frontend subtitle, consensus, manual candidates, TTS và errors dùng trường result cụ thể | Backend-client contract, legacy/fallback và stale handling (A01, A04) |
| Class mapping | Loader và output resolution nối model index với lexicon/scope | Giữ mapping cùng weights; không đồng nhất mapping 84/102/22 lớp (A06, A07, A09) |
| Lexicon | NLP, dictionary, SSTCN links, scope, video/motion resolution | Keys, IDs, region eligibility và cache invalidation; có cache nên không mặc định sửa JSON được reload ngay (A05, A08, A09) |
| Frontend tracker | Smoothing, assignment hands, 75-joint layout, timestamps và sequence windows | Mismatch dữ liệu đầu vào ảnh hưởng cả gate/DTW/SSTCN; cần frontend source và test (A04, A06, A08) |
| Desktop runtime config | `_pth`, env trước import, static mount, loopback guard, data paths và single-process state | Khởi động, bind, permissions, guard, resource lookup và lifecycle; nhiều worker cần đánh giá lại process-local state (A02, A03, A06) |

## 10. Known Limitations

- Gói Local chỉ có minified bundle; Git source bổ sung selected compatible branches theo audit. Exact Portable source/build provenance và source map vẫn thiếu.
- Launcher thiếu source: không xác minh trọn vẹn browser lifecycle, fallback data dir, port retry, crash recovery hoặc process cleanup.
- Không chạy App: chưa xác nhận startup events hoàn tất, dependency import của App, camera/tracker delegate, model load/inference, HTTP response thực, storage hoặc shutdown.
- `digit_aggregator.py` chưa có call site được xác định trong khảo sát; giữ UNKNOWN. Không gắn EXPERIMENTAL cho thành phần chỉ dựa tên file.

Final audit đối chiếu lại imports/callers trong 34 Python files L: không có App caller cho `models/fingerspelling_sequence.py` hoặc `vision/digit_aggregator.py`. Cả hai là source utilities có mặt, lifecycle App **UNKNOWN**, không thuộc active digits/SSTCN pipeline; inventory tách riêng tại chương 07. Empty desktop/__init__.py là package marker, không có flow cần mô tả riêng.
- DTW raw shapes `uni_features=(4695,24,1,28)`, `bi_features=(19096,24,2,28)` được DEV-DOC-04 xác minh là variants/time/hands/features, 28D mỗi tay; [chương06](06-recognition-pipelines.md) mô tả công thức/masks/DP. Chưa inference hoặc benchmark.
- Kiến trúc Web/Render chỉ là bối cảnh do Owner cung cấp; các nhánh Render trong local source không chứng minh deployment Web hiện tại.

## 11. Evidence and References

| ID | Source / artifact | Symbols / markers được dùng |
| --- | --- | --- |
| A01 | [app/backend/app.py](../../app/backend/app.py) | `recognizer`, `warm_common_videos()`, recognition/text/media/motion/calibration routes, `_resolve_request_session()`, `_lease_for_client()`, `clear_sentence()` |
| A02 | [app/desktop/server_entry.py](../../app/desktop/server_entry.py) | `main()`, `desktop_loopback_guard()`, `desktop_meta()`, `desktop_shutdown()`, `uvicorn.Config` |
| A03 | [app/backend/production.py](../../app/backend/production.py) | `_warm_qipedc_index()`, `start_production_background_tasks()`, `healthz()`, module `StaticFiles` mount |
| A04 | [frontend bundle](../../app/dist/assets/index-Dm3ci2eu.js), [index](../../app/dist/index.html) | `getUserMedia`, tracker factory `Ri`, `new bi`, `/api/recognize_*`, `gesture_complete`, `requires_user_confirmation`, `backend_error`, `sessionStorage`, `BroadcastChannel`, `avatar.glb`, robot-mode guard và `Fallback to client-side text tokenizer`; minified names chỉ có nghĩa trong artifact này |
| A05 | [app/backend/nlp/text_to_vsl.py](../../app/backend/nlp/text_to_vsl.py) | `text_to_vsl_glosses()`, `_resolve()`, `_usable()`, `_vocab_item()`, `_letter_item()`, `_spell_items()` |
| A06 | [app/backend/vision/recognizer.py](../../app/backend/vision/recognizer.py) | `VSLRecognizer`, `SessionStore`, `_SessionLease`, `_create_session_clone()`, `predict_camera_frames()`, `predict_sequence()`, `_predict_landmarks_impl()`, `clear_sentence()` |
| A07 | [SSTCN loader](../../app/backend/models/sstcn_model.py), [MLP loader](../../app/backend/models/sign_model.py), [static head](../../app/backend/models/alphabet_static_head.py) | `load_sstcn_model()`, `get_trained_model()`, `load_static_alphabet_head()` |
| A08 | [app/backend/vision/qipedc_live.py](../../app/backend/vision/qipedc_live.py), [practice/gate](../../app/backend/vision/qipedc_practice.py), [word scope](../../app/backend/vision/word_scope.py), [normalization](../../app/backend/vision/skeleton_norm.py) | `_active_index()`, `index_path()`, `_compatible_index()`, `index_feature_schema()`, `match_live_words()`, `corroborate_sstcn_entry()`, `analyze_live_words()`, `validate_word_result_scope()` |
| A09 | [app/backend/models/lexicon.py](../../app/backend/models/lexicon.py), [media service](../../app/backend/models/video_cache.py) | `load_lexicon()`, `resolve_motion_path()`, `sign_description()`, `robot_pose_key()`, `motion_id_of()`, `ensure_cached()`, `read_range()` |
| A10 | [app/backend/models/motion_learn.py](../../app/backend/models/motion_learn.py), [format](../../app/backend/models/motion_format.py), [retarget](../../app/backend/training/retarget_motion.py), [describe](../../app/backend/training/describe_signs.py) | `learn()`, `frames_to_keyframes()`, `retarget()`, `describe()`; [avatar asset](../../app/dist/models/avatar.glb) |
| A11 | [app/backend/vision/personal_words.py](../../app/backend/vision/personal_words.py), [API](../../app/backend/app.py) | `save_reference()`, `load_references()`, `save_calibration_sample()`, `_personal_profile_dir()`, `get_workspace_calibration_profile()` |
| A12 | [pilot logger](../../app/backend/vision/pilot_logger.py), [word debugger](../../app/backend/vision/word_debugger.py) | `PilotDiagnosticLogger`, `get_pilot_logger()`, `WordDebugger`, data-dir constants; API pilot/debug/evaluation routes |
| A13 | [runtime path config](../../app/runtime/python312._pth) | `python312.zip`, `.`, `Lib\site-packages`, `..`, `import site` |
| A14 | [launcher](../../VSL_Connect_AI.exe), [hướng dẫn hiện hữu](../../HUONG_DAN_SU_DUNG.txt) | Binary strings/header và thông tin baseline; không thực thi launcher; các tuyên bố hướng dẫn chưa được dùng thay runtime test |

Review DEV-DOC-01 do ChatGPT trực tiếp đọc và đánh giá đủ chuyển giai đoạn được ghi theo yêu cầu giao DEV-DOC-02 tại [DOCUMENTATION_STATUS.md](DOCUMENTATION_STATUS.md). Không thay thế phê duyệt Owner. Chương môi trường: [02-development-environment.md](02-development-environment.md).

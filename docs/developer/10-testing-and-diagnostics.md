# 10 — Testing and Diagnostics

Trạng thái: **APPROVED** · Task: **DEV-DOC-07** · Đối chiếu: **2026-12-04 (Asia/Saigon)**.

Rà soát nội bộ: **DEV-DOC-08** · [coverage/review dispositions](DOCUMENTATION_STATUS.md#final-audit-dev-doc-08) · Owner APPROVED ngày **2026-12-05 (Asia/Saigon)** trong phạm vi tài liệu.

## 1. Phạm vi và mức kiểm chứng

**L/** là Local App Portable, nguồn chính. **G/** là `SIGN8/SIGN_LANGUAGE`, branch main, commit `c83ae5d41cb029fddef206959f549df7de826d81`, nguồn bổ sung theo [Source Compatibility Reference](00-source-baseline.md#source-compatibility-reference). Test files ở G là **GIT_ONLY**; sự có mặt của test không chứng minh Portable đã vượt test.

Chương này là hướng dẫn thực hiện **trong task kiểm thử được giao riêng**. DEV-DOC-07 chỉ đọc source/config và kiểm tài liệu; không chạy App, webcam, test suite, model evaluation, security testing hoặc fault injection. Không đọc log, token, calibration hoặc browser profile thực tế. Các kết quả cũ trong báo cáo G vẫn là **historical reported results**, không phải kết quả mới.

| Cấp kiểm thử | Mục tiêu và input | Pass/fail cần ghi | Giới hạn |
| --- | --- | --- | --- |
| Unit | Hàm geometry, FSM, parser, scope/helper với fixtures xác định | Expected output/state và negative cases đúng; ghi runner/skips | Tên “unit” không bảo đảm module import không load model hoặc tạo file |
| Integration | API/TestClient, session, logger, preprocessing/load contracts | HTTP **và** inner result/state/accounting theo contract | Mocks/temp data không thay real server hoặc browser |
| Model evaluation | Checkpoint +prepared dataset có manifest/mapping/preprocessing khớp | Metrics/confusion/per-class gắn đúng checkpoint/split | Classifier accuracy khác webcam/subtitle accuracy; xem chương 09 |
| Webcam recognition | Video/webcam, tracker, ánh sáng, signer và capture settings được ghi | Tracking, gates, prediction, confirmation và token behavior theo mode | Không đặt threshold accuracy/latency mới khi chưa có acceptance protocol |
| End-to-end | UI → API → resources/model → caption/TTS hoặc 3D/media | Đủ luồng thành công và fallback; không chỉ HTTP 200 | Node helper tests không chạy camera/WebGL/Web Speech |
| Desktop acceptance | Bản sao Portable, writable data root, startup/close/reopen | Đúng instance/port/readiness/static/resources, dữ liệu được bảo toàn | Không suy launcher lifecycle hoàn chỉnh chỉ từ Python entry |

Contract nền tại [chương04](04-api-and-session-contracts.md), camera/recognition tại [05](05-camera-and-landmarks.md)/[06](06-recognition-pipelines.md), resources tại [07](07-models-and-ai-resources.md), NLP/3D tại [08](08-text-to-sign-and-3d.md). Không lặp lại benchmark/training recipe.

## 2. Existing test suites — inventory chọn lọc

Đếm tên file trong đúng test directories: **52 Backend `test_*.py`**, **5 root JS test files** và **1 component-path protocol test**. Backend trộn unittest, pytest functions/fixtures và unittest-style classes; dùng pytest có thể collect cả hai kiểu nếu môi trường đáp ứng. Ví dụ `test_production.py` dùng fixture monkeypatch dù không import pytest trực tiếp. Không dùng unittest discovery như bằng chứng đã collect toàn bộ pytest tests.

G requirements ứng dụng/cloud không pin pytest/httpx thành bộ test environment đầy đủ. FastAPI TestClient cần HTTP client dependencies; các test import recognizer còn cần Torch/NumPy/OpenCV, weights và data tương ứng. Môi trường dev/test cần được chuẩn bị riêng theo [chương02](02-development-environment.md); không cài gì trong task này.

Production/static tests còn cần G/dist/index.html cho default mount. Khi artifact chưa có, đây là prerequisite cần giải quyết trong task build/runtime riêng, không sửa test để bỏ điều kiện và không build trong DEV-DOC-07.

| Test group / source G | Chức năng có trong source | Dependencies và side effects cần biết | Command | Expected output / verification |
| --- | --- | --- | --- | --- |
| Geometry/digits: `test_digit_classifier.py`, `test_digit_10_detector.py`; cùng nhóm alphabet/landmark tests | Rules, invalid inputs, temporal digit 10 và fixture decisions | pytest; một số tests khác trong nhóm dùng fixtures/recognizer; không đồng nhất digit_aggregator test với active digits path | C01 | Runner report/exit code; **source inspected, NOT RUN** |
| API/session/production: `test_api.py`, `test_session_isolation.py`, `test_production.py` | Health/text/dictionary/recognition, identity/isolation, production health/static contract | TestClient/httpx, Torch/NumPy và resources; import App có thể initialize model/state; tests có mocks/env changes | C02 | Không unexpected assertion/import failures; không là external HTTP/browser test; NOT RUN |
| Word scope/practice: `test_words_scope_filter.py`, `test_qipedc_practice.py`; source coverage tests | Scope/GT exclusions, short/gate behavior, reference/practice logic | pytest, NumPy/Torch/TestClient, lexicon/reference files; một số branches dùng monkeypatch | C03 | Contract tests theo source; không chứng minh signer generalization; NOT RUN |
| Pilot/logging: `test_pilot_flush_contract.py`, `test_pilot_trial_accounting.py`; các `test_pilot_*.py` khác | Enable/flush/accounting/owner/late-record/queue behaviors theo từng file | unittest/pytest, App/logger imports; temp files, threads và environment changes | C04 | Counts/flush/state đúng; không coi HTTP 200 là verified trial; NOT RUN |
| Camera helper JS: `cameraFraming.test.js`, `handTrackerStabilizer.test.js` | Coordinate framing, hand assignment/stabilization helpers | Node `node:test`/assert; synthetic inputs, không getUserMedia | C05 | Node report, exit 0 khi assertions qua; NOT RUN |
| Session/scope/TTS JS: `sessionIsolation.test.js`, `wordScopeGuard.test.js`, `ttsOrchestrator.test.js` | Storage/session rotation, scope rejection, token/TTS deduplication | Node; browser/storage/fetch/timer mocks theo test | C06 | Helper behavior đúng; không là real speech/multi-tab acceptance; NOT RUN |
| Pilot protocol JS: `src/components/pilotProtocol.test.js` | Phase boundaries, IDs, trial validity, logging acknowledgements | Node; pure protocol/helper imports | C07 | Protocol assertions qua; không mount/render Pilot HUD; NOT RUN |
| Diagnostic logger: `test_diagnostic.py` | Logging gating/rate limit/error classification/replay paths | Recognizer/resources, temp file I/O và mocks | C08 | Schema/state đúng trong fixture context; NOT RUN |
| SSTCN/unified: `test_sstcn_pipeline.py`, `test_unified_v2_pipeline.py` | Data/load/split/metrics/resume và unified/fine-tune paths | Torch/NumPy, training/evaluation tooling; **có tests gọi train, evaluate/fine-tune và ghi checkpoints/artifacts tạm** | C09 chỉ minh họa runner đã có | Không mặc định là smoke test; chỉ chạy khi task riêng cho phép các side effects; NOT RUN |
| Static/temporal/diagnostic support khác | `test_static_head_safe_load.py`, `test_static_head_fallback.py`, `test_short_sequences.py`, `test_temp_frame_manager.py` | Model load, fixtures, file cleanup/OpenCV theo module | Chọn file cụ thể qua cùng runner, review side effects trước | Source có; không phân tích từng assertion hoặc công bố pass count mới |

Tên file/expected behavior không là cam kết suite hiện đang pass. Ví dụ resource counts, default mapping hoặc fixture assumptions có thể gắn revision khác; khi chạy thật phải ghi failure/skips thay vì tự sửa expected outputs để có màu xanh.

### 2.1. Command templates

**Tất cả lệnh dưới đây CHƯA CHẠY.** Cwd là **G root**, `python` trỏ tới môi trường dev/test đã chuẩn bị, không mặc nhiên là embedded Python. Dùng bản sao phát triển và vùng ghi test riêng; kiểm imports, fixtures và side effects trước khi chọn lệnh.

| ID | Command theo runner/imports trong source | Phạm vi |
| --- | --- | --- |
| C01 | `python -m pytest backend/tests/test_digit_classifier.py backend/tests/test_digit_10_detector.py -q` | Rules/temporal subset |
| C02 | `python -m pytest backend/tests/test_api.py backend/tests/test_session_isolation.py backend/tests/test_production.py -q` | API/session/static integration |
| C03 | `python -m pytest backend/tests/test_words_scope_filter.py backend/tests/test_qipedc_practice.py -q` | Words/reference subset |
| C04 | `python -m pytest backend/tests/test_pilot_flush_contract.py backend/tests/test_pilot_trial_accounting.py -q` | Selected logging contracts |
| C05 | `node --test tests/cameraFraming.test.js tests/handTrackerStabilizer.test.js` | Camera helpers |
| C06 | `node --test tests/sessionIsolation.test.js tests/wordScopeGuard.test.js tests/ttsOrchestrator.test.js` | Session/scope/TTS helpers |
| C07 | `node --test src/components/pilotProtocol.test.js` | Protocol helper, không UI |
| C08 | `python -m pytest backend/tests/test_diagnostic.py -q` | Diagnostic/replay tests |
| C09 | `python -m unittest backend.tests.test_sstcn_pipeline -v` | Lệnh có trong G/docs/sstcn/README; bao gồm training/resume/evaluation tests, không chạy nếu chỉ được phép test không training |

Package.json không có npm test script. Node commands trên được suy từ `node:test` imports và file paths, không là browser E2E runner đã cấu hình. pytest/unittest/Node exit 0 chỉ là pass của **các cases đã collect**, cần ghi số collected/passed/failed/skipped và lý do skip. Không xem lint/build, keep-alive ping hoặc index workflows là regression suite của Portable.

## 3. Quy trình kiểm thử sau thay đổi

Trong đợt kiểm thử được giao: pin baseline L/G/LB và resource hashes, mô tả change scope, chuẩn bị inputs có provenance, chọn subset và acceptance cases liên quan. Ghi môi trường, cwd/command, flags, checkpoint/index identity, expected/observed behavior, artifacts và giới hạn. Không dùng user data hiện hữu làm fixture mặc định.

| Thay đổi | Prerequisites / input | Expected behavior và tiêu chí pass/fail |
| --- | --- | --- |
| Backend/API | Môi trường có deps/resources; request fixtures và session IDs hợp lệ; C02 | HTTP status và response branch đúng chương 04; phân biệt outer success/inner failure, schema rejection và NEUTRAL hợp lệ. Health response không thay functional test |
| Camera/MediaPipe | Browser permission, loopback/secure context phù hợp, vendor assets, camera settings và sample được ghi | Capture/tracker khởi tạo hoặc báo fallback/lỗi rõ; GPU/CPU fallback đúng nhánh. Ghi actual resolution/FPS, không dùng ideal settings làm phép đo |
| Landmark processing | 21×3 hand hoặc T×75×3 sequence theo endpoint; timestamps/handedness/missing fixtures | Joint order/left-right/aspect/mirror/finite/masks đúng; no tracking không được biến thành confirmed sign. C05 chỉ kiểm helpers |
| SSTCN/DTW | Trusted checkpoint +mapping/prep; compatible index/schema và controlled inputs | Load readiness đúng; gates/scope/rejection/fallback đúng chương 06/07; không đặt top 1/confidence như acceptance toàn pipeline. Evaluation dùng quy trình chương 09 riêng |
| Session/confirmation | Hai test sessions, known epochs/events và sequence reset scenarios | Không trộn tokens/FSM theo session; acknowledgement/epoch đúng branch; accepted UI token/TTS tuân scope/votes/manual/dedup. Không giả định DTW early return có global lease |
| NLP/dictionary | Text cases empty/phrase/compound/proper noun/unknown/marked letters; resource presence/missing variants | Lookup/spelling/region và offline flag đúng chương 08; output duration metadata không bắt buộc bằng animation wall-clock |
| Robot/Mixamo | GLB/rig/resources, selected renderer, known motion/pose symbols | Đúng resource/side/channels, transitions/reset/reopen; xác minh mỗi renderer riêng. Raw landmarks, packed 69D và API keyframes không hoán đổi |
| Desktop startup | Bản sao Portable, isolated data root, target port và browser | Server/static/resources ready, đúng instance, close/reopen theo contract đã quan sát; dữ liệu không bị ghi nhầm vào baseline. Hướng dẫn chương 11 |

NLP/3D có một phần assertions trong Backend API/NLP tests, nhưng không có nghĩa đã có complete browser visual suite cho hai renderers. Các cases manual trên là **proposed acceptance**, chưa triển khai hoặc chạy trong DEV-DOC-07.

## 4. Diagnostics và logging hiện có

### 4.1. Chọn công cụ đúng câu hỏi

| Công cụ | Cách dùng trong đợt được phép | Output, vị trí source/storage | Ý nghĩa và giới hạn |
| --- | --- | --- | --- |
| API health | GET `/api/health` | L app.py `health_check`: online, package/device/model class/prep/topic metadata, lexicon counts | API handler trả được metadata; không kiểm camera, caption, all resources hoặc model accuracy |
| Production readiness | GET/HEAD `/healthz` | L production.py `healthz`: 200/503 theo SSTCN has_weights; GET có ready, index available/count, commit env | HEAD không body; index count có thể null trước warm. ready không là benchmark hoặc mọi feature ready; commit env không tự là Portable provenance |
| Desktop metadata | GET `/api/desktop/meta` | L desktop entry: pid, port, ready, data_dir và conditional token fields | Chỉ có khi dùng desktop entry. Không thu/đưa instance_token vào report; không cần token để mô tả nonsecret readiness fields |
| Application/launcher logs | Thu console/stderr/exit context của bản sao test | Source print/load warnings và Uvicorn; desktop log_level=warning, access_log=false | Python entry không định nghĩa launcher log file thống nhất; không suy file app.log tồn tại |
| Camera Full Log UI | Camera tab: ghi chẩn đoán và download video/full log | G CameraDiagnostic/useCameraDiagnostic; MediaRecorder 10s +export `vsl-camera-diagnostic-v2`: settings, durationMs, summary, frames, events, pipelineLog | Browser download video/JSON; không tự upload bằng exportReport. Có thể chứa hình ảnh/nội dung người dùng, thu dữ liệu test có chủ đích |
| Recognition diagnostic response | `SequenceRequest.include_diagnostic=true`; L recognize_sequence/_build_sequence_explanation | Gate/tracking, QIPEDC/SSTCN candidates, timings/decision/pipeline steps theo branch | Không phải mọi return đều có cùng fields; diagnostic timings không là benchmark hardware chuẩn |
| Legacy JSONL logging | VSL_DIAGNOSTIC=1 hoặc recognizer diagnostic_enabled; `_log_diagnostic` | D/diagnostics hoặc bundled fallback; `diagnostic_<date>.jsonl`; geometry/MLP/finger states/history/decision | Rate-limit interval.45s; I/O catch theo source. Không đại diện mọi frame hoặc mọi mode; expected_sign không mặc nhiên logging-only ở legacy arbitration |
| WordDebugger | GET targets/status; POST `/api/debug/word/session` action=start/stop; POST event | L word_debugger: session JSON, events/predictions, trial CSV và trials_summary.csv; D/word_debug hoặc fallback app/debug/words | Target class/word/trial, checkpoint identity và window diagnostics; summary accuracy là trial observation, không system accuracy |
| Pilot logging | POST `/api/pilot/control` rồi stats/config, trial open/accounting/flush; stop theo contract | L pilot_logger/API; JSONL, manifest/sidecar/evaluation theo helpers; roots có ở chương 03 | Enable success khác queued/logged/flush verified; dùng session/trial context. Không gửi filepath tùy ý, API từ chối |
| Calibration diagnostics | Workspace profile/summary APIs; save endpoint ghi sample/reference nếu được giao | L get_workspace_calibration_profile, get_calibration_summary, save_calibration_sample | Summary counts/profile không là model fit hoặc accuracy; profile creation/save có side effects. Không gọi save chỉ để “xem diagnostics” |
| Media diagnose | GET `/api/media/diagnose` theo chương 04 | DNS/connect/download/error metadata, có thể proxy_env | Có network và có thể lộ env; không dùng làm safe default collector, không gọi trong task |

**D** ở bảng là VSL_DATA_DIR nếu có. Source có nhiều fallback roots; Pilot helper default D/diagnostics/pilot không có nghĩa mọi API pilot files luôn ở subdir đó vì handlers có thể truyền recognizer.diagnostic_dir. Tra chính xác theo [chương03](03-configuration-and-storage.md), không quét các roots để tìm user logs.

Frontend evidence dùng lại LB hash trong baseline: MediaRecorder marker offset 262758, `vsl-camera-diagnostic-v2`273011, download filename 273295; WordDebugger session/status routes 256251/256182, calibration summary 247690. Offsets là Unicode zero-based trong LB đã định danh. Scope này **BEHAVIOR_MATCHED/PARTIALLY_MATCHED chọn lọc**, không là full frontend source equivalence.

Pilot API/backend và G HUD/protocol sources hiện hữu; không suy mọi Pilot controls đều lộ trong UI Portable từ sự tồn tại G component. Marker trực tiếp /api/pilot/control không thấy trong LB ở phép tìm chọn lọc; điều này cũng không chứng minh route không thể được gọi qua URL composition. Availability của UI controls cần acceptance riêng.

### 4.2. Word/Pilot workflow và dữ liệu cần giữ

WordDebugger: chọn known target → start với target/trial/session context → thực hiện controlled sequence → stop để finalize summary. Events whitelist gồm SEQUENCE_RESET, HOLISTIC_UNAVAILABLE, ENGINE_FALLBACK_BLOCKED, POSE_TRACKING_LOST; event success chỉ ghi nhận được sự kiện, không chứng minh nguyên nhân hoặc prediction đúng. Không nhập thêm class mappings chỉ để logger nhận target.

Pilot: enable bằng session_id, kiểm acknowledgement/session/file metadata → trial/open → ghi nhận đúng phase/clock → trial/flush/seal → accounting → stop/manifest theo flow được giao. Cần record_count>0, queued=logged, pending 0, dropped 0, late 0 và barrier/verification state phù hợp; HTTP 200 hoặc control enabled chưa đủ. Global/session flush khác scoped trial flush; không có fsync/disk-durability guarantee từ queue flush.

Minimal evidence report nên giữ build/resource identity, mode/session/trial identifiers đã sanitize, timestamps đúng units, tracking counts, gate reasons, top-k/scope/confirmation/event IDs và expected-vs-observed result. Không đính token, proxy values hoặc log/calibration/video cá nhân ngoài scope. Schema request/response chi tiết ở chương 04; không nhân bản toàn endpoint inventory.

## 5. Troubleshooting guide

Các hàng dưới là **đường kiểm tra**, không chẩn đoán nguyên nhân đã xảy ra trên máy người dùng.

| Triệu chứng | Thành phần cần kiểm | File/symbol | Evidence nên thu trong task riêng | Cách xác minh | Hướng xử lý source hỗ trợ |
| --- | --- | --- | --- | --- | --- |
| App không khởi động | Launcher/runtime/import paths | server_entry.main, python312._pth, production | Exit/stderr, package identity, cwd/port; không token | Xác định process đã launch/bind/import đến bước nào | Dùng entry đã biết trong bản sao dev để tách launcher/backend; giữ launcher provenance gap |
| Backend chưa ready | Weights/import/static/startup/index warm | load_sstcn_model, healthz, warm_common_videos | HTTP/body hoặc startup failure, checkpoint path/hash | So has_weights với exception; server chưa bind khác 503 | Kiểm override/deps/resources trước; invalid override không tự fallback default |
| Camera không hoạt động | Permission/capture/tracker assets | CameraSignRecognizer, fastVisionTracker | Browser error, permissions, selected engine/delegate, asset status | Tách getUserMedia fail khỏi tracker fail | Nhánh GPU → CPU/legacy theo source; không khuyên đổi weights cho lỗi capture |
| Landmark mất/nhảy | Assignment, bridge, smoothing, aspect | Tracker/stabilizer/feature contracts chương 05 | Controlled clip, multi_hands/pose validity, timestamps | So raw/delivered landmarks và left/right tracking | Giữ missing semantics, kiểm frame/crop/quality; không tăng confidence để che lỗi |
| Sequence reset | Buffer/window/epoch/tracker lifecycle | CameraSignRecognizer, WordDebugger events | SEQUENCE_RESET reason, generation/epoch, window length | Reset do mode/lost tracking/segmentation hay clear? | Dùng reason và decision table chương 06; không kết luận reset luôn là lỗi |
| Webcam nhận dạng sai | Input quality/model/template/mapping | recognizer, word_scope, qipedc_live | Model/index identity, raw/top-k, scope/gates, controlled ground truth | Phân biệt classifier sai, template miss, region/mapping hoặc poor tracking | Kiểm compatibility và case phù hợp; không tự retrain/giảm threshold trong troubleshooting docs |
| Có prediction nhưng không phụ đề | Confirmation/frontend acceptance | wordScopeGuard, camera vote/manual/TTS | Outer/inner success, confirmed, new_token, reject reason, event IDs | Candidate đã vượt scope/votes/release/manual chưa? | NEUTRAL/reject/confirmed=false có thể hợp lệ; API error fallback không chốt caption |
| Model/index không tương thích | Architecture/mapping/prep/schema | load_sstcn_model, _compatible_index | Load error, hash/schema/shapes và selected path | So contract chương 07/09, phân biệt override/cache/bundled | Rollback verified baseline; không chỉ sửa schema string để qua loader |
| Không tải video/motion | Media cache/source/region/format/cache | video_cache, fetchMotion, lexicon, frames_to_keyframes | Status 400/404/502, eligible ID, format/clip, timing | Missing resource khác transport/malformed JSON | Proxy → direct/retry ở media; motion fallback có điều kiện, không luôn spelling khi đã có motion_id |
| Avatar không hoạt động | GLB/bones/WebGL/adapter | MixamoAvatarSigner, RobotSigner 3D | Selected renderer, asset error, supported symbol, console context | Tách asset load/target mapping/timing/unsupported symbol | UI cho chọn Robot khi GLB lỗi; không claim automatic retarget/fallback mọi trường hợp |

## 6. Regression và acceptance backlog

Đây là **test cases tương lai**, không mở điều tra/sửa technical debt trong DEV-DOC-07. Kết quả execution vẫn NOT RUN; behavior đáng ngờ cần expected behavior được review trước khi thành pass criterion.

| Case / review link | Scenario và tiêu chí cần kiểm trong task riêng |
| --- | --- |
| SESSION-EPOCH / REV-02 | Hai sessions, cùng/cũ/future/null epoch; landmark/SSTCN/DTW/gate branches riêng. Xác minh actual lease/early-return scope, không đặt giả định global serialization |
| CLEAR-ACK / REV-03/04 | Clear duplicate/retry/in-flight requests, failed acknowledgement, refresh/duplicate tab. Server max(previous+1, requested) không idempotent; ghi actual epoch/order, không công bố race-free trước test |
| LEGACY-EXPECTED / REV-08 | Cùng input legacy digits 1/2/6 đổi expected_sign; kiểm reachability/arbitration và giới hạn tuyên bố logging-only |
| CORROBORATION-NO-CHECK / REV-11 | No-entry/no-index/not-indexed trả true phải tách indexed pass/reject, invalid variants/bucket; không tính no-check thành DTW corroboration đo được |
| DYNAMIC-MAPPING / B09 | Dynamic class order/entry IDs, indices 0..38 và legacy exclusions, predict/prep/replay compatibility; load được metadata chưa đủ words integration |
| INDEX-SCHEMA / IDX-RETRY | Current v5/28D, legacy 14D, missing/wrong schema, sources provenance và retry merge outputs; reject đúng thay vì nhận mixed semantics |
| PERSONAL-VERSION / REV-09 | Old/no-schema/same-shape different features, cache invalidation và rollback policy; chưa có version gate không được suy compatibility |
| RESOURCE-FALLBACK / REV-15 | API error/offline, missing/failed motion có hoặc không motion_id/pose_key, blocked video/region; kiểm spelling/REST/video fallback đúng điều kiện sơ đồ/chương 08 |
| MOTION-FORMAT / REV-16 | Raw 9+21+21 world landmarks, packed 69D và API named keyframes; fps/units/clip bounds, Robot seconds khác Mixamo normalized progress |
| TRACKING/ACCEPTANCE | One/two hands, pose loss/bridge, crop/aspect, short/completed sequence, votes/manual/dedup; không chốt token từ backend_error hoặc scope reject |
| NLP/AVATAR | Empty/compound/marked spelling, renderer switch, pause/replay/cleanup và late resource response; hai renderer có clocks/fallback khác nhau |
| LOGGING/SECURITY-REVIEW / REV-05 | Khi được giao riêng mới kiểm owner/guard/redaction/transport và media diagnose/proxy exposure; chỉ lưu case, không thực hiện security/fault testing hiện tại |
| DOC-CONSISTENCY / REV-06/10/12/13/14 | Final audit đã xử lý link strategy, lifecycle và scope/readiness trong docs. Mermaid vẫn chỉ kiểm tĩnh, chưa render; giữ external-link/runtime limitations. Không gán test module là active production caller |
| DESKTOP-ACCEPTANCE | Startup/reopen/close/port/static/readiness/resource paths, offline vs missing online assets và data preservation theo chương 11 |

Release acceptance nên ghi từng case PASS/FAIL/SKIPPED/NOT RUN kèm evidence, phạm vi và người chấp nhận. Không đặt project APPROVED chỉ vì tài liệu có checklist hoặc historical tests từng qua.

## 7. Source references và handoff

| ID | Source tại baseline | Nội dung |
| --- | --- | --- |
| T01 | [G/backend/tests](../../../SIGN8/SIGN_LANGUAGE/backend/tests), [API tests](../../../SIGN8/SIGN_LANGUAGE/backend/tests/test_api.py), [session tests](../../../SIGN8/SIGN_LANGUAGE/backend/tests/test_session_isolation.py), [production test](../../../SIGN8/SIGN_LANGUAGE/backend/tests/test_production.py) | Inventory/framework/imports và integration scope; không execute |
| T02 | [scope tests](../../../SIGN8/SIGN_LANGUAGE/backend/tests/test_words_scope_filter.py), [practice tests](../../../SIGN8/SIGN_LANGUAGE/backend/tests/test_qipedc_practice.py), [digit classifier](../../../SIGN8/SIGN_LANGUAGE/backend/tests/test_digit_classifier.py), [digit10](../../../SIGN8/SIGN_LANGUAGE/backend/tests/test_digit_10_detector.py) | Selected helper/resource contracts |
| T03 | [pilot flush](../../../SIGN8/SIGN_LANGUAGE/backend/tests/test_pilot_flush_contract.py), [trial accounting](../../../SIGN8/SIGN_LANGUAGE/backend/tests/test_pilot_trial_accounting.py), [diagnostic tests](../../../SIGN8/SIGN_LANGUAGE/backend/tests/test_diagnostic.py) | Logging/queue/trial/replay scope |
| T04 | [G/tests](../../../SIGN8/SIGN_LANGUAGE/tests), [pilotProtocol.test.js](../../../SIGN8/SIGN_LANGUAGE/src/components/pilotProtocol.test.js), [package.json](../../../SIGN8/SIGN_LANGUAGE/package.json) | Node `node:test` runner/imports; không npm test script |
| T05 | [SSTCN test](../../../SIGN8/SIGN_LANGUAGE/backend/tests/test_sstcn_pipeline.py), [unified test](../../../SIGN8/SIGN_LANGUAGE/backend/tests/test_unified_v2_pipeline.py), [SSTCN README](../../../SIGN8/SIGN_LANGUAGE/docs/sstcn/README.md) | C09 và heavy test side effects, không training/evaluation mới |
| T06 | [L/app.py](../../app/backend/app.py), [production.py](../../app/backend/production.py), [desktop entry](../../app/desktop/server_entry.py) | health_check, healthz, desktop_meta, diagnostic/calibration/pilot/word routes |
| T07 | [L/recognizer.py](../../app/backend/vision/recognizer.py), [word_debugger.py](../../app/backend/vision/word_debugger.py), [pilot_logger.py](../../app/backend/vision/pilot_logger.py) | SessionStore, _log_diagnostic, WordDebugger, PilotDiagnosticLogger, flush/accounting |
| T08 | [G/CameraDiagnostic.jsx](../../../SIGN8/SIGN_LANGUAGE/src/components/CameraDiagnostic.jsx), [useCameraDiagnostic.js](../../../SIGN8/SIGN_LANGUAGE/src/components/useCameraDiagnostic.js), [PilotTestingHUD.jsx](../../../SIGN8/SIGN_LANGUAGE/src/components/PilotTestingHUD.jsx), [api.js](../../../SIGN8/SIGN_LANGUAGE/src/services/api.js), [LB](../../app/dist/assets/index-Dm3ci2eu.js) | Recording/export/protocol/UI helpers, selective Local markers; không full renderer/UI equivalence |

G tests/config là bằng chứng có đường kiểm thử, không thay runtime acceptance của L. Tài liệu đã qua final audit tĩnh; thiếu data/reproduction/build recipe tiếp tục giới hạn cam kết kỹ thuật theo [Status](DOCUMENTATION_STATUS.md#final-audit-dev-doc-08). Owner APPROVED ngày 2026-12-05 trong phạm vi tài liệu; runtime/test acceptance vẫn chưa thực hiện.

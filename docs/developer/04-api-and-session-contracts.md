# 04 — API and Session Contracts

Trạng thái: **APPROVED** · Task: **DEV-DOC-03** · Đối chiếu: **2026-12-04 (Asia/Saigon)**.

Rà soát nội bộ: **DEV-DOC-08** · [coverage/review dispositions](DOCUMENTATION_STATUS.md#final-audit-dev-doc-08) · Owner APPROVED ngày **2026-12-05 (Asia/Saigon)** trong phạm vi tài liệu.

Đọc nhanh: mục 2–4 cho routes/schema/response, mục 5–6 cho session/epoch; ví dụ JSON và validation ở mục 9–11. Lỗi/diagnostics thực hành: [chương10](10-testing-and-diagnostics.md).

Phạm vi là gói Local App và các contracts đã truy vết trong source. Đọc cùng [Configuration & Storage](03-configuration-and-storage.md) và [Architecture](01-architecture.md). Path trong code span tính từ gốc gói; IDs K01–K17 ở cuối chương chỉ rõ source path/symbol. **VERIFIED — tĩnh** cho route/handler/bundle; kiểm tra JSON/request models được thực hiện offline, không import `backend.app`, không chạy HTTP/App hoặc model inference. Ví dụ là dữ liệu tổng hợp, không phải response thu từ phiên thật.

## 1. API Boundary và quy ước schema

`app/backend/app.py` tạo FastAPI API version `1.0.0`, đăng ký CORS cho origins/methods/headers `*`, credentials true và GZip minimum 2000 byte. Desktop thêm Host/Origin/Referer guard và phục vụ static cùng origin. Client không được suy ra quyền truy cập/identity chỉ từ CORS hoặc loopback; guard khác session và instance token (K01–K03).

Không có `response_model` trên 45 khai báo route ứng dụng hiện hữu. Vì vậy schemas response trong tài liệu là **union các dict/Response branches đọc từ implementation**, không phải response models đã được server validate. Nhánh lỗi/NEUTRAL có thể thiếu field mà nhánh thành công có. OpenAPI sinh từ request declarations không mô tả đầy đủ response branches này (K01–K03).

Quy ước ở bảng: `s` string, `i` integer, `n` number, `b` boolean, `O` object/dict, `T[]` array, `?` field có thể thiếu, `T/null` có thể null. `O` đánh dấu dữ liệu mở hoặc helper-specific được dẫn chiếu, không cam kết object đóng. HTTP success mặc định là 200 nếu handler không chọn status khác; cột lỗi nêu các nhánh handler cụ thể, không loại trừ lỗi I/O/import/native chưa bắt dẫn tới 500. Validation request do framework thường trả 422 theo default handlers; chưa test HTTP (K01, K16).

## 2. Complete Endpoint Inventory

**45 route declarations = 46 method/path pairs** trong ba file ứng dụng: 42 ở `app/backend/app.py`, một `/healthz` GET/HEAD ở production, hai desktop routes. Các routes đăng ký là ACTIVE theo entry phù hợp; pilot/calibration/debug/learn là tính năng OPTIONAL. Chưa thấy caller frontend không đồng nghĩa endpoint LEGACY. Tính chất LEGACY chỉ ghi cho nhánh có bằng chứng.

### 2.1. Health, dictionary, media, motion và text

Mọi symbol trong bảng R01–R14, R27, R31–R35, R37–R42 thuộc [app/backend/app.py](../../app/backend/app.py) (K01); schema records `Entry`, `Motion`, `SignItem`, `Topics` được giải thích tại mục 4. Query khác body JSON; các POST prepare không có body model.

| ID | Method / endpoint | Request | Response contract | Lỗi / symbol |
| --- | --- | --- | --- | --- |
| R01 | GET `/api/health` | Không body/query | `{status:s,pytorch_version:s,cuda_available:b,sstcn_classes:i,sstcn_word_classes:i,sstcn_preprocessing_version:i,sstcn_topics_count:i,total_classes:i,total_vocabulary:i,total_alphabet:i,lexicon_total:i,lexicon_common:i,classes:s[]}` | `health_check()`; lỗi helper không có catch riêng |
| R02 | GET `/api/pilot/config` | Không body | `{success:b,classifier_rule_version:s,schema_version:s,feature_extractor_version:s,classifier_config:{O_D_TI_MAX:n,O_IDX_STRAIGHT_MAX:n}}` | `get_pilot_runtime_config()` |
| R03 | GET `/api/dictionary` | Không body | `{alphabet:map<Sign>,vocabulary:map<Sign>,total:i,lexicon_total:i}` | `get_dictionary()`; catalog built-in khác unified lexicon |
| R04 | GET `/api/lexicon` | Query `q:s/null=null`, `filter:s/null=all`, `limit:i=0>=0`, `offset:i=0>=0` | `{success:b,meta:O,total:i,entries:Entry[]}`; meta thêm `live_qipedc_ids:s[]` | `get_lexicon()`; filter là string, không Enum. `offset` chỉ được áp dụng khi limit truthy |
| R05 | GET `/api/media/{kind}/{filename}` | Path kind `videos`/`thumbs`, filename extension tương ứng; optional `Range` header | Binary MP4/PNG; 200 toàn file, 206 một range, 416 range không hợp lệ theo helper; xem mục 7 | 404 kind/extension; 502 không cache/tải được; `get_media()`, K07 |
| R06 | POST `/api/qipedc/live/prepare` | Query `entry_id:s/null=null`; không body | `{entries:[{id:s,word:s,ready:b,builtin:b,reject_reason?:s}],indexed_count:i,max_extra_words:i}` | 404 ID không có; GT/ineligible hoặc prepare lỗi có thể trả `ready=false` trong 200; `prepare_qipedc_live()` |
| R07 | POST `/api/qipedc/practice/{entry_id}/prepare` | Path entry_id; query `video_id:s/null=null` | `{success:b,video_id:s}` | 404 entry/video không hợp lệ, 503 ImportError Python MediaPipe, 422 extraction lỗi; `prepare_qipedc_practice()` |
| R08 | POST `/api/qipedc/practice/{entry_id}/match` | Path/query như R07; body `QipedcPracticeRequest` | `{success:b,entry_id:s,word:s,matched:b,similarity:n/null,reason:s/null}` | 404 entry/video, 409 reference chưa chuẩn bị, 422 input/compare ValueError; `match_qipedc_practice()`, `compare_recording()` (K06) |
| R09 | GET `/api/media/diagnose` | Không body; helper dùng video ID default trong source | `O` với `dns_ms/addrs` hoặc `dns_error`, connect/get/keepalive timings/errors, queue và có thể `proxy_env` | `diagnose_media()` → `video_cache.diagnose()`; có network side effects, có thể lộ env/path; không gọi trong task |
| R10 | POST `/api/media/prefetch` | `PrefetchRequest` | `{success:b,queued:i}` | 400 kind không hợp lệ; queued không bảo đảm download hoàn tất; `prefetch_media()` |
| R11 | GET `/api/motion/{motion_id}` | Path ID `[A-Za-z0-9_-]+` | `{success:b,motion:Motion}` | 400 ID, 404 chưa có file, lỗi JSON/format có thể 500; `get_motion()`, `frames_to_keyframes()` (K08) |
| R12 | POST `/api/motion/learn` | `LearnRequest` | Thành công `{success:true,motion_id:s,clip:array/null,sign_description:O/null,hand_coverage:O}`; reject `{success:false,reason:s}` | `learn_motion()` → `learn()`; reject có thể HTTP 200; exception ngoài helper có thể 500 (K08) |
| R13 | POST `/api/motion/import` | Form URL-encoded field `data=base64(gzip(JSON list<LearnRaw>))`; không phải JSON body trực tiếp | `{success:b,imported:i,failed:array,ids:s[]}`; failed thường `[id,reason][]` | 400 decode/non-list; xử lý tối đa 400 item; `import_raw_motions()`; lỗi thực thi không bắt có thể 500 |
| R14 | GET `/api/lexicon/{entry_id}` | Path entry_id | `{success:b,entry:Entry}`; entry thêm `sign_description:O/null` | 404 ID; `get_lexicon_entry()`, `compact_entry()` (K05) |
| R27 | GET `/api/sstcn/topics` | Không body | `{success:b,...Topics}` | 500 helper; `get_sstcn_topics()`, `get_sstcn_topics_info()` (K04) |
| R31 | GET `/api/vsl_102_classes` | Không body | `{success:b,total:i,signs:SignMetadata[],classes:s[]}` | Catalog mapping 102 trong source, không mặc định chính là mọi output của checkpoint thay thế; 500 helper; `get_vsl_102_classes()` (K05) |
| R32 | POST `/api/recognize_frame` | `FrameRequest` | `{success:b,hand_detected:b,resolution:s,message:s}` | Chỉ skin/contour detection, không trả sign. Decode/image lỗi → 500, kể cả HTTPException 400 ở bên trong bị catch-all bọc lại; `recognize_frame()` |
| R33 | GET `/api/letters` | Không body | `{success:b,letters:map<SignItem>}` | `fingerspell_alphabet()`; không trả cùng schema với R03 |
| R34 | GET `/api/letter/{name}` | Path name | `{success:b,sequence:SignItem[]}` với một item | 404 không có letter clip key; `fingerspell_letter()` |
| R35 | POST `/api/text_to_sign` | `TextToSignRequest` | `{success:b,input_text:s,sequence:SignItem[],total_tokens:i,total_duration_ms:i}` | 500 NLP/lookup exception; `convert_text_to_sign()` (K09) |
| R37 | GET `/api/dataset_info` | Không body | Nội dung `dataset_metadata.json` (`total_samples,features_dim,num_classes,classes,samples_per_class,sources`); nếu thiếu `{status:s,message:s}` | Không có envelope success chung; `get_dataset_info()` |
| R38 | POST `/api/train_model` | Không body model | Nếu chạy được `{success:b,message:s,weights_path:s}` | Handler import hai module vắng mặt trong gói → có cơ sở dự kiến 500 khi gọi, chưa thực nghiệm; không gọi; `trigger_training()` |

### 2.2. Recognition, state và calibration

Các routes dưới đây vẫn thuộc `app/backend/app.py` (K01). `RecognitionResult` là union mô tả tại mục 4–6, không phải Pydantic response class.

| ID | Method / endpoint | Request | Response contract | Lỗi / symbol |
| --- | --- | --- | --- | --- |
| R15 | POST `/api/recognize_landmarks` | `LandmarkRequest`; identity/telemetry headers mục 5 | `{success:true,data:RecognitionResult}`; camera batch thêm `results:RecognitionResult[]`, `data=results[-1]` | 400 session/mode/batch/timestamps; 503 SessionStore capacity; 500 unexpected; `recognize_landmarks()` |
| R26 | POST `/api/recognize_sequence` | `SequenceRequest`; `X-Session-ID`, optional mode header | `{success:true,data:RecognitionResult}`; inner `data.success=false,error` có thể đi cùng outer true | 400 identity; 503 capacity; 500 unexpected; gates có thể trả NEUTRAL/200. Mode không có whitelist validation giống R15; `recognize_sequence()` |
| R28 | GET `/api/calibration/workspace-profile` | `X-VSL-Workspace-Profile:1`, loopback client/host và Origin nếu có cũng loopback | `{calibration_profile:s}`; `Cache-Control:no-store` | 404 nếu không thỏa guard, pointer thiếu/lỗi hoặc không đúng 32 hex; `get_workspace_calibration_profile()` |
| R29 | POST `/api/calibration/save_sample` | `CalibrationSampleRequest`; optional `X-Session-ID` | Profile branch `{success:b,label:s,sample_count:i,available_live:true}`; sample branch `{success:b,label:s,slug:s,file:s,sample_count:i}` | 400 identity/label/shape/all-zero/profile scope/ref validation; 500 unexpected; `save_calibration_sample()` |
| R30 | GET `/api/calibration/summary` | `X-VSL-Calibration-Profile` hoặc `X-Session-ID`, đều optional | `{success:b,total_samples:i,labels:[{entry_id?:s/null,slug?:s,label:s,count:i}]}` | Profile hợp lệ ưu tiên; profile header sai format rơi sang session/global branch, không tự 400. Session sai → 400; `get_calibration_summary()` |
| R36 | POST `/api/clear_sentence` | Optional body `ClearSentenceRequest`; identity header/body | `{success:true,data:{sentence:s,sentence_epoch:i}}` | 400 session; 503 capacity; optional body không có nghĩa xóa mọi session; `clear_sentence()` |

### 2.3. Pilot & Word Diagnostics

Các routes K01 dưới đây là OPTIONAL, có thể tạo/đọc file hoặc đổi process-global diagnostic state. `session_id` ở pilot body là **campaign/log session**, không tự động cùng nghĩa client identity ở header. Phần owner controls không thay authentication; không phải mọi route đều áp dụng `_resolve_request_session()` (mục 5, 8).

| ID | Method / endpoint | Request | Response contract | Lỗi / symbol |
| --- | --- | --- | --- | --- |
| R16 | POST `/api/pilot/control` | `PilotControlRequest`; optional owner `X-Session-ID` | Enabled `{success:b,enabled:true,session_id:s,filepath:s,stats:O/null}`; disabled `{success:b,enabled:false,session_id:s/null}` | 400 filepath non-null hoặc ID; 409 khác active session/owner; 500 I/O; `control_pilot_logging()` |
| R17 | POST `/api/pilot/flush` | Optional `PilotFlushRequest` | `PilotFlushResult`, mục 8 | HTTP 200 có thể `success=false`; `trial_id` trong model không được handler dùng; `flush_pilot_log()` |
| R18 | GET `/api/pilot/stats` | Không body | `{success:b,stats:O/null,session_id:s/null,filepath:s/null,has_static_head:b,pilot_logging_enabled:b}` | `get_pilot_stats()` |
| R19 | POST `/api/pilot/trial/open` | `PilotTrialRequest` | `{success:b,session_id:s,trial_id:s,counter_scope:session_trial,trial_exists:true,stats:TrialStats}` | 400 ID; 409 session mismatch/duplicate; 503 logger; `open_pilot_trial()` |
| R20 | GET `/api/pilot/trial/accounting` | Required query `session_id:s`, `trial_id:s` | `{success:true,session_id:s,trial_id:s,counter_scope:session_trial,trial_exists:true,trial_verified:b,verification_status:s,flush_barrier_passed:b,error_code:s/null,stats:TrialStats}` | 400 ID, 409 session mismatch, 503 logger, 404 trial; `get_pilot_trial_accounting()` |
| R21 | POST `/api/pilot/trial/flush` | `PilotTrialRequest` | `{success:b,flush_success:b,flush_semantics:s,session_id:s,trial_id:s,filepath:s/null,counter_scope:session_trial,trial_exists:true,trial_verified:b,verification_status:s,error_code:s/null,stats:TrialStats}` | 400/409/503 context, 404 trial; barrier/accounting lỗi có thể 200 false; `flush_pilot_trial()` |
| R22 | POST `/api/pilot/manifest` | `PilotManifestRequest` | `{success:b,manifest_path:s}` | 400 manifest/session validation, 500 I/O; body session và manifest.session_id được validate riêng, không có cross-match check; `save_pilot_manifest()` (K10) |
| R23 | POST `/api/pilot/sidecar_sync` | `PilotSidecarRequest` | `{success:b,sidecar_path:s}` | 400 session/trial validation, 409 trial artifact đã có, 500 I/O; `save_pilot_sidecar()` (K10) |
| R24 | POST `/api/pilot/save_evaluation` | `PilotEvaluationRequest` | `{success:b,filename:s,filepath:s,frames_filename:s/null,frames_filepath:s/null,total_letters_evaluated:i,summary:O}` | 500 save/invalid nested report structures; session string được sanitize cho filename thay vì strict pilot validator; `save_pilot_evaluation()` |
| R25 | GET `/api/pilot/evaluations` | Không body | `{success:b,evaluations:[{filename:s,session_id:s,saved_at:s,mode:s,total_letters:i,summary:O}]}` | Thiếu directory → list rỗng; skip file JSON lỗi; 500 outer I/O; `list_pilot_evaluations()` |
| R39 | GET `/api/debug/word/targets` | Không body | `{success:b,total:i,targets:[{class:i,word:s}]}` | Mapping source classes 39..101, không tự đổi theo mọi checkpoint; `get_word_debug_targets()` (K11) |
| R40 | POST `/api/debug/word/session` | `WordDebugSessionRequest`; optional owner `X-Session-ID` | Start `{success:b,...DebugStatus}`; stop idle thêm message/status; stop active `{success:b,message:s,session_id:s,session_dir:s,target_word:s,target_class:i,trial:i,total_sequences:i,summary:O}` | 400 action/target/trial/ID, 409 owner conflict; `manage_word_debug_session()` (K11) |
| R41 | POST `/api/debug/word/event` | `WordDebugEventRequest`; optional owner header | `{success:b}`; false nếu event bị bỏ qua | 400 invalid owner ID; HTTP 200 false cho whitelist/inactive/owner mismatch; `log_word_debug_event()` (K11) |
| R42 | GET `/api/debug/word/status` | Không body | `DebugStatus`, không có success wrapper mặc định | `get_word_debug_status()` (K11) |

### 2.4. Production, desktop và framework routes

| ID | Method / endpoint | Request | Response contract | Source / điều kiện |
| --- | --- | --- | --- | --- |
| R43 | GET, HEAD `/healthz` | Không body | GET `{ready:b,qipedc_index_available:b,qipedc_indexed_count:i/null,commit:s/null}`; HEAD body rỗng. 200 nếu SSTCN has_weights, 503 nếu không | `app/backend/production.py`, `healthz()` (K02); production/desktop entry |
| R44 | GET `/api/desktop/meta` | Optional `X-VSL-Instance-Token` | `{desktop:true,pid:i,port:i,ready:b,data_dir:s,token_match:b/null,instance_token:s/null}` | `app/desktop/server_entry.py`, `desktop_meta()` (K03); token chỉ echo khi header khớp, không có header → null |
| R45 | POST `/api/desktop/shutdown` | Instance header phải khớp; không body model | `{success:true,stopping:true}`; đặt `should_exit` trong thread sau delay | 403 invalid token; `desktop_shutdown()` (K03); không chứng minh tất cả browser-close paths đều gọi route |

Ngoài 45 declarations, default `FastAPI.__init__()` / `setup()` trong package hiện hữu sinh `/openapi.json` (JSON OpenAPI), `/docs` (Swagger HTML), `/docs/oauth2-redirect` (HTML), `/redoc` (HTML). Đăng ký qua `add_route` với GET/HEAD theo `starlette.routing.Route` default; suy ra tĩnh từ framework, chưa xác nhận qua HTTP. Ba route R43–R45 có `include_in_schema=False`, nên chỉ đọc OpenAPI không đủ inventory. Static mount `/` phục vụ `app/dist` qua GET/HEAD, không phải JSON API; CORS có thể xử lý preflight OPTIONS, không phải endpoint nghiệp vụ mới (K01–K03, K16).

## 3. Request Schemas

Có **18 class BaseModel / 99 fields**, gồm một nested camera frame và 17 body model. Tất cả khai báo ở `app/backend/app.py` (K01). `Optional` có default null cho phép gửi null; required field không có default được đánh dấu `required`. Source không cấu hình `extra='forbid'` hoặc strict mode: kiểm tra offline cho thấy extra field bị bỏ qua theo Pydantic default, không coi unknown keys là lỗi chắc chắn. Constraints dưới đây không thay semantic checks trong handler.

### 3.1. LandmarkRequest / CameraLandmarkFrame

| Field group | Type / default | Constraint / cách dùng |
| --- | --- | --- |
| `landmarks` | `float[][]/null=null` | Nhánh một tay thường cần 21×3 finite; model không ép chiều. Rỗng/null có thể là hand-release |
| `multi_hands` | `dict[]/null=null` | Nếu có, recognizer ưu tiên phần tử đầu, rồi tay thứ hai; entry cần `landmarks`, optional `handedness`. Top-level list không có max_length schema |
| `handedness` | `s/null=Right` | Accepted nhưng R15 không forward trực tiếp field này; recognizer lấy từ multi_hands hoặc default Right (K04) |
| `mode` | `s/null=null` | Handler lấy body truthy trước `X-Conversion-Mode`; whitelist `letters,digits,words,sentence,letters_numbers` |
| `timestamp` | `n/null=null` | Handler truyền vào recognizer; wrapper có fallback từ landmark_extract_ts |
| `expected_sign`, `session_id`, `trial_id` | `s/null=null` | Context/logging/session semantics khác nhau; expected_sign có legacy arbitration exception bên dưới; không dùng campaign session như auth token |
| `frame_idx` | `i/null=null` | Diagnostic index; parse header fallback nếu body null |
| `client_capture_ts`, `landmark_extract_ts`, `request_send_ts` | `n/null=null` | Telemetry; header fallback chỉ khi body null |
| `signer_id` | `s/null=null` | Metadata, không phải authenticated identity |
| `image_width`, `image_height`, `mediapipe_model_complexity` | `i/null=null` | Không có schema ge/range constraint trong source |
| `handedness_score`, `tracking_confidence`, `camera_fps` | `n/null=null` | Không có schema 0..1/FPS constraint riêng |
| `processing_resolution` | `s/null=null` | Telemetry |
| `video_pts_sec`, `video_frame_idx` | `(n hoặc s)/null=null` | Cho phép giá trị như `UNKNOWN`; không coi video_frame_idx là field integer-only |
| `phase` | Literal hoặc null, default null | `PRE_IDLE,ENTRY,STABLE_HOLD,EXIT,POST_IDLE` |
| `camera_frames` | `CameraLandmarkFrame[]/null=null` | Nếu có: 1..16 frames, mode phải letters/digits và có camera_session_id; timestamp finite, tăng nghiêm ngặt trong batch |
| `camera_session_id` | `s/null=null` | Pattern `^[A-Za-z0-9_-]{12,64}$`; khác client session validator |
| `sentence_epoch` | `i/null=null`, ge 0 | Null nghĩa bỏ qua epoch compare ở branches có check, không tự lấy epoch client |

Nested `CameraLandmarkFrame`: `timestamp:n` **required**; `landmarks:float[][]` **required**, max 21 điểm nhưng không min 21/không schema ép 3 tọa độ; `multi_hands:dict[]=[]`, max 2. Batch processor dùng timestamp/landmarks/multi_hands, không tự forward toàn bộ telemetry/expected_sign ở request ngoài cho từng frame. `multi_hands` có thể làm đường chọn tay khác `landmarks` (K01, K04).

### 3.2. SequenceRequest

| Field | Type / default | Constraint / semantics |
| --- | --- | --- |
| `sequence` | `float[][][]`, required | Contract thường T×75×3, pose 33 + left 21 + right 21. Schema không ép shape/T, handler/gate/model kiểm tra theo nhánh |
| `threshold` | `n/null=0.65` | Không có schema ge/le; null/out-of-range không được coi là giá trị model đã xác nhận hỗ trợ |
| `mode`, `session_id`, `topic_id` | `s/null=null` | Mode body truthy thắng header; R26 không có cùng whitelist check của R15 |
| `timestamps` | `n[]/null=null` | Handler dùng khi length khớp sequence; không có schema đảm bảo matching length/monotonic |
| `debug_meta` | `O/null=null` | Mở; metadata/debug không phải authentication |
| `live_words` | `b=false` | Chỉ kích hoạt live path khi mode == words |
| `vocab_scope` | Literal `all/common`, default all | Dùng trong live matching; không phải arbitrary string |
| `qipedc_entries` | `s[]=[]`, max 12 | Additional IDs phải qua scope/eligibility checks, không mặc định được chấp nhận |
| `include_diagnostic` | `b=false` | Bổ sung diagnostic/pipeline/timing branches |
| `include_word_candidates` | `b=false` | Effective ở words; candidate schema mục 4 |
| `gesture_complete` | `b=false` | Live end-of-gesture behavior; không tự nghĩa đã confirm token |
| `calibration_profile` | `s/null=null` | Pattern `^[a-f0-9]{32}$`; personal examples chỉ được load khi nhánh completed gesture cho phép |
| `aspect_ratio` | `n=1.0`, 0.25..4.0 | Browser gửi tỷ lệ frame; khác timestamp/coordinate scaling |
| `allow_short_sequences` | `b/null=null` | Explicit thắng global flag; live fallback có điều kiện explicit riêng |
| `sentence_epoch` | `i/null=null`, ge 0 | Xem phạm vi epoch check tại mục 6 |

`recognize_sequence()` cho non-live có min request gate 12 frame khi allow_short, nếu không 30; model helper còn shape/visibility checks riêng. Live dùng window tới 140 frames ở API và có early gate/DTW returns. Không suy ra mọi nested array JSON hợp schema sẽ được inference; công thức/features/threshold tuning thuộc DEV-DOC-04/05 (K01, K04, K06).

### 3.3. Các body models còn lại

| Model | Required fields | Optional/default fields và semantic validation |
| --- | --- | --- |
| `FrameRequest` | `image_base64:s` | Data URL prefix có thể được bỏ trước decode; semantic decode lỗi ở handler |
| `TextToSignRequest` | `text:s` | Chuỗi rỗng được NLP trả sequence rỗng |
| `PrefetchRequest` | Không | `ids:s[]=[]`, `kind:s=videos`; kind phải videos/thumbs ở handler |
| `LearnRequest` | `id:s` | `fps:n=8.0`, `dur:n=0.0`, `frames:array=[]`; `learn()` kiểm ID và 4..600 frame objects, các vector p/l/r nếu có cần độ dài 27/63/63 |
| `QipedcPracticeRequest` | `sequence:float[][][]` | T từ 4..180 ở schema; `aspect_ratio:n=1.0` 0.25..4; `mirror:b=false`. Geometry/visibility còn kiểm ở helper |
| `CalibrationSampleRequest` | `label:s`, `sequence:float[][][]` | `entry_id:s/null=null`, `timestamps:n[]/null=null`, `signer_id:s/null=personal`, `calibration_profile:s/null=null` 32 lowercase hex, `aspect_ratio:n=1.0` 0.25..4 |
| `ClearSentenceRequest` | Không | `session_id:s/null=null`, `sentence_epoch:i/null=null` ge 0; body toàn phần cũng optional |
| `PilotControlRequest` | `enabled:b` | `filepath:s/null=null` nhưng **mọi non-null filepath bị API từ chối**; `session_id:s/null=null` |
| `PilotFlushRequest` | Không | `session_id:s/null=null`, `trial_id:s/null=null`; field trial_id không được session-flush handler dùng |
| `PilotTrialRequest` | `session_id:s`, `trial_id:s` | Semantic validation riêng: session 3..64 và trial 3..128, chars theo source; trial ID không strip như session |
| `PilotManifestRequest` | `session_id:s`, `manifest:O` | Helper yêu cầu manifest.session_id; không tự tạo đầy đủ manifest/hash từ arbitrary body |
| `PilotSidecarRequest` | `session_id:s`, `sync_data:O` | sync_data.trial_id optional; có thì được validate/digest và exclusive create |
| `PilotEvaluationRequest` | `session_id:s`, `report:O` | `frames:O[]/null=null`; report mở nhưng handler kỳ vọng `letters`, `summary` có cấu trúc thích hợp nếu gửi |
| `WordDebugSessionRequest` | `action:s` | `target_class:i/null=null`, `target_word:s/null=null`, `trial:i/null=1`, `session_prefix:s/null=A01_1_T01`; action manual start/stop, target 39..101 và mapping match, trial>=1 |
| `WordDebugEventRequest` | `event_type:s` | `frame_count,frames_before_reset,consecutive_missing_frames,debounce_threshold,pose_zero_frames,left_hand_zero_frames,right_hand_zero_frames`: i/null=null; `reason,tracker_engine,active_instance_engine,requested_engine,landmarks_source,detail`: s/null=null |

`WordDebugEventRequest.event_type` chỉ được logger nhận khi thuộc `SEQUENCE_RESET`, `HOLISTIC_UNAVAILABLE`, `ENGINE_FALLBACK_BLOCKED`, `POSE_TRACKING_LOST`; model chỉ yêu cầu string, ngoài whitelist có thể HTTP 200 success false. `expected_sign`/target metadata không phải bằng chứng prediction đúng; các data quality/eligibility checks vẫn độc lập (K01, K04, K10, K11).

**REV-08 — ngoại lệ expected_sign:** K04 `_predict_landmarks_impl()`, nhánh `is_legacy_mode` cho digit 1/2/6 kiểm `expected_sign == digit_sign or geom_sign == "NEUTRAL"` để chọn digit geometry. Vì vậy không áp tuyên bố “logging-only” cho mọi compatibility branch. Không suy ra target được dùng trong mọi classifier hoặc mọi route; batch processor không tự forward toàn request context xuống từng frame. [Chương 06](06-recognition-pipelines.md) mô tả arbitration; chương 10 giữ test **LEGACY-EXPECTED** để kiểm reachability/ảnh hưởng với cùng input đổi expected_sign, vẫn NOT RUN, chưa sửa nghiệp vụ.

## 4. Response Records và các union branches

| Record | Fields / ý nghĩa | Source symbol |
| --- | --- | --- |
| `Entry` | `id,word,label,gloss,pos,definition,how_to,category,source,region_label:s`; `keys:s[]` tối đa 4; nullable `video_url,thumb_url,image_url,pose_key,motion_id,region,rank,sstcn_index`; `variants:array`; optional `regional_practice_variants`; bool `no_south,common,fingerspelling,proper_noun` | `app/backend/models/lexicon.py`, `compact_entry()`; `rank/sstcn_index` số/null theo dữ liệu, không có response validator (K05) |
| Built-in `Sign` / `SignMetadata` | Record từ `VSL_ALPHABET`, `VSL_VOCABULARY` hoặc `SIGN_METADATA_102`, có description/pose/fingers/motion hoặc index/term/category/video metadata tùy catalog. R31 bổ sung/đổi image, entry, word, variants, definition nếu có lexicon link | `app/backend/models/vsl_dictionary.py`, các mappings; `get_dictionary()`, `get_vsl_102_classes()` (K01, K05) |
| `Topics` | `num_classes,word_classes_count,excluded_gt_count,preprocessing_version:i`; `topics:[{id:s,label:s,count:i,indices:i[],words:s[]}]`; `words:[{index:i,term:s,entry_id:s/null}]` | `app/backend/vision/recognizer.py`, `get_sstcn_topics_info()` (K04) |
| `SignItem` | `token,gloss,label,word,type:s`, `duration_ms:i`; `motion_id,pose_key,clip`, `avatar_symbol?`, `has_pose:b`, `description:s`; vocabulary còn `entry_id,definition,how_to,pos,source,video_url,thumb_url,variants,region,region_label,no_south,video_id,spell,sign_description,sstcn_index,motion_type,avatar_pose,fingers_state`; fingerspelling còn `spelled_word` | `app/backend/nlp/text_to_vsl.py`, `_vocab_item()`, `_letter_item()` (K09); nullable/absence tùy branch, không bắt buộc tất cả keys ở mọi item |
| `Motion` | `id:s,fps:n,duration_ms:i,video_duration_ms:i,sync_video:b,tongue:any/null,hand_coverage:O/null,active:n[],source:s,keyframes:array` | `app/backend/models/motion_format.py`, `frames_to_keyframes()` (K08) |
| Motion keyframe | `t:n` giây; `body:{torso:n[],head:n[]}`; cho mỗi right/left có `Arm,Forearm,Wrist:n[]`, `Twist:n`, `Fingers:O` theo `FINGER_CHANNELS` | `frames_to_keyframes()`, `LAYOUT`, `FINGER_CHANNELS`; không truyền flat disk row thẳng cho UI |
| `DebugStatus` | `active:b,owner_session_id:s/null,session_id:s/null,campaign:s/null,target_word:s/null,target_class:i/null,trial:i/null,seq_count:i,reset_count:i,blocked_fallback_count:i,checkpoint:O` | `app/backend/vision/word_debugger.py`, `get_status()` (K11) |
| Debug stop `summary` | Backend-computed observation summary có verdict, counts/windows, confidence, labels, tracking/source, client FPS/latency/window duration và timestamps | `WordDebugger._end_session_locked()`/`CSV_FIELDNAMES` (K11); accuracy field trong một debug trial không phải accuracy benchmark toàn hệ thống |

**Motion contracts (REV-16):** LearnRequest/raw frame là 9 pose +21 left +21 right world landmarks đã pack; file motion trên disk là 69 channels radians/frame; GET motion trả named keyframes với t seconds. Không gửi packed 69D hoặc SSTCN 75-joint tensor thay raw learn frames. [Chương08](08-text-to-sign-and-3d.md#41-ba-dạng-dữ-liệu-cần-phân-biệt) mô tả fields, units và format conversion; Mixamo action t là normalized progress, khác Robot API time.

### 4.1. RecognitionResult

| Branch | Contract |
| --- | --- |
| Landmark prediction | Thường có `sign,label,type:s`, `confidence:n`, `confirmed:b`, `new_token:s/null`, `sentence:s`; event fields `confirm_event_id,tts_event_id`, `tts_speak,replaced_token` nullable/có thể thiếu theo return branch; letters thêm `source,prediction_source,classifier_details`, `pending_tts`; digits có thể có `tts_text,detector_10` |
| SSTCN prediction | `success:b,sign,label:s,index:i,confidence:n,category,description,video_url,image_url`, `entry_id`, `variants`, `region`, `topic_id`, `preprocessing_version:i`, `confirmed,new_token,replaced_token,tts_speak,sentence`, `top_k`, `inference_time_ms:n`; words thêm `scope_rejected,reject_reason,word_scope_valid` |
| `top_k` item | `{index:i,term:s,confidence:n,entry_id?:s/null}`; không bảo đảm label được nhận vào subtitle |
| Live DTW accepted candidate | `success:true,sign,label,entry_id,category,source,confidence,video_url,region,word_scope_valid,scope_rejected,top_k,match_method,hand_count,requires_user_confirmation,confirmed:false,new_token:null` |
| Gate/ambiguous/rejected | `NEUTRAL`, confidence 0, confirmed false/new_token null; có thể có `motion_detected`, suggestions/reject_reason/fallback_blocked và các fields khác tùy nhánh |
| Internal model error | `data:{success:false,error:s}` có thể được bọc bởi outer `{success:true,data:...}`; khác HTTP 500 |
| Stale | `_build_stale_discarded_payload()` có `sign:NEUTRAL,label,type,confidence:0,confirmed:false`, null confirm/token/TTS fields, `stale_discarded:true`, `sentence` hiện tại |
| Candidate/diagnostic extension | Khi flags tương ứng hiệu lực: `word_candidates:[{entry_id,word,confidence,video_url,region,source,match_method}]`, tối đa 5 từ đã deduplicate/scope-check; `diagnostic:O` chứa gate, QIPEDC, SSTCN, timings, pipeline steps và decision theo nhánh |

Source: `app/backend/app.py`, `recognize_landmarks()`, `recognize_sequence()`, `_manual_word_candidates()`, `_build_stale_discarded_payload()`; `app/backend/vision/recognizer.py`, `predict_sequence()`, `_predict_landmarks_impl()` (K01, K04). Không coi field vắng mặt là lỗi schema mặc định hoặc `confirmed=true` chỉ vì `sign` khác NEUTRAL. `confidence` từ DTW similarity và classifier probability có nguồn khác nhau; không coi chúng được hiệu chuẩn đồng nhất.

## 5. Identity, Headers và Request Precedence

### 5.1. Các loại ID khác nhau

| ID | Định dạng / scope | Không được đồng nhất với |
| --- | --- | --- |
| Client session | `validate_client_session_id()`: strip, 3..64 `[A-Za-z0-9_-]`, có ít nhất một chữ/số; key trong SessionStore | Authenticated user, calibration profile hoặc pilot campaign |
| Camera session | Body regex12..64, key camera temporal states bên trong client recognizer | Client session; có thể làm fallback identity khi thiếu header/body theo quy tắc dưới |
| Pilot session | `pilot_logger.validate_session_id()`: strip, 3..64 ASCII chữ/số/underscore/hyphen, có chữ/số | Header owner; pilot body session có thể khác owner session hợp lệ |
| Pilot trial | `validate_trial_id()`:3..128 ASCII chars như source, không strip; key `(pilot_session,trial_id)` | Camera frame_idx, client epoch hoặc log filename |
| Calibration profile | 32 lowercase hex, chọn persistent live references | Login token hoặc server SessionStore entry |
| Instance token | Process-local desktop token đối chiếu header | Recognition session hoặc document sample ID |

Source: K01, K03, K04, K10, K12. Header owner là cơ chế context/conflict control hiện hữu, không chứng minh authentication; các IDs này có validation và lifecycle khác nhau.

### 5.2. `_resolve_request_session()` đúng thứ tự

1. Validate header `X-Session-ID` nếu có và body `session_id` nếu có; sai một trong hai trả 400.
2. Nếu cả hai có nhưng khác nhau, trả 400; không chọn một bên thắng im lặng.
3. Nếu resolved header/body có mặt, dùng ID đó. Body hợp lệ vẫn được nhận dù có `X-Enforce-Session-ID:1`; flag chỉ chặn fallback khi không có resolved identity.
4. Nếu chưa có ID và có camera fallback hợp lệ, không enforce, dùng camera ID làm client identity; effective recognizer session argument có thể null.
5. Nếu vẫn thiếu và enforce=1, trả 400.
6. Nếu được helper xác nhận internal-test context, dùng `_testclient_default_`; production/Render/Uvicorn guard được kiểm trước. Test default không phải network session mặc định.
7. Trường hợp online còn lại: sinh `ephemeral_<uuid>` và lease clone dùng một lần, không thêm vào stored sessions. Client không được kỳ vọng giữ sentence giữa các request kiểu này.

`_lease_for_client()` nhận dạng ephemeral bằng prefix để chọn lease mode. Các nhánh compatibility cho recognizer không có method mới có fallback `hasattr/TypeError`; không suy ra behavior của gói hiện tại chỉ từ nhánh test tương thích. Source: `app/backend/app.py`, `_resolve_request_session()`, `_is_verified_internal_test_request()`, `_lease_for_client()` (K01); `SessionStore._acquire_ephemeral()` (K04).

### 5.3. Headers và field precedence

| Dữ liệu | Nguồn được dùng | Handler / giới hạn |
| --- | --- | --- |
| Mode | Body truthy → `X-Conversion-Mode` | R15 whitelist; R26 không có check whitelist tương tự |
| Identity | Header/body phải nhất quán; rồi fallback như trên | R15/R26/R36; không áp cùng quy tắc tự động cho pilot/debug/calibration |
| Expected sign / trial / signer | Body truthy → `X-Expected-Sign`, `X-Trial-ID`, `X-Signer-ID` | R15 truyền recognizer/context; không phải auth hoặc kết quả ground truth đã xác minh |
| Frame index | Body nếu không null → `X-Frame-Idx`; parse integer lỗi → null | R15; nội bộ có thể tự cấp frame index |
| Telemetry timestamps | Body nếu không null → `X-Client-Capture-Ts`, `X-Landmark-Extract-Ts`, `X-Request-Send-Ts`; parse header lỗi → null | R15; không ép cùng clock với server |
| Video metadata | Body nếu không null → `X-Video-Pts-Sec`, `X-Video-Frame-Idx` | R15; string/number theo request |
| Camera batch | Body camera_frames nếu không null chọn batch path trước single-frame | Phải mode letters/digits, camera ID và monotonic finite timestamps; không merge hai payload thành hai lần inference |
| Calibration summary | Hợp lệ `X-VSL-Calibration-Profile` → nếu không, `X-Session-ID` → global labels | R30; malformed profile header có thể không bị reject |
| Desktop control | `X-VSL-Instance-Token` | R44 có thể thiếu; R45 bắt buộc khớp; không gửi token thật trong ví dụ |
| Workspace profile | `X-VSL-Workspace-Profile:1` + loopback guard | R28; không dùng X-Session-ID thay điều kiện này |

### 5.4. Timestamp/shape contract frontend–backend

Bundle camera/pilot có helper `Qr()` tính epoch seconds từ `performance.timeOrigin + performance.now()` hoặc `Date.now()/1000`; server nhận `time.time()` cho receive timestamp. Window words còn dùng `performance.now()`/duration milliseconds trong buffer/diagnostic paths. `video_pts_sec` là media time, frame index là thứ tự, `sentence_epoch` là counter logic. Không trừ hoặc so trực tiếp các clock/đơn vị này mà chưa đối chiếu đúng field/caller. Camera batch phải tăng theo timestamp trong cùng batch; schema sequence không bảo đảm monotonic và handler có thể bỏ timestamps khi length lệch (K01, K04, K13).

Model không đồng nghĩa validators đã ép đủ shape: R15 nhận nested float arrays rồi recognizer chọn `multi_hands` trước landmarks, kiểm 21×3/finite và có thể trả NEUTRAL cho invalid tracking; R26 có gate/model validation theo nhánh; calibration/profile/practice có ràng buộc khác. Không gửi JPEG/frame RGB vào landmark API hoặc coi HTTP 422 là cách duy nhất báo input không đủ chất lượng (K01, K04, K06).

## 6. SessionStore, Epoch, Reset và Confirmation

### 6.1. Lifecycle và concurrency

| Thành phần | Contract source | Ảnh hưởng |
| --- | --- | --- |
| Root recognizer | Model resources nạp một lần trong import App; clone chia sẻ SSTCN/MLP/static head/alphabet classifier | Session mới không phải model mới hoặc checkpoint mới |
| Stored sessions | OrderedDict, `SESSION_TTL_SEC=1800`, `MAX_SESSIONS=256`; TTL/LRU dựa activity, cleanup khi acquire/get hoặc gọi helper | Không có daemon cleanup được chứng minh; các giá trị là code defaults, không phải env |
| Acquisition | Store RLock cập nhật active_count/LRU, tạo clone nếu cần; không evict entry có active_count>0 | Chờ per-session lock cũng có thể đã pin active_count; khi không còn slot idle raise capacity error → 503 |
| Lease | `_SessionLease` lấy per-session `_pilot_temporal_lock`; `finally` release lock và giảm active_count | Cùng client được serialize theo lock acquisition, không đảm bảo capture/network arrival order |
| Khác client | Clone có histories/FSM/detector/token/epoch riêng, chung model | Không có global model-inference serialization lock được chứng minh; không suy ra độc lập toàn bộ diagnostics/cache |
| Ephemeral | Clone dùng một lần, không chiếm persistent SessionStore slots | Request thiếu stable identity không có sentence continuity |
| Camera states | `predict_camera_frames()` tạo trạng thái theo camera ID, tối đa 64 LRU entries; ordered list processing | Một client có nhiều camera state; sentence list được share với client khi có `_client_session_id`, còn temporal gesture state riêng |
| Eviction/restart | Bỏ clone RAM hoặc process state | Không xóa calibration/logs; epoch/events/tokens mới không được khôi phục từ disk trong source này |
| Multi-worker | Desktop cấu hình workers 1; SessionStore/cache/logger là process-local | Không có shared state coordination cho nhiều worker; không tăng workers như thay đổi vô hại |

Source: `app/backend/vision/recognizer.py`, `SessionStore`, `_SessionLease`, `_create_session_clone()`, `predict_camera_frames()`; desktop config K03/K04. Lock tests/concurrent HTTP chưa thực hiện; đây là concurrency contract đọc từ source.

`get_or_create()` / `get_session_recognizer()` trả recognizer mà không tự tăng active_count hoặc giữ per-session lease lock cho caller. Các guarantee pinning/serialization ở bảng áp dụng đường `lease_session()` context manager; không suy rộng sang caller nội bộ giữ object trực tiếp. `SessionStore.clear()` chỉ bỏ entries idle, không bảo đảm xóa entry đang được lease (K04).

**REV-02, làm rõ trong DEV-DOC-04:** không phải mọi recognition request đi qua lease. R26 có length/motion rejection và DTW accepted/scope-rejected early returns trước `_lease_for_client()`; chỉ nhánh SSTCN/tie-break tương ứng đi qua check đó. Identity resolution không đồng nghĩa đã acquire lease. [Decision table chương 06](06-recognition-pipelines.md#8-hybrid-decision-logic-và-epoch-boundary) ghi thứ tự; REV-03/04 về clear retry/race/failed acknowledgement nằm trong backlog chương 10, vẫn Deferred, chưa sửa source.

### 6.2. Epoch và reset không tương đương nhau

| Operation | Thay đổi | Không được suy ra |
| --- | --- | --- |
| `clear_sentence(sentence_epoch)` | Dưới per-recognizer lock, đặt `max(previous+1, requested nếu có)`, clear token list/history, một số neutral/digit/TTS state; cập nhật camera states và reset digit 10 detector; trả sentence rỗng và epoch | Không xóa SessionStore hoặc persistent data; không gọi toàn bộ `reset_diacritic_fsm()`; không phải reset mọi field |
| `reset()` nội bộ | Reset temporal fields và diacritic FSM; root không có client ID còn gọi `session_store.clear()` chỉ bỏ idle entries | Không có HTTP `/api/reset` hiện hữu; reset không tự đồng nghĩa tăng epoch hoặc xóa tất cả busy sessions |
| Frontend clear wrapper `Qn()` | Tăng local epoch trước, POST clear với stable client header, cập nhật local epoch nếu server trả số lớn hơn | Catch trả `{success:true}` không có acknowledgement epoch; chưa chứng minh server đã clear khi lỗi mạng |
| Mode/window/generation reset frontend | Bỏ buffers, candidate votes và phản hồi không còn khớp generation/mode/topic/window | Không tự xóa checkpoint, calibration hoặc mọi server session |

Clear **không idempotent theo requested epoch**: gọi lặp với cùng số vẫn có thể tăng `previous+1`. Không dùng retry như upsert epoch giữ nguyên. Request có epoch lớn hơn không tự cập nhật server clear epoch; các check chỉ so `request_epoch < current_clear_epoch`. Request null bỏ compare, không tương đương epoch 0 (K01, K04, K13).

Epoch stale check hiện có ở camera/landmark lease và các nhánh gọi SSTCN/tie-break trong sequence API. Gate/DTW early-return paths có thể trả trước lease/epoch compare; **không có global epoch filter bao mọi response R26**. Frontend generation/window checks vẫn cần để loại kết quả cũ. Stale response payload không trả field sentence_epoch mới, khác clear response (K01, K13).

```mermaid
sequenceDiagram
    participant F as Frontend
    participant A as FastAPI
    participant S as SessionStore
    participant R as Client recognizer
    F->>A: Recognition with session and old epoch
    A->>S: Acquire entry and increment active_count
    S->>R: Acquire per-session lock
    A->>R: Compare epoch and process allowed branch
    F->>F: Clear display and increment local epoch
    F->>A: POST clear_sentence
    Note over A,R: Same-client clear waits for recognizer lock
    R-->>A: Prior prediction
    A->>S: Release lease
    A->>R: Clear under lease, advance epoch
    R-->>A: Empty sentence and new epoch
    A-->>F: Clear response
    A-->>F: Prior response may arrive late
    F->>F: Discard old generation/window response
    Note over F,R: Diagram illustrates a race; arrival order is not guaranteed
```

Căn cứ K01/K04/K13. Sơ đồ minh họa một interleaving có thể xảy ra, không phải runtime trace; response clear có thể đến trước/sau prediction tùy scheduling/network. Các nhánh early-return không lấy lease không nằm trong guarantee của lock này. Mermaid chưa render.

### 6.3. Prediction, token và speech contract

- `sign`/`label` mô tả prediction; `confirmed` là quyết định của branch backend, không tự là quyết định cuối của UI words.
- `new_token` là nội dung token mới, `replaced_token` báo nội dung trước được thay; không dùng nó như stable token ID. Digits/diacritics có thể sửa token thay vì append thêm một sign.
- `confirm_event_id` và `tts_event_id` phục vụ chống chốt/phát âm trùng; `_next_event_id()` dùng prefix, session key và counter của recognizer/camera object. Không phải global UUID hoặc durable idempotency key sau eviction/restart.
- `tts_speak`/`tts_text` có nghĩa riêng so với `new_token`; có pending/delayed TTS. Không mặc định confirmed và speech luôn xảy ra cùng frame.
- `sentence` backend là state tương ứng client/branch; live words thường gọi `confirm=False` và frontend tự consensus/manual acceptance, nên không xem nó là canonical subtitle cho mọi mode.
- Live DTW candidate có thể `confirmed=false`; UI xét scope, GT rejection, votes/release/cooldown, manual confirmation và duplicate suppression. SSTCN live gọi QIPEDC corroboration gate; bị chặn có thể trả NEUTRAL. `corroborate_sstcn_entry()==true` có cả trường hợp không entry/index/indexed ID để kiểm, không tự chứng minh reference đồng thuận (REV-11; chương 06).
- Bundle TTS controller `speakConfirmedEvent()` nhớ tối đa 256 event IDs theo default; duplicate ID bị bỏ, history reset có lựa chọn riêng. Đây là dedup trong client, không phải exactly-once delivery giữa server và browser.

Source: K01/K04/K13, cụ thể `_next_event_id()`, `_predict_landmarks_impl()`, `predict_sequence()`, `_manual_word_candidates()`, các markers `requires_user_confirmation`, `accepted_qipedc`, `accepted_sstcn`, `speakConfirmedEvent`. Rules/threshold nhận diện chi tiết tại [chương06](06-recognition-pipelines.md).

```mermaid
sequenceDiagram
    participant F as Frontend word window
    participant A as recognize_sequence
    participant G as Gate and DTW
    participant R as Session recognizer
    F->>A: Sequence, identity, flags, optional epoch/profile
    A->>G: Analyze motion and scope; match if eligible
    alt Gate or DTW early return
        G-->>A: NEUTRAL / candidate / suggestions
        A-->>F: Candidate response without universal epoch lease
    else Conditional SSTCN or tie-break
        A->>R: Lease, compare epoch, predict
        R-->>A: Prediction / stale / model error
        A->>G: Scope and corroboration if required
        A-->>F: Filtered result
    end
    F->>F: Generation/window check, consensus or manual choice
    F->>F: Commit subtitle and optional speech only when accepted
```

Căn cứ K01/K04/K06/K13. Phân nhánh được rút gọn; không ngụ ý tất cả requests chạy DTW rồi SSTCN. Chưa render và chưa runtime-test race/consensus.

## 7. Error Handling, Fallback & Readiness

| Lớp / trường hợp | Hành vi có bằng chứng | Consumer cần phân biệt |
| --- | --- | --- |
| Request model / query validation | Framework parse body/types/Field constraints; offline models có coercion/defaults và bỏ extra fields | JSON hợp lệ chưa chứng minh semantic hợp lệ; HTTP 422 dự kiến theo default handler, không phải mọi bad input đều 422 |
| Desktop guard | HTTP 403 cho Host/Origin/Referer không hợp lệ; shutdown token 403 | Không đi vào nghiệp vụ; header absent và mismatch được source xử lý khác nhau (K03) |
| Session/mode/batch validation | R15/R26/R36 có nhánh HTTP 400; batch thiếu camera ID/mode phù hợp hoặc timestamp không tăng/finite → 400 | Query/body optional không loại bỏ handler validation |
| Capacity | SessionStore không evict active entries, API catch → 503 | Là resource/state capacity, không phải model confidence thấp |
| Model/gate result | Có NEUTRAL/200, inner success false/200 hoặc explicit blocked fields | Kiểm cả outer/inner success, source, stale/scope flags và confirmation |
| Practice | Missing preparation 409, import dependency 503, extraction/recording validation 422 | Message có đề cập MediaPipe version trong source không phải xác nhận đã cài/test version đó |
| Media | API 404/502; range 206/416; download SSL error có nhánh `_download()` thử kết nối không verify certificate | Mô tả fallback đang có, không coi nó là cam kết an toàn hoặc mọi browser tự quay về URL gốc (K07) |
| Unexpected exceptions | Nhiều handler bọc HTTP 500 detail str; một số propagate framework 500 | Error text có thể chứa paths/metadata; không đưa giá trị thật vào báo cáo |
| Pilot/session flush | HTTP 200 có thể success false/error_code; disable chỉ báo tắt state | Không dùng HTTP 200, queue.empty hoặc enabled=false làm durable flush acknowledgement |
| OpenAPI/documentation | Generated routes không có đầy đủ dynamic return contracts, desktop routes bị ẩn khỏi schema | Không thay inventory source bằng OpenAPI fetch chưa thực hiện |

`video_cache.read_range()` chỉ xử lý pattern một range theo implementation; multi-range/RFC edge cases chưa kiểm thử. Binary response có `Content-Encoding:identity`, `Accept-Ranges`, cache header immutable/max-age; 206 thêm Content-Range, 416 trả `bytes */size`. Không áp success/data JSON parser lên response này (K01, K07).

### Frontend wrapper contracts

| Wrapper / marker trong `app/dist/assets/index-Dm3ci2eu.js` | Failure result / caller behavior xác minh tĩnh |
| --- | --- |
| `Yn()` / `/api/recognize_landmarks` | Catch tạo `{success:true,backend_error:true,error,data:<heuristic fallback>}`; **camera response handler có check `backend_error` rồi log/callback và return trước caption processing**. Không xem fallback heuristic là backend inference thành công |
| `Un()` / `/api/recognize_sequence` | Fetch không ok hoặc exception → `{success:false,error}`; API 200 inner success false cần caller kiểm thêm |
| `Zn()` / `/api/text_to_sign` | API lỗi → client tokenizer `cr()`, trả success true, offline true, spelling items; khác NLP backend |
| `Qn()` / clear | Tăng local epoch trước request; catch trả success true nhưng không có server epoch acknowledgement |
| `kn()` / health | Catch → `{status:offline,error}`; không phải response của server `/api/health` |
| `Wn()` / practice | HTTP non-ok parse detail string nếu có rồi throw; không có cùng fallback envelope với landmarks |

Các wrappers là client-generated objects, không ghi chúng vào schema HTTP backend. Chưa runtime-test mọi caller/fallback; phát hiện camera handler guard là đối chiếu sâu hơn so với giới hạn đã ghi ở DEV-DOC-02 (K13).

### Readiness khác nhau theo endpoint

`healthz()` trả 200/503 dựa `sstcn_model.has_weights`, thêm index availability/count/commit nhưng không dùng tất cả làm điều kiện ready. HEAD không có JSON body. Desktop meta dùng cùng SSTCN flag; `/api/health` trả metadata, không phải health gate đầy đủ. DTW warm count có thể null khi background chưa cập nhật. Nếu default SSTCN load raise trong import, có thể **không có server để trả 503**; không đồng nhất import failure với một health response quan sát được (K01–K04).

## 8. Pilot Accounting, Calibration và Owner Scope

### 8.1. Pilot records / flush contract

`PilotStats` gồm `queued_count,logged_count,dropped_queue_full,dropped_io_error,total_dropped,pending_in_queue:i` và `out_of_trial:O`. `TrialStats` gồm các counters `queued_count,logged_count,dropped_queue_full,dropped_io_error,total_dropped,pending_count,record_count,late_record_count:i`, `sealed,flush_barrier_passed:b` (K10).

`PilotFlushResult` có `success,flush_success,flush_attempted:b`, `flush_semantics:s`, `error_code,error,session_id,requested_session_id,filepath:s/null`, `counter_scope:session_cumulative`, `stats:O/null`, và sáu counters session phía trên (nullable khi stats không có). Các error_code gồm `logger_unavailable,session_mismatch,logging_disabled,flush_failed,io_error,stats_unavailable,record_accounting_mismatch`. Request `trial_id` không biến session flush thành scoped flush (K01, K10).

Trial workflow: open ID duy nhất → recognition/log records có trial context → seal/flush → accounting. Verification đòi record_count>0, queued==logged, pending 0, dropped 0, late 0 và barrier/sealed state phù hợp. R20 có thể success true nhưng trial_verified false; R21 success phản ánh verification. Các `verification_status=VERIFIED/UNKNOWN_OR_INVALID` là **field runtime accounting của API**, khác trạng thái bằng chứng tài liệu (K01, K10).

```mermaid
sequenceDiagram
    participant C as Pilot client
    participant A as Pilot API
    participant L as Logger and queue
    participant W as FIFO worker
    C->>A: Open trial
    A->>L: register_trial(session, trial)
    C->>A: Recognition frames with trial context
    A->>L: Enqueue records, update counters
    C->>A: trial/flush
    A->>L: Seal trial under enqueue barrier lock
    L->>W: Insert FIFO FlushBarrier
    W->>W: Process prior records and update counters
    W-->>L: Barrier completed / timeout or drop
    A->>L: mark_trial_flush and read scoped stats
    A-->>C: success, trial_verified, error_code, stats
    Note over C,W: No fsync / physical-media durability guarantee
```

Căn cứ `flush_pilot_trial()`, `_pilot_trial_context()`, `PilotDiagnosticLogger.register_trial()/seal_trial()/flush()/_worker_loop()` (K01/K10). Barrier nằm trên queue process-global; không chứng minh capture/network frame chưa gửi đã được ghi. Late records sau seal làm verification không hợp lệ. Chưa render Mermaid, chưa chạy flush/concurrency tests.

### 8.2. Owner scope và persistent samples

Pilot root có một active campaign/session với optional owner; start/stop kiểm conflict khi context có đủ IDs. Trial routes kiểm active session/logger, không tự resolve mọi client header. WordDebugger là singleton có owner checks, nhưng `_is_owner()` cho phép khi owner hoặc caller là null; không coi việc chỉ thêm X-Session-ID là authentication cho toàn bộ diagnostics API. Một số file/list/manifest routes không có cùng owner enforcement (K01, K04, K10, K11).

Calibration save có profile: resolve entry, validate scope, gọi `personal_words.save_reference()`; cần finite sequence 10..180, motion/tracking hợp lệ theo helper. Không profile: shape T×75×3, T>=4, sanitize non-finite, reject all-zero, resample 30 và lưu NPY+metadata, có client header thì session directory riêng. Summary có profile/session/global branches tương ứng. Không có optimizer/checkpoint update hoặc endpoint xóa calibration được tìm thấy trong API inventory (K01, K12; storage lifecycle ở chương 03).

## 9. JSON Examples — Source-derived, Offline Only

### 9.1. Payload fixtures cho đủ 18 request models

Object ngoài `{model,payload}` **chỉ là fixture tài liệu**, không phải HTTP envelope. Khi sử dụng contract, body thực là `payload`; CameraLandmarkFrame chỉ là nested object. Tất cả payload dưới đây được validate offline với đúng declarations chọn bằng AST từ source và Pydantic đóng gói; không execute handler. Các sequence/frame rỗng cố ý minh họa **schema hợp lệ nhưng không đủ semantic/tracking**: calibration bị 400, practice có thể 422, learn trả false; không phải mẫu ký hiệu được nhận diện.

```json
[
  {"model":"CameraLandmarkFrame","payload":{"timestamp":1.0,"landmarks":[],"multi_hands":[]}},
  {"model":"LandmarkRequest","payload":{"session_id":"client_demo","mode":"letters","landmarks":[],"sentence_epoch":0}},
  {"model":"FrameRequest","payload":{"image_base64":"not-base64"}},
  {"model":"PilotControlRequest","payload":{"enabled":false,"session_id":"pilot_demo"}},
  {"model":"PilotFlushRequest","payload":{"session_id":"pilot_demo","trial_id":null}},
  {"model":"PilotTrialRequest","payload":{"session_id":"pilot_demo","trial_id":"trial_demo"}},
  {"model":"PilotManifestRequest","payload":{"session_id":"pilot_demo","manifest":{"session_id":"pilot_demo","metadata":{}}}},
  {"model":"PilotSidecarRequest","payload":{"session_id":"pilot_demo","sync_data":{"trial_id":"trial_demo","frames":[]}}},
  {"model":"PilotEvaluationRequest","payload":{"session_id":"pilot_demo","report":{"letters":{},"summary":{}},"frames":[]}},
  {"model":"SequenceRequest","payload":{"session_id":"client_demo","mode":"words","live_words":true,"sequence":[],"sentence_epoch":0}},
  {"model":"CalibrationSampleRequest","payload":{"label":"demo","sequence":[]}},
  {"model":"QipedcPracticeRequest","payload":{"sequence":[[],[],[],[]],"aspect_ratio":1.0,"mirror":false}},
  {"model":"TextToSignRequest","payload":{"text":""}},
  {"model":"PrefetchRequest","payload":{"ids":[],"kind":"videos"}},
  {"model":"LearnRequest","payload":{"id":"demo_motion","frames":[]}},
  {"model":"ClearSentenceRequest","payload":{"session_id":"client_demo","sentence_epoch":1}},
  {"model":"WordDebugSessionRequest","payload":{"action":"start","target_class":39,"trial":1,"session_prefix":"demo"}},
  {"model":"WordDebugEventRequest","payload":{"event_type":"SEQUENCE_RESET","frames_before_reset":0,"reason":"synthetic example"}}
]
```

Camera batch body hợp schema; timestamps chỉ minh họa tăng trong một batch, landmarks rỗng là không có tay, không chứng minh prediction cụ thể:

```json
{
  "session_id":"client_demo",
  "camera_session_id":"camera_demo01",
  "mode":"digits",
  "sentence_epoch":0,
  "camera_frames":[
    {"timestamp":1.0,"landmarks":[],"multi_hands":[]},
    {"timestamp":1.04,"landmarks":[],"multi_hands":[]}
  ]
}
```

Không có JSON body cho GET hoặc POST prepare/shutdown/train không có model. Ví dụ query: R04 có `filter=common&limit=10&offset=0`; R20 dùng `session_id=pilot_demo&trial_id=trial_demo`. R13 form truyền encoded list, không gửi nguyên fixture wrapper. Header instance dùng placeholder qua cấu hình test riêng, không ghi token thật vào tài liệu.

### 9.2. Response branches có căn cứ

R35 text rỗng: response dựng trực tiếp từ `text_to_vsl_glosses('') → []` và `convert_text_to_sign()`, không phải HTTP đã gọi:

```json
{"success":true,"input_text":"","sequence":[],"total_tokens":0,"total_duration_ms":0}
```

R36: giả sử previous epoch 0, request epoch 1; R15 sau đó gửi old epoch 0, sentence hiện rỗng. Hai response dưới đây minh họa đúng hai loại payload khác nhau:

```json
{
  "clear_response":{"success":true,"data":{"sentence":"","sentence_epoch":1}},
  "stale_landmark_response":{
    "success":true,
    "data":{
      "sign":"NEUTRAL","label":"Chờ cử chỉ...","type":"alphabet","confidence":0.0,
      "confirmed":false,"confirm_event_id":null,"new_token":null,"replaced_token":null,
      "tts_speak":null,"tts_event_id":null,"stale_discarded":true,"sentence":""
    }
  }
}
```

R26 outer success không đảm bảo model success; message dưới đây là synthetic placeholder cho `predict_sequence()` catch branch:

```json
{"success":true,"data":{"success":false,"error":"Synthetic model error"}}
```

R17 khi không có logger/session/filepath: handler trả 200 với failure accounting, không phải exception HTTP:

```json
{
  "success":false,"flush_success":false,"flush_attempted":false,
  "flush_semantics":"FIFO worker barrier processed without a logger-reported drop before the barrier; this does not guarantee fsync or physical-media durability.",
  "error_code":"logger_unavailable","error":"No pilot logger is available to verify a flush.",
  "session_id":null,"requested_session_id":null,"filepath":null,"counter_scope":"session_cumulative","stats":null,
  "queued_count":null,"logged_count":null,"pending_in_queue":null,
  "dropped_queue_full":null,"dropped_io_error":null,"total_dropped":null
}
```

R20: nếu active campaign/logger hợp lệ nhưng trial không tồn tại, HTTP 404 có object detail, khác string detail thông thường:

```json
{"detail":{"error_code":"trial_not_found","session_id":"pilot_demo","trial_id":"trial_demo","trial_exists":false}}
```

R44 minh họa shape khi không gửi instance header; PID/path/ready dưới đây đều synthetic, không phải máy/phiên thật:

```json
{"desktop":true,"pid":1234,"port":18765,"ready":true,"data_dir":"<DATA_ROOT>","token_match":null,"instance_token":null}
```

Field vắng mặt, null và false khác nhau. Không dùng các ví dụ synthetic để chứng minh trạng thái runtime, vocabulary coverage, accuracy hoặc logger durability.

## 10. Change Impact Analysis

| Thay đổi contract tương lai | Consumers / state chịu ảnh hưởng | Kiểm chứng cần thiết khi được giao |
| --- | --- | --- |
| Env/data-root/default entry | Import-time constants, static/API boundary, cache/calibration/log roots | Precedence, working directory, permissions, fallback và startup; C01–C12 chương 03 |
| Request shape/field defaults | Pydantic validation, batch selection, tracker payload, model preprocessing | Offline model schema + semantic tests + frontend caller compatibility (K01, K04, K13) |
| Session ID/header semantics | `_resolve_request_session`, SessionStore, camera/pilot owners, clear | Mismatch/ephemeral/enforce/test cases, multi-tab và shared-model isolation (K01, K04, K10, K11) |
| Epoch/reset | Old request rejection, live early returns, browser generation và clear retry | Same-client race, null/future/old epoch, duplicate clear, restart/eviction; không chỉ happy path (K01, K04, K13) |
| Confirmation/token/TTS fields | Caption append/replace, word consensus, event dedup | Repeated event IDs, pending TTS, digits/diacritics replacement, manual candidates (K04, K13) |
| Response envelopes/errors | Client wrappers, inner success checks, fallback objects, diagnostics detail | HTTP 200 false, object/string detail, 503/422/500 và failed clear ack (K01–K03, K13) |
| Pilot accounting | FIFO queue/barrier/trial lifecycle, session vs trial counters | In-flight writes, drops, timeouts, late records, duplicate trial/sidecar và durability wording (K01, K10) |
| Profile/calibration scope | Persistent live refs, session NPY samples, summary precedence, workspace pointer | Header/body validation, latest 5 loader, cleanup và no implicit model fine-tune (K01, K12) |
| Media/motion/schema | Binary range consumers, cache paths, renderer keyframes/SignItem | Content types/ranges, ID validation, partial resources, renderer fallback và cache invalidation (K05, K07–K09, K13) |
| API inventory/readiness | Generated docs, hidden desktop routes, deployment health checks | Route registration/method coverage, GET/HEAD differences, import failure vs 503 (K01–K03, K16) |

## 11. Verification Limits & References

- Không gọi endpoint, không mở browser/camera, không bật logger hoặc ghi calibration. Không chạy App/training/build/deploy; không đọc dữ liệu cá nhân.
- Route/request inventory bằng AST source; JSON syntax và request examples kiểm offline bằng các BaseModel declarations riêng. Đây không phải FastAPI integration test hoặc xác nhận native/model compatibility.
- Response descriptions bằng source returns/helpers; không có response validator chung để tự xác nhận schema closed. Các object mở/conditional fields phải tiếp tục truy vết khi sửa module tương ứng.
- Mermaid sequence diagrams được kiểm cấu trúc và đối chiếu call sites; **chưa render**, không phải log thực nghiệm concurrency.
- Source frontend/launcher vẫn thiếu trong gói Local; DEV-DOC-03.5/04 đã bổ sung Git frontend evidence theo [compatibility scope](00-source-baseline.md#source-compatibility-reference). Kết luận Portable tiếp tục neo theo Local source/bundle, không suy exact build provenance từ commit Git.

| ID | Source path | Symbols / bằng chứng |
| --- | --- | --- |
| K01 | [app/backend/app.py](../../app/backend/app.py) | Toàn bộ R01–R42 và 18 BaseModel declarations; `_resolve_request_session()`, `_lease_for_client()`, `_build_stale_discarded_payload()`, `_pilot_trial_context()`, `_manual_word_candidates()` |
| K02 | [app/backend/production.py](../../app/backend/production.py) | `healthz()`, production mount/startup; R43 |
| K03 | [app/desktop/server_entry.py](../../app/desktop/server_entry.py) | `main()`, `desktop_loopback_guard()`, `desktop_meta()`, `desktop_shutdown()`; R44/R45 |
| K04 | [app/backend/vision/recognizer.py](../../app/backend/vision/recognizer.py) | `SessionStore`, `_SessionLease`, `VSLRecognizer`, `_create_session_clone()`, `predict_camera_frames()`, `predict_landmarks()`, `_predict_landmarks_impl()`, `predict_sequence()`, `_next_event_id()`, `clear_sentence()`, `reset()` |
| K05 | [lexicon.py](../../app/backend/models/lexicon.py), [vsl_dictionary.py](../../app/backend/models/vsl_dictionary.py), [vsl_102_dictionary.py](../../app/backend/models/vsl_102_dictionary.py) | `compact_entry()`, `ALL_SIGNS`, `SIGN_METADATA_102`, mapping/data records và source lookup |
| K06 | [qipedc_live.py](../../app/backend/vision/qipedc_live.py), [qipedc_practice.py](../../app/backend/vision/qipedc_practice.py), [word_scope.py](../../app/backend/vision/word_scope.py) | `match_live_words()`, `analyze_live_words()`, `prepare_reference()`, `compare_recording()`, `validate_word_result_scope()`, `corroborate_sstcn_entry()` |
| K07 | [app/backend/models/video_cache.py](../../app/backend/models/video_cache.py) | `ensure_cached()`, `prefetch()`, `read_range()`, `diagnose()`, `_download()` |
| K08 | [motion_learn.py](../../app/backend/models/motion_learn.py), [motion_format.py](../../app/backend/models/motion_format.py) | `learn()`, `_valid_frames()`, `frames_to_keyframes()`, `LAYOUT`, `FINGER_CHANNELS` |
| K09 | [app/backend/nlp/text_to_vsl.py](../../app/backend/nlp/text_to_vsl.py) | `text_to_vsl_glosses()`, `_vocab_item()`, `_letter_item()`, `_spell_items()` |
| K10 | [app/backend/vision/pilot_logger.py](../../app/backend/vision/pilot_logger.py) | Validators, `PilotDiagnosticLogger`, `get_stats()`, `register_trial()`, `seal_trial()`, `flush()`, `_worker_loop()`, `get_trial_stats()`, `save_session_manifest()`, `save_sidecar_sync()` |
| K11 | [app/backend/vision/word_debugger.py](../../app/backend/vision/word_debugger.py) | `get_word_targets()`, `WordDebugger.start_session()/stop_session()/get_status()`, `_is_owner()`, `log_frontend_event()`, `_end_session_locked()`, `CSV_FIELDNAMES` |
| K12 | [app/backend/vision/personal_words.py](../../app/backend/vision/personal_words.py), [API](../../app/backend/app.py) | `save_reference()`, `load_references()`, calibration helpers/save/summary/workspace-profile |
| K13 | [app/dist/assets/index-Dm3ci2eu.js](../../app/dist/assets/index-Dm3ci2eu.js) | Service wrappers `Tn`, `En`, `Yn`, `Un`, `Zn`, `Qn`, `kn`, `Wn`; markers `backend_error`, `sentence_epoch`, `discarded_stale_window`, `speakConfirmedEvent`, `Qr`; minified names có scope/phiên bản, không phải source frontend đầy đủ |
| K14 | [SSTCN loader](../../app/backend/models/sstcn_model.py) | `load_sstcn_model()` import-time failure và runtime metadata contract |
| K15 | [Configuration & Storage](03-configuration-and-storage.md) | Env precedence, data lifetime, root/path resolution và deletion impact; evidence C01–C12 |
| K16 | [FastAPI application](../../app/runtime/Lib/site-packages/fastapi/applications.py), [Starlette routing](../../app/runtime/Lib/site-packages/starlette/routing.py) | `FastAPI.__init__()/setup()`, framework route/default methods; không import App hoặc fetch OpenAPI |
| K17 | [hướng dẫn hiện hữu](../../HUONG_DAN_SU_DUNG.txt), [Source Baseline](00-source-baseline.md) | Portable context, thiếu components/dataset/training; không dùng thay HTTP/runtime test |

Trạng thái review và phần chưa xác minh tại [DOCUMENTATION_STATUS.md](DOCUMENTATION_STATUS.md). Các bổ sung cục bộ REV-02 trong DEV-DOC-04 và REV-08/11 trong DEV-DOC-05 đã được giữ; tài liệu được Owner APPROVED ngày 2026-12-05. Recognition/acceptance chuyên sâu: [chương05](05-camera-and-landmarks.md), [chương06](06-recognition-pipelines.md).

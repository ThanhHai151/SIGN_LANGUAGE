# 03 — Configuration and Storage

Trạng thái: **APPROVED** · Task: **DEV-DOC-03** · Đối chiếu: **2026-12-04 (Asia/Saigon)**.

Rà soát nội bộ: **DEV-DOC-08** · [coverage/review dispositions](DOCUMENTATION_STATUS.md#final-audit-dev-doc-08) · Owner APPROVED ngày **2026-12-05 (Asia/Saigon)** trong phạm vi tài liệu.

Căn cứ là [Source Baseline](00-source-baseline.md), [Architecture](01-architecture.md) và [Development Environment](02-development-environment.md). Path trong code span tính từ gốc gói, trừ path có biến minh họa. Các kết luận dưới đây là **VERIFIED — source/config tĩnh** khi không đánh dấu khác; không chạy App, không đọc dữ liệu cá nhân. IDs C01–C12 cuối chương cung cấp source path và symbol cho từng nhóm nhận định.

## 1. Nguồn cấu hình và thứ tự áp dụng

| Nguồn | Khi áp dụng | Ưu tiên / giới hạn |
| --- | --- | --- |
| Launcher / process environment | Trước Python entry | Source launcher thiếu: cách chọn port, writable root, env và browser profile là INFERRED/UNVERIFIED; không dùng binary strings làm bằng chứng đầy đủ (C12) |
| Embedded path config | Khi interpreter khởi động | `app/runtime/python312._pth` dẫn tới ZIP, runtime, site-packages và `app/`; khác với application data paths (C01) |
| `desktop.server_entry.main()` | Trước import backend | Gán cứng desktop/production flags; `setdefault` giữ giá trị env đã có; tạo data dir nếu env không rỗng; chọn frontend/seed defaults (C01) |
| Module-level constants | Khi import module | Lexicon/cache/log roots và feature flag API chụp env tại thời điểm import; đổi env sau đó không cập nhật các constant này (C03–C07) |
| Constructor / function arguments | Khi gọi loader/recognizer | Một số argument thắng env hoặc default; không có API sửa trực tiếp tất cả tham số constructor (C04) |
| API body/header/query | Mỗi request | Override theo từng handler; không có thứ tự chung cho mọi trường. Session có quy tắc đối chiếu riêng (C03; chương API) |
| Browser URL/storage/state | Khi frontend khởi tạo hoặc người dùng đổi lựa chọn | Scope theo origin/tab hoặc component; không đồng nhất với env Python (C11) |

Không thấy loader `.env` hoặc development manifest cấu hình ứng dụng trong source hiện hữu. Các JSON trong `app/backend/data/` là tài nguyên/contracts và một số policy dữ liệu; không thay thế process environment. Đường import, data paths và frontend API base là ba cơ chế riêng (C01, C03, C05, C11).

## 2. Environment Inventory

Phạm vi bảng là toàn bộ env keys được source Python ứng dụng đọc/ghi trực tiếp, không phải toàn bộ env của thư viện/vendor hoặc tên chỉ xuất hiện trong binary. Không đọc giá trị env thực tế có thể nhạy cảm.

### 2.1. Desktop, tài nguyên và compute

| Key | Default / parser | Ưu tiên và call sites | Thời điểm / sử dụng |
| --- | --- | --- | --- |
| `VSL_PORT` | `18765`, chuyển bằng `int()` | Env → default; lỗi integer không có nhánh sửa tự động | `app/desktop/server_entry.py`, `main()`; port, allowed hosts/origins và meta (C01) |
| `VSL_INSTANCE_TOKEN` | Env truthy hoặc token ngẫu nhiên mới | Được gán lại vào process env; header chỉ dùng đối chiếu, không phải nguồn cấu hình token | `main()`, `desktop_meta()`, `desktop_shutdown()`; không lưu/tiết lộ giá trị thật (C01) |
| `VSL_DESKTOP_MODE` | `main()` gán `1` | Ghi đè giá trị có sẵn; chưa thấy consumer đọc key này trong Python ứng dụng khảo sát | Desktop entry; không suy ra mọi desktop behavior do flag này điều khiển (C01) |
| `VSL_PRODUCTION` | Desktop gán `1`; production `setdefault('1')` ngoài điều kiện test | Desktop assignment thắng env trước đó; production setdefault không ghi đè. Internal-test guard kiểm tra đúng chuỗi `1` | `main()`, module production, `_is_verified_internal_test_request()` (C01–C03) |
| `VSL_DATA_DIR` | `''`, `.strip()` | Không rỗng → root ghi tùy chọn; không tự lấy tên `user_data/` trong Python entry | `main()` và các helpers/constructors dưới mục 3; có consumer import-time lẫn request-time (C01, C03–C09) |
| `VSL_FRONTEND_DIR` | Env truthy hoặc `app/dist` | `Path(...)`, không `.strip()` hay normalize về gốc gói | `main()`; override remount chỉ sau khi import production mount mặc định thành công (C01, C02) |
| `VSL_QIPEDC_REFERENCE_DIR` | Desktop setdefault tới `app/backend/data/qipedc_reference` nếu thư mục tồn tại | Env có sẵn được giữ, kể cả chuỗi rỗng; index/NPY lookup có fallback khác nhau, xem mục 3 | `main()`, `index_path()`, `reference_path()`, `_resolve_seed_dir()` (C01, C07) |
| `VSL_SSTCN_WEIGHTS` | Không có → checkpoint bundled | `load_sstcn_model(weights_path=...)` truthy → env truthy → default; path override không hợp lệ không tự chuyển sang checkpoint mặc định | Model load lúc khởi tạo recognizer (C04) |
| `OMP_NUM_THREADS` | Desktop `setdefault('1')` | Env có sẵn được giữ; hiệu lực native runtime chưa thực nghiệm | `main()` trước import backend (C01) |
| `MKL_NUM_THREADS` | Desktop `setdefault('1')` | Như trên; không phải số worker Uvicorn | `main()` (C01) |
| `OPENBLAS_NUM_THREADS` | Desktop `setdefault('1')` | Như trên | `main()` (C01) |

`setdefault` chỉ kiểm tra key đã tồn tại, không thay chuỗi rỗng bằng default. Các path override tương đối được giải theo working directory của process khi sử dụng; `_pth` không chuyển chúng thành đường dẫn tương đối với source. Default dùng `__file__` được neo vào vị trí gói. Không có bằng chứng Python tự chuyển root ghi sang vị trí khác nếu `os.makedirs()` hoặc thao tác ghi bị từ chối; fallback chọn root của launcher còn thiếu source (C01, C05–C09).

### 2.2. Feature flags và diagnostics

| Key | Default / điều kiện bật | Override / call sites |
| --- | --- | --- |
| `VSL_PREFETCH` | `0`; handler bỏ video prefetch chỉ khi giá trị đúng `0` | Desktop setdefault; `warm_common_videos()` đọc mỗi startup. Các chuỗi khác, kể cả `false`, không bị parser này coi là tắt; warm DTW diễn ra trước flag (C01, C03) |
| `VSL_ALLOW_SHORT_SEQUENCES` | `1`; `.lower()` thuộc `1,true,yes`, không `.strip()` | API chụp `FEATURE_ALLOW_SHORT_SEQUENCES` lúc import; `recognize_sequence()` ưu tiên body `allow_short_sequences` nếu không null. `predict_sequence()` có env fallback nếu argument null (C03, C04) |
| `VSL_PILOT_LOGGING` | `0`; chỉ chuỗi `1` bật | Argument `pilot_logging_enabled` không null thắng env tại constructor; `/api/pilot/control` đổi trạng thái root lúc chạy, không sửa env (C03, C04, C08) |
| `VSL_DIAGNOSTIC` | `0`; đúng `1` bật | `VSLRecognizer.__init__()` chụp `diagnostic_enabled`; `_log_diagnostic()` kiểm tra env hiện tại **OR** attribute. Đổi env về 0 không tự tắt attribute đã chụp true; nhánh logging mang tính LEGACY nhưng vẫn reachable (C04) |
| `VSL_DIACRITIC_DEBUG` | `0`; đúng `1` bật | `debug_diacritic` được chụp trong constructor; không phải API confidence threshold (C04) |

Với live words, điều kiện cho SSTCN fallback ngắn còn kiểm tra `req.allow_short_sequences is True`; default flag toàn cục không tự biến mọi partial live window thành request ngắn hợp lệ. Body, frontend flush và backend gate phải được xét cùng nhau; chi tiết length/response tại chương API (C03, C11).

### 2.3. Production/test context và env gián tiếp

| Key / nhóm | Default / nghĩa trong local source | Call sites |
| --- | --- | --- |
| `RENDER_EXTERNAL_URL` | Rỗng; `.strip().rstrip('/')` | Chỉ khi có URL và self-ping enabled mới tạo thread ping `/healthz`; không kiểm chứng deployment Web (C02) |
| `VSL_SELF_PING` | `1`; tắt khi strip/lower thuộc `0,false,no,off` | `start_production_background_tasks()` (C02) |
| `VSL_SELF_PING_INTERVAL_SEC` | `600`; `max(60,int(...))`; invalid integer → 600 | Production startup (C02) |
| `RENDER_GIT_COMMIT` | Không có → null | `healthz()` trả giá trị env; không dùng làm commit đã xác minh của gói local (C02) |
| `RENDER`, `RENDER_SERVICE_ID` | Không có → false; non-empty coi là true | `_is_verified_internal_test_request()` chặn internal-test fallback (C03) |
| `PYTEST_CURRENT_TEST` | Không có → false | Production tránh setdefault/startup tasks trong test; session helper nhận biết test context (C02, C03) |
| `VSL_ALLOW_TEST_DEFAULT_SESSION` | Không có → false; đúng `1` là một dấu hiệu test runner | Không vượt được production/Render/Uvicorn guard phía trước; không bật default session cho request production (C03) |
| Env có tên chứa `proxy` | Không có danh sách key/default ứng dụng cố định | `video_cache.diagnose()` có thể trả map giá trị env. Không gọi endpoint hoặc sao chép giá trị vào tài liệu (C06) |
| `PYTHONPATH`, `PYTHONHOME`, `PYTHONNOUSERSITE`, `PYTHONUTF8` | Tên thấy trong launcher binary ở baseline, chưa xác minh giá trị hoặc thứ tự launcher gán | INFERRED/UNVERIFIED; `_pth` là bằng chứng path config cụ thể đang có (C01, C12) |

Các check `pytest`/`unittest` trong `sys.modules`, tên process hoặc `uvicorn.server` là **process context**, không phải env key mới. Không coi các cờ test là authentication hoặc cơ chế production bypass (C02, C03).

## 3. Path Resolution & Portable Runtime

Đặt ký hiệu minh họa: **B** = `app/backend/data` bundled; **D** = `VSL_DATA_DIR` sau strip nếu không rỗng; **CACHE** = `D/media_cache` nếu có D, nếu không `B/media_cache`. Đây là ký hiệu trong tài liệu, không phải biến cấu hình mới. Thư mục ghi có thể chưa tồn tại; chỉ tạo khi entry/helper thực sự chạy.

| Dữ liệu / helper | Thứ tự chọn path | Điều kiện và bằng chứng |
| --- | --- | --- |
| Python module imports | Runtime ZIP → runtime → site-packages → `app/` từ `_pth`; desktop thêm `app/` vào `sys.path` nếu cần | Không quyết định data root; C01 |
| Frontend serving | Production trước hết mount `app/dist`; desktop sau đó có thể remount env frontend path | Routes desktop đăng ký trước catch-all mới; env override không sửa import-time default mount đã lỗi (C01, C02) |
| SSTCN | Truthy function argument → truthy env weights → `app/backend/models/weights/sign_sstcn_attention_model.pth` | Chỉ candidate đã chọn; load lỗi có thể chặn App startup (C04) |
| MLP / static head | MLP `weights_path is None` dùng default, giá trị explicit được tôn trọng; static head argument truthy hoặc default | Không có env key MLP/head riêng trong source; defaults tại `app/backend/models/weights.pt`, `app/backend/models/alphabet_static_head_v1.pt` (C04) |
| Lexicon / quality / letter clips | Lexicon/quality ở B; letter clips và compound sources theo source-relative paths | D không tự override lexicon hoặc policy bundled (C05, C10) |
| Motion reader | `D/motions/<id>.json` nếu có D và file có mặt → `B/motions/<id>.json` | `resolve_motion_path()`; `motion_ids()` hợp IDs rồi trừ blocked quality (C05) |
| Descriptions reader | Đọc bundled rồi merge `D/sign_descriptions.json` nếu có | User keys ghi sau thắng cùng key; lỗi JSON/OSError từng file bị bỏ qua (C05) |
| Media reader/writer | Đọc CACHE trước → bundled `B/media_cache` nếu khác root → tải QIPEDC và ghi CACHE | `_existing_cache_path()`, `ensure_cached()`; download failure trả None, lỗi filesystem không có cùng nhánh fallback (C06) |
| DTW index | `<seed env>/live_index.npz` nếu env truthy → `CACHE/practice/live_index.npz` → bundled seed nếu CACHE resolve bằng bundled default | Mỗi candidate phải là file và compatible; chọn candidate đầu hợp lệ, không merge index (C07) |
| Canonical NPY reference | Existing `<seed>/v3_<video>.npy` nếu có seed → `CACHE/practice/v3_<video>.npy` | Khi env seed thiếu và CACHE là bundled default, helper tự dùng seed bundled; nếu đổi D thì cần xét seed env riêng (C07) |
| Practice reference set | Các file `v6_<video>_crop/full.npy` trong CACHE/practice → v5 cùng dạng → canonical v3 | `_practice_reference_paths()` khác index priority; không coi NPY và NPZ index là cùng tài nguyên (C07) |
| Reference provenance | Explicit `seed_dir` argument → env seed truthy → default bundled seed | `word_scope._resolve_seed_dir()` / `load_seed_provenance()` đọc `sources.json`; không chuyển provenance theo D một cách mặc định (C07) |
| Calibration | `_calibration_dir()` dùng D/personal_calibration hoặc B/personal_calibration, tạo thư mục | Đọc env lúc gọi; profile `.live/<profile>`, session `.sessions/<sid>`, hoặc label root (C03, C09) |
| Recognizer diagnostics | Constructor dùng D/diagnostics hoặc B/diagnostics | `diagnostic_dir` được root recognizer chụp; `_pilot_diag_dir()` ưu tiên attribute đó so với default mới tính (C03, C04) |
| Pilot helper default | D/diagnostics/pilot hoặc B/diagnostics/pilot | `DEFAULT_PILOT_LOG_DIR` tại import; **API pilot control/manifest/sidecar thường truyền root recognizer.diagnostic_dir**, nên ghi trực tiếp D/diagnostics hoặc B/diagnostics (C03, C08) |
| WordDebugger | D/word_debug nếu có D → `app/debug/words` nếu không | `PROJECT_ROOT` ở `app/`, không phải B; master CSV tại cùng debug base (C09) |

`VSL_DATA_DIR` tương đối không được Python entry canonicalize thành path tuyệt đối. Vì vậy cần ghi lại working directory khi kiểm thử sau này. Các helper tạo safe pilot file có `realpath/commonpath` riêng; không suy ra mọi writer có cùng cơ chế containment hoặc fallback. Đây là mô tả source, không phải thao tác chuyển/xóa dữ liệu (C01, C03, C08, C09).

## 4. Persistent Storage Structure & Lifecycle

Sơ đồ logic dưới đây dùng **D** cho root ghi đã chọn; khi không có env, nhiều nhánh ghi dưới B, riêng WordDebugger fallback như mục 3. Không xác nhận nội dung hoặc sự có mặt của từng thư mục trong user data thực tế.

```text
D/
├── media_cache/
│   ├── videos/<id>.mp4
│   ├── thumbs/<id>.png
│   └── practice/<reference>.npy hoặc live_index.npz
├── motions/<id>.json
├── raw_motion/<id>.json
├── sign_descriptions.json
├── personal_calibration/
│   ├── <slug>/sample_<time>.npy và .json
│   ├── .sessions/<client_sid>/<slug>/sample_<time>.npy và .json
│   └── .live/
│       ├── .workspace-profile
│       └── <profile>/<entry_id>/<fingerprint>.npz
├── diagnostics/
│   ├── diagnostic_<date>.jsonl
│   ├── pilot_<session>*.jsonl, *_manifest.json, *_sync.json
│   ├── pilot_eval_29_<session>_<time>.json và *_frames.jsonl
│   └── pilot/ (helper default khi không có override)
└── word_debug/
    ├── trials_summary.csv
    └── <debug_session>/session.json, events.jsonl, trial_summary.csv, sequences/
```

| Loại | Writer / cấu trúc | Vòng đời / ghi đè |
| --- | --- | --- |
| Media | `ensure_cached()` tạo `.part`, `os.replace()` sang final; videos được faststart | Không thấy TTL/eviction disk tự động; file có mặt được tái dùng. Background queue LIFO, `N_WORKERS=3`; `prefetch()` xét tối đa 60 IDs/request; docstring nói 4 threads không khớp constant (C06) |
| Canonical reference | `prepare_reference()` khóa chuẩn bị, có file thì return; tạo NPY qua temporary rồi replace, finally xóa temporary | Không tự trích lại vì nội dung video đổi; còn cần Python ingest/MediaPipe nếu thiếu seed (C07) |
| Learned motion | `motion_learn.learn()` ghi raw JSON, retarget rồi motion `.part` → replace; thử descriptions dưới lock | Cùng ID có thể được thay thế; raw có thể đã ghi trước khi kiểm tra coverage/motion thành công. Description failure không nhất thiết chặn motion result (C10) |
| Calibration sample | API ghi `sample_<milliseconds>.npy` và metadata JSON riêng | Không phải transaction nguyên tử cho cả hai file; branch session có cleanup, branch global label không thấy TTL (C03) |
| Live personal reference | `save_reference()` lưu `features/observed/penalties`, filename từ SHA-256 feature bytes, temporary hidden NPZ → replace | Cùng fingerprint cùng file; loader chỉ dùng tối đa **5 mẫu mới nhất theo mtime mỗi entry**, không đồng nghĩa xóa mẫu cũ khỏi disk (C09) |
| Workspace profile pointer | GET workspace-profile đọc tối đa 33 ký tự ASCII rồi kiểm tra 32 hex | Không thấy Python endpoint này tạo hoặc sửa pointer; writer/launcher lifecycle chưa xác minh; GET có thể tạo calibration root trước khi trả 404 (C03) |
| Pilot log | `create_safe_pilot_file()` dùng exclusive create; nếu trùng tạo suffix time/counter; logger append JSONL | Queue worker và barrier; không ghi đè log cũ. Disable gọi flush nhưng response disable không có đầy đủ accounting acknowledgement (C03, C08) |
| Manifest/sidecar | Manifest: `pilot_<manifest.session_id>_manifest.json`, temp → replace. Sidecar có trial: digest 24 hex, exclusive create; không trial: temp → replace | Manifest và sidecar LEGACY không trial có thể ghi đè. Trial sidecar trùng trả lỗi; lưu manifest không tự xác minh lại tất cả hash bên trong (C08) |
| Evaluation | `save_pilot_evaluation()` ghi report JSON, optional frames JSONL; bổ sung saved_at/server_timestamp/filename vào report | Không thấy exclusive create hoặc retention; cùng sanitized session và timestamp giây có thể trùng tên. Listing bỏ file JSON lỗi (C03) |
| Legacy diagnostic | `_log_diagnostic()` append `diagnostic_<date>.jsonl`, rate limit, catch exception | OPTIONAL/LEGACY; lỗi ghi có thể bị bỏ qua, không có guarantee record accounting như pilot (C04) |
| WordDebug | `start_session()` tạo thư mục tên riêng tránh overwrite, metadata/events/sequences; stop ghi summary/CSV | Master CSV append; một số lỗi writer được catch/print; không thấy tự dọn lịch sử (C09) |

**Cleanup có bằng chứng:** `_cleanup_expired_calibration_sessions()` dùng mtime thư mục session: xóa thư mục quá 1800 giây; nếu số thư mục còn lại >=64 thì bỏ các thư mục cũ để dành chỗ cho lượt ghi. Hàm được gọi ở branch save sample có client header, không phải daemon TTL toàn bộ calibration. Mtime không được coi là đồng hồ hoạt động hoàn hảo của mọi mẫu. SessionStore TTL là **RAM**, không xóa file calibration cùng tên (C03, C04).

Ngày tên file/log dùng `time.strftime()` theo timezone process; một số manifest helper dùng UTC `gmtime()`, browser clocks có gốc khác. Không coi mọi timestamp có cùng timezone/đơn vị; contract timestamp cụ thể ở chương API (C03, C08, C09, C11).

## 5. In-memory Cache & Browser Storage

| State/cache | Key / invalidation | Ảnh hưởng thay đổi file |
| --- | --- | --- |
| Model weights | Nạp trong root recognizer khi import App | Thay file không tự thay model đang ở RAM; cần quy trình reload/restart được kiểm thử (C04) |
| `load_lexicon()` | `lru_cache(maxsize=1)` | Không có mtime invalidation; sửa JSON không đồng nghĩa mọi reader nhìn thấy ngay (C05) |
| Motion IDs / quality / descriptions | IDs theo mtime thư mục; quality theo file mtime; descriptions merge theo bundled/user mtimes | Không phải một cache chung; xóa quality có thể làm `blocked_motion_ids()` trả tập rỗng, thay đổi policy thay vì chỉ mất mô tả (C05) |
| `motion_clip()` | LRU theo ID, không theo mtime; learn gọi `cache_clear()` | Sửa clip trên disk bằng công cụ khác có thể chưa được phản ánh; motion API đọc final file riêng (C05, C10) |
| DTW index | Compatibility LRU theo path/mtime; load cache max 2 theo path/mtime, global load lock | Path lookup/schema có thể chuyển candidate; không cam kết hot reload mọi reference state (C07) |
| Canonical NPY variants | `_reference_variants(path)` LRU không có mtime; practice `_reference_features(path,mtime_ns)` khác | Thay file cùng path không có cùng invalidation giữa live/practice (C07) |
| Personal examples | `_read_reference(path,mtime)` LRU 128; loader enumerate allowed entries/mẫu mới nhất | Bỏ file khỏi disk ảnh hưởng lần enumerate sau, không thu hồi data mà request đang giữ (C09) |
| Recognition state | SessionStore/client clone, camera states, event counters | Process-local; restart hoặc eviction mất temporal state/epoch/token history, không mất weights trên disk (C04) |
| Browser session | `sessionStorage`: `vsl_session_id`, `vsl_sentence_epoch`, `vsl_session_reloading_at`; BroadcastChannel conflict handling | Reload và tab clone có logic riêng; không bảo đảm session sống qua mọi cách mở browser (C11) |
| Browser calibration | `localStorage`: `vsl_live_calibration_profile`; fallback workspace pointer qua API | Xóa storage có thể mất liên kết đến profile còn trên disk; origin/port thay đổi cần test (C11) |
| Browser feature/cache | `vsl_allow_short_sequences`; URL `shortGestures` nếu có thắng storage; frontend lexicon/motion Maps | Chỉ chuỗi `0` tắt short gesture ở parser này; không phải env. Không mặc định response JSON mới thay cache UI đã có (C11) |

Không có filesystem transaction hoặc distributed cache thống nhất đã được chứng minh. Các lock trong source có phạm vi process và writer cụ thể; không suy ra chúng bảo vệ nhiều process ghi chung root hoặc thao tác ngoài App (C04–C10).

## 6. Modification / Deletion Impact

Đây là phân tích tác động, **không phải lệnh xóa hoặc thay đổi tài nguyên**.

| Thay đổi / xóa | Hệ quả có cơ sở | Việc cần xác minh khi có task thực hiện |
| --- | --- | --- |
| Đổi D hoặc working directory | Writer và một số reader đổi root; constants đã import có thể giữ root cũ | Lập mapping đầy đủ và restart scope; không coi đổi env là migration (C01, C03–C09) |
| Xóa media cache | Lần sau có thể fallback bundled hoặc cần tải lại; không xóa lexicon/model | Offline behavior, mạng và browser cache; giữ nguyên reference/index độc lập (C06, C07) |
| Xóa selected index | Candidate tiếp theo có thể được chọn hoặc mất indexed IDs; scope/readiness fields thay đổi | Check schema, allowed vocabulary và matcher fallback; không suy ra SSTCN ready sẽ false (C02, C03, C07) |
| Xóa NPY reference | Practice có thể cần prepare/ingest lại; live cached variants còn ở RAM theo key | So path/mtime cache, provenance và thiếu Python MediaPipe (C07) |
| Xóa user motion/description | Motion reader có thể quay về bundled cùng ID; description merge mất user override | Có bundled fallback thật hay không; cache IDs/clip/description khác nhau (C05) |
| Xóa calibration profile/samples | Mất personal matching examples hoặc dữ liệu thu thập, không reset toàn bộ model | Profile pointer/browser key và sessions/global/live branches (C03, C09, C11) |
| Xóa logs/sidecar/manifest | Mất bằng chứng/accounting/provenance; writer đang mở hoặc queue chưa flush có thể tiếp tục | Dừng/flush có acknowledgement trước thao tác trong task riêng; FIFO flush không chứng minh fsync (C08, C09) |
| Xóa weights/lexicon/vendor assets | Có thể chặn startup, mất lookup hoặc tracking/rendering | Giữ contract và artifact provenance; không coi đây là dữ liệu cache có thể bỏ tùy ý (C01, C04, C05, C11) |
| Clear subtitle / reset UI | Reset temporal display/state theo contract, không xóa disk resources | Epoch và client identity phải được giữ đúng; xem chương API (C03, C04, C11) |

## 7. Limitations & Evidence

Không chạy App/HTTP, không mở `user_data/`, không cài package, không thử quyền ghi hoặc cleanup. Tài nguyên chỉ được kiểm tra bằng source/config và checksum baseline. Logger/clock/locking behavior khi chạy thật còn UNVERIFIED. Portable launcher chọn fallback root/profile/log file chỉ được mô tả trong giới hạn binary/tài liệu đã có; chưa dựng lại lifecycle thiếu source.

| ID | Source path | Symbols / căn cứ |
| --- | --- | --- |
| C01 | [app/desktop/server_entry.py](../../app/desktop/server_entry.py), [app/runtime/python312._pth](../../app/runtime/python312._pth) | `main()`, desktop guard/meta/shutdown; path/env order và runtime search path |
| C02 | [app/backend/production.py](../../app/backend/production.py) | `start_production_background_tasks()`, `healthz()`, static mount |
| C03 | [app/backend/app.py](../../app/backend/app.py) | `FEATURE_ALLOW_SHORT_SEQUENCES`, `warm_common_videos()`, `_is_verified_internal_test_request()`, `recognize_sequence()`, `_calibration_dir()`, `_cleanup_expired_calibration_sessions()`, `_pilot_diag_dir()`, các pilot/calibration writers |
| C04 | [recognizer.py](../../app/backend/vision/recognizer.py), [SSTCN loader](../../app/backend/models/sstcn_model.py), [MLP loader](../../app/backend/models/sign_model.py), [head loader](../../app/backend/models/alphabet_static_head.py) | `VSLRecognizer.__init__()`, `enable_pilot_logging()`, `disable_pilot_logging()`, `_log_diagnostic()`, `SessionStore`, model loaders |
| C05 | [app/backend/models/lexicon.py](../../app/backend/models/lexicon.py) | `_ENV_DATA_DIR`, `LEXICON_PATH`, `MOTION_DIR`, `DESC_PATH`, `load_lexicon()`, `resolve_motion_path()`, `blocked_motion_ids()`, `motion_ids()`, `motion_clip()`, `sign_description()` |
| C06 | [app/backend/models/video_cache.py](../../app/backend/models/video_cache.py) | `CACHE_DIR`, `_existing_cache_path()`, `ensure_cached()`, `_download()`, `_worker()`, `N_WORKERS`, `prefetch()`, `read_range()`, `diagnose()` |
| C07 | [qipedc_live.py](../../app/backend/vision/qipedc_live.py), [qipedc_practice.py](../../app/backend/vision/qipedc_practice.py), [word_scope.py](../../app/backend/vision/word_scope.py) | `index_path()`, `_active_index()`, `_reference_variants()`, `reference_path()`, `prepare_reference()`, `_practice_reference_paths()`, `_resolve_seed_dir()`, `load_seed_provenance()` |
| C08 | [app/backend/vision/pilot_logger.py](../../app/backend/vision/pilot_logger.py) | `DEFAULT_PILOT_LOG_DIR`, `create_safe_pilot_file()`, `PilotDiagnosticLogger`, `flush()`, `save_session_manifest()`, `save_sidecar_sync()` |
| C09 | [personal_words.py](../../app/backend/vision/personal_words.py), [word_debugger.py](../../app/backend/vision/word_debugger.py) | `save_reference()`, `load_references()`, `_read_reference()`, `DEBUG_BASE_DIR`, `WordDebugger.start_session()`, `_write_session_json()`, `_write_trial_csv()` |
| C10 | [motion_learn.py](../../app/backend/models/motion_learn.py), [text_to_vsl.py](../../app/backend/nlp/text_to_vsl.py) | `RAW_DIR`, `learn()`, `letter_clips()`, `vietnamese_compounds()` |
| C11 | [app/dist/assets/index-Dm3ci2eu.js](../../app/dist/assets/index-Dm3ci2eu.js) | Markers `vsl_session_id`, `vsl_sentence_epoch`, `vsl_live_calibration_profile`, `vsl_allow_short_sequences`, `shortGestures`, session/profile API wrappers; minified names chỉ áp dụng artifact này |
| C12 | [VSL_Connect_AI.exe](../../VSL_Connect_AI.exe), [hướng dẫn hiện hữu](../../HUONG_DAN_SU_DUNG.txt) | Binary/tài liệu baseline; không thực thi launcher, không dùng tên file log/profile suy ra đầy đủ writer |

Tiếp theo: [API & Session Contracts](04-api-and-session-contracts.md). Tiến độ: [DOCUMENTATION_STATUS.md](DOCUMENTATION_STATUS.md).

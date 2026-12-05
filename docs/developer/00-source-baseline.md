# 00 — Source Baseline

Trạng thái: **APPROVED** · Khởi tạo: **DEV-DOC-01** · Compatibility bổ sung: **DEV-DOC-03.5/04** · Baseline khảo sát: **2026-12-04 (Asia/Saigon)**.

Rà soát nội bộ: **DEV-DOC-08** · [coverage/review dispositions](DOCUMENTATION_STATUS.md#final-audit-dev-doc-08) · Owner APPROVED ngày **2026-12-05 (Asia/Saigon)** trong phạm vi tài liệu.

Chương này định danh gói Local App dùng làm căn cứ Developer Documentation. Nội dung tái sử dụng DEV-DOC-00 và chỉ đối chiếu bổ sung các đường dẫn, metadata, checksum và số liệu cần thiết. Đường dẫn trong code span tính từ gốc gói; Markdown links tính từ file này.

`VERIFIED` trong chương này là **xác minh tĩnh**, trừ thông tin được ghi rõ là do Owner xác nhận. Không chạy App, training, build hoặc deploy. `ACTIVE` mô tả đường gọi hiện hành đã truy vết, không chứng minh thực thi thành công. Quy chuẩn đầy đủ tại [DOCUMENTATION_SPEC.md](DOCUMENTATION_SPEC.md).

## A. Project Identification

| Thuộc tính | Baseline | Bằng chứng và giới hạn |
| --- | --- | --- |
| Tên dự án | VSL Connect AI | VERIFIED — tiêu đề frontend và tài liệu đi kèm [E01, E04] |
| Tên gói portable | `VSL_Connect_AI_Portable` | Tên gói local được Owner chỉ định; có `VSL_Connect_AI.exe` tại gốc |
| Nguồn bàn giao | Local App được thành viên Hằng cung cấp dạng ZIP | Theo xác nhận Project Owner trong yêu cầu công việc; chưa có checksum ZIP hoặc source revision gốc |
| Quan hệ với Web | Owner xác nhận dùng chung lõi; DEV-DOC-03.5 đối chiếu có chọn lọc Git source/artifacts | Kết quả lưu ở Source Compatibility Reference; không xác nhận deployment Web hiện tại hoặc exact Portable build |
| Thời điểm khảo sát | 2026-12-04, Asia/Saigon | DEV-DOC-00 và đối chiếu bổ sung DEV-DOC-01 |
| API version | `1.0.0` | VERIFIED — `app/backend/app.py`, khởi tạo `FastAPI(version=...)` [E02] |
| Product release version | UNVERIFIED | Executable báo FileVersion/ProductVersion `0.0.0.0` trong DEV-DOC-00; chưa đủ làm mã release |
| Git metadata | Không tìm thấy `.git` trong gói khảo sát | Không xác định được branch hoặc commit nguồn; không tạo repository hoặc đồng bộ Git |
| Độ đầy đủ source | Có Python Backend/Desktop; frontend và launcher ở dạng artifact | Không phải repository phát triển đầy đủ [B, C, G] |

**API version không phải product release version.** Biến môi trường liên quan Render trong source cũng không chứng minh commit của gói local. Baseline Local được giữ nguyên; phần Git dưới đây là bằng chứng bổ sung theo phạm vi DEV-DOC-03.5/04.

## Source Compatibility Reference

Mục này lưu bằng chứng audit DEV-DOC-03.5 trong hội thoại, được ChatGPT review ở mức báo cáo theo yêu cầu DEV-DOC-04. DEV-DOC-04 kiểm lại có chọn lọc, không khảo sát lại toàn bộ hai dự án. **Local App vẫn là nguồn chính**, Git không phải exact build provenance. Các classification định nghĩa ở [Specification](DOCUMENTATION_SPEC.md#21-dual-source-evidence-và-compatibility), tách biệt evidence status và module lifecycle.

| Baseline | Giá trị đã xác minh |
| --- | --- |
| L | Gốc gói `VSL_Connect_AI_Portable`, không có Git metadata |
| G | Repository trong workspace `SIGN8/SIGN_LANGUAGE` |
| Git | Branch `main`; commit `c83ae5d41cb029fddef206959f549df7de826d81`; commit date `2026-12-02T12:06:13+07:00`; working tree sạch ở đầu DEV-DOC-04 |
| LB | `L/app/dist/assets/index-Dm3ci2eu.js`; SHA-256 `b971ccf77e2b01860fdb71e53306e074f126d352525f7e402d3b8f16d5c6b2d3` |
| Xác minh DEV-DOC-04 | Git commit, LB, index/weights defaults và sáu core files IDENTICAL dưới đây vẫn khớp audit |
| Xác minh DEV-DOC-05 | Git HEAD vẫn cùng commit, working tree sạch; 80 protected source/resource hashes không đổi trong task. [Chương07](07-models-and-ai-resources.md) bổ sung checkpoint/static/MLP/MediaPipe identities;[chương09](09-data-preparation-and-training.md) kiểm manifest/CSV/index offline, không runtime |
| Giới hạn | Không fetch/pull/build/reproduce; không xác minh Render live, model URLs và vendor bytes tương đương hoặc runtime equivalence |

Đối chiếu Backend dùng root `L/app/backend/` và `G/backend/`. SHA-256 đầy đủ của các file IDENTICAL:

| File | Classification / SHA-256 |
| --- | --- |
| `vision/qipedc_live.py` | IDENTICAL · `22e0733bc57aae46369c88a4cf195617a1641be301b418710501bbf8d455b489` |
| `vision/qipedc_practice.py` | IDENTICAL · `22ec86bbbd8b73a80ae585c6e17c28bb4c68d3632d74e83c678402dc3e331d1f` |
| `vision/skeleton_norm.py` | IDENTICAL · `8ff1eaa23996d820ff880f0c13c3b17bde7d6cd0816e2bbdb7b1395c6085b826` |
| `vision/feature_extractor.py` | IDENTICAL · `0990db13da701ed9060fe5f5cdb4799c89a53a60353c12809ceabef05082f585` |
| `models/sstcn_model.py` | IDENTICAL · `739a9886b09f4b17d777925c4b7b32f20aac69fb035650a22d2f1ca0725cc4d4` |
| `vision/word_scope.py` | IDENTICAL · `c64d12947faebb6dc514d74376da64d19fb354ac7707d8cc99a024f9a347b41c` |
| `app.py` | DIFFERENT: L SHA-256 `146a7499bf00d085ebe74f3ba50f2738b523b68c7d62c6aeabd9dd8d82d97175`; G `aa99a0f162281cb0c679c454dd3b59c9246e4d002142c4b00c2adc467b3214ee` |
| `vision/recognizer.py` | DIFFERENT: L SHA-256 `a96d0dd7e571a3653332ffab1c589e44bd92c8b76f2cf68afbbc56c108a405b7`; G `d4ca4467cdd4c2fdd0f620439d80cb53e9cee0000b33dc1ca12121060374b4c0` |

`app.py` khác ở motion path resolution, pilot evaluation và calibration roots; `recognizer.py` khác diagnostic root theo `VSL_DATA_DIR`. Recognition handlers/request models không có khác biệt AST trong audit. Local `lexicon`, `video_cache`, `motion_learn`, `pilot_logger`, `word_debugger` cũng DIFFERENT về user/bundled paths và fallback; khi mô tả storage phải dùng L. Audit thấy 24/32 Python files Backend trùng byte, không suy ra cả ứng dụng giống nhau.

| Frontend source trong G | Compatibility với LB / evidence scope |
| --- | --- |
| [CameraSignRecognizer.jsx](../../../SIGN8/SIGN_LANGUAGE/src/components/CameraSignRecognizer.jsx) | BEHAVIOR_MATCHED: capture, layout 75, bridging exclusion, segmentation, windows/payload, selected confirmation/error branches |
| [fastVisionTracker.js](../../../SIGN8/SIGN_LANGUAGE/src/utils/fastVisionTracker.js) | Assignment/options/selection BEHAVIOR_MATCHED; asset URLs DIFFERENT: G CDN/Google models, L `/vendor/mediapipe/...` |
| [handTrackerStabilizer.js](../../../SIGN8/SIGN_LANGUAGE/src/utils/handTrackerStabilizer.js) | One Euro, pose/kinematic bridge, model/draw outputs BEHAVIOR_MATCHED |
| [api.js](../../../SIGN8/SIGN_LANGUAGE/src/services/api.js), [apiBase.js](../../../SIGN8/SIGN_LANGUAGE/src/services/apiBase.js) | Selected endpoints/fields/error handling BEHAVIOR_MATCHED; API base PARTIALLY_MATCHED: G env override, LB built with empty base |
| [wordScopeGuard.js](../../../SIGN8/SIGN_LANGUAGE/src/utils/wordScopeGuard.js) | Selected GT/scope/neutral guard functions BEHAVIOR_MATCHED; không mặc định mọi export có trong build |

LB định vị bằng ký tự Unicode zero-based: vendor URLs 360974; assignment `Pi`~361632; filters `ii`353575, `bi`356294; capture 382534; bridged exclusion 390640; segmentation 394440; response~400000; instant 406800/409690; manual 412669. DEV-DOC-04 bổ sung kiểm `AdaptivePerfController`369403/369830, batching/manual/timestamps. Scope và citations chi tiết tại [camera](05-camera-and-landmarks.md#9-evidence-and-compatibility-references) và [recognition](06-recognition-pipelines.md#12-verification-limits-corrections-và-references). Offset không là source map hoặc bằng chứng identity toàn frontend.

Audit xác nhận defaults weights SSTCN/static head/MLP và bundled `live_index.npz`, `sources.json`, 21 supplemental NPY IDENTICAL. Hash SSTCN/index tại E. Index schema v5, FRAMES 24, FEATURE_DIM28 **mỗi tay**; axes `(variants,frames,hands,features)`. Git có reconstructed candidates GIT_ONLY; không thay defaults/metrics của Local.

| Phần phát triển đã tìm thấy trên G | Phần chưa được lấp cho Portable |
| --- | --- |
| `src/`, `package.json`, `package-lock.json`, Vite config | Exact source/patch/build provenance của LB; source map không có |
| Root requirements, cloud/training manifests | Dependency recipe đã nghiệm thu cho Portable, không lấy cloud manifest thay installed runtime |
| `backend/training/train_sstcn.py`, preparation/evaluation, `build_qipedc_live_index.py` | Historical training recipe/provenance; đầy đủ raw/prepared datasets và NPY inputs để tái dựng index |
| 5 root JS tests +1 component JS test, 52 Backend test files | Chưa chạy suite trên Portable; chưa có runtime acceptance/benchmark mới |
| Docker/Render/start/Vite/Web workflows | Launcher source/project, target framework, Portable assembly/release recipe vẫn thiếu |

Các source/config trên là GIT_ONLY theo loại artifact phát triển; không mặc nhiên ACTIVE trong L. Python desktop entry là LOCAL_ONLY; launcher source vẫn UNVERIFIED/thiếu ở cả hai. Không xóa kết luận thiếu frontend source/launcher/manifests **trong gói Local** ở mục G. Không chạy generator; retry workflow Git bỏ feature_schema/*_sources được lưu rủi ro tại status cho DEV-DOC-05/07.

## B. Source and Artifact Inventory

| Loại | Vị trí | Nội dung / trạng thái sử dụng |
| --- | --- | --- |
| Source code | `app/backend/` | API, recognition, models, NLP và training utilities; ACTIVE hoặc OPTIONAL tùy call site |
| Source code | `app/desktop/` | Python desktop entry, loopback guard, static serving và shutdown; ACTIVE theo entry Python |
| Build artifacts | `app/dist/index.html`, `assets/`, `models/avatar.glb` | Frontend đã build, CSS và asset 3D; có thể khảo sát nội dung nhưng thiếu source tương ứng |
| Build artifact | `VSL_Connect_AI.exe` | Launcher PE x64 có CLR metadata; source/toolchain UNVERIFIED |
| Runtime | `app/runtime/` | Python embedded, DLL, package đã đóng gói và `python312._pth` |
| Frontend runtime/vendor | `app/dist/vendor/` | MediaPipe JS/WASM/models, fonts và vendor manifests |
| AI resources | `app/backend/models/*.pt`, `app/backend/models/weights/`, `app/backend/data/` | Weights, mappings, lexicon, motion, reference/index; chi tiết tại E |
| User-generated data | `user_data/` | Vùng dữ liệu vận hành/người dùng theo hướng dẫn và code storage; không đọc hoặc kiểm kê dữ liệu cá nhân trong DEV-DOC-01 |
| Existing documentation | Hai file TXT gốc và `data/sources/README.md` | Tài liệu người dùng, notices và provenance dữ liệu; chi tiết tại F |
| Developer Documentation | `docs/developer/` | Đủ 15 file: README, Specification, Status và các chương 00..11. Đã biên soạn và final audit DEV-DOC-08; Owner APPROVED ngày 2026-12-05 trong phạm vi tài liệu |

Tệp `__pycache__`/`.pyc` có thể đi kèm gói; đó là artifact Python, không thay cho source phát triển. Tên thư mục `training/` không quyết định trạng thái sử dụng: `motion_learn.learn()` gọi `retarget_motion.retarget()` và `describe_signs.describe()` trong tính năng học motion [E13].

## C. Repository Structure

Tiêu đề mục theo cấu trúc tài liệu; cây dưới đây mô tả **gói portable**, không khẳng định có repository phát triển đầy đủ.

```text
VSL_Connect_AI_Portable/
├── VSL_Connect_AI.exe
├── HUONG_DAN_SU_DUNG.txt
├── THIRD_PARTY_LICENSES.txt
├── app/
│   ├── backend/
│   │   ├── app.py
│   │   ├── production.py
│   │   ├── vision/
│   │   ├── models/
│   │   ├── nlp/
│   │   ├── training/
│   │   └── data/
│   ├── desktop/
│   │   └── server_entry.py
│   ├── dist/
│   │   ├── index.html
│   │   ├── assets/
│   │   ├── models/
│   │   └── vendor/
│   └── runtime/
├── user_data/
└── docs/developer/
```

| Thành phần / entry | Trách nhiệm đã xác minh | Mức / trạng thái |
| --- | --- | --- |
| `desktop.server_entry.main()` | Thiết lập biến môi trường desktop, import production, đăng ký desktop routes và chạy Uvicorn | VERIFIED — source; ACTIVE [E03] |
| `backend.production` | Import backend, warm QIPEDC index khi startup, health check, mount frontend | VERIFIED — source; ACTIVE qua desktop import [E05] |
| `backend.app` | Tạo FastAPI và recognizer; điều phối API hai chiều, media, calibration và diagnostics | VERIFIED — source; ACTIVE [E02] |
| `app/backend/vision/` | Recognition engine, classifiers, normalization, DTW, scope và logging | VERIFIED — source; từng module cần xét call site [E06, E10, E11] |
| `app/backend/models/` | Kiến trúc/loader, mappings, lexicon, motion và media service | VERIFIED — source; có thành phần phục vụ runtime và fallback [E07–E09, E12–E13] |
| `app/backend/nlp/text_to_vsl.py` | Chuyển văn bản thành gloss/từ vựng/đánh vần | VERIFIED — `text_to_vsl_glosses()`; ACTIVE qua API [E14] |
| `app/backend/training/` | Bốn utilities ingest, dữ liệu SSTCN, retarget và mô tả motion | VERIFIED — file inventory; không phải full training pipeline [E13, E16] |
| `app/dist/index.html` | Nạp frontend bundle/CSS và vendor assets | VERIFIED — artifact; ACTIVE qua StaticFiles [E04] |

Đường import Python có thể truy vết: `desktop.server_entry.main()` → `backend.production` → `backend.app` → `VSLRecognizer.__init__()`. Executable chứa `-m desktop.server_entry`, tên interpreter và các biến `VSL_*`; kết luận launcher gọi chuỗi này là **INFERRED từ binary strings và entry source**, chưa kiểm chứng lifecycle đầy đủ do thiếu launcher source [E03, E17]. Call graph tại [Architecture](01-architecture.md); runtime/release tại [chương11](11-desktop-build-and-release.md).

`backend.app` cũng có nhánh `__main__` chạy Uvicorn ở port 8000. Đây là entry khác; không thay thế cấu hình desktop mặc định tại `server_entry.main()` [E02, E03].

## D. Technology Stack

| Lớp | Công nghệ | Bằng chứng / giới hạn |
| --- | --- | --- |
| Frontend | React/ReactDOM `19.3.0`; Three.js `r183`; CSS | VERIFIED — định danh trong bundle của DEV-DOC-00 [E04]; chưa có dev manifest hoặc source map |
| Webcam và speech | Browser `getUserMedia`, Speech Synthesis, Speech Recognition/WebKit variant | VERIFIED — bundle call sites; tính khả dụng trên browser/máy đích chưa kiểm thử |
| Landmark tracking | MediaPipe Tasks Vision; nhánh fallback Hands/Holistic | VERIFIED — bundle và vendor assets/manifests [E04, E18]; tracker/delegate thực tế khi chạy UNVERIFIED |
| Backend | Python embedded, FastAPI, Uvicorn, Pydantic | VERIFIED — source và runtime metadata [E02, E03, E19] |
| AI và xử lý ảnh | PyTorch, NumPy, OpenCV; SSTCN Attention, static head và luật hình học | VERIFIED — source/dependency metadata [E06–E11, E19] |
| Giao tiếp | HTTP/JSON qua `fetch`, local API; HTTP Range cho media | VERIFIED — frontend bundle, request models và `video_cache.read_range()` [E02, E04, E12] |
| Lưu trữ | JSON, NPY/NPZ, file cache/motion; session trong RAM; browser storage | VERIFIED — các reader/writer và `SessionStore` [E06, E10, E12, E13] |
| Database | Chưa thấy database ứng dụng hoặc ORM trong phạm vi khảo sát | Không suy ra sử dụng SQLite từ DLL SQLite đi kèm runtime |
| Đóng gói | Launcher Windows x64 có CLR/.NET metadata; embedded Python và frontend production | VERIFIED — binary header, runtime, artifact; framework target và build toolchain UNVERIFIED [E17, E19] |
| Công cụ kiểm thử | Có nhánh nhận biết pytest/unittest trong source Local; Git có test suite theo compatibility reference | Không thấy suite trong gói Local; chưa chạy suite Git hoặc chứng minh dependency test của Portable |

### Phiên bản đóng gói

Các giá trị dưới đây là **VERIFIED — package metadata**, không phải dependency đã kiểm thử import/chạy thành công. Metadata dưới `app/runtime/Lib/site-packages/`; mỗi dòng chỉ rõ file:

| Package | Phiên bản đóng gói | Metadata tương đối từ gốc gói |
| --- | --- | --- |
| torch | 2.14.1 | `app/runtime/Lib/site-packages/torch-2.14.1.dist-info/METADATA` |
| numpy | 2.5.4 | `app/runtime/Lib/site-packages/numpy-2.5.4.dist-info/METADATA` |
| opencv-python | 5.0.0.93 | `app/runtime/Lib/site-packages/opencv_python-5.0.0.93.dist-info/METADATA` |
| fastapi | 0.162.0 | `app/runtime/Lib/site-packages/fastapi-0.162.0.dist-info/METADATA` |
| uvicorn | 0.54.0 | `app/runtime/Lib/site-packages/uvicorn-0.54.0.dist-info/METADATA` |
| pydantic | 2.14.1 | `app/runtime/Lib/site-packages/pydantic-2.14.1.dist-info/METADATA` |

Notices ghi Python **3.12.10**; `python312.dll`, `python312.zip` và `_pth` xác nhận dòng runtime 3.12. Patch version 3.12.10 ở đây là thông tin tài liệu đi kèm, chưa kiểm tra bằng cách khởi chạy App [E01, E19].

| Vendor package | Phiên bản đóng gói | Metadata dưới `app/dist/vendor/mediapipe/` |
| --- | --- | --- |
| `@mediapipe/tasks-vision` | 0.10.14 | `tasks-vision/package.json` |
| `@mediapipe/hands` | 0.4.1675469240 | `hands/package.json` |
| `@mediapipe/holistic` | 0.5.1675471629 | `holistic/package.json` |
| `@mediapipe/camera_utils` | 0.3.1675466862 | `camera_utils/package.json` |
| `@mediapipe/drawing_utils` | 0.3.1675466124 | `drawing_utils/package.json` |

Vendor `package.json` và Python installed metadata không phải manifest/lockfile của ứng dụng để tái dựng môi trường phát triển.

## E. AI Resource Baseline

### E.1. SSTCN checkpoint

| Thuộc tính | Giá trị / bằng chứng |
| --- | --- |
| Path | `app/backend/models/weights/sign_sstcn_attention_model.pth` |
| Kích thước | **8186546 byte** — stat file |
| SHA-256 | `2a8ddcc4d06c4f23aa7910caf77371848034dcdf8f4749d134c5894764cf9697` |
| Metadata tĩnh | `epoch = 32`; `fc.weight` có shape `(102, 512)`; đọc ZIP/pickle opcodes, không deserialize thực thi object hoặc nạp model |
| Loader | `load_sstcn_model()` trong `app/backend/models/sstcn_model.py`; mặc định path này, có override `VSL_SSTCN_WEIGHTS` [E07] |
| Phân loại | Hash khớp nhánh `historical` của `_inspect_checkpoint_metadata()`; đây vẫn là tài nguyên được chọn mặc định |
| Class/preprocessing contract | 102 output classes; mapping legacy từ `SIGN_DICT_102`; loader dùng preprocessing v1 khi checkpoint không cung cấp preprocessing dict, qua `get_preprocessing_version()` [E07, E09, E11] |
| Input model | `SSTCN_Attention`: `(B, 3, 30, 75)`; `predict_sequence()` có resampling và nhánh preprocessing theo version [E06, E07] |
| Trạng thái | VERIFIED — file/hash/metadata/source; ACTIVE theo đường nạp mặc định. Load thành công, inference đúng và accuracy: UNVERIFIED |

Không gán schema_version v2 hoặc normalization v2 cho checkpoint này chỉ vì loader hỗ trợ chúng. Nhánh v1/102 lớp có xử lý `reflect_legacy_left_hand()` khi nhận diện words; v2 chỉ được áp dụng khi checkpoint yêu cầu [E06, E11].

### E.2. DTW reference index

| Thuộc tính | Giá trị đọc trực tiếp |
| --- | --- |
| Path | `app/backend/data/qipedc_reference/live_index.npz` |
| Kích thước | **33365307 byte** |
| SHA-256 | `c85ad330d3ecf5350d9b9ac888539bfc0b2cb474821e1b22b0f26cf9b40d3d89` |
| `feature_schema` | `qipedc-geometry-v5/24/28/0.36,0.54,0.56,0.96,0.36,0.12,0.24` |
| `uni_ids` | 988 IDs; shape `(988,)` |
| `bi_ids` | 2272 IDs; shape `(2272,)` |
| IDs duy nhất hợp hai nhóm | **3240**; có 20 IDs xuất hiện ở cả hai nhóm, không cộng thành 3260 từ khác nhau |
| `uni_features` | Shape `(4695, 24, 1, 28)`, dtype `float16`; 4695 variants |
| `bi_features` | Shape `(19096, 24, 2, 28)`, dtype `float16`; 19096 variants |
| Nguồn số liệu | `numpy.load(..., allow_pickle=False)` ở chế độ đọc; shape/IDs/schema, không gọi matcher |
| Loader và trạng thái | `qipedc_live.index_path()`, `_compatible_index()`, `_load_index_cached()`; ACTIVE theo cấu hình desktop mặc định [E03, E10] |

`server_entry.main()` đặt `VSL_QIPEDC_REFERENCE_DIR` mặc định tới seed directory nếu tồn tại. `index_path()` kiểm tra schema trước khi chọn index. Schema hiện hữu khớp chuỗi mà source `index_feature_schema()` tạo; chưa kiểm thử việc warm/load toàn bộ matcher khi App chạy [E03, E10].

Theo review DEV-DOC-01/02, thời điểm đó mới xác minh raw shapes. DEV-DOC-03.5/04 đã làm rõ axes `(variants,frames,hands,features)`, 28D mỗi tay và 24 normalized samples; đặc tả/công thức ở [Recognition Pipelines](06-recognition-pipelines.md#5-dtw-28d-feature-specification). Không coi 28D là tổng chiều hai tay.

### E.3. Các tài nguyên khác

| Tài nguyên | Path và số liệu | Vai trò / giới hạn |
| --- | --- | --- |
| Static alphabet head | `app/backend/models/alphabet_static_head_v1.pt`; **35544 byte**; metadata input 72, output 22 lớp | `load_static_alphabet_head()`, `STATIC_CLASSES_22`; dùng có điều kiện trong nhánh letters, cho phép thiếu/lỗi head [E06, E08] |
| VSLGestureNet weights | `app/backend/models/weights.pt`; **369179 byte** | `get_trained_model()` được gọi khi khởi tạo recognizer; model `CLASSES` có 84 lớp, input 72; inference thuộc nhánh tổng quát/tương thích, không thay classifier letters chuyên biệt [E06, E09] |
| Class mappings | `app/backend/models/vsl_102_dictionary.py`, `app/backend/models/sign_model.py`, `app/backend/models/alphabet_static_head.py`, `app/backend/training/sstcn_data.py` | Tương ứng các không gian 102/84/22 lớp; mapping/helper source, không phải bằng chứng dataset đã có |
| Reference templates | `app/backend/data/qipedc_reference/`: **21 file NPY**, `sources.json` có **21 records**, một `live_index.npz` | Seed runtime/practice; NPY là chuỗi landmarks, khác feature variants đã đóng gói trong NPZ [E10, E15] |
| Lexicon | `app/backend/data/vsl_lexicon.json`: **3327 entries**; metadata common 804, SSTCN-linked 66, total_videos 6595 | ACTIVE qua `load_lexicon()`; các số metadata không chứng minh số video đã tải hoặc số từ nhận diện hiệu quả [E12] |
| Dictionary nguồn | `app/backend/data/sources/qipedc_dictionary.json`: **4362 records** | Catalog nguồn; không phải 4362 model classes hoặc unique runtime template IDs [E15] |
| Motion resources | `app/backend/data/motions/`: **3286 JSON**, gồm **3285 motion JSON và một `_layout.json`** | Dữ liệu motion phục vụ text-to-sign/3D theo tra cứu [E12–E14] |
| Descriptions | `app/backend/data/sign_descriptions.json`: **3285 mục** | Mô tả ký hiệu; không phải training samples |
| Letter clips | `app/backend/data/letter_clips.json`: **33 khóa** | NLP/đánh vần; không suy ra bảng chữ cái có 33 lớp [E14] |
| Motion quality | `app/backend/data/motion_quality.json`: **11 mục blocked** | `lexicon.blocked_motion_ids()` lọc tài nguyên theo quality [E12] |
| Dataset metadata | `app/backend/data/dataset_metadata.json` ghi **12600 samples**, **84 classes**, **72 features**, **150 samples/class** | VERIFIED là nội dung metadata nhánh MLP; dataset thực và provenance chưa xác minh; không dùng số này cho SSTCN |

**Phân biệt đơn vị:** model classes là số output của model; dictionary records là dòng catalog; lexicon entries là mục từ hợp nhất; template IDs là ID trong index; variants là các biểu diễn template. Không đại lượng nào tự chứng minh accuracy hoặc số từ nhận diện hiệu quả.

Về runtime reachability, `recognize_sequence()` có motion gate, QIPEDC/DTW và SSTCN fallback/tie-break theo điều kiện; kết quả còn scope validation và frontend confirmation. Không mô tả toàn bộ App như một model SSTCN duy nhất [E02, E06, E10, E11]. Chi tiết tại [Camera & Landmarks](05-camera-and-landmarks.md), [Recognition Pipelines](06-recognition-pipelines.md), [Models & AI Resources](07-models-and-ai-resources.md) và [Data Preparation & Training](09-data-preparation-and-training.md). REV-07 sửa dẫn chiếu, không thay baseline source.

## F. Existing Documentation

| Tài liệu hiện hữu | Phạm vi | Khả năng tái sử dụng / giới hạn |
| --- | --- | --- |
| [HUONG_DAN_SU_DUNG.txt](../../HUONG_DAN_SU_DUNG.txt) | Khởi chạy portable, offline/online, user data và thoát | Dùng lấy bối cảnh; không xem cam kết vận hành là kết quả runtime test |
| [THIRD_PARTY_LICENSES.txt](../../THIRD_PARTY_LICENSES.txt) | Notices dependency/resource, Python version và signing notice | Inventory ban đầu; quyền phân phối một số asset được chính file ghi chưa xác minh |
| [data/sources/README.md](../../app/backend/data/sources/README.md) | Nguồn dictionary/frequency/compounds và lệnh rebuild | Tái sử dụng provenance được tài liệu ghi; các module rebuild được tham chiếu không có trong gói |
| Docstrings/comments Python | Module purpose, model/data contracts, CLI và lý do một số nhánh | Đối chiếu với code; có mô tả lịch sử, không dùng thay call graph |
| JSON/NPZ/checkpoint metadata | Số liệu và hợp đồng tài nguyên | Bằng chứng bổ trợ; không thay architecture/training/evaluation documentation |

DEV-DOC-00 không tìm thấy architecture guide, API guide riêng, test plan, benchmark report, model card hoặc build guide trong source dự án. Tài liệu vendor/runtime không được coi là tài liệu thiết kế riêng của VSL Connect AI.

Các module được tài liệu/source nhắc tới nhưng **không có file tương ứng** trong `app/backend/training/`: `build_lexicon`, `build_compounds`, `batch_retarget`, `download_dataset`, `train_model`. Hai module cuối được `/api/train_model` import; endpoint tồn tại không chứng minh khả năng training trong gói [E02, E13, E15].

## G. Missing Development Components

Các kết luận thiếu dưới đây giới hạn trong gói local được khảo sát; không khẳng định thành phần đó không tồn tại ở nơi bàn giao khác.

| Thành phần thiếu | Ảnh hưởng đối với developer |
| --- | --- |
| Frontend source và source map | Khó sửa UI/tracker/segmentation/consensus có kiểm soát; không tái tạo bundle từ source hiện có |
| Launcher source/project | Chưa truy vết đầy đủ browser lifecycle, chọn port, data fallback, instance reuse và shutdown |
| Dependency manifests và lockfiles của ứng dụng | Installed/vendor metadata chỉ cho biết gói hiện hữu; chưa đủ thiết lập môi trường dev tái lập |
| Build/assembly scripts và toolchain config | Chưa thể hướng dẫn build lại frontend, launcher và portable package từ đầu |
| Full training pipeline và script dựng index | Utilities hiện hữu không đủ tái tạo weights hoặc DTW index bằng một quy trình đã xác minh |
| Training dataset, split và provenance đầy đủ | Metadata không chứng minh có samples thực, nguồn, seed, augmentation hoặc khả năng tái tạo benchmark |
| Test suite và CI của dự án | Chưa có regression suite hoặc tiêu chí nghiệm thu đã thực thi; nhánh hỗ trợ pytest/unittest không thay test suite |
| Release/Git metadata | Không xác định commit, branch, product release, mapping giữa source và artifact hoặc checksum ZIP bàn giao |

Một giới hạn dependency cần theo dõi: `qipedc_practice.prepare_reference()` có nhánh gọi Python ingest/MediaPipe khi thiếu reference. Runtime khảo sát không có package Python `mediapipe`; MediaPipe web vendored không thay thế package Python này. Khả năng tạo reference mới theo nhánh Python là **UNVERIFIED**; không suy ra các nhánh dùng reference/index sẵn đều thất bại [E15, E16, E19].

## H. Documentation Scope & Limitations

| Mức tài liệu hóa | Nội dung và điều kiện |
| --- | --- |
| Có thể mô tả đầy đủ ở phạm vi tĩnh | Inventory, Python entry/import/call sites, API schemas, cấu hình mặc định, resource path/schema/hash và xử lý lỗi có trong source; cần lần theo từng chương |
| Chỉ mô tả một phần | Frontend tracker/segmentation/confirmation và Robot/Mixamo dùng G source trong scope đã đối chiếu LB tại chương 05/06/08; exact build/visual runtime vẫn UNVERIFIED. Launcher qua binary/Python interface, Portable assembly theo layout |
| Cần bổ sung source/config/data | Frontend/launcher development, reproducible build, đầy đủ training và dựng index, release provenance |
| Cần thực nghiệm riêng | Import/load weights, camera và tracker/delegate, local storage fallback, shutdown lifecycle, offline behavior, latency, accuracy và build/training tái lập |

Trong DEV-DOC-01, chỉ tạo bốn file tại `docs/developer/`; không sửa business source, frontend artifact, launcher, runtime, weights, dataset hoặc index. Không truy cập dữ liệu cá nhân trong `user_data/`, không chạy App/training/build/deploy, không tạo repository hoặc đồng bộ Git.

Không có test accuracy hoặc benchmark mới. Việc DEV-DOC-00 parse AST 34 file Python chỉ xác nhận cú pháp có thể parse, không xác nhận imports, dependency compatibility hoặc tính đúng nghiệp vụ. Các kiểm tra DEV-DOC-01 tập trung vào tài liệu và bằng chứng bổ sung; không khảo sát lại toàn bộ source.

## I. Evidence and References

Các ID sau dùng trong bảng nội dung để truy vết. Với link tới thư mục, file/symbol cụ thể được nêu trong cột bằng chứng; không yêu cầu truy cập Internet.

| ID | File / tài nguyên | Symbol, trường hoặc phép kiểm tra |
| --- | --- | --- |
| E01 | [HUONG_DAN_SU_DUNG.txt](../../HUONG_DAN_SU_DUNG.txt), [THIRD_PARTY_LICENSES.txt](../../THIRD_PARTY_LICENSES.txt) | Tên gói, mô tả portable, runtime notices; tuyên bố của tài liệu, không phải test mới |
| E02 | [app/backend/app.py](../../app/backend/app.py) | `FastAPI`, `recognizer`, `recognize_landmarks()`, `recognize_sequence()`, `trigger_training()`, nhánh `__main__` |
| E03 | [app/desktop/server_entry.py](../../app/desktop/server_entry.py) | `main()`, `VSL_PORT`, `VSL_DATA_DIR`, `VSL_QIPEDC_REFERENCE_DIR`, `uvicorn.Config` |
| E04 | [app/dist/index.html](../../app/dist/index.html), [frontend bundle](../../app/dist/assets/index-Dm3ci2eu.js) | Script/assets, React version, Three revision, `getUserMedia`, `fetch`, tracker, browser storage và speech API |
| E05 | [app/backend/production.py](../../app/backend/production.py) | Import `backend.app`, `_warm_qipedc_index()`, startup, `healthz()`, `StaticFiles` |
| E06 | [app/backend/vision/recognizer.py](../../app/backend/vision/recognizer.py) | `VSLRecognizer`, `SessionStore`, `predict_sequence()`, `_predict_landmarks_impl()` |
| E07 | [app/backend/models/sstcn_model.py](../../app/backend/models/sstcn_model.py), [checkpoint](../../app/backend/models/weights/sign_sstcn_attention_model.pth) | `SSTCN_Attention`, `load_sstcn_model()`, `_inspect_checkpoint_metadata()`, `_attach_runtime_metadata()`; stat, SHA-256 và pickle opcodes |
| E08 | [alphabet_static_head.py](../../app/backend/models/alphabet_static_head.py), [static weights](../../app/backend/models/alphabet_static_head_v1.pt) | `STATIC_CLASSES_22`, `VSLStaticAlphabetHead`, `load_static_alphabet_head()`; file size và checkpoint metadata |
| E09 | [sign_model.py](../../app/backend/models/sign_model.py), [MLP weights](../../app/backend/models/weights.pt), [vsl_102_dictionary.py](../../app/backend/models/vsl_102_dictionary.py) | `CLASSES`, `VSLGestureNet`, `get_trained_model()`, `SIGN_DICT_102` |
| E10 | [qipedc_live.py](../../app/backend/vision/qipedc_live.py), [DTW index](../../app/backend/data/qipedc_reference/live_index.npz) | `index_path()`, `index_feature_schema()`, `_compatible_index()`, `_load_index_cached()`, `match_live_words()`; hash và NPZ arrays |
| E11 | [skeleton_norm.py](../../app/backend/vision/skeleton_norm.py), [word_scope.py](../../app/backend/vision/word_scope.py) | `get_preprocessing_version()`, normalization/resampling, `validate_word_result_scope()` |
| E12 | [lexicon.py](../../app/backend/models/lexicon.py), [video_cache.py](../../app/backend/models/video_cache.py), [lexicon JSON](../../app/backend/data/vsl_lexicon.json) | `load_lexicon()`, `blocked_motion_ids()`, resource paths, `read_range()`; JSON `entries` và `meta` |
| E13 | [motion_learn.py](../../app/backend/models/motion_learn.py), [retarget_motion.py](../../app/backend/training/retarget_motion.py), [describe_signs.py](../../app/backend/training/describe_signs.py) | `learn()`, `retarget()`, `describe()` và tham chiếu `batch_retarget` |
| E14 | [text_to_vsl.py](../../app/backend/nlp/text_to_vsl.py), [motion resources](../../app/backend/data/motions/), [letter clips](../../app/backend/data/letter_clips.json) | `text_to_vsl_glosses()`, `letter_clips()`; số file JSON và số khóa |
| E15 | [sources/README.md](../../app/backend/data/sources/README.md), [dictionary](../../app/backend/data/sources/qipedc_dictionary.json), [reference sources](../../app/backend/data/qipedc_reference/sources.json), [qipedc_practice.py](../../app/backend/vision/qipedc_practice.py) | Số record, nguồn được ghi, lệnh rebuild, `prepare_reference()` và reference lookup |
| E16 | [training/](../../app/backend/training/), [sstcn_data.py](../../app/backend/training/sstcn_data.py), [dataset metadata](../../app/backend/data/dataset_metadata.json) | Bốn utilities hiện hữu, `CLASS_NAMES`, `PREPROCESSING`, dataset metadata và năm module thiếu tại F |
| E17 | [VSL_Connect_AI.exe](../../VSL_Connect_AI.exe) | PE machine `0x8664`, CLR directory hiện hữu, binary strings; version properties từ DEV-DOC-00; không chạy launcher |
| E18 | [MediaPipe vendor](../../app/dist/vendor/mediapipe/) | `tasks-vision/package.json`, `hands/package.json`, `holistic/package.json`, `camera_utils/package.json`, `drawing_utils/package.json` |
| E19 | [runtime path config](../../app/runtime/python312._pth), [installed packages](../../app/runtime/Lib/site-packages/) | DLL/ZIP dòng Python 3.12, `*dist-info/METADATA` liệt kê tại D; chưa kiểm thử tương thích toàn bộ runtime |
| E20 | [motion quality](../../app/backend/data/motion_quality.json), [sign descriptions](../../app/backend/data/sign_descriptions.json) | JSON `blocked` và số mục descriptions |

### Phương pháp và giới hạn đối chiếu DEV-DOC-01

- Tái sử dụng khảo sát DEV-DOC-00; đọc lại source loader/entry/config và tài liệu cần xác nhận, không thực hiện lại toàn bộ khảo sát.
- Tính SHA-256 từ byte file ở chế độ đọc; đọc NPZ bằng `allow_pickle=False`; đọc checkpoint bằng ZIP/pickle opcodes, không gọi `torch.load()` hoặc model inference.
- Đối chiếu kích thước/count/schema, package metadata và sự tồn tại của các đường dẫn/module được viện dẫn. Chỉ chạy tiện ích kiểm tra dữ liệu/tài liệu bằng embedded Python với `-B`, không gọi module ứng dụng.
- Kiểm tra links, đường dẫn tương đối, trạng thái review, số liệu nhất quán và phạm vi file thay đổi trước bàn giao. Không có dữ liệu cá nhân hoặc giá trị token/key trong tài liệu.

Checksum DTW được bổ sung ở DEV-DOC-01; checksum SSTCN giữ nguyên so với DEV-DOC-00. Chưa có bằng chứng mới làm thay đổi kết luận chính về kiến trúc, sự thiếu source/build/training hoặc mức xác minh runtime.

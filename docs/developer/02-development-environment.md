# 02 — Development Environment

Trạng thái: **APPROVED** · Task: **DEV-DOC-02** · Đối chiếu: **2026-12-04 (Asia/Saigon)**.

Rà soát nội bộ: **DEV-DOC-08** · [coverage/review dispositions](DOCUMENTATION_STATUS.md#final-audit-dev-doc-08) · Owner APPROVED ngày **2026-12-05 (Asia/Saigon)** trong phạm vi tài liệu.

Chương này xác định điều kiện tiếp quản gói Local App, không cam kết một dev setup tái lập hoàn chỉnh. Đọc cùng [Source Baseline](00-source-baseline.md) và [Architecture](01-architecture.md). Các đường dẫn code span tính từ gốc gói. Các lệnh mẫu là tài liệu cho bản sao phát triển; **không chạy App, training, build hoặc deploy trong DEV-DOC-02**.

Bổ sung DEV-DOC-04: các nhận định thiếu source/manifests/tests trong bảng dưới giới hạn **gói Local**. Git đã cung cấp frontend source, manifests/lockfile, training/evaluation/index scripts, tests và Web build config; phạm vi tương thích ở [Source Compatibility Reference](00-source-baseline.md#source-compatibility-reference). Chưa có exact Portable source/build recipe, không dùng cloud requirements làm manifest đã nghiệm thu của embedded runtime. Không chạy test suite hoặc cài dependencies.

## 1. Environment Overview

| Môi trường / mục tiêu | Có trong gói | Mức sẵn sàng và giới hạn |
| --- | --- | --- |
| Chạy App Portable | Launcher, embedded Python, frontend production, models/resources | Có đủ nhóm artifact được thiết kế để chạy; vận hành end-to-end chưa kiểm thử |
| Phát triển Python Backend/Desktop | Source dưới `app/backend/`, `app/desktop/`; runtime package metadata | L thiếu dev manifest/test suite; G có manifests/tests bổ sung. Complete dev/test environment khớp Portable chưa được nghiệm thu; xem chương 10/11 |
| Phát triển frontend | Bundle, CSS, vendor assets và GLB | Phân tích boundary/behavior tĩnh được; thiếu source, manifest và lockfile để rebuild frontend |
| Phát triển launcher | Executable và Python desktop interface | Có thể khảo sát interface/binary; thiếu project/source/toolchain để phát triển có kiểm soát |
| Training/evaluation | Model definitions, mappings, một số data utilities và diagnostics | Thiếu full pipeline, dataset/split/provenance và benchmark; chưa thể mô tả recipe đã kiểm chứng |
| Build/packaging | File layout portable và notices | Thiếu frontend/launcher build source, assembly scripts và release recipe |

Embedded runtime là môi trường phân phối để ứng dụng sử dụng; nó không tự cung cấp IDE, venv, package manager, compiler, test runner hay toolchain frontend/launcher hoàn chỉnh. Không xem installed packages như một lockfile phát triển.

## 2. System Requirements có bằng chứng

| Hạng mục | Bằng chứng hiện hữu | Kết luận / mức |
| --- | --- | --- |
| Operating system | `HUONG_DAN_SU_DUNG.txt` ghi Windows 64-bit; launcher là PE và runtime có Windows DLL/PYD | VERIFIED tĩnh: gói phân phối Windows; minimum Windows version UNVERIFIED |
| CPU architecture | PE machine `0x8664`; embedded runtime Win64 theo notices/file layout | VERIFIED tĩnh: x64 distribution; không suy ra CPU model tối thiểu |
| Python | `app/runtime/python.exe`, DLL/ZIP 3.12, `_pth`; utility chỉ đọc báo `sys.version` **3.12.10** | Interpreter đã chạy được utility kiểm tra; chưa chứng minh App imports/inference hoạt động |
| Browser | Binary strings có Edge/Chrome App Mode và fallback browser; bundle dùng camera, WASM, WebGL và speech APIs | INFERRED cho lựa chọn shell; VERIFIED cho API calls. Browser version tối thiểu và fallback behavior UNVERIFIED |
| Camera | Sign-to-Text gọi `navigator.mediaDevices.getUserMedia()` | Cần camera khả dụng và browser permission cho tính năng; không phải điều kiện để đọc tài liệu/tra cứu text |
| 3D rendering | Bundle tạo WebGL renderer và nạp avatar GLB | Cần browser/driver hỗ trợ renderer; không có benchmark GPU tối thiểu |
| Tracking delegate | Tasks Vision thử GPU rồi CPU, có legacy fallback | Source artifact có nhánh lựa chọn; delegate thực tế tùy môi trường và chưa kiểm thử |
| Backend compute | Recognizer chọn device theo PyTorch availability; `app/runtime/Lib/site-packages/torch/version.py` ghi `2.14.1+cpu`, `cuda=None` | VERIFIED tĩnh: metadata/module version chỉ bản CPU được đóng gói. Không coi GPU delegate web là CUDA của Python |
| File storage/quyền ghi | Media/motion/calibration/diagnostics writers; `VSL_DATA_DIR` | Cần vùng writable cho tính năng có ghi; dung lượng tối thiểu và launcher fallback chưa kiểm thử |
| RAM/CPU/GPU performance | Không có benchmark hoặc acceptance result trong gói | UNVERIFIED; không đặt con số cấu hình tối thiểu |

Bằng chứng liên kết tại mục 9 và bảng component/flow trong architecture. Đây là yêu cầu suy ra từ nhánh source hoặc tuyên bố đóng gói, không phải danh sách thiết bị đã được chứng nhận.

### Connectivity theo tính năng

| Tính năng | Tài nguyên local / nhu cầu mạng | Giới hạn xác minh |
| --- | --- | --- |
| Recognition dùng weights/index bundled | Có models, MediaPipe web assets và reference/index local | Không thấy cần remote inference trong đường nhận diện chính; chưa kiểm thử offline end-to-end |
| Text-to-sign với motion/pose hiện hữu | NLP, lexicon, motion/GLB ở local | Không cần lấy model từ mạng trong đường đã có tài nguyên; không bảo đảm mọi từ đều có ký hiệu |
| Video/ảnh dictionary | `video_cache.ensure_cached()` dùng cache hoặc tải QIPEDC | Cache miss cần mạng/source truy cập được; không coi catalog là media đã tải |
| Học motion từ video chưa có | Browser tải/xử lý video, POST landmarks cho Python retarget | Cần video khả dụng và tracker web phù hợp; có thể cần mạng khi chưa cache |
| Practice/reference mới | Reference seed có sẵn hoặc nhánh Python ingest tạo mới | Nhánh mới còn thiếu Python MediaPipe; kết nối mạng không tự giải quyết dependency này |
| TTS | Bundle chọn giọng Việt qua Speech Synthesis, ưu tiên local voice nếu có | Hướng dẫn yêu cầu gói giọng phù hợp; chưa kiểm chứng mọi voice chạy offline |
| Speech Recognition | Browser Web Speech API, transcript chuyển thành text | Hướng dẫn ghi cần Internet; chưa xác nhận provider/browser cụ thể |
| Production self-ping | Chỉ khi có `RENDER_EXTERNAL_URL` và flag enabled | Không phải dependency mạng bắt buộc cho desktop mặc định; không khảo sát deployment Web |

## 3. Runtime & Dependencies

### 3.1. Embedded Python và path resolution

`app/runtime/python312._pth` chứa lần lượt:

```text
python312.zip
.
Lib\site-packages
..
import site
```

Trong embedded layout, các path được dẫn xuất tương đối với runtime; `..` đưa `app/` vào module search path. Vì vậy command dùng embedded Python có cơ sở tìm `desktop`/`backend` ngay cả khi shell đang ở gốc gói. `server_entry.main()` còn thêm `app/` từ vị trí file vào `sys.path`. Cơ sở này được xác minh từ config/source; **các command khởi chạy App bên dưới chưa được chạy**.

Runtime có interpreter, Python DLL/ZIP, extension `.pyd`, `vcruntime140*.dll` và package DLL/resources. Sự tồn tại của DLL không chứng minh mọi dependency native hoặc browser/driver đã đáp ứng trên máy khác. Không hướng dẫn cài thêm package hoặc đổi `_pth` khi chưa có task phù hợp.

### 3.2. Phiên bản và mức kiểm chứng

Metadata Python dưới `app/runtime/Lib/site-packages/`; source import được đọc trong `app/backend/app.py`, desktop entry và model loaders. Chỉ trạng thái dưới đây được ghi nhận:

| Dependency | Có trong gói / metadata | Import đã kiểm chứng | Hoạt động tính năng |
| --- | --- | --- | --- |
| Embedded Python | 3.12.10; utility `sys.version` thực thi thành công trong DEV-DOC-02 | Có: interpreter và stdlib dùng cho kiểm tra chỉ đọc | App startup: chưa kiểm thử |
| NumPy | `numpy-2.5.4.dist-info/METADATA` → 2.5.4 | Đã dùng `numpy.load` đọc NPZ ở DEV-DOC-01; phạm vi utility | Recognition/preprocessing runtime: chưa kiểm thử |
| PyTorch | `torch-2.14.1.dist-info/METADATA` → 2.14.1; `torch/version.py` → 2.14.1+cpu | Chưa import PyTorch để xác minh trong các task này | Model load/inference: chưa kiểm thử |
| OpenCV | `opencv_python-5.0.0.93.dist-info/METADATA` → 5.0.0.93 | Chưa kiểm chứng import | Image/video ingest: chưa kiểm thử |
| FastAPI | `fastapi-0.162.0.dist-info/METADATA` → 0.162.0 | Chưa kiểm chứng import | API/startup: chưa kiểm thử |
| Uvicorn | `uvicorn-0.54.0.dist-info/METADATA` → 0.54.0; có module entry | Chưa kiểm chứng import/server | Bind/lifespan/shutdown: chưa kiểm thử |
| Pydantic | `pydantic-2.14.1.dist-info/METADATA` → 2.14.1 | **Đã import cho offline validation trong DEV-DOC-03**: chọn BaseModel declarations từ AST, validate fixtures độc lập, không import backend.app | Request schema validation offline đã kiểm; FastAPI HTTP/handler/model integration chưa kiểm thử (REV-01; chương API mục 9/11) |
| MediaPipe web | Vendor manifests: Tasks Vision 0.10.14 và legacy packages như baseline; JS/WASM/task files có sẵn | Chưa load trong browser ở task này | Camera/video extraction: chưa kiểm thử |
| Python MediaPipe | Không thấy package directory trong installed runtime khảo sát | Không chạy thử import để tạo lỗi | Nhánh ingest cần nó chưa được chứng minh đáp ứng |

Giá trị package metadata là **phiên bản đóng gói**. Source `torch/version.py` bổ sung định danh CPU variant, không thay thế kiểm thử native library loading. Chi tiết toàn bộ vendor versions và AI checksums ở [Source Baseline](00-source-baseline.md); không coi bảng này là manifest cài đặt.

### 3.3. Dependency theo tính năng

| Đường chức năng | Dependency chính | Có sẵn / điều kiện |
| --- | --- | --- |
| Desktop/API | Python, FastAPI, Uvicorn, Pydantic; `cv2`, NumPy, torch được App import | Metadata/files có; import App có thể thất bại trước khi dùng tính năng tùy chọn |
| Letters/digits | MediaPipe web trong browser; classifiers/static head và state ở Python | Assets/weights có, nhánh thiếu head có fallback; chưa kiểm thử |
| Words | Browser pose/hands; QIPEDC gate/index/matcher, SSTCN, mappings/lexicon | Default resource paths có baseline; schema và scope vẫn phải tương thích |
| Robot motion hiện có | Three.js bundle, motion API/format và JSON | Không cần chạy Python video extraction cho mỗi playback |
| Học motion từ browser | MediaPipe web/video; Python `retarget_motion`/`describe_signs` và NumPy | Không đồng nhất với nhánh Python MediaPipe ingest |
| Tạo practice reference từ video | OpenCV + Python MediaPipe qua `app/backend/training/ingest_videos.py` | Thiếu Python MediaPipe trong runtime khảo sát |
| Training model | Training driver, dataset, mapping/preprocessing, optimizer/evaluation tooling | Thiếu pipeline/dataset; endpoint training có import module vắng mặt |
| Diagnostics | PilotLogger/WordDebugger, writable paths, session/owner context | Source có; thao tác có thể ghi dữ liệu nên chưa thực thi trong task |

## 4. Entry Points & Startup Methods

### 4.1. So sánh entry point

| Entry | Mục đích | Working directory / môi trường | Default và giới hạn | Bằng chứng |
| --- | --- | --- | --- | --- |
| `VSL_Connect_AI.exe` | Portable launcher/browser shell | Hướng dẫn đặt ở gốc gói; working directory do launcher chọn UNVERIFIED | Có strings gọi embedded Python và App Mode; port/data/cleanup lifecycle chưa đủ source | INFERRED binary + tài liệu; chưa chạy |
| `app/desktop/server_entry.py`, module `desktop.server_entry` | Local desktop service đầy đủ Python guard/routes | Ví dụ từ gốc **bản sao phát triển**, dùng embedded `_pth`; data dir riêng writable được cấu hình trước import | Loopback, port mặc định 18765, một worker, production/desktop flags, seed refs, prefetch mặc định 0; không tự mở browser trong `main()` | VERIFIED source `main()`; command chưa chạy |
| `app/backend/production.py`, ASGI `backend.production:app` | Production wrapper/API/static | Dùng ASGI server; với Python ngoài embedded cần `app/` trong import path. Các env/storage/seed phải thiết lập trước import | Module không có `__main__` chạy server; tự import không khởi động Uvicorn. Không có desktop guard/meta/shutdown nếu bỏ desktop entry | VERIFIED module/source; ASGI command suy ra, chưa chạy |
| `app/backend/app.py`, module `backend.app` | Standalone backend entry | Embedded `_pth` hoặc cấu hình import path tương đương; writable data cần tách riêng | `__main__` chạy 127.0.0.1:8000; không có production static mount/healthz hoặc desktop routes | VERIFIED source; command chưa chạy |

Standalone `backend.app` vẫn đăng ký startup handler `warm_common_videos()` của chính module. Production wrapper thêm handler warm nền và static mount. `VSL_PRODUCTION` được desktop đặt trước backend import; module production riêng đặt mặc định sau `from backend.app import ...`. Không coi các cách khởi chạy có cùng thứ tự cấu hình hoặc boundary guard.

### 4.2. Command examples — chưa thực thi

Tất cả ví dụ PowerShell dưới đây giả định shell ở **gốc một bản sao phát triển riêng**, vẫn giữ đủ `app/dist`, runtime và AI resources. Đây không phải hướng dẫn chạy đã được nghiệm thu. `dev_user_data` là tên vùng ghi minh họa; không tạo nó trong task này. Chỉ dùng các entry thích hợp khi có phạm vi kiểm thử runtime được giao.

Desktop Python entry; module và defaults xác minh từ source, toàn command **chưa chạy**:

```powershell
$env:VSL_DATA_DIR = Join-Path (Get-Location) 'dev_user_data'
& .\app\runtime\python.exe -B -m desktop.server_entry
```

`main()` sẽ tạo data dir khi được chạy, dùng seed bundled và phục vụ frontend; việc mở browser tự động thuộc launcher, không có trong command này.

Production ASGI entry; command **INFERRED** từ ASGI object, Uvicorn module và path config, **chưa chạy**:

```powershell
$env:VSL_DATA_DIR = Join-Path (Get-Location) 'dev_user_data'
$env:VSL_QIPEDC_REFERENCE_DIR = Join-Path (Get-Location) 'app/backend/data/qipedc_reference'
$env:VSL_PRODUCTION = '1'
& .\app\runtime\python.exe -B -m uvicorn backend.production:app --host 127.0.0.1 --port 18765 --workers 1
```

Đặt reference dir rõ ràng vì đây là entry bypass desktop seed setup. Production vẫn import/mount `app/dist`; không có desktop loopback middleware hoặc desktop shutdown routes. Không dùng một health response làm bằng chứng hoàn tất mọi tính năng.

Standalone backend; `__main__` xác minh từ source, command **chưa chạy**:

```powershell
$env:VSL_DATA_DIR = Join-Path (Get-Location) 'dev_user_data'
$env:VSL_QIPEDC_REFERENCE_DIR = Join-Path (Get-Location) 'app/backend/data/qipedc_reference'
& .\app\runtime\python.exe -B -m backend.app
```

Môi trường PowerShell giữ env giữa các lần gọi; cần biết giá trị đang áp dụng trong bản sao dev. Ghi env trước khi process import backend; đổi sau import không tự đổi constants trong resource helpers. Không có lệnh pip install, training hoặc build đã được xác nhận trong chương này.

## 5. Developer Workflow với gói hiện tại

1. Giữ bản demo/bàn giao nguyên trạng; khi chuẩn bị sửa hoặc chạy thử trong task sau, dùng một bản sao phát triển riêng có vùng dữ liệu writable riêng. DEV-DOC-02 không tạo bản sao hoặc sửa source.
2. Đọc baseline và architecture để nhận diện source, artifact, runtime, user state. Lần theo entry/callers của module định thay đổi thay vì dựa tên thư mục.
3. Đối chiếu config và resource contracts: path resolution, class/mapping/preprocessing, index schema, lexicon IDs và API boundary. Không sửa resources chỉ để vượt qua lỗi load chưa hiểu nguyên nhân.
4. Trước thay đổi Python trong bản sao, xác định phạm vi regression từ Architecture và chương 10. G có manifests/test suite, nhưng không tự là dev environment đã nghiệm thu cho Portable; embedded package set không thay recipe/test dependencies.
5. Khi được giao runtime testing riêng, kiểm tra import/startup, health và từng tính năng liên quan; dùng diagnostics hiện hữu với dữ liệu kiểm thử không nhạy cảm và hiểu rõ nơi ghi file. Chương này chỉ mô tả công cụ, chưa bật logger hoặc gọi API.
6. Ghi baseline/resource fingerprint, cấu hình và kết quả test thật để reviewer phân biệt thay đổi source, artifact, data và môi trường. Chọn cơ chế định danh bàn giao ở giai đoạn phù hợp; chưa tạo manifest/fingerprint file mới.

### Phạm vi test sau các nhóm thay đổi

| Nhóm thay đổi tương lai | Phạm vi nên kiểm tra khi được phép |
| --- | --- |
| Backend API/session | Schema, identity/epoch, isolation, capacity/error và frontend consumers |
| Models/preprocessing/reference | Load contract, labels, scope/gate, known sequences, fallback và regression chất lượng |
| Storage/config/desktop | Env trước import, permissions, resource resolution, static route order, bind/shutdown và dữ liệu riêng |
| NLP/lexicon/motion | Phrase/spelling, region eligibility, motion lookup, robot/Mixamo và media fallback theo nhánh |
| Frontend tracker | Camera permissions, hand assignment, shape/timestamp contract, missing tracking, words confirmation và backend compatibility |

Đây là kế hoạch kiểm tra tác động, không phải test suite đã có hoặc đã chạy.

## 6. Missing Components & Development Readiness Matrix

`Readiness` là đánh giá giới hạn cho mục tiêu cụ thể: **Có thể tiến hành tĩnh**, **Có điều kiện**, hoặc **Cần bổ sung**. Nó độc lập với `VERIFIED/INFERRED/UNVERIFIED` và không có nghĩa task sửa/chạy đã được cấp trong giai đoạn này.

| Development task | Required components | Available components | Missing components | Verification status | Readiness | Recommended next action |
| --- | --- | --- | --- | --- | --- | --- |
| Đọc/truy vết backend/desktop | Source và tài nguyên để hiểu contracts | Python source, config, weights/metadata | Revision gốc đầy đủ | VERIFIED tĩnh | Có thể tiến hành tĩnh | Lần theo symbol và callers của phạm vi cần sửa |
| Sửa/kiểm thử Python | Source, dev dependency spec, môi trường test, fixtures | L source/runtime; G manifests và test suite | Complete test environment và compatibility với Portable chưa kiểm | Source/packages VERIFIED tĩnh; App runtime UNVERIFIED | Có điều kiện | Chọn test subset/prerequisites tại chương 10; không dùng suite heavy như smoke mặc định |
| Phát triển frontend | Source, manifest/lockfile, build config, assets | L bundle/vendor; G src/package/lock/Vite | Exact source/patch/build mapping khớp LB | Selected BEHAVIOR_MATCHED; exact rebuild UNVERIFIED | Có điều kiện cho G Web; cần bổ sung cho L exact | Web commands tại chương 11; giữ provenance gap của Portable |
| Phát triển launcher | Source/project, compiler/framework, lifecycle spec | Executable, Python entry và strings | Source, target framework/toolchain/build config | Interface INFERRED; lifecycle UNVERIFIED | Cần bổ sung | Bổ sung launcher source và process/lifecycle contract |
| Huấn luyện model | Dataset/splits/provenance, train/eval code, config | G có drivers, reconstructed checkpoints/reports; L architectures/default weights | Raw/prepared SSTCN, original historical recipe/dirty archived source recovery | Metadata/source VERIFIED; training NOT RUN | Cần bổ sung inputs | Readiness/commands tại chương 09; không mở nghiên cứu training |
| Rebuild DTW index | Generator, reference extraction, feature/schema contract | G generator; L index, seed NPY và matcher | Complete videos/NPY inputs, exact extraction recipe/dependencies | 24 samples/28D mỗi tay/schema v5 đã tài liệu hóa; rebuild UNVERIFIED | Cần bổ sung inputs | Generation/migration checklist chương 09; không khảo sát lại feature math |
| Dùng diagnostics | Source, session/owner context, writable target, runtime | PilotLogger/WordDebugger/API và hướng dẫn chương 10 | Runtime execution, controlled fixtures và data authorization | Call sites VERIFIED; runtime NOT RUN | Có điều kiện | Dùng diagnostics/troubleshooting guide chương 10 khi được giao thực thi |
| Build portable package | Frontend/launcher source, manifests, runtime assembly, scripts | Layout hiện hữu, runtime và resources | Toolchain, build/assembly scripts, nguồn đầy đủ | Inventory VERIFIED; reproducible build UNVERIFIED | Cần bổ sung | Bổ sung recipe và release validation |
| Release management | Revision/release ID, artifact provenance, checksums, acceptance | G commit, resource registers và fingerprints chương 07/11 | Exact Local release mapping, checksum ZIP gốc, acceptance/Owner approval | Baseline VERIFIED trong scope; release NOT RUN | Có điều kiện cho inventory; cần bổ sung để release | Checklist release/rollback chương 11; Owner xác nhận release identity |

## 7. Dependency Issues & Troubleshooting

Đây là phân tích tĩnh để định hướng chẩn đoán trong task runtime sau; không phải các lỗi đã tái hiện bằng cách chạy App.

| Vấn đề / dấu hiệu có thể gặp | Bằng chứng | Phạm vi ảnh hưởng / hành động tiếp |
| --- | --- | --- |
| Không tạo được reference từ video mới qua Python ingest | `qipedc_practice.prepare_reference()` gọi `ingest_videos`; `_import_mediapipe_solutions()` import Python MediaPipe; runtime khảo sát không có package directory | Reference/index có sẵn và browser MediaPipe là đường khác; xác định nhánh trước khi kết luận. Không cài package trong task |
| Training/rebuild command tham chiếu module vắng mặt | Không có `app/backend/training/download_dataset.py`, `train_model.py`, `build_lexicon.py`, `build_compounds.py`, `batch_retarget.py`; được code/README tham chiếu | Cần pipeline/source tương ứng; `/api/train_model` không chứng minh training khả dụng |
| Không thiết lập được frontend dev/rebuild | Chỉ có `app/dist`, thiếu project manifest/lockfile | Cần source/toolchain; vendor manifests không phải manifest của app |
| Chưa xác định được cách rebuild launcher/portable | Thiếu launcher project/build scripts | Không đoán compiler hoặc packaging system từ executable name |
| Thiếu runner trong gói Local | L không kèmtest suite; G có pytest/unittest/Node tests | Chọn prerequisites/subset ở chương 10; nhánh nhận biết test trong source không thay kết quả execution |
| Không import được `backend` với Python môi trường khác | `_pth` embedded thêm `app/`; source dùng absolute module imports | So sánh module search path và working directory; không coi runtime bất kỳ là tương đương embedded |
| Đổi `VSL_DATA_DIR` sau import không đổi output path | Resource modules chụp env ở module scope | Cấu hình trước process import trong bản sao; lập test path resolution |
| Chạy ASGI production trực tiếp thiếu guard/seed/data behavior của desktop | Bypass `desktop.server_entry.main()` | So sánh entries và env; không mô tả ASGI command như bản sao đầy đủ launcher path |
| Health online nhưng tính năng thiếu tracking/media | Readiness dùng SSTCN flag, không kiểm tra mọi feature; frontend có flagged fallback | Kiểm tra feature boundary và error fields, không chỉ `success`/HTTP 200 |
| Kỳ vọng CUDA do máy có GPU | `torch/version.py` ghi bản CPU; browser GPU delegate là hệ khác | Chưa có cơ sở dùng runtime này cho CUDA; không đổi dependency chỉ từ kỳ vọng đó |

## 8. Verification & Limitations

- Chỉ truy vết sâu entry/startup, API orchestration, session, NLP/resource và frontend markers cần cho hai chương; dùng lại inventory DEV-DOC-00/01.
- Interpreter đã chạy utilities chỉ đọc với `-B`; không import `backend.app`, không gọi model loader, không chạy Uvicorn/launcher, không mở camera hoặc browser.
- Metadata package/native file không chứng minh runtime compatibility. NumPy dùng cho inventory là bằng chứng import utility giới hạn, không thay model/API tests.
- Các command examples chưa thực thi, không có dependency installation hoặc dev environment tái lập đã được nghiệm thu.
- Không đọc dữ liệu cá nhân, không sửa nguồn/dependency/model/index. Không tạo test/build/config placeholders.
- Chưa kiểm tra Mermaid render ở chương architecture. Review ngữ nghĩa sơ đồ dựa source/call sites và phân biệt nhánh launcher suy luận.
- DTW raw shapes được giữ; DEV-DOC-04 đã xác minh 28D mỗi tay/24 samples và matcher feature usage tại [Recognition Pipelines](06-recognition-pipelines.md), không cần suy từ tên array.

## 9. Evidence and References

| Căn cứ | Nội dung dùng cho chương |
| --- | --- |
| [Source Baseline](00-source-baseline.md) | File inventory, phiên bản đóng gói, checksum, missing components và giới hạn khảo sát |
| [Architecture](01-architecture.md) | Call graph/startup, component boundaries và modification impact; evidence IDs A01–A14 |
| [app/desktop/server_entry.py](../../app/desktop/server_entry.py) | `main()`: import path, env, data/seed/frontend config, Uvicorn và desktop guard/routes |
| [app/backend/production.py](../../app/backend/production.py) | ASGI app import, static mount, startup warm nền, `healthz()`; không có server `__main__` |
| [app/backend/app.py](../../app/backend/app.py) | Standalone `__main__`, `warm_common_videos()`, imports, request processing và training/calibration routes |
| [python312._pth](../../app/runtime/python312._pth), [Uvicorn module entry](../../app/runtime/Lib/site-packages/uvicorn/__main__.py) | Module search path và cơ sở command ASGI; chưa chạy server |
| [torch/version.py](../../app/runtime/Lib/site-packages/torch/version.py), [installed package metadata](../../app/runtime/Lib/site-packages/) | `__version__='2.14.1+cpu'`, `cuda=None`; metadata paths cụ thể tại mục 3 và baseline |
| [MediaPipe vendor](../../app/dist/vendor/mediapipe/), [frontend bundle](../../app/dist/assets/index-Dm3ci2eu.js) | Tasks/legacy assets, GPU/CPU fallback, WebGL, speech, API wrappers và browser storage |
| [qipedc_practice.py](../../app/backend/vision/qipedc_practice.py), [ingest_videos.py](../../app/backend/training/ingest_videos.py) | `prepare_reference()`, `_import_mediapipe_solutions()`, video extraction và Python MediaPipe dependency |
| [lexicon.py](../../app/backend/models/lexicon.py), [video_cache.py](../../app/backend/models/video_cache.py), [motion_learn.py](../../app/backend/models/motion_learn.py) | Env captured tại import, writable paths, cache/motion source fallback |
| [pilot logger](../../app/backend/vision/pilot_logger.py), [word debugger](../../app/backend/vision/word_debugger.py) | Diagnostics hiện hữu và các đường ghi có điều kiện |
| [sources/README.md](../../app/backend/data/sources/README.md), [hướng dẫn hiện hữu](../../HUONG_DAN_SU_DUNG.txt), [notices](../../THIRD_PARTY_LICENSES.txt) | Tham chiếu rebuild vắng mặt, tuyên bố nền tảng/connectivity và dependency notices |

Tiến độ và các điểm review tại [DOCUMENTATION_STATUS.md](DOCUMENTATION_STATUS.md). DEV-DOC-04 đã sửa cục bộ REV-01 và bổ sung source compatibility; tài liệu được Owner APPROVED ngày 2026-12-05. Camera/recognition contracts hiện ở [chương05](05-camera-and-landmarks.md) và [chương06](06-recognition-pipelines.md).

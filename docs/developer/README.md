# VSL Connect AI — Developer Documentation

Trạng thái: **APPROVED** · Giai đoạn: **DEV-DOC-08 — Final audit** · Cập nhật: **2026-12-05 (Asia/Saigon)**.

Bộ tài liệu đã hoàn thành biên soạn, final audit DEV-DOC-08 và kiểm duyệt cuối của ChatGPT; **Project Owner xác nhận nghiệm thu — APPROVED ngày 2026-12-05 (Asia/Saigon)** trong phạm vi Developer Documentation. Các chương không phải bằng chứng App, test suite, build hoặc training đã chạy thành công.

## Project overview và phạm vi

VSL Connect AI có hai chiều chính: camera/landmarks → nhận diện/validation/confirmation → văn bản; và text → lexicon/spelling → Robot/Mixamo hoặc media. Python Backend cung cấp HTTP API, model/template services và resource/storage helpers; browser thực hiện tracking, UI, playback và speech theo tính năng.

**L/** = gói `VSL_Connect_AI_Portable`, đối tượng tài liệu chính thức được Owner bàn giao dạng ZIP. **G/** = checkout bổ sung `SIGN8/SIGN_LANGUAGE`, branch main, commit `c83ae5d41cb029fddef206959f549df7de826d81`. **LB** = bundle Local được định danh bằng hash trong [Source Baseline](00-source-baseline.md#source-compatibility-reference).

G có frontend source, manifests/tests và Web build configs; L có Backend/Desktop source, frontend đã build, launcher, embedded runtime và resources. Compatibility chỉ áp cho scope đã đối chiếu, không coi G là exact source/build provenance của Portable. Xem [evidence policy](DOCUMENTATION_SPEC.md#21-dual-source-evidence-và-compatibility).

## Quick Start

### 1. Chạy bản Portable hiện hữu

1. Giữ bản bàn giao gốc và dùng bản sao ở vị trí có quyền ghi trên Windows 64-bit theo [hướng dẫn đi kèm](../../HUONG_DAN_SU_DUNG.txt).
2. Từ gốc L, mở `VSL_Connect_AI.exe`. Đây là cách khởi chạy được tài liệu package mô tả; **các task DEV-DOC chưa chạy launcher/App để nghiệm thu**.
3. Khi cần tách launcher/Backend để debug, đọc [Desktop runtime](11-desktop-build-and-release.md#3-desktop-runtime-và-launcher) và [command Desktop](11-desktop-build-and-release.md#32-phần-chỉ-có-executable--lịch-sử-hướng-dẫn). Command Python này không tự mở browser hoặc tái hiện đầy đủ launcher lifecycle.
4. Đối chiếu readiness/resource identity trước functional tests bằng [Diagnostics](10-testing-and-diagnostics.md#4-diagnostics-và-logging-hiện-có). Health trả được không chứng minh camera, accuracy hoặc Avatar đúng.
5. Đọc [data roots](03-configuration-and-storage.md#3-path-resolution--portable-runtime) trước khi ghi diagnostics/calibration/motion. Không mặc định mọi user data nằm cạnh exe.

Không cần cài Python/Node chỉ để mở package hiện hữu theo hướng dẫn đi kèm; điều đó không có nghĩa embedded runtime là dev/test environment hoàn chỉnh. Cached/local resources và missing online media/voice có prerequisites khác nhau.

### 2. Phát triển Backend/Frontend

| Mục đích | Điều kiện có bằng chứng | Điểm bắt đầu |
| --- | --- | --- |
| Đọc/sửa Backend Local | L có Python source; dev dependencies/test environment và data root cần chuẩn bị riêng | [Entries/environment](02-development-environment.md#4-entry-points--startup-methods), [API](04-api-and-session-contracts.md), [tests](10-testing-and-diagnostics.md#21-command-templates) |
| Phát triển Web frontend | G có src/package/lock/Vite; Docker khai báo Node 24, engine constraints ở lock | [Web prerequisites](11-desktop-build-and-release.md#21-prerequisites-và-manifests), BUILD-01..BUILD-08 tại [commands](11-desktop-build-and-release.md#22-command-templates--chưa-chạy) |
| Sửa frontend Portable | Cần exact source/patch/build mapping khớp LB; G chỉ matched chọn lọc | [Compatibility baseline](00-source-baseline.md#source-compatibility-reference), [release gaps](11-desktop-build-and-release.md#41-những-phần-còn-thiếu-để-tái-dựng-portable) |
| Chạy tests/AI evaluation | G có suite nhưng không có complete test environment đã nghiệm thu; some tests có train/fine-tune/eval side effects | [Testing](10-testing-and-diagnostics.md), [evaluation/readiness](09-data-preparation-and-training.md#7-evaluation-và-metric-to-checkpoint-association) |
| Rebuild/release | Web build khác Windows Portable assembly; launcher source/runtime recipe còn thiếu | [Build & Release](11-desktop-build-and-release.md) |

Mọi command templates trong bộ tài liệu **chưa chạy**; thực hiện ở đúng cwd/shell và với prerequisites/input/output đã review trong task thực thi riêng. `npm run build` không tạo toàn bộ Portable.

## Bản đồ các chương

Đọc README → 00 → 01 trước; lấy chương tác vụ từ bảng dưới. Không cần đọc hết phần DTW/training chuyên sâu để sửa UI hoặc API.

| File | Nội dung chính | Khi cần nội dung chuyên sâu |
| --- | --- | --- |
| [00 — Source Baseline](00-source-baseline.md) | L/G/LB, inventory, hashes và compatibility | Provenance/resource identity |
| [01 — Architecture](01-architecture.md) | Entrypoints, boundaries, startup và hai data flows | Callers/lifecycle/modification impact |
| [02 — Environment](02-development-environment.md) | Runtime/dependencies, entries, development readiness | Installed metadata khác manifests/build recipe |
| [03 — Configuration & Storage](03-configuration-and-storage.md) | Env precedence, paths, cache/user-data lifecycle | Import-time config/invalidation |
| [04 — API & Session Contracts](04-api-and-session-contracts.md) | Endpoints, schemas, identity/epoch/errors | Response branches, session/clear/pilot accounting |
| [05 — Camera & Landmarks](05-camera-and-landmarks.md) | Tracker, capture, handedness, timestamps/windows | Smoothing/bridge/segmentation và LB evidence |
| [06 — Recognition Pipelines](06-recognition-pipelines.md) | Modes/gates/validation/confirmation | §5/6: DTW 28D features/24 samples và matching math |
| [07 — Models & AI Resources](07-models-and-ai-resources.md) | Architectures, weights, mapping/load compatibility | Checkpoint comparison/integration rollback |
| [08 — Text-to-Sign & 3D](08-text-to-sign-and-3d.md) | NLP/lexicon, motion/pose, Robot/Mixamo | Conditional fallbacks và renderer contracts |
| [09 — Data & Training](09-data-preparation-and-training.md) | Existing preparation/train/eval/index paths | Archived dataset/split audit, augmentation/readiness; không mở nghiên cứu mới |
| [10 — Testing & Diagnostics](10-testing-and-diagnostics.md) | Test inventory, diagnostics, troubleshooting | Proposed regression/acceptance cases — NOT RUN |
| [11 — Build & Release](11-desktop-build-and-release.md) | Web build, Desktop/package/release handoff | BUILD commands, contents, smoke/backup/rollback |
| [Documentation Specification](DOCUMENTATION_SPEC.md) | Quy chuẩn evidence/lifecycle/compatibility | Dùng khi sửa hoặc rà docs |
| [Documentation Status](DOCUMENTATION_STATUS.md) | Tiến độ, current coverage, review dispositions/handoff | [Final audit](DOCUMENTATION_STATUS.md#final-audit-dev-doc-08), [coverage](DOCUMENTATION_STATUS.md#repository-coverage-matrix), [review notes](DOCUMENTATION_STATUS.md#review-disposition-rev-01rev-20) |

## Tra cứu theo công việc

| Developer muốn… | Đọc trước | Sau đó kiểm |
| --- | --- | --- |
| Chạy dự án | [Quick Start](#quick-start), [entries chương 02](02-development-environment.md#4-entry-points--startup-methods) | Entrypoint/data roots, readiness, known limitations |
| Sửa camera/tracker | [Chương 05](05-camera-and-landmarks.md) | Chương 03/04/06 và camera helper/acceptance cases chương 10 |
| Sửa recognition/confirmation | [Chương 06](06-recognition-pipelines.md) | API/session chương 04, resource contracts chương 07 |
| Thay checkpoint/model | [Chương 07](07-models-and-ai-resources.md) | Preprocessing/mapping/scope, readiness chương 09 và regression chương 10 |
| Thêm từ/alias/reference | [Chương 08 §3](08-text-to-sign-and-3d.md#3-lexicon-dictionary-và-resource-selection) | Lexicon region/IDs; DTW generation chương 09 hoặc model class mapping chương 07, tùy mục tiêu |
| Sửa NLP/Robot/Avatar | [Chương 08](08-text-to-sign-and-3d.md) | API motion formats/cache chương 03/04; maintenance và visual acceptance |
| Debug lỗi | [Chương 10 §4/5](10-testing-and-diagnostics.md#4-diagnostics-và-logging-hiện-có) | Source symbol/reason/status và paths chương 03; không suy nguyên nhân từ một symptom |
| Chạy test | [Chương 10 §2/3](10-testing-and-diagnostics.md#2-existing-test-suites--inventory-chọn-lọc) | Framework, deps, fixtures và side effects của đúng subset |
| Build/release/rollback | [Chương 11](11-desktop-build-and-release.md) | BUILD-01..BUILD-10, prerequisites, resource hashes và data compatibility |

## Workspace và Git links

Git source links được chuẩn hóa từ `L/docs/developer/` bằng prefix `../../../SIGN8/SIGN_LANGUAGE/`. Layout tương đối cần giữ:

```text
workspace/
├── VSL_Connect_AI_Portable/    # L; docs/developer nằm tại đây
└── SIGN8/
    └── SIGN_LANGUAGE/         # G; đúng revision đã nêu
```

- **Có cả L/G:** mở local relative links trực tiếp; kiểm G ở đúng commit trước khi dùng classification.
- **Chỉ nhận L:** các chapter/L source links vẫn dùng được; G local links sẽ thiếu đích. Dùng [G source snapshot theo commit](https://github.com/ThanhHai151/SIGN_LANGUAGE/tree/c83ae5d41cb029fddef206959f549df7de826d81) và path sau prefix ở trên để tra source, hoặc nhận thêm source snapshot có identity từ người bàn giao.
- **Cần tìm lại G:** repo URL được ghi trong G/docs/CLOUD_DEPLOYMENT.md; pin commit `c83ae5d41cb029fddef206959f549df7de826d81`, không thay bằng main/latest. File permalink theo mẫu `<repo>/blob/<commit>/<path>`; directory dùng tree. Chưa kiểm online availability trong audit này.

Không pull/checkout/sync trong task tài liệu. Nếu quyền truy cập hoặc commit không khả dụng, giữ G-dependent conclusions đúng scope UNVERIFIED và yêu cầu source snapshot trong đợt handoff phù hợp; không đổi sang branch khác để làm link trông hợp lệ. Chính sách tại [Specification](DOCUMENTATION_SPEC.md#21-dual-source-evidence-và-compatibility).

## Mức sẵn sàng bàn giao

| Phạm vi | Kết luận |
| --- | --- |
| Documentation completion | Đủ 15 file; biên soạn, final static audit và kiểm duyệt cuối hoàn tất; Owner APPROVED ngày 2026-12-05 |
| Runtime/test acceptance | Chưa chạy App/webcam/model/suite/visual acceptance trong các task tài liệu |
| Portable rebuild | Exact frontend/launcher source và assembly recipe chưa đầy đủ |
| AI reproducibility | Historical recipe/data, signer identity và complete index inputs còn thiếu; giữ giới hạn chương 09 |

B/C/D kỹ thuật còn thiếu không chặn hoàn thành mô tả/checklist hệ thống hiện hữu. [Status](DOCUMENTATION_STATUS.md) giữ toàn bộ review history, technical debt và next actions theo phạm vi; không đánh dấu technical issue đã sửa chỉ vì docs đã làm rõ.

**Owner APPROVED — kết thúc kế hoạch Developer Documentation.** Phê duyệt tài liệu không là nghiệm thu runtime hoặc phê duyệt phát hành; không mở nhiệm vụ nghiên cứu, kiểm thử, training hoặc build.

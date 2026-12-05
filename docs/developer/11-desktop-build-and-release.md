# 11 — Desktop Build and Release

Trạng thái: **APPROVED** · Task: **DEV-DOC-07** · Đối chiếu: **2026-12-04 (Asia/Saigon)**.

Rà soát nội bộ: **DEV-DOC-08** · [coverage/review dispositions](DOCUMENTATION_STATUS.md#final-audit-dev-doc-08) · Owner APPROVED ngày **2026-12-05 (Asia/Saigon)** trong phạm vi tài liệu.

## 1. Deployment overview và giới hạn bằng chứng

**L/** là Local App `VSL_Connect_AI_Portable`, nguồn chính. **G/** là `SIGN8/SIGN_LANGUAGE`, branch main, commit `c83ae5d41cb029fddef206959f549df7de826d81`, nguồn bổ sung theo [Source Compatibility Reference](00-source-baseline.md#source-compatibility-reference). Chương này mô tả cấu trúc/commands đọc từ source và đề xuất release handoff; **không build, package, deploy, chạy launcher/App hoặc smoke test**.

| Thành phần / dạng phân phối | Hiện hữu và vai trò | Không được suy ra |
| --- | --- | --- |
| Local Portable | Launcher Windows, embedded Python, Backend/Desktop source, frontend dist, vendor/AI/resources | Không là source checkout đầy đủ hoặc reproducible packaging recipe |
| Git Web source | React source, package.json/package-lock, Vite, Backend, requirements, Dockerfile/start.sh/render.yaml | Không là exact frontend source/build provenance của L |
| Backend source | L app/backend và app/desktop; G backend cho Web | Production ASGI entry khác desktop guard/browser/instance lifecycle |
| Frontend artifacts | L app/dist; G npm build target dist | npm build không tạo launcher, embedded Python hoặc Portable ZIP |
| Embedded runtime | L app/runtime, Python DLL/ZIP/site-packages/_pth | Installed package metadata không thay dependency assembly/locking recipe |
| Desktop launcher | L VSL_Connect_AI.exe, PE x64/CLR theo baseline | Không đoán project/framework/compiler version hoặc launcher behavior hoàn chỉnh |
| AI/resources | Weights, mappings, index, references, lexicon, motions, avatar/vendor models | Có file không chứng minh inference/animation hoặc generalization đã nghiệm thu |
| User data | Calibration/profiles, learned motion, cache, diagnostics/browser state theo roots | Không trộn vào public release hoặc dùng lại user data làm acceptance fixture mặc định |

**VERIFIED — tĩnh** cho source/config/path/checksum; runtime/build success vẫn UNVERIFIED. Chủ sở hữu xác nhận Local được bàn giao qua ZIP không cung cấp source mapping chính xác cho mọi artifact. Đọc cùng [Architecture](01-architecture.md), [Environment](02-development-environment.md) và [Configuration & Storage](03-configuration-and-storage.md); không nhân bản startup/storage details.

## 2. Web build được xác định từ G

### 2.1. Prerequisites và manifests

| Source G | Contract tại revision khảo sát | Developer cần giữ |
| --- | --- | --- |
| package.json / package-lock.json | ES modules; dev/build/preview qua Vite CLI, lint qua oxlint; không có test script | Giữ manifest+lock cùng revision, dùng npm ci trong môi trường dev/build được chuẩn bị |
| Dockerfile frontend stage | `node:24-bookworm-slim`, WORKDIR /build, npm ci --no-audit --no-fund, COPY src/public/config rồi npm run build | Node 24 là image tag khai báo, không đã pin image digest/toolchain Portable |
| Lockfile engine metadata | Vite 8.3.0/plugin-react 6.1.1 yêu cầu Node ^20.19.0 hoặc>=22.12.0 theo lock; Docker chọn 24 | Kiểm engine thực tế trước build; không suy version Node đang cài trên máy từ metadata |
| vite.config.js | React plugin; dev/preview /api proxy → `127.0.0.1:8000` | Backend chạy riêng cho dev/preview; proxy không tự launch Python |
| src/services/apiBase.js | VITE_API_BASE_URL hoặc empty string, bỏ slash cuối | Frontend build-time config khác Python env; default same-origin khi production serving |
| requirements.txt | Pinned app dependencies, ví dụTorch 2.14.1, NumPy 2.5.4 | Không là standalone test/launcher/Portable-runtime assembly manifest |
| requirements-cloud.txt | Docker dùng Torch 2.12.0+cpu, NumPy 1.26.4, MediaPipe 0.10.21, FastAPI 0.136.3 và pins khác | Khác root requirements và L runtime metadata; không cài cloud set lên embedded runtime theo suy đoán |
| Python runtime image | python: 3.12-slim-bookworm +native libgl1/libglib2.0-0/libportaudio2 | Linux container dependency contract, không là Windows DLL/native package recipe |

Package metadata `university/0.0.0`, API version 1.0.0 hoặc Docker tag là những identifiers khác nhau; không dùng chúng để tự gán release version mới cho Portable.

### 2.2. Command templates — chưa chạy

**Tất cả lệnh ở chương này CHƯA THỰC THI/CHƯA KIỂM THỬ.** Chúng dành cho task dev/build/runtime riêng, cwd và shell như bảng. Placeholder phải thay bằng giá trị/path thật đã review; không tạo script/dataset giả để lấp artifact còn thiếu.

| ID / cwd / shell | Command | Expected output và giới hạn |
| --- | --- | --- |
| BUILD-01 /G /terminal có Node/npm | `npm ci --no-audit --no-fund` | Cài từ lock vào node_modules, có network/writes; không làm trong task tài liệu |
| BUILD-02 /G /terminal | `npm run build` | Vite tạo dist gồm index/assets; không build Python/launcher hoặc chứng minh LB tương đương |
| BUILD-03 /G /terminal | `npm run lint` | oxlint report; không là test suite hoặc build acceptance |
| BUILD-04 /G /terminal | `npm run dev -- --host 127.0.0.1 --port 5173` | Vite dev server, API proxy cần backend 8000 đã chạy riêng |
| BUILD-05 /G /terminal | `npm run preview -- --host 127.0.0.1` | Preview dist đã build; không là desktop launcher, API vẫn cần proxy target |
| BUILD-06 /G /Bash | `bash ./start.sh` | Backend 8000 → poll /api/health tối đa 60s → Vite 5173; script trap/cleanup khi process exit |
| BUILD-07 /G /Bash | `bash ./start.sh --production` | Cần dist/index.html; exec Uvicorn `backend.production:app` tại `127.0.0.1:8000`, 1 worker; không desktop guard/routes |
| BUILD-08 /G /Python dev terminal | `python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000` | Backend API standalone; dùng với dev frontend, không production static/desktop meta |
| BUILD-09 /G /Docker terminal | `docker build -t "<REVIEWED_IMAGE_TAG>" .` | Linux Web image theo Dockerfile, có dependency/model downloads trong build; không Portable package |
| BUILD-10 /G /Docker terminal | `docker run --rm -p 127.0.0.1:7860:7860 "<REVIEWED_IMAGE_TAG>"` | Chạy image đã review; API/static cùng cổng 7860, không Windows launcher |

start.sh cần Bash, curl, Node và Python chọn qua VSL_PYTHON/venv/python3. `npm start` trỏ ./start.sh; không mặc định coi Bash script chạy trực tiếp trong Windows PowerShell. Dùng đúng shell hoặc các entries đã mô tả, không trộn syntax hai shell.

Expected output ở bảng là output **theo config/source**, không là build success đã quan sát. Các lệnh tests/model evaluation nằm chương 10/09 và có authorization/prerequisites riêng.

### 2.3. Backend/static serving và Docker contents

Backend Python hiện chạy source qua ASGI; không tìm thấy recipe compile/freeze Backend thành Windows binary trong phạm vi build configs khảo sát.

G production.py mount `G/dist`; L production.py mount `L/app/dist`, theo __file__ paths tương ứng. Static mount “/” sau API routes; desktop entry có thể remount frontend nhưng vẫn import production/default mount trước. VSL_FRONTEND_DIR không tự sửa được một failed import/default mount.

Dockerfile stage 2 COPY backend và frontend dist; chạy user 1000: 1000, PORT default 7860, host 0.0.0.0, 1 worker, no access log, VSL_PREFETCH0 và reference seed dir. Build còn tải Pose Lite .tflite với SHA-256 check trong Dockerfile; đó là network build step chưa chạy, không chứng minh resource giống mọi MediaPipe task model trong L.

.dockerignore dùng allowlist selective cho Backend/data/models và loại backend/tests/; không suy mọi test file ở paths khác cũng bị loại, đặc biệt src/ được copy riêng. Không giả định mọi checkpoint/archives/user files trên G sẽ vào image: reconstructed best/last khác default và không được tự coi đã đóng gói chỉ vì có ở checkout. Release content phải được đối chiếu với COPY/ignore rules và manifest outputs.

render.yaml khai báo Docker service, branch main, free plan, Singapore, healthCheckPath=/healthz, autoDeployTrigger=commit. Đây là **configuration trong repo**, không xác nhận Dashboard/deployment Render hiện tại. Không deploy hoặc truy cập service trong task. keep-alive workflow ping health không là regression gate; index workflows tạo resources, không build launcher.

## 3. Desktop runtime và launcher

### 3.1. Phần đã biết từ Python source

L `app/desktop/server_entry.py.main()`:

- Đặt app import path và UTF-8 stdio; chọn host 127.0.0.1, port từ VSL_PORT hoặc 18765; workers 1.
- Đặt desktop/production flags và thread defaults trước import Backend; prefetch default 0, seed reference dir nếu có.
- Dùng VSL_DATA_DIR khi được cung cấp, không tự chọn user_data hoặc LocalAppData trong Python main; config trước import vì nhiều helpers chụp env sớm.
- Import backend.production, cài Host/Origin/Referer loopback guard, desktop meta/shutdown routes rồi remount static frontend nếu cần.
- Chạy Uvicorn log_level=warning/access_log=false. main không tự mở browser.

GET desktop/meta trả nonsecret pid/port/readiness/root metadata và conditional token fields; POST shutdown cần matching instance header, đặt server.should_exit sau delay. Không coi response stopping=true là bằng chứng OS process/browser đã thoát. Không đưa token vào release checklist/report hoặc sample command.

VSL_PREFETCH0 chỉ bỏ video prefetch theo nhánh; DTW index warm ở startup khác. /healthz ready dựa SSTCN has_weights, index count có thể chưa warm; không coi health là toàn bộ desktop acceptance.

### 3.2. Phần chỉ có executable / lịch sử hướng dẫn

`VSL_Connect_AI.exe` tồn tại 28160 bytes; baseline xác định PE x64 có CLR metadata và strings liên quan embedded Python/browser App Mode. **Chưa có launcher source/project/build recipe** để khẳng định target framework/compiler, port allocation, instance reuse, read-only data fallback hoặc browser-close cleanup đầy đủ.

HUONG_DAN_SU_DUNG.txt mô tả mở browser và root user_data/LocalAppData fallback. Giữ đó là **hướng dẫn đi kèm package**, không chuyển thành Python-source guarantee hoặc runtime measurement. Claims startup 4–8s/offline coverage cần acceptance theo thiết bị/tính năng; missing video/learning/Speech Recognition có thể cần network.

Ví dụ tách Backend khỏi launcher, trong **PowerShell ở L root của bản sao dev**, chỉ chạy khi có task runtime riêng:

```powershell
$env:VSL_PORT = '18765'
$env:VSL_DATA_DIR = '<ABSOLUTE_ISOLATED_TEST_DATA_DIR>'
& .\app\runtime\python.exe -B -m desktop.server_entry
```

Command này dựa _pth và desktop entry hiện hữu, **không mở browser tự động và không tái hiện toàn launcher lifecycle**. Không đặt VSL_INSTANCE_TOKEN thật trong tài liệu. Khi ghi acceptance, kiểm đúng port/instance qua metadata đã loại token, không dừng process khác chỉ vì trùng port.

## 4. Portable packaging hiện hành

| Thành phần đóng gói | Source/artifact / vị trí L | Vai trò/dependencies | Cần bảo toàn khi release |
| --- | --- | --- | --- |
| Launcher | Artifact `VSL_Connect_AI.exe` ở root | Entry người dùng, phụ thuộc Windows/browser/runtime lifecycle chưa đầy source | Binary identity và toolchain/source gap; không thay bằng Web build |
| Embedded Python | Runtime `app/runtime/`, python.exe, DLL/ZIP, _pth, site-packages | Interpreter/native deps/module search path; baseline ghi Python 3.12.10, CPU Torch metadata | DLL/PYD/runtime layout, _pth và license notices; không coi pip freeze là đủ assembly recipe |
| Backend/Desktop | Source `app/backend/`, `app/desktop/` | API, recognizer, storage, NLP, motion và desktop guards | Giữ runtime helper modules kể cả một số nằm training/; không bỏ cả thư mục chỉ vì tên “training” |
| Frontend | Artifact `app/dist/index.html`, assets, vendor | React UI, WebGL, MediaPipe/browser modules, same-origin serving | Bundle/CSS/vendor paths và mapping source revision; không tự ghép G dist với L mà chưa acceptance |
| Avatar/media dependencies | `app/dist/models/avatar.glb`, vendor task/WASM assets | Renderer/landmark dependencies; video mẫu có thể fetch theo nhu cầu | Asset paths/model identities/rig contract; source tồn tại không chứng minh animation |
| AI resources | `app/backend/models/*.pt`, weights và data/qipedc_reference | Classifiers, DTW schema/reference inputs | Weights+mappings+preprocessing+index feature schema đồng bộ; không lẫn candidates với default |
| Dictionary/motion | `app/backend/data/` JSON, motions, source metadata, letter clips | NLP, dictionary, Robot resources và quality policy | IDs/region/clip/69D format và cache/version compatibility |
| Documentation/notices | HUONG_DAN_SU_DUNG.txt, THIRD_PARTY_LICENSES.txt, docs/developer | Operations/handoff/provenance boundaries | Release contents, license notices và review status; không tự sửa APPROVED |
| User-generated data | Roots từ VSL_DATA_DIR/fallbacks và browser storage | Profiles/calibration/cache/logs/learned motions/session state | Preserve separately; không chép dữ liệu cá nhân vào public package hoặc ghi đè bằng defaults |

Windows 64-bit package không xác định minimum Windows version, driver/camera support hoặc test matrix đã nghiệm thu. Không tạo assembly script giả định; đây là inventory/handoff contract.

### 4.1. Những phần còn thiếu để tái dựng Portable

| Thiếu/chưa xác minh | Ảnh hưởng thực tế |
| --- | --- |
| Exact frontend source/patch/build inputs khớp LB | G source giúp định vị behavior, nhưng buildG không tự tái tạo artifact L |
| Launcher source/project/toolchain/build config | Không rebuild hoặc giải thích đầy đủ browser/process/data fallback từ Python source |
| Embedded runtime acquisition/assembly recipe và native binary identities | Root/cloud requirements không tái tạo Windows embedded distribution tự động |
| Portable assembly/release scripts, source-to-ZIP mapping và release identity được Owner xác nhận | Không cam kết deterministic package/release provenance |
| Complete AI rebuild inputs/old dirty source recipe | Giới hạn train/index reproduction, không chặn đóng gói lại nguyên resources đã được phép phân phối và định danh; khả năng đóng gói vẫn phải được nghiệm thu riêng |
| Executed Desktop/browser/resource acceptance | Không thể công bố launcher shutdown, offline coverage hoặc compatibility chỉ từ docs |

Thiếu recipe không chặn hoàn thành tài liệu mô tả package hiện hữu (REV-14). Nó chặn lời hứa rebuild/reproduce chính xác; Owner đã nghiệm thu tài liệu ngày 2026-12-05; runtime/release acceptance không thuộc xác nhận này.

## 5. Release identification, smoke test và rollback — đề xuất

Phần này là **quy trình đề xuất cho developer tiếp quản**, không phải release pipeline đã có/chạy thành công. Không đặt version mới hoặc phát hành artifact trong DEV-DOC-07.

### 5.1. Identity và release contents

Một release record được review nên ghi: Owner-approved release ID, date/source revision, G commit và scope compatibility, exact Portable source provenance còn unknown nếu chưa phục hồi, build inputs/tool versions/config names, resource hashes, package file manifest/ZIP hash, validation scope/results và known limitations. Không dùng tên thư mục hoặc package 0.0.0 làm release identity duy nhất.

Các fingerprints baseline hiện có để đối chiếu **không phải release manifest hoàn chỉnh**:

| Resource L | SHA-256 |
| --- | --- |
| `VSL_Connect_AI.exe` | `0f4d75d60524aff88faf4ff2840009fc1b5caf2938baa31fe5594d83eceaa6cf` |
| `app/dist/assets/index-Dm3ci2eu.js` | `b971ccf77e2b01860fdb71e53306e074f126d352525f7e402d3b8f16d5c6b2d3` |
| Default `app/backend/models/weights/sign_sstcn_attention_model.pth` | `2a8ddcc4d06c4f23aa7910caf77371848034dcdf8f4749d134c5894764cf9697` |
| `app/backend/data/qipedc_reference/live_index.npz` | `c85ad330d3ecf5350d9b9ac888539bfc0b2cb474821e1b22b0f26cf9b40d3d89` |

Static/MLP/MediaPipe resources tại chương 07; avatar identity và motion contracts tại chương 08. Khi release đổi resource, record mới phải nói rõ thay đổi, không ghi đè lịch sử baseline.

### 5.2. Pre-release checklist

- Review intended target: Web image hayWindows Portable; định danh source/artifact set vành ững phần UNVERIFIED.
- Kiểm package contents, entry/import/static paths, native deps, vendor/GLB/dictionary/motion và default weights/index đã chọn; candidate chỉ vào release khi được chấp nhận rõ.
- Kiểm config compatibility: relative paths/cwd, VSL_DATA_DIR trước import, reference precedence, class order/preprocessing, index/personal schema và browser origin/storage.
- Giữ data backup riêng và phương án migration/rollback; không overwrite profiles/calibration/learned motions hoặc include logs trong public package.
- Chọn tests/acceptance theo change scope ở chương 10; ghi PASS/FAIL/SKIPPED/NOT RUN, evidence và điều kiện chưa hỗ trợ. Không mặc định mọi Python test đều không train.
- Thu kết quả build/package/smoke thật trong task được giao; chưa có kết quả thì giữ NOT RUN/UNVERIFIED. Owner review release contents/limitations trước phát hành.

### 5.3. Desktop smoke checklist — chưa thực hiện

| Case | Input/precondition | Acceptance cần quan sát |
| --- | --- | --- |
| Startup/static/readiness | Approved test copy, known port, writable isolated data root | Launcher/Python process behavior được ghi; frontend/API trả đúng asset/routes; health/metadata khớp instance/resources |
| Camera/recognition | Known camera/browser, test inputs cho letters/digits/words | Permission/tracker/gates/confirmation/scope đúng; caption/TTS không chốt từ error/reject; không công bố accuracy chỉ từ vài samples |
| Text/dictionary/3D | Known phrase/unknown/marked text và từng renderer | Lookup/spelling, motion/pose/video fallback theo điều kiện; GLB load, step transitions và controls kiểm riêng |
| Network boundaries | Cached/local assets và missing online resource cases được giao | UI nhận diện offline/missing dependency; không tự coi mọi feature là 100% offline |
| Close/reopen | Instance do test mở, không process khác | Thực tế server/browser shutdown/reopen được ghi; không còn orphan process do test và data còn nguyên theo policy |
| Data preservation/rollback | Backup test data, compatible previous artifact set | Profiles/motions/calibration format đúng version; restore không trộn feature/index semantics giữa releases |

Mô tả case network/close không phải fault-injection hoặc security campaign đã thực hiện. Theo task riêng mới xác định cách tạo điều kiện và pass criteria cụ thể cho thiết bị/môi trường.

### 5.4. Backup và rollback đề xuất

Trước thay package, đóng instance đúng quy trình được xác minh; giữ previous package+checksums/config record và backup dữ liệu đã được phép. Xác định actual data root từ config/metadata đã loại token; không chỉ đoán user_data nằm cạnh exe. Browser storage theo origin/tab là state khác với files trên disk.

Phục hồi previous package nguyên bộ hoặc approved resource set đồng bộ; kiểm overrides trước restart. Nếu đã migration personal features/mapping, rollback cả representation/code/index tương ứng theo chương 09, không trộn same-shape semantics. Không delete hoặc ghi đè userdata để “reset”; clear sentence/session không xóa calibration/cache/motions.

Sau rollback, đối chiếu identity/readiness và smoke theo scope; ghi kết quả thật. Không khẳng định rollback thành công chỉ vì file đã copy hoặc health trả 200.

## 6. Handoff requirements

| Tài nguyên cần bàn giao | Hiện có | Thiếu/ảnh hưởng và next action thuộc task riêng |
| --- | --- | --- |
| Source code/revision | L Backend/Desktop; G Web source tại commit nêu trên | Cần exact L frontend/launcher provenance; giữ hai nguồn riêng, không sync để ép khớp |
| Developer Documentation | Đủ README/spec/status và các chương 00..11; final audit DEV-DOC-08 hoàn tất | Owner APPROVED ngày 2026-12-05 sau kiểm duyệt cuối của ChatGPT; chỉ trong phạm vi tài liệu |
| Dependency/build manifests | G package+lock, requirements, Web build configs; L runtime metadata | Chưa complete Windows runtime/launcher/assembly recipe |
| Model weights/mappings | Default và candidate identities chương 07 | Không đổi default âm thầm; document class/prep/load policy và evaluation identity |
| Reference index/resources | Bundled compatible index, seed references, dictionary, motions | Complete rebuild inputs không đầy đủ; giữ schema/provenance và limitation |
| Required assets | L vendor models/WASM, GLB, frontend assets | Kiểm identity trước khi thay asset từ nguồn khác; kiểm release content/paths riêng |
| Launcher/build source | Executable và Python desktop entry | Project/source/toolchain chưa có; chưa reproducible Portable build |
| Release identity/config | Known artifact hashes, source commit bổ sung, env names/defaults | Owner xác nhận release ID/source-to-package mapping; không bàn giao secrets/real tokens |
| User data và compatibility | Có format/path/lifecycle documentation | Chỉ bàn giao/migrate data khi được phép; không mở dữ liệu cá nhân trong task này |
| Verification record | Static documentation checks và historical reports phân biệt rõ | Runtime/build/test execution, acceptance và release approval cần task riêng |

Git links dùng [workspace layout hoặc pinned-revision fallback](README.md#workspace-và-git-links) (REV-10). Blockers B03/B07/B08/B10 tại Status giới hạn AI reconstruction/generalization. Final audit đã phân loại review notes; technical debt và runtime acceptance chưa được xử lý bằng thay đổi source.

## 7. Evidence references

| ID | Source reference | Scope |
| --- | --- | --- |
| R01 | [G/package.json](../../../SIGN8/SIGN_LANGUAGE/package.json), [package-lock.json](../../../SIGN8/SIGN_LANGUAGE/package-lock.json), [vite.config.js](../../../SIGN8/SIGN_LANGUAGE/vite.config.js), [apiBase.js](../../../SIGN8/SIGN_LANGUAGE/src/services/apiBase.js) | Frontend commands, engine/dependency metadata, API build config |
| R02 | [G/start.sh](../../../SIGN8/SIGN_LANGUAGE/start.sh), [Dockerfile](../../../SIGN8/SIGN_LANGUAGE/Dockerfile), [requirements.txt](../../../SIGN8/SIGN_LANGUAGE/requirements.txt), [requirements-cloud.txt](../../../SIGN8/SIGN_LANGUAGE/requirements-cloud.txt), [.dockerignore](../../../SIGN8/SIGN_LANGUAGE/.dockerignore) | Web development/production build/runtime instructions và selective contents; không execute |
| R03 | [G/render.yaml](../../../SIGN8/SIGN_LANGUAGE/render.yaml), [keep-alive workflow](../../../SIGN8/SIGN_LANGUAGE/.github/workflows/keep-alive.yml) | Repo configuration, không xác nhận live hosting hoặc test gate |
| R04 | [L/desktop entry](../../app/desktop/server_entry.py), [production.py](../../app/backend/production.py), [app.py](../../app/backend/app.py), [python312._pth](../../app/runtime/python312._pth) | main, desktop guards/meta/shutdown, healthz, static mount và import paths |
| R05 | [Launcher](../../VSL_Connect_AI.exe), [user guide](../../HUONG_DAN_SU_DUNG.txt), [notices](../../THIRD_PARTY_LICENSES.txt), [baseline](00-source-baseline.md) | PE/checksum và historical package instructions; source/toolchain gap |
| R06 | [Testing & Diagnostics](10-testing-and-diagnostics.md), [Models](07-models-and-ai-resources.md), [Text-to-Sign/3D](08-text-to-sign-and-3d.md), [data/reproduction](09-data-preparation-and-training.md), [status](DOCUMENTATION_STATUS.md) | Acceptance, resource/version contracts, review notes và blockers |

Các command/checklists là hướng dẫn tiếp quản có phạm vi, chưa phải completed build/release. Bộ tài liệu đã qua final audit DEV-DOC-08 và kiểm duyệt cuối của ChatGPT; Owner APPROVED ngày 2026-12-05. Kết thúc kế hoạch Developer Documentation.

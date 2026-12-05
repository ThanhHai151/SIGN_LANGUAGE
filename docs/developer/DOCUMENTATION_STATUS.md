# Documentation Status

Cập nhật: **2026-12-05 (Asia/Saigon)** · Giai đoạn: **Owner Final Approval — kết thúc kế hoạch** · **APPROVED**.

## Owner Final Approval — 2026-12-05

Project Owner xác nhận nghiệm thu bộ Developer Documentation sau DEV-DOC-08 và kiểm duyệt cuối của ChatGPT. **Owner APPROVED ngày 2026-12-05 (Asia/Saigon)** cho toàn bộ 15 file: README, Specification, Status và các chương 00..11, cùng các kết quả khảo sát/review đã được tổng hợp trong bộ tài liệu.

Phê duyệt này chỉ áp dụng cho tài liệu, không chuyển runtime UNVERIFIED/NOT RUN thành VERIFIED/PASS và không là phê duyệt phát hành. Giữ nguyên Known Limitations, technical debt, review dispositions và các giới hạn rebuild/AI reproducibility. Các ghi nhận IN_REVIEW/chưa Owner APPROVED ở nhật ký và review trước ngày này là lịch sử, không phải trạng thái hiện hành.

**Kết thúc kế hoạch Developer Documentation.** Không mở thêm nhiệm vụ nghiên cứu, kiểm thử, training hoặc build.

## Quy ước tiến độ và review

| Status | Ý nghĩa |
| --- | --- |
| NOT_STARTED | Chưa bắt đầu biên soạn |
| IN_PROGRESS | Đang biên soạn hoặc xác minh |
| DRAFT | Đã có bản nháp, chưa đưa review |
| IN_REVIEW | Đã bàn giao, đang chờ review/phê duyệt còn thiếu |
| REVISION_REQUIRED | Có yêu cầu chỉnh sửa sau review |
| APPROVED | Project Owner đã phê duyệt rõ ràng |

DEV-DOC-00 đã hoàn thành khảo sát trong hội thoại. Theo yêu cầu DEV-DOC-01 của Project Owner, ChatGPT đã đánh giá báo cáo đủ điều kiện chuyển giai đoạn. Chưa ghi nhận phê duyệt chính thức của Owner cho tài liệu, vì vậy không dùng APPROVED. DEV-DOC-01 được bàn giao ở IN_REVIEW sau khi viết và kiểm tra tài liệu; trạng thái này không có nghĩa đã chạy App hoặc kiểm thử runtime.

Theo yêu cầu giao DEV-DOC-02, ChatGPT đã **trực tiếp đọc và kiểm duyệt nội dung cả bốn file DEV-DOC-01**, đánh giá đủ điều kiện chuyển giai đoạn. Chưa có xác nhận phê duyệt chính thức của Owner. Giữ DEV-DOC-01 ở IN_REVIEW và bàn giao DEV-DOC-02 ở IN_REVIEW; review kỹ thuật không tự chuyển thành APPROVED.

DEV-DOC-03 được thực hiện theo yêu cầu giao task riêng. Không suy ra DEV-DOC-02 đã được review hoặc Owner phê duyệt chỉ từ việc chuyển task. DEV-DOC-03 được bàn giao IN_REVIEW, không tự APPROVED và không bắt đầu DEV-DOC-04.

**Bổ sung theo yêu cầu DEV-DOC-04:** ChatGPT đã review các chương DEV-DOC-01/02/03 và báo cáo DEV-DOC-03.5, đánh giá đủ điều kiện tiếp tục. DEV-DOC-03.5 hoàn tất khảo sát, review ở mức báo cáo trong hội thoại; bằng chứng bền vững được lưu tại [Source Compatibility Reference](00-source-baseline.md#source-compatibility-reference). Đây là thông tin review được giao, không tự là Project Owner APPROVED. DEV-DOC-04 bàn giao IN_REVIEW; giữ nguyên lịch sử các giai đoạn trên.

Các tên file tương lai dùng code span, không tạo liên kết tới file chưa tồn tại. `Files` là đường dẫn dưới `docs/developer/`, trừ khi có ghi chú khác.

**Tiếp nhận DEV-DOC-05:** theo yêu cầu giao task, ChatGPT đã trực tiếp đọc sáu file bàn giao DEV-DOC-04, kiểm feature indices, JSON syntax, bảng Markdown và tính lại ví dụ DP chương 06; đánh giá đủ điều kiện chuyển bước. Đây là review kỹ thuật được người dùng cung cấp, không là Owner APPROVED hoặc xác minh source/runtime độc lập. DEV-DOC-05 bàn giao IN_REVIEW, dừng trước DEV-DOC-06.

**Tiếp nhận DEV-DOC-06:** theo yêu cầu giao task, ChatGPT đã trực tiếp kiểm duyệt ba file bàn giao DEV-DOC-05, đánh giá đủ điều kiện chuyển bước. Đây là review kỹ thuật được cung cấp trong yêu cầu, chưa là Owner APPROVED hoặc runtime verification. DEV-DOC-06 bàn giao IN_REVIEW, dừng trước DEV-DOC-07.

**Tiếp nhận DEV-DOC-07:** theo yêu cầu giao task, ChatGPT đã trực tiếp kiểm duyệt chương 08 và đánh giá đủ điều kiện chuyển bước. Giữ DEV-DOC-06/07 ở IN_REVIEW, chưa Owner APPROVED. DEV-DOC-07 chỉ biên soạn testing/diagnostics/build/release documentation; không thực hiện runtime tests, security/fault testing, build hoặc deploy.

**Tiếp nhận DEV-DOC-08:** theo yêu cầu người dùng, ChatGPT đã trực tiếp kiểm duyệt hai chương 10/11 của DEV-DOC-07 và đánh giá đủ điều kiện final audit. Codex đã đọc và rà soát nội bộ 15/15 file trước chỉnh sửa; review/Owner approval cho bản final vẫn pending. Các mốc “dừng trước DEV-DOC…” trong nhật ký và bảng evidence theo giai đoạn là lịch sử, không thay tiến độ hiện hành dưới đây.

## Final audit DEV-DOC-08

Bộ Developer Documentation **đã hoàn thành biên soạn và final audit tĩnh**, đã được Owner APPROVED ngày 2026-12-05 sau kiểm duyệt cuối của ChatGPT. Đủ 15 file hiện hữu: README, Specification, Status và 12 chương 00..11; không tạo chương/file quản lý mới.

| Phạm vi bàn giao | Trạng thái tại final audit | Ý nghĩa và giới hạn |
| --- | --- | --- |
| A. Documentation completion | Hoàn tất biên soạn, final audit và kiểm duyệt cuối; APPROVED | Owner xác nhận nghiệm thu bộ Developer Documentation ngày 2026-12-05 |
| B. Application runtime verification | NOT RUN/UNVERIFIED trong các task tài liệu | Không chạy App/webcam/inference/test suite/security/fault/visual acceptance |
| C. Portable rebuild readiness | Chưa đầy đủ | Exact frontend provenance, launcher source/project và Windows runtime/assembly recipe còn thiếu; Web build configs không thay Portable |
| D. AI training/index reproducibility | Có source/artifact evidence nhưng inputs/provenance chưa đủ | Historical recipe/data, signer independence, complete index inputs và archived dirty source recovery còn hạn chế |

B/C/D không là điều kiện để hoàn thành A, không được biến final audit thành task nghiên cứu/rebuild/runtime campaign. Owner đã APPROVED trong phạm vi tài liệu; các kết luận runtime/rebuild/reproducibility vẫn giữ nguyên. [README](README.md) là điểm bắt đầu, [chương10](10-testing-and-diagnostics.md) giữ backlog test cases, [chương11](11-desktop-build-and-release.md) giữ handoff/resource/rollback requirements.

## Repository coverage matrix

Phạm vi bounded inventory: 34 L Python files (32 Backend +2 Desktop), root launcher/frontend artifacts và các resource/config contracts liên quan; G chỉ bổ sung source thiếu theo compatibility. Đọc AST/imports kể cả `from backend.models/vision import module`, routes và named callers, không coi import graph là đo runtime coverage. Không đi sâu runtime libraries/site-packages/node_modules/cache/user data hoặc phân tích lại weights/dataset/math.

`Covered — static` là đủ mô tả để định vị/tiếp quản trong scope source hiện hữu; `Scoped frontend` giữ BEHAVIOR_MATCHED/PARTIALLY_MATCHED giới hạn; `Unknown App caller` không là ACTIVE; không công bố 100% behavioral/test coverage.

| Component | Source | Caller/Role | Documentation Chapter | Coverage Status | Action |
| --- | --- | --- | --- | --- | --- |
| Entrypoints/Desktop/launcher | L server_entry, production, app; root exe | Desktop main → production → App; binary launch/browser lifecycle INFERRED | 00/01/02/03/11 | Covered — static; launcher source UNVERIFIED | Giữ provenance/runtime gaps, không tạo build recipe giả |
| API/request/response boundary | L app.py, desktop routes, production.healthz | 42 App routes +healthz GET/HEAD +2 desktop routes; 45 declarations/46 method-path pairs | 04/10/11 | Covered — static | Schema/HTTP/runtime acceptance chưa chạy |
| Session/epoch/tokens/confirmation | L recognizer SessionStore, _SessionLease, API; LB selected branches | Per-client temporal state, clear, votes/events/frontend commit | 01/03/04/06/10 | Covered — static | Cases CLEAR-ACK/SESSION-EPOCH deferred, không gọi race-free |
| Camera/tracker/frame scheduling | LB; G CameraSignRecognizer, fastVisionTracker, stabilizer | Capture → observed/model/draw landmarks, windows/timestamps/HTTP | 05/06/10 | Scoped frontend | Giữ URL/delegate/cadence và timing limits |
| Geometry/static feature/FSM/digits | L feature_extractor, alphabet_classifier, digit_classifier, digit_10_detector, diacritic_state_machine, recognizer | Active letters/digits và compatibility arbitration | 06/07/10 | Covered — static | Không gán digit_aggregator cho active digits path |
| SSTCN loader/architecture/mapping | L sstcn_model, skeleton_norm, sstcn_data, vsl_102_dictionary | Conditional sequence model; historical default và candidate contracts | 06/07/09 | Covered — static | Không re-load/re-evaluate; giữ dynamic scope/historical provenance limits |
| Static head/MLP 84 | L alphabet_static_head, sign_model và weights | Gated letters fallback/general legacy ensemble | 06/07 | Covered — static | Phân biệt model score/acceptance/accuracy |
| Standalone FingerspellingSequence | L models/fingerspelling_sequence.py | 24-sample/72-channel utility/model source; không tìm thấy App caller | 01/07 | Gap closed in docs; Unknown App caller | Không gán active, không nghiên cứu/train/load model |
| Standalone sequential digit aggregator | L vision/digit_aggregator.py; G utility tests | Hold/timeout/provisional/committed utility; không có App import/caller trong L | 01/06/07/10 | Lifecycle reconciled — UNKNOWN | Test existence không chứng minh production reachability |
| DTW/live scope/practice | L qipedc_live, qipedc_practice, word_scope | Template variants, 24 samples/28D mỗi tay, gates, eligibility/reference comparison | 03/05/06/07/09 | Covered — static | Giữ schema/provenance/rebuild input limits |
| Calibration/personal references | L App calibration, personal_words | Profile/session samples và feature exemplars; không cập nhật model weights | 03/04/06/07/09/10 | Covered — static | Personal no-schema/version migration còn technical debt |
| NLP/lexicon/dictionaries | L text_to_vsl, lexicon, vsl_dictionary và JSON; G builder | Text lookup/compound/spelling, resource selection và mapping links | 03/04/07/08 | Covered — static | Không claim semantic/grammar translation tổng quát |
| Motion/retarget/rotation/description | L motion_format, motion_learn, rotation; training retarget/describe/ingest | Raw landmarks → packed 69D → API keyframes; optional runtime utilities | 01/03/04/08/11 | Covered — static | Giữ runtime helper dependencies; formats không hoán đổi |
| Robot/Mixamo/GLB | LB; G renderer/adapter/handPoses; L GLB | Procedural Robot vs bone-target Avatar, timing/fallback/cleanup | 08/10/11 | Scoped frontend | REV-15 diagram clarified; visual correctness UNVERIFIED |
| Media/network/cache | L video_cache; LB/G api/SmoothVideo | API/ingest/practice/live callers qua package aliases; cache/source fallback | 03/04/08/10 | Covered — static | Giữ network/SSL/proxy/redaction issues Deferred |
| Pilot/WordDebugger/camera diagnostics | L logger/debugger/API; LB selected export/route markers; G HUD/hooks | Optional logging/accounting/export, khác recognition success | 03/04/05/10 | Covered — static; UI scope bounded | Không đọc logs; Pilot UI exposure/actual accounting chưa runtime-test |
| G data/train/eval/index utilities | G training/manifests/reports; L runtime helpers 4 files | Source bổ sung recipe/readiness, evidence archived | 07/09/10 | Covered — static/GIT_ONLY | Không mở nghiên cứu, không tính lại dataset/DP hoặc chạy heavy tests |
| Existing tests/diagnostics guide | G 52 Backend +6 JS files; L diagnostics | Regression sources vs proposed manual/runtime acceptance | 10 | Covered — inventory/commands | Mọi suite execution NOT RUN |
| Web build vs Portable packaging | G manifests/lock/Docker/start/render; L runtime/exe/dist | G Web build/static serving; L package inventory | 02/11 | Covered — static; exact Portable rebuild UNVERIFIED | BUILD IDs tách blocker IDs; không build/deploy |
| Runtime/vendor/resources/package marker | L runtime metadata, _pth, vendor, weights/index/JSON; desktop/__init__.py | Dependencies/resource contracts; empty __init__ chỉ package marker | 00/02/03/07/11 | Covered — bounded inventory | Không quét runtime libraries, user data hoặc gán unused files là active |

## Review disposition REV-01..REV-20

Đây là kết luận review hiện hành. **Resolved in documentation** chỉ là sửa/làm rõ docs; **Deferred technical issue** là code/runtime/migration/test work chưa thực hiện; **Unverified** là chưa đủ execution/availability evidence. Các bảng giai đoạn phía sau được giữ làm lịch sử, bằng chứng và yêu cầu ban đầu.

| Note | Disposition | Evidence / next action theo phạm vi |
| --- | --- | --- |
| REV-01 | Resolved in documentation; HTTP runtime Unverified | 02/04 phân biệt offline Pydantic declaration validation từ DEV-DOC-03 với App/HTTP test; không import App để đóng note |
| REV-02 | Resolved in documentation; Deferred technical issue | 01/04/06 ghi lease/epoch theo branch, DTW/gate early returns; 10 giữ SESSION-EPOCH case |
| REV-03 | Resolved in documentation; Deferred technical issue | 04/10 nêu clear max(previous+1, requested) không idempotent; duplicate/retry acknowledgement NOT RUN |
| REV-04 | Resolved in documentation; runtime Unverified | 04/10 ghi in-flight/future/null epoch và failed-clear ack; không tuyên bố đã fix race |
| REV-05 | Resolved in documentation; Deferred technical issue | 03/10 ghi SSL fallback/proxy exposure/owner-redaction scope; security/fault testing không chạy |
| REV-06 | Resolved in documentation — static structure; render Unverified | 21 Mermaid blocks kiểm nodes/edges/fences/branches và nội dung; không có renderer sẵn tại vị trí đã kiểm, không cài dependency |
| REV-07 | Resolved in documentation | 00/01/02/04/06/09 và README dẫn chiếu các chương đã có; chronology ở Status giữ nguyên |
| REV-08 | Resolved in documentation; Deferred technical issue | 04/06/10 ghi expected_sign legacy digits 1/2/6 exception; LEGACY-EXPECTED chưa thực thi |
| REV-09 | Resolved in documentation; Deferred technical issue | 06/07/09/10 ghi personal NPZ không version gate/same-shape mismatch; migration policy là đề xuất, chưa sửa format |
| REV-10 | Resolved in documentation; online availability Unverified | README/Spec thống nhất relative prefix, L/G layout, L-only pinned commit/source snapshot fallback; không fetch/checkout |
| REV-11 | Resolved in documentation; runtime tests Deferred | 04/06/07/10 tách no-check true khỏi indexed corroboration; CORROBORATION-NO-CHECK vẫn NOT RUN |
| REV-12 | Resolved in documentation | 01/06/07 thống nhất digit_aggregator App lifecycle UNKNOWN; AST/rg không thấy production caller, không gán ACTIVE từ unit tests |
| REV-13 | Resolved in documentation | 09 giữ existing evidence/readiness, không mở training research hoặc chạy lại dataset/math audit; fingerspelling model chỉ bổ sung bounded inventory |
| REV-14 | Resolved in documentation | A/B/C/D readiness matrix tách docs completion, runtime, Portable rebuild và AI reproducibility; không lấy B/C/D trì hoãn hoàn tất A |
| REV-15 | Resolved in documentation; implementation unchanged | 01/08 diagrams ghi usable keyframes vs per-step pose/REST; temp spelling cần predicate, fetch fail không tự spelling; 10 giữ future case |
| REV-16 | Resolved in documentation | 04/08/10/11 tách raw 9+21+21 landmarks, packed 69D và API named keyframes; Robot seconds khác Mixamo normalized progress |
| REV-17 | Resolved in documentation | 15 files được chuẩn hóa prose/khoảng trắng/đơn vị/format; code/hash/JSON/math contracts được giữ |
| REV-18 | Resolved in documentation | Chương 11 dùng BUILD-01..BUILD-10; B01..B11 ở Status vẫn là blockers; command text không đổi |
| REV-19 | Resolved in documentation | README có overview, Quick Start, môi trường, Portable documented launch và task navigation tới đúng commands/prerequisites |
| REV-20 | Resolved in documentation | README phân lớp main/deep reading; chapter entry links và cross-references dẫn đến math/training/evidence sections; không xóa nội dung có giá trị |

## Final validation và integrity

Kết quả kiểm chứng DEV-DOC-08 ngày **2026-12-04 (Asia/Saigon)**: không còn lỗi trong các phép kiểm tĩnh dưới đây. Đây là documentation validation, không phải application test suite hoặc runtime acceptance.

| Phép kiểm | Kết quả và giới hạn |
| --- | --- |
| Inventory/review | Đọc đủ 15 file trước sửa; đủ 12 chương 00..11 + README/Spec/Status, không tạo file mới trong bộ tài liệu; tại thời điểm final audit cả 15 giữ IN_REVIEW; Owner APPROVED ngày 2026-12-05 |
| Coverage/dispositions | 34 L Python files được đối chiếu AST/imports/callers/routes; 20 nhóm coverage, đủ REV-01..20 có disposition/evidence/next action; không suy thành behavioral/test coverage |
| Markdown | 261 headings, 153 tables, 44 fenced blocks; kiểm hierarchy, số cột, đóng/mở fence và relative paths; không còn machine-specific absolute paths |
| Links/anchors | 521 lượt internal links kiểm target/anchor trong layout hiện hữu; gồm 102 G links dùng cùng relative prefix. Một external pinned-commit URL chỉ kiểm provenance/định dạng, chưa xác minh online availability |
| JSON/examples | 11 JSON blocks parse được; các non-Mermaid code fences ngoài README không đổi so snapshot trước task. Ví dụ là source-derived, không là HTTP/inference results |
| Mermaid | 21 blocks: 17 flowcharts, 4 sequence diagrams; kiểm declarations, 197 flow edges, 50 sequence messages, participants/branch delimiters và nội dung các nhánh. Chỉ sửa hai sơ đồ tại chương 01/08 cho fallback. Chưa render: không tìm thấy renderer trong PATH/các package paths đã kiểm; không cài dependencies |
| Command IDs/contracts | Chương 11 có đủ BUILD-01..BUILD-10; blocker IDs B01..B11 ở Status vẫn giữ riêng. Command text giữ nguyên; raw landmarks, packed 69D và API keyframes được phân biệt, không đổi format |
| Source/resource integrity | Snapshot 80 files gồm 15 docs và 65 protected source/artifact/resource/config files: chỉ 15 docs đổi, 65 protected files không đổi SHA-256. G vẫn main tại c83ae5d41cb029fddef206959f549df7de826d81, working tree sạch. Đây là tập kiểm soát có giới hạn, không phải hash toàn bộ filesystem |
| Execution boundary | Chỉ ghi Developer Documentation trong L; đọc source/AST/checksums theo scope. Không sửa G/production/resources/user data; không chạy App, webcam, model, test suite, training/evaluation, build/package/deploy hoặc Git mutations |

Tái sử dụng baseline/dataset/math evidence vì các core hashes không đổi; không chạy lại pickle, dataset audit hoặc phép tính DTW. Known limitations và technical debt tiếp tục giữ trong blockers/chương chuyên môn. **Biên soạn, final audit và kiểm duyệt cuối hoàn tất; Owner APPROVED ngày 2026-12-05.** Kết thúc kế hoạch Developer Documentation.

## Bảng quản lý

| Task ID | Scope | Status | Files | Evidence | Unverified information | Blockers | Review status | Next action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DEV-DOC-00 | Local App Source Discovery | APPROVED | Báo cáo trong hội thoại; không có file local | Source/artifact inventory, call sites, metadata và kiểm tra tĩnh 34 file Python được ghi trong báo cáo | Runtime, build/training tái lập, source provenance đầy đủ | Không chặn khởi tạo DEV-DOC-01 | ChatGPT: đủ điều kiện chuyển giai đoạn theo yêu cầu Owner; Owner APPROVED 2026-12-05 (documentation) | Kết thúc kế hoạch Developer Documentation; giữ các giới hạn và technical debt đã ghi nhận |
| DEV-DOC-01 | Initialization & Source Baseline | APPROVED | [README.md](README.md), [DOCUMENTATION_SPEC.md](DOCUMENTATION_SPEC.md), [DOCUMENTATION_STATUS.md](DOCUMENTATION_STATUS.md), [00-source-baseline.md](00-source-baseline.md) | Tái sử dụng DEV-DOC-00; source/metadata/checksums; ChatGPT trực tiếp review nội dung bốn file theo yêu cầu giao DEV-DOC-02 | Product release, source frontend/launcher, runtime correctness và khả năng tái dựng | Thiếu thành phần phát triển chặn hướng dẫn tái dựng đầy đủ | ChatGPT: đủ điều kiện chuyển DEV-DOC-02; Owner APPROVED 2026-12-05 (documentation) | Kết thúc kế hoạch Developer Documentation; giữ các giới hạn và technical debt đã ghi nhận |
| DEV-DOC-02 | Architecture & Development Environment | APPROVED | [01-architecture.md](01-architecture.md); [02-development-environment.md](02-development-environment.md) | Entry/startup/session/resource, bốn Mermaid; DEV-DOC-04 sửa REV-01 và lease scope cục bộ | App/runtime, Mermaid render, dev setup và launcher lifecycle | Git có counterparts phát triển; exact Portable source/build vẫn thiếu | ChatGPT đã review theo yêu cầu DEV-DOC-04; Owner APPROVED 2026-12-05 (documentation) | Kết thúc kế hoạch Developer Documentation; giữ các giới hạn và technical debt đã ghi nhận |
| DEV-DOC-03 | Configuration, API & Session Contracts | APPROVED | [03-configuration-and-storage.md](03-configuration-and-storage.md); [04-api-and-session-contracts.md](04-api-and-session-contracts.md) | AST routes/models, offline JSON/Pydantic, ba diagrams; DEV-DOC-04 làm rõ lease/early return | HTTP/concurrency/storage, response branches, clear acknowledgement | Integration tests chưa chạy; exact Portable provenance thiếu | ChatGPT đã review theo yêu cầu DEV-DOC-04; Owner APPROVED 2026-12-05 (documentation) | Kết thúc kế hoạch Developer Documentation; giữ các giới hạn và technical debt đã ghi nhận |
| DEV-DOC-03.5 | Repository Source Gap Audit | APPROVED | Báo cáo trong hội thoại; lưu tóm tắt tại [00-source-baseline.md](00-source-baseline.md#source-compatibility-reference) | Git commit, clean tree, LB/core/resource SHA-256, selected frontend behavior | Exact Portable build provenance/runtime equivalence | Launcher/Portable assembly source; source video/dataset recipe đầy đủ | Hoàn tất; ChatGPT review mức báo cáo, đủ tiếp tục; Owner APPROVED 2026-12-05 (documentation) | Kết thúc kế hoạch Developer Documentation; giữ các giới hạn và technical debt đã ghi nhận |
| DEV-DOC-04 | Camera, Landmarks & Recognition Pipelines | APPROVED | [05-camera-and-landmarks.md](05-camera-and-landmarks.md); [06-recognition-pipelines.md](06-recognition-pipelines.md); cập nhật management/baseline và review cục bộ | L source/LB +G theo commit; feature 28/DP/gates/decision branches; AST, checksum, links/structure và synthetic arithmetic offline | Tracker/delegate/timing/accuracy; Mermaid render; HTTP/race/clear behaviors | Exact frontend/launcher release provenance, runtime acceptance và reproducibility | ChatGPT trực tiếp review sáu file theo yêu cầu DEV-DOC-05; đủ chuyển bước; Owner APPROVED 2026-12-05 (documentation) | Kết thúc kế hoạch Developer Documentation; giữ các giới hạn và technical debt đã ghi nhận |
| DEV-DOC-05 | AI Models, Dataset & Training | APPROVED | [07-models-and-ai-resources.md](07-models-and-ai-resources.md); [09-data-preparation-and-training.md](09-data-preparation-and-training.md); README/status; baseline/API/chương 06 cục bộ | Architecture/opcode metadata/checksums, 41645-row manifest overlap audit, CSV prediction recount, source/run config và index schema/workflows | Model load/inference/evaluation/training chưa chạy; raw/prepared SSTCN, signer identity, exact recipe/trajectory, Mermaid render | B03/B06 và B07..B10; source drift, layout resume thiếu, dynamic scope assumptions, personal schema, index inputs | ChatGPT trực tiếp review ba file bàn giao theo yêu cầu DEV-DOC-06; đủ chuyển bước; Owner APPROVED 2026-12-05 (documentation) | Kết thúc kế hoạch Developer Documentation; giữ các giới hạn và technical debt đã ghi nhận |
| DEV-DOC-06 | Text-to-Sign, NLP & 3D | APPROVED | [08-text-to-sign-and-3d.md](08-text-to-sign-and-3d.md); README/status; baseline chỉ sửa inventory cross-reference | L NLP/lexicon/motion source; G/LB selective behavior/format/GLB metadata audit; 3 diagrams và maintenance matrix | Exact Portable frontend build provenance; visual correctness/timing/dependency behavior và Mermaid render chưa kiểm | Các giới hạn provenance/runtime hạn chế cam kết sửa/build; không chặn bàn giao tài liệu tĩnh | ChatGPT trực tiếp kiểm duyệt chương 08 theo yêu cầu DEV-DOC-07; đủ chuyển bước; Owner APPROVED 2026-12-05 (documentation) | Kết thúc kế hoạch Developer Documentation; giữ các giới hạn và technical debt đã ghi nhận |
| DEV-DOC-07 | Testing, Diagnostics & Deployment | APPROVED | [10-testing-and-diagnostics.md](10-testing-and-diagnostics.md);[11-desktop-build-and-release.md](11-desktop-build-and-release.md); README/status | Selected G suites/frameworks/imports, command/config contracts; L diagnostics/desktop source; artifact hashes | App/suite/build/evaluation/security/fault execution NOT RUN; Mermaid render chưa kiểm | Exact Portable recipe/test prerequisites thiếu, không chặn hoàn tất static docs | ChatGPT đã trực tiếp review hai chương theo yêu cầu DEV-DOC-08; Owner APPROVED 2026-12-05 (documentation) | Kết thúc kế hoạch Developer Documentation; giữ các giới hạn và technical debt đã ghi nhận |
| DEV-DOC-08 | Final Review & Handoff | APPROVED | Toàn bộ 15 files hiện có trong docs/developer; không tạo file mới | Đọc 15 files, bounded L tree/34 Python AST files, entrypoints/routes/imports, G scope, coverage/consistency/format/link/diagram audit | Runtime/visual acceptance, external link availability, Portable rebuild và AI reproduction còn Unverified | known technical gaps giới hạn cam kết, không chặn documentation completion | Codex final audit hoàn tất; ChatGPT kiểm duyệt cuối theo xác nhận Owner; Owner APPROVED 2026-12-05 (documentation) | Kết thúc kế hoạch Developer Documentation; giữ các giới hạn và technical debt đã ghi nhận |


## Các blocker cần theo dõi

| ID | Thành phần thiếu / chưa xác minh | Ảnh hưởng | Hành động cần thiết |
| --- | --- | --- | --- |
| B01 | Exact frontend source/build provenance và launcher source Portable | Git frontend BEHAVIOR_MATCHED chọn lọc, không thay source release exact | Hằng cung cấp source/patch/build config và launcher project |
| B02 | Portable dependency/build/assembly recipe | G có manifest/lockfile/Web build; chưa dựng Portable từ đó | Xác nhận toolchain/runtime assembly và release recipe |
| B03 | Historical training provenance và full rebuild inputs | G có reconstructed training/index scripts; checkout thiếu raw/prepared datasets và NPY inputs đầy đủ | Cung cấp dữ liệu, split, nguồn video/recipe khớp weights/index; không gán candidate metrics cho defaults |
| B04 | Test execution, benchmark và runtime acceptance | G có 5 root JS tests +1 component test, 52 Backend files; chưa chạy suite hoặc nghiệm thu Portable | Xác định baseline/môi trường/test scope khi được phép |
| B05 | Exact Local release/source mapping | Git branch/commit đã biết cho G, chưa nối với Local ZIP/bundle bằng build provenance | Owner/Hằng xác nhận mã release/checksum ZIP/mapping |
| B06 | Python MediaPipe không có trong runtime được khảo sát | Nhánh tạo reference mới qua Python ingest chưa được chứng minh chạy được | Xác minh dependency và đường fallback trong giai đoạn phù hợp |
| B07 | Archived full run dirty/source drift; 5/5 recorded source hashes khác current G; raw/prepared và original run layout vắng | Có RB/RL và states nhưng không full resume/bitwise reproduction-ready | Phục hồi đúng dữ liệu/hash, dirty source patch, run layout và môi trường; kiểm current resume limitations |
| B08 | Legacy manifest không có signer_id; test thiếu source_group, group IDs restart/collide | Hash-disjoint không chứng minh source/signer independence; H training membership chưa biết | Thu identity/provenance và hold-out independent data, không sửa split bằng suy đoán |
| B09 | Dynamic checkpoint indices từ 0 nhưng runtime scope lọc>=39/legacy exclusions; predict CLI decode legacy | Load metadata được vẫn có thểbỏ/sai lớp; replay/prep validation hạn chế | Deferred technical issue; cases ở chương 10, chưa integration-test hoặc sửa source |
| B10 | Retry index bỏ schema/sources; personal NPZ chưa schema, complete reference inputs thiếu | 28D no-schema bị reject; personal same-shape semantic mismatch có thể âm thầm; không full rebuild-ready | Theo checklist chương 09; versioned migration/rebuild/provenance/rollback, cần task riêng |
| B11 | Git relative links cần L/G layout; L-only không có local target | Link strategy đã resolved trong README/Spec; online commit availability vẫn Unverified | Dùng pinned commit/path hoặc source snapshot có identity khi handoff; không thay G bằng main/latest |

## Theo dõi review DEV-DOC-01 và bàn giao DEV-DOC-02

| Điểm | Xử lý / bằng chứng | Trạng thái theo dõi / bước tiếp |
| --- | --- | --- |
| Review trực tiếp bốn file DEV-DOC-01 | Ghi theo thông tin trong yêu cầu giao DEV-DOC-02; ChatGPT đánh giá đủ chuyển giai đoạn | Đã ghi nhận; chưa có Owner APPROVED |
| Path rút gọn dễ nhầm | Chuẩn hóa cục bộ inventory, component paths và class mappings trong baseline về gốc gói; các chương mới dùng path từ gốc | Đã xử lý tài liệu, không sửa source |
| ACTIVE và LEGACY | Bổ sung quy chuẩn reachability khác tính chất tương thích; architecture nêu compatibility branch còn reachable | Đã làm rõ; không suy ra LEGACY là ngừng dùng |
| DTW feature dimensions | DEV-DOC-03.5/04 xác minh 28D mỗi tay, 24 samples, axes variants/time/hands/features; feature order/formulas/masks tại chương 06 | Đã làm rõ tĩnh; không phải model/matcher test |
| Baseline identity khi source/resources đổi | Hiện có checksum SSTCN/DTW; lần bàn giao này so dấu vết file trước/sau trong bộ nhớ, không tạo manifest | Cân nhắc content fingerprint/source revision và resource checksums ở handoff/release; chưa coi metadata fingerprint là chứng minh byte-level cho toàn gói |
| Mermaid và startup commands | Bốn sơ đồ theo call sites; commands tách source-confirmed và INFERRED, tất cả chưa chạy | Chưa render Mermaid hoặc runtime-test commands; ghi giới hạn trong hai chương |
| Các phát hiện kiến trúc bổ sung | Startup có warm index đồng bộ ở app và warm nền production; calibration lưu samples/refs; `torch/version.py` ghi bản CPU | VERIFIED tĩnh, interpreter utility báo Python 3.12.10; không có App test |

## Theo dõi contracts DEV-DOC-03

| Điểm | Kết quả có bằng chứng | Phần còn mở |
| --- | --- | --- |
| Route và schema coverage | 42 routes app + healthz GET/HEAD + hai routes desktop; generated docs/static tách riêng. 18 BaseModel/99 fields kiểm bằng AST/Pydantic offline | Không fetch OpenAPI, không gọi endpoint; response schemas suy ra từ source returns, không có response_model chung |
| Epoch và reset | Clear tăng `max(previous+1,requested)`; request epoch check theo branch; DTW/gate early returns không có global lease filter | Cần runtime tests race/retry/multi-tab; không coi clear là idempotent hoặc reset toàn bộ persistent data |
| Frontend errors | Camera caller bỏ `backend_error` trước caption processing; text có offline tokenizer; clear catch có thể success true thiếu server ack | Chưa test network faults; wrapper object khác HTTP backend response |
| Storage và logging | Roots/priority cụ thể; pilot API thường ghi diagnostics root, WordDebug default app/debug/words; personal refs dùng tối đa 5 mẫu mới nhất/entry | Không thực hiện writes/cleanup hoặc đọc user data; không cam kết hot reload/durability |
| Pilot accounting | Session/trial scopes, drops/late records/seal và FIFO barrier; HTTP 200 không bảo đảm flush success | Chưa test concurrency/I/O, không có fsync guarantee; owner context không đồng nghĩa authentication |
| Kiểm tra JSON/schema | Validate payload fixtures bằng declarations riêng chọn từ source; không import backend.app | Không chứng minh shape/semantic/tracking hợp lệ hoặc model inference thành công |
| Validation bàn giao | 184 Markdown links; route coverage 45 declarations/46 method-path pairs; 18 models/99 fields; 8 JSON blocks, 19 payloads hợp request schema và 9 negative schema checks; ba sequence diagrams kiểm cấu trúc | Không render Mermaid hoặc integration-test HTTP; chỉ tạo hai chương và cập nhật README/status, các tài nguyên khác giữ nguyên trong phạm vi kiểm tra |

## Theo dõi review DEV-DOC-04 và việc để lại

| ID | Xử lý trong DEV-DOC-04 | Việc còn mở / phạm vi sau |
| --- | --- | --- |
| REV-01 | Sửa bảng Pydantic ở Development Environment: đã import/validate declarations offline trong DEV-DOC-03 | Không import App hoặc thử FastAPI HTTP validation; không biến thành runtime pass |
| REV-02 | Architecture/API/chương 06 ghi rõ recognition early returns không đi qua lease/epoch toàn cục | DEV-DOC-07 kiểm concurrency của từng branch; không sửa code |
| REV-03 | Lưu clear retry: server `max(previous+1,requested)` không idempotent | DEV-DOC-07 kiểm duplicate/retry và acknowledgement |
| REV-04 | Lưu epoch race, future/null epoch và failed-clear client success thiếu ack | DEV-DOC-07 fault injection/in-flight ordering; frontend generation/window check không chứng minh đã hết mọi race |
| REV-05 | Lưu `_download()` SSL verification fallback và `diagnose()` proxy env exposure risk | DEV-DOC-07/security review: kiểm guard/redaction/transport, không gọi endpoint hoặc đọc proxy values |
| REV-06 | Rà fences/nodes/edges và cross-links của Mermaid | Render thực tế dành final review; chưa có renderer execution |
| IDX-RETRY | Workflow Git retry merge bỏ feature_schema/*_sources, có nguy cơ 28D bị loader reject | DEV-DOC-05/07 review generator/workflow/provenance; không chạy/sửa |
| LEGACY-EXPECTED | Compatibility arbitration 1/2/6 đọc expected_sign; doc ghi exception với tuyên bố logging-only | DEV-DOC-07 kiểm reachability/mức ảnh hưởng, không sửa business source |
| Pipeline robustness | Đã mô tả invariance có giới hạn từ công thức, masks/phase/thresholds | Accuracy/signer-independent/video timing vẫn UNVERIFIED; không lấy metrics Git làm kết quả Portable |
| Validation DEV-DOC-04 | Kiểm 265 relative links/anchors, table columns/fences, 14 Mermaid blocks (7 mới, 71 edges mới với nodes đã khai báo), thứ tự 28 features, 12 source constants, 35 principal Python symbols và ví dụ DP offline | Không có lỗi ở các phép kiểm tĩnh này; chưa render Mermaid hoặc chạy suite.37 protected hashes (34 Python files +LB/index/default SSTCN) không đổi so đầu task; G working tree vẫn sạch |

## Recommended scope for DEV-DOC-05

Khi được giao: viết models/resources và data/training; kiểm checkpoint metadata/mapping/preprocessing v1/v2, tách historical default khỏi reconstructed candidate; đối chiếu dataset manifests/splits/provenance và thiếu raw data; review generator contract/index inputs và retry-workflow issue. Tái dùng đặc tả live 28D/DTW 24 tại chương 06, không chép lại như legacy 14D; không tự train/rebuild/evaluate nếu task chưa cho phép. Launcher/build và review runtime/security giữ cho DEV-DOC-07.

Mục trên giữ lại như đề xuất tại bàn giao DEV-DOC-04; DEV-DOC-05 đã thực hiện trong phạm vi hai chương mới, không chạy pipeline.

## Review notes và kết quả DEV-DOC-05

| ID / điểm | Xử lý / evidence mới | Phần còn mở |
| --- | --- | --- |
| REV-07 | Baseline dẫn chiếu chương 05/06/07/09 thay “pipeline chưa biên soạn”; inventory cập nhật | Không thay source baseline identity |
| REV-08 / LEGACY-EXPECTED | API Contracts ghi exception expected_sign cho legacy digits 1/2/6, khớp recognizer/chương 06 | DEV-DOC-07 cùng input đổi target, kiểm reachability/ảnh hưởng, không chạy hiện tại |
| REV-09 | Source xác nhận personal NPZ chỉ features/observed/penalties, không schema gate; chương 09 có migration/rollback | Same 28D shape không đủ compatibility; không đọc/đổi user samples |
| REV-10 | Chương 07 và B11 ghi layout dependence của Git relative links | Final audit handoff/source snapshot/link strategy |
| REV-11 / CORROBORATION-NO-CHECK | API/chương 06 tách true vì no-entry/no-index/not-indexed khỏi indexed reference pass | DEV-DOC-07 test no-check/indexed pass/indexed reject/invalid variants/bucket |
| Architecture | SSTCN thực tế 679014 params, hand attention riêng, không graph/residual/dilation; static 7670, MLP 90388 từ tensor shapes | Chưa model load hoặc inference; không suy layer từ paper |
| Checkpoints | H default/RB best/RL last có full sizes/hash/epoch/state/mapping/prep register; RB/RL manifest e334…3920 | H thiếu recipe; best không thay last; states không tự là full resume |
| Dataset/splits | Manifest 41645 rows:38818/1407/1420, train 7562 original+31256 augmented; hash overlap 0; source_group thiếu toàn test; signer 0 | Source/signer independence UNVERIFIED; original convention không là video/signer count |
| Evaluation | Archived JSON gắn đúng H/RB; offline CSV recount H 1230/1420, RB 1259/1420, val 1207/1407; cùng 1420 hashed test examples H/RB | Không model evaluation, webcam/subtitle/new-signer accuracy; không gán RB metrics cho H/RL |
| Reproduction / fine-tune | Archived config khác current defaults; 5 source hashes drift; personal fine-tune không heldout/replay semantic validation đầy đủ | B07/B09; frozen BN params vẫn có thể cập nhật running stats khi train |
| Index compatibility | Current schema v5/24/28 có 15 keys; generator/provenance/coarse/mapping table và checklist; retry thiếu schema khác thiếu sources | Không chạy/sửa workflow, index hoặc profile; Windows os.fchmod portability chưa kiểm |

**Validation DEV-DOC-05:** kiểm 363 relative links/anchors, Markdown table widths/fences, 18 Mermaid blocks toàn bộ (4 mới, 45 cạnh mới có declared nodes), 28 feature indices/12 source constants và 8 LB markers không drift. Kiểm opcode metadata/counts/mapping 5 checkpoints, 11 command templates có module/flags tồn tại theo AST, 15-key index shapes/finite/mapping và coarse masked-pooling equality (max difference 0 hai buckets).80 protected source/resource files không đổi, 5 protected docs cũ ngoài scope không đổi; chỉ 5 existing docs được phép sửa và 2 chương mới. G HEAD cùng commit/working tree sạch. Không render Mermaid hoặc chạy model/test suite; không thay validation DEV-DOC-04 bằng kết quả runtime mới.

AST parse được 71 Python files trong protected snapshot; có SyntaxWarning về escape sequences tồn tại trong source, không phải parse failure và không sửa trong task tài liệu. Đây không là import/dependency/runtime check.

## Recommended scope for DEV-DOC-06

Khi có task riêng: viết `08-text-to-sign-and-3d.md`, truy L text normalization/tokenization → lexicon/compound/spelling → motion/pose → 3D; dùng G renderers/retarget source theo commit với compatibility/LB audit chọn lọc. Kiểm paths, region/fallback, asset schemas và failure behaviors; không suy animation correctness từ resource tồn tại. Không mở rộng sang training/rebuild hoặc release; runtime/tests/security/packaging và các test notes cũ giữ DEV-DOC-07. Chưa bắt đầu DEV-DOC-06.

Mục trên giữ như đề xuất ở bàn giao DEV-DOC-05; DEV-DOC-06 đã thực hiện theo task riêng, không chạy pipeline.

## Review notes và bàn giao DEV-DOC-06

| ID / điểm | Ghi nhận / xử lý trong scope | Theo dõi tiếp |
| --- | --- | --- |
| Review DEV-DOC-05 | ChatGPT đã trực tiếp kiểm duyệt ba file bàn giao và đánh giá đủ chuyển bước theo yêu cầu người dùng | Owner chưa APPROVED; không thay review kỹ thuật bằng runtime verification |
| REV-12 | Chương 06 ghi digit_aggregator không là active digits path, chương 07 inventory nhóm digits/aggregator dưới mô tả ACTIVE rộng hơn | Final audit thống nhất lifecycle/caller scope giữa 06/07; DEV-DOC-06 không sửa hai chương hoặc nghiệp vụ |
| REV-13 | Không mở rộng nghiên cứu training; chương 09 được giữ nguyên | Final audit kiểm scope Developer Documentation; không biến blockers thành nhiệm vụ nghiên cứu mới |
| REV-14 | Tách blocker tái dựng AI (B03/B07/B08/B10) khỏi bàn giao tài liệu tĩnh đã có evidence | Thiếu data/recipe không chặn hoàn tất docs trong scope; chúng chặn cam kết reproduction/generalization. Review/Owner approval và các chương chưa viết vẫn là công việc bàn giao còn lại |
| NLP | Current exact/headword/SAME_SIGN_WORDS/compound/stopword pipeline; backend tone omission khác temp/offline/Mixamo spelling | Không khẳng định dịch semantic/grammar; test cases bảo trì chỉ đề xuất, chưa chạy |
| Motion | Packed layout 69 channels, mẫu bundled khớp; API t seconds khác normalized Mixamo action t; read/retarget/learn formats tách riêng | Không chạy extraction/learning/import hoặc đổi resources; đọc metadata không chứng minh animation đúng |
| Frontend | Robot/Mixamo selectors, sampling, clocks/cleanup và media fallback được đối chiếu chọn lọc LB | PARTIALLY_MATCHED cho module có khác URL/error UI; exact build/visual/runtime vẫn UNVERIFIED |

**Validation DEV-DOC-06:** kiểm 402 relative links/anchors, Markdown table widths/fences và 21 Mermaid blocks toàn bộ (3 mới, 30 cạnh mới có declared nodes). Parse 18 Python AST files, kiểm 10 principal symbols, 15 minified LB function offsets và 3 JSON examples; đối chiếu clip durations của ví dụ, 33 channels/side và 69 packed channels với 3 bundled motion samples. Đây là kiểm tĩnh/offline, không gọi NLP endpoint, model, renderer hoặc test suite; Mermaid chưa render.

Protected snapshot 51 files:39 source/resource hashes không đổi và 9 existing docs ngoài scope không đổi (bao gồm chương 06/07/09). Chỉ tạo chương 08, sửa README/status và một inventory cross-reference trong baseline. G vẫn main/cùng commit và working tree sạch. Các giới hạn AI/runtime cũ được giữ; không bắt đầu DEV-DOC-07.

## Review notes và bàn giao DEV-DOC-07

| ID / điểm | Xử lý trong scope tài liệu | Theo dõi tiếp |
| --- | --- | --- |
| Review DEV-DOC-06 | Ghi nhận ChatGPT trực tiếp kiểm duyệt chương 08, đủ chuyển bước theo yêu cầu | Không chuyển thành Owner APPROVED hoặc runtime verification |
| REV-15 | Chương 10 giữ RESOURCE-FALLBACK case; motion fetch fail khi đã có motion_id không tự thỏa temp-spell predicate | Final audit làm rõ điều kiện motion/spelling fallback trong sơ đồ chương 08; không sửa sơ đồ/source trong DEV-DOC-07 |
| REV-16 | Chương 10/11 dẫn chiếu raw 9+21+21 world landmarks, packed motion 69D và API named keyframes như contracts khác nhau | Final audit duy trì distinction, bao gồm Robot seconds/Mixamo normalized progress; không đổi format |
| Review notes cũ | Chương 10 tổng hợp cases session/epoch/clear, LEGACY-EXPECTED, CORROBORATION-NO-CHECK, dynamic mapping, index schema, personal version, resource/logging/security và desktop acceptance | Chỉ backlog test cases tương lai; không mở chiến dịch điều tra/sửa technical debt và không đánh dấu runtime pass |
| Test suites | 52 Backend test files, 5 root JS tests và 1 component-path protocol test; trộn pytest/unittest/Node | Test environment chưa được cài/kiểm execution; G/dist/index.html vắng làm production/static tests thiếu prerequisite |
| Heavy test side effects | SSTCN/unified tests gọi train, load model và fine-tune; trainer có thể tự evaluate/export | Không chạy suite broad như “safe smoke”; giữ authorization/input/output riêng cho task thực thi |
| Build/release | G Web manifests/lock/Docker/start/render contracts đã mô tả, Portable assembly chỉ inventory/gap/checklist đề xuất | Không giả định npm build tạo launcher/runtime; chưa build/deploy hoặc gán release version mới |
| REV-14 / docs handoff | Hai chương cuối đã biên soạn; AI reproduction/Portable rebuild gaps được giữ đúng ảnh hưởng | Không dùng gaps để trì hoãn hoàn tất docs; Owner review/final audit vẫn còn |
| Cross-references lịch sử | README/status là tiến độ hiện tại; baseline và các chương trước còn phát biểu “chưa tạo/chưa biên soạn” tại thời điểm cũ | Final audit đồng bộ inventory/cross-references theo scope toàn bộ docs; DEV-DOC-07 chỉ sửa bốn file được giao |

**Validation DEV-DOC-07:** kiểm 472 relative links/anchors, Markdown table widths/fences và 21 Mermaid blocks cũ không đổi; không thêm hoặc render sơ đồ. Parse 61 Python AST files để kiểm source references/frameworks, kiểm 9 testing commands, 10 Web build/runtime commands và 1 Desktop PowerShell block theo paths/scripts/entry source. Kiểm 6 diagnostic LB markers/offsets và 4 release/resource fingerprints. Đây là static documentation validation, không collect/run tests hoặc import App.

Protected snapshot 103 files:90 source/resource hashes không đổi và 11 existing docs ngoài scope không đổi. Chỉ tạo 10/11 và sửa README/status; G vẫn main, commit c83ae5d41cb029fddef206959f549df7de826d81, working tree sạch. Không đọc/ghi user logs/calibration, không chạy App/suite/evaluation/build/package/deploy/security/fault testing; giữ IN_REVIEW, dừng trước DEV-DOC-08.

## Nhật ký bàn giao tiếp nối

- **2026-12-04 — DEV-DOC-00:** khảo sát hoàn thành trong hội thoại; ChatGPT đánh giá đủ điều kiện chuyển giai đoạn theo yêu cầu giao DEV-DOC-01.
- **2026-12-04 — DEV-DOC-01:** khởi tạo đúng bốn file; bổ sung checksum DTW index, quy chuẩn bằng chứng và baseline có dẫn chiếu. Bàn giao IN_REVIEW; không tự chuyển sang DEV-DOC-02.
- **2026-12-04 — DEV-DOC-02:** theo yêu cầu giao giai đoạn mới, ghi nhận ChatGPT trực tiếp review DEV-DOC-01; tạo architecture/environment, cập nhật README/status, chuẩn hóa cục bộ spec/baseline. Hai chương IN_REVIEW, chưa có Owner APPROVED; không chạy App/training/build/deploy và dừng trước DEV-DOC-03.
- **2026-12-04 — DEV-DOC-03:** đọc lại spec/status/baseline/hai chương DEV-DOC-02; tạo config/storage và API/session contracts, cập nhật README/status. Giữ IN_REVIEW; kiểm tra offline, không chạy App/HTTP/training/build/deploy, không sửa nguồn/tài nguyên và không bắt đầu DEV-DOC-04.
- **2026-12-04 — DEV-DOC-03.5:** hoàn tất audit trong hội thoại, Git commit/LB/core/resource hashes và selected behavior comparison; ChatGPT review ở mức báo cáo theo yêu cầu tiếp theo. Không sửa file trong audit.
- **2026-12-04 — DEV-DOC-04:** tạo camera/landmarks và recognition pipelines, lưu Source Compatibility Reference, bổ sung dual-source policy/review notes và sửa cục bộ REV-01/02. Baseline đầu task không đổi so audit; kiểm tra AST/metadata/checksum/links/structure và phép tính minh họa offline. Không chạy App/webcam/inference/test suite/training/build/deploy, không sửa G hoặc source/resources L; giữ IN_REVIEW, dừng trước DEV-DOC-05.
- **2026-12-04 — DEV-DOC-05:** tiếp nhận review trực tiếp sáu file DEV-DOC-04 theo yêu cầu; tạo chương 07/09 và cập nhật management/baseline/API/chương 06 cục bộ REV-07..11. Architecture/checkpoint metadata bằng source, ZIP/opcodes không thực thi pickle; manifest/CSV/index audit offline, không train/infer/evaluate/rebuild/download hoặc test suite. Validation tĩnh nêu ở trên; giữ IN_REVIEW, dừng trước DEV-DOC-06.
- **2026-12-04 — DEV-DOC-06:** tạo chương 08, cập nhật README/status và inventory cross-reference nhỏ trong baseline. Đọc source/resources chọn lọc và đối chiếu G frontend với LB; không chạy App/test suite/extraction, không sửa source, G hoặc motion/avatar assets. Lưu REV-12/13/14, giữ IN_REVIEW, dừng trước DEV-DOC-07.
- **2026-12-04 — DEV-DOC-07:** tiếp nhận ChatGPT review chương 08; tạo chương 10/11, cập nhật README/status. Tái sử dụng source audit trước, chỉ đọc chọn lọc tests/diagnostics/manifests/build configs và artifact identities. Không chạy App/webcam/suite/training/inference/evaluation/build/package/deploy/security/fault testing, không sửa G hoặc production/resources/user data. Lưu REV-15/16 và giữ notes/blockers trước; IN_REVIEW, dừng trước DEV-DOC-08.
- **2026-12-04 — DEV-DOC-08:** đọc đủ 15 file trước chỉnh sửa; bổ sung bounded coverage matrix và phân loại REV-01..20, sửa lifecycle/helper coverage/motion fallback/cross-references, BUILD IDs, Quick Start/navigation/link strategy và format. Rà soát nội bộ hoàn tất trong scope source/artifact tĩnh; không sửa ứng dụng, G, resources hoặc user data; không chạy App/model/suite/build/evaluation. Bộ docs đủ 15 file, final audit hoàn tất, IN_REVIEW, sẵn sàng cho ChatGPT/Owner review; dừng sau DEV-DOC-08.

- **2026-12-05 — Owner Final Approval:** ghi nhận Owner nghiệm thu sau DEV-DOC-08 và kiểm duyệt cuối của ChatGPT; chuyển toàn bộ 15 file và bảng tiến độ sang APPROVED trong phạm vi tài liệu. Sửa trình bày hash rút gọn `e334…3920` ở chương 09 và Status; giữ nguyên hash đầy đủ, nội dung kỹ thuật, Known Limitations, technical debt và runtime UNVERIFIED/NOT RUN. Chỉ sửa tài liệu; kết thúc kế hoạch Developer Documentation.

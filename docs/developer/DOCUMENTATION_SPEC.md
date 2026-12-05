# Documentation Specification

Trạng thái: **APPROVED** · Khởi tạo: **DEV-DOC-01** · Evidence policy: **DEV-DOC-04** · Final audit: **DEV-DOC-08** · Cập nhật: **2026-12-05 (Asia/Saigon)**.

## 1. Ngôn ngữ, người đọc và phạm vi

Viết bằng tiếng Việt, giữ thuật ngữ kỹ thuật tiếng Anh khi cần để developer đối chiếu trực tiếp với source. Nội dung phục vụ developer tiếp quản và ưu tiên khả năng áp dụng: thành phần làm gì, gọi từ đâu, hợp đồng dữ liệu, cấu hình, lỗi và tác động khi thay đổi.

Căn cứ chính là gói Local App được định danh trong [Source Baseline](00-source-baseline.md). Từ DEV-DOC-04, Git được dùng bổ sung theo [Source Compatibility Reference](00-source-baseline.md#source-compatibility-reference), không suy rộng sang deployment Render hiện tại hoặc thay đối tượng Portable. Thông tin do Project Owner cung cấp phải ghi rõ nguồn xác nhận và tách khỏi kết luận kiểm chứng kỹ thuật.

## 2. Quy tắc bằng chứng

Mỗi kết luận kỹ thuật quan trọng phải chỉ tới đường dẫn tương đối từ gốc gói và symbol, khóa cấu hình, trường metadata hoặc tài nguyên cụ thể. Link Markdown dùng đường dẫn tương đối từ file tài liệu. Không ghi đường dẫn tuyệt đối trên máy cá nhân.

Ví dụ dẫn chiếu: `app/desktop/server_entry.py`, symbol `main()`, đọc `VSL_PORT` trước khi tạo `uvicorn.Config`; liên kết tới [source desktop](../../app/desktop/server_entry.py).

| Trạng thái bằng chứng | Ý nghĩa | Yêu cầu khi ghi nhận |
| --- | --- | --- |
| VERIFIED | Có bằng chứng cụ thể cho đúng phạm vi kết luận | Ghi loại bằng chứng, vị trí, kết quả và giới hạn |
| INFERRED | Suy luận có cơ sở từ bằng chứng | Nêu bằng chứng, bước suy luận và phần chưa chứng minh |
| UNVERIFIED | Chưa đủ bằng chứng | Nêu thông tin còn thiếu và cách xác minh tiếp |

Các loại bằng chứng được phân biệt:

| Loại | Chứng minh được | Không tự chứng minh được |
| --- | --- | --- |
| Tĩnh — source/config | Nhánh xử lý, đường gọi và giá trị mặc định | Nhánh đã thực thi thành công |
| Tĩnh — artifact/metadata | File có mặt, phiên bản đóng gói, schema, kích thước, hash | Dependency import được hoặc model inference đúng |
| Thực nghiệm — runtime/test | Hành vi quan sát trong điều kiện đã ghi | Mọi thiết bị, signer, tập dữ liệu hoặc release khác |
| Xác nhận Owner | Nội dung và phạm vi Owner đã xác nhận | Tương đương source tree hoặc kết quả test chưa thực hiện |

`VERIFIED — metadata` cho phiên bản package phải viết là **phiên bản đóng gói**. Với dataset metadata, phân biệt việc đọc được con số với việc có dataset và đã kiểm tra provenance. Với checkpoint, phân biệt metadata tĩnh, nạp weights thành công và inference đã kiểm thử.

Khi báo cáo thực nghiệm ở giai đoạn được phép, ghi ngày, baseline, môi trường, input, thao tác, kết quả và giới hạn. Chưa thực hiện thì ghi rõ chưa kiểm thử; không dựng kết quả giả định.

### 2.1. Dual-source evidence và compatibility

`L/` là gốc Local App; `G/` là repository `SIGN8/SIGN_LANGUAGE`; `LB` là Local frontend bundle được định danh bằng SHA-256. Git references phải nêu commit tương ứng, path tương đối và symbol. Link từ `docs/developer/` tới Git dùng `../../../SIGN8/SIGN_LANGUAGE/...`; không ghi absolute machine paths. Bundle marker/offset phải nêu scope/hash và đơn vị offset (ký tự Unicode zero-based khi sử dụng), không coi minified symbol là source map.

**REV-10 — bàn giao links:** layout L/G, source snapshot đúng revision và L-only fallback được định nghĩa tại [README](README.md#workspace-và-git-links). Giữ local relative links thống nhất khi có cả hai workspace; chỉ nhận L thì dùng G path +pinned commit permalink hoặc source snapshot có identity. GitHub URL/availability chưa kiểm online; không đổi sang main/latest hoặc giả định G đã tải vào L. Internal links được kiểm filesystem/anchors trong layout hiện hữu, external links chỉ kiểm định dạng/provenance nguồn.

| Compatibility | Nghĩa và giới hạn |
| --- | --- |
| IDENTICAL | Nội dung file trùng byte, đối chiếu SHA-256 đầy đủ; không tự chứng minh dependency/runtime equivalence |
| BEHAVIOR_MATCHED | Những hành vi/contract cụ thể đã đối chiếu source với artifact; phải ghi phạm vi, không coi toàn component giống nhau |
| PARTIALLY_MATCHED | Chỉ xác minh được một phần; nêu phần còn thiếu |
| DIFFERENT | Có khác biệt; mô tả Portable bằng L/LB, không tự thay bằng G |
| GIT_ONLY | Chỉ tìm thấy loại source/artifact đang xét ở G; không tự là tính năng active của L |
| LOCAL_ONLY | Chỉ tìm thấy loại thành phần đang xét ở L |
| UNVERIFIED | Chưa đủ bằng chứng tương thích; không suy từ tên hoặc declaration giống nhau |

Compatibility này **độc lập** với evidence status VERIFIED/INFERRED/UNVERIFIED và lifecycle ACTIVE/OPTIONAL/LEGACY/EXPERIMENTAL/UNKNOWN. Ví dụ: source generator GIT_ONLY có thể VERIFIED là tồn tại nhưng chưa biết có được dùng tạo index Portable; một legacy fallback vẫn ACTIVE theo caller. Với kết luận mới ngoài audit DEV-DOC-03.5, kiểm Local bundle có chọn lọc trước khi gắn cho Portable. Git commit không là exact build provenance; model URL/version giống nhau không chứng minh model bytes giống nhau. Không checkout/sync để ép khớp.

## 3. Trạng thái sử dụng module

| Trạng thái | Tiêu chí |
| --- | --- |
| ACTIVE | Có đường gọi hiện hành từ entry point hoặc luồng tính năng; chỉ rõ mode và điều kiện |
| OPTIONAL | Được gọi khi bật flag, gọi endpoint, chọn tính năng hoặc có tài nguyên tùy chọn |
| LEGACY | Có bằng chứng là nhánh tương thích/hành vi cũ; có thể vẫn được gọi |
| EXPERIMENTAL | Source/config hoặc xác nhận thiết kế chỉ rõ tính thử nghiệm |
| UNKNOWN | Chưa xác định được call site, điều kiện hoặc vai trò hiện tại |

Trạng thái sử dụng độc lập với trạng thái bằng chứng. Không gắn ACTIVE chỉ vì file tồn tại. Không gắn LEGACY vì file cũ hoặc không tìm được call site; trường hợp thiếu bằng chứng dùng UNKNOWN. Checkpoint được loader gọi là `historical` vẫn có thể là tài nguyên mặc định đang dùng. Không coi EXPERIMENTAL là nhãn suy đoán từ tên file.

Theo review DEV-DOC-01, khi cần hãy ghi riêng **reachability hiện hành** và **tính chất tương thích cũ**: một nhánh LEGACY vẫn có thể ACTIVE trong điều kiện cụ thể. Việc ghi LEGACY không có nghĩa nhánh đã ngừng sử dụng; phải nêu caller/mode làm căn cứ.

## 4. Phân loại thành phần

- **Source code:** mã có thể đọc/sửa của ứng dụng, như Python Backend/Desktop. Module nằm trong `training/` có thể được gọi lúc runtime; phải lần theo call site.
- **Build artifacts:** frontend bundle, CSS đã build, executable và tài nguyên build. Không coi việc có bundle là có source frontend hoặc build recipe.
- **Runtime:** interpreter, DLL, packages và tài nguyên vendored. Metadata package không thay thế manifest và lockfile phát triển.
- **AI resources:** weights, mappings, reference/index và dữ liệu hỗ trợ. Tách dữ liệu phục vụ runtime khỏi training/evaluation hoặc tài nguyên cũ.
- **User data:** profile, cache, calibration, logs và dữ liệu phát sinh. Tách chúng khỏi tài nguyên bundled và không đưa nội dung cá nhân vào tài liệu.

Mô tả kiến trúc hiện hành theo call graph; đánh dấu rõ legacy, optional và experimental. Không suy diễn hành vi từ tên thư mục hoặc file.

## 5. Cấu trúc tài liệu module

Chọn các mục phù hợp từ danh sách sau; có thể gộp hoặc bỏ mục không có giá trị, không cần tạo đủ 14 mục:

1. Mục đích.
2. Trách nhiệm.
3. Vị trí mã nguồn và symbol.
4. Input, schema, shape, đơn vị và điều kiện hợp lệ.
5. Output, trạng thái thành công/thất bại và ý nghĩa các trường.
6. Processing workflow, mode, nhánh điều kiện và call sites.
7. Dependencies và tài nguyên.
8. Configuration, giá trị mặc định, override và path resolution.
9. Design decisions, chỉ khi có bằng chứng; tách lý do suy luận khỏi ý định tác giả đã được xác nhận.
10. Error handling, fallback và tình huống không đủ dữ liệu.
11. Testing: test hiện hữu, kết quả thực sự đã chạy hoặc phần chưa kiểm thử.
12. Known limitations.
13. Modification impact: callers, schema, preprocessing, tài nguyên và kiểm thử chịu ảnh hưởng.
14. Usage example khi giúp áp dụng và đã nêu rõ điều kiện chạy.

Không sao chép mã dài; ưu tiên diễn giải hợp đồng, bảng và đoạn mã tối thiểu. Các lệnh tham chiếu module không tồn tại phải ghi rõ không thực hiện được với gói hiện tại, không đưa vào hướng dẫn chạy như quy trình đã xác minh.

## 6. Sơ đồ và số liệu

Dùng Mermaid khi sơ đồ giúp hiểu architecture, sequence hoặc state flow. Mọi node và cạnh quan trọng phải truy vết về file/symbol. Chú thích nhánh conditional, optional và legacy. Sơ đồ suy luận hoặc đơn giản hóa phải ghi rõ tính minh họa và giới hạn; không trình bày như call graph đã xác minh đầy đủ.

Ghi rõ đơn vị cho mỗi số liệu: byte, model classes, dictionary records, lexicon entries, unique template IDs, variants, frames, joints, channels. Phân biệt số lượng đọc từ dữ liệu với số lượng ghi trong metadata. Hash phải kèm thuật toán và đường dẫn tài nguyên.

Không suy ra accuracy, coverage thực tế hoặc số từ nhận diện hiệu quả từ kích thước inventory. Không công bố training tái lập hoặc build thành công khi thiếu source, manifest, dữ liệu hay kết quả thực nghiệm tương ứng.

## 7. Dữ liệu nhạy cảm và phạm vi thao tác

Không đưa token, API key, credential, dữ liệu cá nhân, browser profile, calibration cá nhân hoặc log chứa nội dung người dùng vào tài liệu. Tên biến cấu hình được phép dẫn chiếu; giá trị nhạy cảm phải bỏ hoặc dùng placeholder rõ ràng. Không coi tài liệu license đi kèm là kết luận pháp lý đã được thẩm định.

Phạm vi sửa file và thao tác được quyết định theo từng task. Riêng DEV-DOC-01 chỉ tạo/cập nhật bốn file được giao trong `docs/developer/`; không đọc dữ liệu cá nhân trong `user_data/`, không chạy App/training/build/deploy hoặc thực hiện đồng bộ Git.

## 8. Kiểm chứng và review

Trước bàn giao:

- Đối chiếu đường dẫn và symbol; kiểm tra Markdown links, anchor nếu có và tên file đúng chữ hoa/thường.
- Kiểm tra số liệu với metadata/tài nguyên; ghi rõ những gì tái sử dụng từ khảo sát trước.
- Kiểm tra không có đường dẫn tuyệt đối cá nhân, bí mật hoặc kết luận vượt bằng chứng.
- Tách rõ source, artifact, runtime và user data; tĩnh, thực nghiệm và thông tin Owner xác nhận.
- Không tạo liên kết tới chương chưa tồn tại hoặc placeholder rỗng.
- Cập nhật status, review, blockers và next action; xác nhận chỉ thay đổi file trong phạm vi task.

Tiến độ dùng `NOT_STARTED`, `IN_PROGRESS`, `DRAFT`, `IN_REVIEW`, `REVISION_REQUIRED`, `APPROVED`. Sau khi soạn xong DEV-DOC-01, ghi `IN_REVIEW`. Review kỹ thuật của ChatGPT và phê duyệt của Project Owner là hai việc riêng; chỉ dùng `APPROVED` sau xác nhận phê duyệt rõ ràng của Owner. Yêu cầu thực hiện giai đoạn kế tiếp không tự động được ghi thành phê duyệt tài liệu trước đó.

Sau final audit DEV-DOC-08 và kiểm duyệt cuối của ChatGPT, Project Owner đã xác nhận nghiệm thu toàn bộ 15 file ngày 2026-12-05 (Asia/Saigon); cập nhật APPROVED theo xác nhận trực tiếp này. Kết thúc kế hoạch Developer Documentation. Status phân biệt documentation completion, runtime verification, Portable rebuild readiness và AI reproducibility; thiếu ba khả năng kỹ thuật cuối không tự chặn hoàn tất tài liệu mô tả hiện trạng.

## 9. Duy trì baseline

Khi source hoặc tài nguyên đổi, ghi ngày, phạm vi thay đổi, bằng chứng mới và chương chịu ảnh hưởng. Không ghi đè lịch sử xác minh bằng một kết luận runtime chưa kiểm thử. Nếu thiếu source, giữ nội dung ở phạm vi có bằng chứng và đưa phần thiếu vào [Documentation Status](DOCUMENTATION_STATUS.md).

Trước mỗi giai đoạn dùng hai nguồn, kiểm nhanh branch/commit/working tree, LB hash và các core checksums liên quan so Source Compatibility Reference. Nếu lệch, ghi phạm vi ảnh hưởng, không tự đồng bộ hoặc dùng classification cũ cho nội dung mới. Giữ kết luận Local thiếu frontend/launcher source và development manifests; việc tìm thấy counterparts trên Git không lấp exact Portable provenance. DEV-DOC-04 chỉ sửa tài liệu, cho phép AST/metadata/checksum và toán học offline không side effect; không chạy App/inference/tests/generator.

## 10. Usability và final review dispositions

README là entry point và task navigation; chương 01/02 mô tả hệ thống/môi trường, chương 03..08 giải thích runtime contracts, chương 09 giữ readiness/evidence chuyên sâu, chương 10/11 hướng dẫn test/diagnostics/build/release có điều kiện. Dùng cross-reference thay chép lặp; không xóa công thức, source evidence hoặc known limitations để rút ngắn.

Review notes ở Status dùng **Resolved in documentation**, **Deferred technical issue** hoặc **Unverified**, có evidence/next action và scope. Một note có thể đã làm rõ docs nhưng runtime/security/migration issue vẫn Deferred; không gọi đó là code fix.

Chuẩn hóa prose tiếng Việt/khoảng trắng/đơn vị nhưng giữ nguyên source identifiers, hashes, JSON, commands và công thức. IDs command chương 11 là BUILD-01..BUILD-10; B01..B11 trong Status là blockers. Mermaid dùng node/edge declarations rõ; không có renderer sẵn thì chỉ ghi kiểm cấu trúc tĩnh, chưa render.

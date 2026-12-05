# 08 — Text-to-Sign, NLP and Avatar 3D

Trạng thái: **APPROVED** · Task: **DEV-DOC-06** · Đối chiếu: **2026-12-04 (Asia/Saigon)**.

Rà soát nội bộ: **DEV-DOC-08** · [coverage/review dispositions](DOCUMENTATION_STATUS.md#final-audit-dev-doc-08) · Owner APPROVED ngày **2026-12-05 (Asia/Saigon)** trong phạm vi tài liệu.

## 1. Phạm vi và bản đồ module

**L/** là Local App Portable, nguồn chính; **G/** là `SIGN8/SIGN_LANGUAGE`, branch `main`, commit `c83ae5d41cb029fddef206959f549df7de826d81`. Dùng [Source Compatibility Reference](00-source-baseline.md#source-compatibility-reference), [Architecture](01-architecture.md), [storage](03-configuration-and-storage.md) và [API Contracts](04-api-and-session-contracts.md) cùng chương này. Không lặp lại inventory toàn dự án hoặc mở rộng nghiên cứu training.

Kết luận là **VERIFIED — đọc source/artifact tĩnh** trong phạm vi ghi rõ; ví dụ là source-derived, không phải response/runtime thu được. Không chạy App, NLP endpoint, renderer, extraction, motion learning/import hoặc test suite; không đọc user motions. ACTIVE chỉ caller hiện hành, không chứng minh animation đúng về kỹ thuật hoặc ngôn ngữ.

| Thành phần / evidence | Chức năng, input → output | Source / symbol và caller | Dependencies |
| --- | --- | --- | --- |
| Text-to-Sign API (T01) | JSON text → SignItem sequence, token count, duration sum | L `app/backend/app.py`: `TextToSignRequest`, `convert_text_to_sign()`; UI `handleTranslate()` gọi qua API service | FastAPI/Pydantic, NLP và lexicon; không gọi SSTCN |
| NLP (T02) | Chuỗi tiếng Việt → vocabulary/fingerspelling items | L `app/backend/nlp/text_to_vsl.py`: `text_to_vsl_glosses`, `_resolve`, `_spell_items`; API caller | Unicode/re, lexicon, compounds, letter clips, motion availability |
| Lexicon/dictionary (T03/T04) | Entry/keys/resource metadata → lookup và compact API records | L `models/lexicon.py`: `load_lexicon`, `gloss_of`, `robot_pose_key`, `motion_id_of`; NLP/dictionary/recognition callers | Bundled JSON, `vsl_dictionary.py`, source catalog; builder ở G |
| Motion API/format (T05) | Packed JSON → timed keyframes | L `app.py.get_motion`, `models/motion_format.py.frames_to_keyframes`; Robot `fetchMotion` caller | JSON, layout contract; read/format path không retarget |
| Motion learning/import (T06) | Video landmarks → robot joint angles/files/description | Browser `motionLearner.learnMotion` → API → L `motion_learn.learn`, `retarget_motion.retarget` | Tasks Vision/video/media, NumPy, `models/rotation.py`, writable data roots; OPTIONAL writes |
| Robot renderer (T07) | Current step/motion/pose → procedural Three.js rig | G `src/components/RobotSigner3D.jsx`, `sampleMotion`, `applyKeyframe`; selected by TextToSignVisualizer | Three.js, `handPoses.js`, motion API; không load avatar.glb |
| Mixamo renderer (T08/T09) | Symbol → configured pose/action targets → skinned GLB bones | G `MixamoAvatarSigner.jsx`, `MixamoPoseAdapter.js`; visualizer avatar mode | Three.js, GLTFLoader, SkeletonUtils, OrbitControls, `avatar.glb` |
| Media/fallback (T10/T11) | QIPEDC URL → backend cache/direct video; API failure → offline spelling | L `models/video_cache.py`; G `api.mediaUrl`, `SmoothVideo`, `clientSideTextToSign` | HTTP/cache/browser video; network khi cache thiếu |

Git frontend được dùng **sau đối chiếu chọn lọc với Local bundle**, với giới hạn tại mục 7. Paths trong bảng tính từ L/G root; links và symbols cụ thể tại evidence register cuối chương.

## 2. Text → sequence: quy tắc NLP thực tế

### 2.1. API và thứ tự xử lý

`POST /api/text_to_sign` nhận `{"text":"..."}`; request không có model/region/avatar selector. `convert_text_to_sign()` gọi NLP, trả `success,input_text,sequence,total_tokens,total_duration_ms`; duration là tổng `duration_ms` của items, **không phải thời gian render đo được**. Exception thành HTTP 500. Chuỗi trắng/rỗng cho sequence rỗng; không gọi model AI để dịch (T01).

T02 `text_to_vsl_glosses()`:

1. `norm_key()` NFC, lowercase, trim, đổi dấu hỏi full-width, thay nhóm punctuation bằng space và gộp whitespace. NLP tiếp tục bỏ newline/tab, em dash/underscore/ngoặc/quotes và hyphen cạnh space. Không có parser ngữ pháp hoặc semantic clause model.
2. Split whitespace thành các tiếng. Thử cụm dài nhất từ vị trí hiện tại, giới hạn theo lexicon `max_phrase_len<=6`. Cụm được thử **trước stopwords**, nên cụm chứa hư từ vẫn có thể khớp.
3. `_resolve()` dùng `exact_index()` theo headword, thử `SAME_SIGN_WORDS`, rồi classifier-prefix như con/quả/quyển nếu chưa có candidate và không phải stopword. Chọn candidate usable trước; nếu không có usable vẫn có thể trả candidate đầu. Caller quyết định chia ngắn/đánh vần theo nhánh.
4. Nếu chưa có phrase match, `_compound_len()` dùng `vi_compounds.txt` để bảo vệ từ ghép 2–4 tiếng. Tránh cắt ở pronoun hoặc xuyên một phrase khác; nếu không phải mọi phần là stopword hoặc usable sign thì đánh vần cả compound.
5. Bỏ stopword đơn; resolve từ đơn. Entry không usable và không proper_noun → spelling. Entry còn lại → vocabulary item. Số dạng digits không khớp entry cả từ được thử từng digit có trong exact index; digit thiếu không tạo unknown placeholder.
6. Từ chưa có entry → spelling. `push()` bỏ vocabulary items liên tiếp có cùng gloss; fingerspelling giữ lặp. Kết quả giữ thứ tự xử lý input sau các quy tắc trên; không có bước sắp lại tổng quát theo “Time–Topic–Comment”.

`SEMANTIC_SYNONYM_MAP` có khai báo trong file nhưng đường `_resolve()` đang đọc `SAME_SIGN_WORDS`, không dùng bảng đó để suy nghĩa. `multi` có trong signature nhưng việc quyết định bỏ cụm chưa usable nằm ở caller. Không diễn giải docstring “semantic mapping/ngữ pháp VSL” thành năng lực đã được chứng minh.

### 2.2. Headwords, usability và item fields

`headword_keys()` bỏ chú thích trong ngoặc khỏi headword; chỉ thêm alias ngoặc theo quy tắc như “giống:”, “như”, “miền Nam:” hoặc numeric/stem phù hợp. Chú thích nghĩa bất kỳ không tự là keyword. `AMBIGUOUS_PROPER_KEYS={"anh"}` tránh chọn proper-noun entry “Anh” cho từ đứng riêng theo nhánh này.

`exact_index()` **khác** lexicon `by_key`: ưu tiên có primary QIPEDC video, khớp headword đầu, ít ngoặc rồi rank. Không tự lấy mọi key gần nghĩa từ data cũ. `_usable()` chỉ kiểm pointer: có available motion, permitted pose hoặc primary video ID không bị blocked. Đây là readiness heuristic theo data/source, không kiểm renderer hay chất lượng ngôn ngữ.

Vocabulary item có token=input phrase, word=entry headword, entry_id, gloss, label, type=vocabulary, duration_ms=1400; kèm resource metadata. `gloss_of()` ưu tiên raw pose_key, nếu không tạo uppercase không dấu/ngăn bằng underscore. Vì vậy gloss có thể tồn tại dù `robot_pose_key()` không cho dùng tư thế đó.

`motion_id` lấy từ primary QIPEDC video khi ID nằm available motions; `clip` lấy active interval của motion. `has_pose` phản ánh permitted pose/motion. `video_id` còn cho browser học motion khi chưa có; blocked ID được bỏ khỏi field này. `variants=[]` trong vocabulary response dù lexicon entry có variants; video_url chỉ giữ QIPEDC theo branch. Không áp contract của compact dictionary entry nguyên xi lên SignItem.

### 2.3. Fingerspelling và fallback khác nhau

| Đường xử lý | Cách tạo chữ / tài nguyên | Giới hạn cần giữ |
| --- | --- | --- |
| Backend `_spell_items` | `split_syllable` bỏ 5 tone marks, giữ chữ có dấu phụ Ă/Â/Ê/Ô/Ơ/Ư/Đ; `_letter_item` ưu tiên available motion+letter clip, nếu không dùng ASCII-base pose khi có | Tone bị bỏ trong sentence spelling; không tự thêm TONE actions. Ký tự không được alphabet/clip hỗ trợ có thể bị bỏ |
| Vocabulary chưa có motion/pose | Item `spell` lấy `remove_accents(entry.word)`, lọc VSL_ALPHABET, tối đa 12 characters; Robot phát tạm | Bỏ cả dấu phụ theo helper này, khác backend spelling; không là sign vocabulary đã học |
| Frontend mất API | `convertTextToVSL` catch network/non-OK/JSON error → `clientSideTextToSign`; mỗi word một vocabulary-shaped item, offline=true, pose/motion=null, ASCII A–Z tối đa 12/spell | Không phrase/lexicon/stopword lookup; duration metadata 1500/word; success=true là fallback client, không chứng minh backend thành công |
| Mixamo | `createMixamoPlayback` lấy avatar_symbol/token/word/gloss; nếu chưa là supported symbol thì tách chữ và tone của syllable, drop unsupported symbols | Có thể spelling có tone từ vocabulary token còn dấu; không phục hồi tone đã bị backend spelling bỏ. Không phát motion_id của Robot |

`_letter_item` đặt avatar_symbol và gloss `ALPHA_<letter>`; duration là clip length(ms)+250 nếu motion available, nếu không 800. `_spell_items` không có limit 12 cho toàn unknown word; limit 12 thuộc các fallback khác ở bảng.

### 2.4. Ví dụ source-derived, chưa gọi API

Input rỗng có thể mô tả đầy đủ theo handler:

```json
{"text": ""}
```

```json
{"success": true, "input_text": "", "sequence": [], "total_tokens": 0, "total_duration_ms": 0}
```

Input `"ZZQ và!"`: normalize → `zzq và`; zzq không có entry trong bundled lexicon, không là compound; “và” là stopword. Với bundled letter motions available, output **projection chỉ các fields liên quan** là:

```json
{
  "total_tokens": 3,
  "total_duration_ms": 4875,
  "sequence": [
    {"token": "Z", "gloss": "ALPHA_Z", "type": "fingerspelling", "motion_id": "D0519", "clip": [1.375, 3.0], "duration_ms": 1875},
    {"token": "Z", "gloss": "ALPHA_Z", "type": "fingerspelling", "motion_id": "D0519", "clip": [1.375, 3.0], "duration_ms": 1875},
    {"token": "Q", "gloss": "ALPHA_Q", "type": "fingerspelling", "motion_id": "D0510", "clip": [1.5, 2.375], "duration_ms": 1125}
  ]
}
```

Không bỏ hai Z vì fingerspelling được giữ lặp. Ví dụ phụ thuộc resource availability/quality và không chứng minh playback 4875ms. Dùng đầy đủ SignItem/response/error contract ở [chương04](04-api-and-session-contracts.md#4-response-records-và-các-union-branches) khi tích hợp; projection này không phải schema response tối thiểu mới.

```mermaid
flowchart TD
    A["Text input or browser transcript"] --> B["API service: POST text_to_sign"]
    B --> C["Backend normalize; longest phrase; compound; stopwords"]
    C --> D["Lexicon lookup; resource availability"]
    D --> E["Vocabulary items or backend fingerspelling"]
    B -->|API error| F["Client offline word spelling"]
    E --> G["Visualizer sourceSequence"]
    F --> G
    G -->|Robot| H["Motion API or hand pose / temporary spelling"]
    G -->|Avatar| I["Mixamo symbol expansion and action queue"]
    H --> J["Three.js render and caption"]
    I --> J
```

Luồng chính: T01/T02/T07/T08/T11. Browser speech chỉ cung cấp transcript; việc nhận giọng nói/mạng là chức năng khác, không là NLP sign translation.

## 3. Lexicon, dictionary và resource selection

### 3.1. IDs không thay thế cho nhau

| Khái niệm | Ví dụ / source contract | Hệ quả khi sửa |
| --- | --- | --- |
| Entry ID | `q-chao` trong vsl_lexicon.json; key của by_id/API detail | Giữ stable hoặc cập nhật references/callers; không tự là video filename |
| Word / keys | `chào`, các cách gõ; NLP headword index và dictionary search khác nhau | Sửa aliases có thể đổi phrase selection/spelling dù entry ID giữ nguyên |
| Gloss | Ví dụ `XIN_CHAO`; pose_key hoặc derived text | Không là neuron index, không bảo đảm permitted pose |
| Video ID | Primary URL `.../videos/<ID>.mp4` hoặc variant URL | Dùng media cache, motion learning và primary-motion lookup |
| Motion ID | Thường cùng QIPEDC video ID theo current lookup; file `motions/<ID>.json` | Có file không đồng nghĩa được chọn: còn primary selection/blocked list |
| Pose key | Khóa `handPoses.HAND_POSES`/legacy dictionary | Backend có thể từ chối vocabulary pose; không đồng nhất với Mixamo bone targets |
| SSTCN index | Ví dụ q-chao 52, q-ban 60 | Link từ entry về model class; không dùng làm Text-to-Sign coverage/accuracy; xem chương 07 |

T03 `load_lexicon()` đọc **bundled** `app/backend/data/vsl_lexicon.json`, tạo by_id/by_key/by_sstcn/by_pose và max_phrase_len. Cache lru 1; JSON thay đổi không bảo đảm tự reload. `vsl_dictionary.py` cung cấp VSL_ALPHABET, VSL_VOCABULARY descriptions/pose fields; QIPEDC source catalog nằm `data/sources/qipedc_dictionary.json`. Chương baseline giữ inventory counts; chương này chỉ mô tả contracts.

G `build_lexicon.build()` nhóm nguồn, merge curriculum/SSTCN links và pose keys, tạo IDs/rank/common flags. Current policy ưu tiên miền Nam (N), sau đó nationwide; Bắc/Trung (B/T) được giữ riêng như regional_practice_variants. Chỉ có regional variant không có nghĩa là primary Text-to-Sign resource. Curriculum GT có provenance/region riêng, không coi tương đương QIPEDC primary video.

T03 `SOUTH_ONLY=True`, `VERIFIED_POSES=set()`: vocabulary hand-drawn poses chỉ được cho qua nếu explicitly verified hoặc entry fingerspelling. Primary video policy chủ yếu được hình thành ở dữ liệu/builder; `_video_id()` không là một full region validator cho JSON tùy ý. Thay video/region cần kiểm cả builder và runtime selectors.

Dictionary UI “Robot 3D” filter dựa pose_key/motion_id, không phải test animation. Nút diễn 3D gửi lại `keys[0] || word || label` vào Text-to-Sign qua App, không gửi entry ID để ép đúng resource; NLP có thể resolve alias theo priority của nó (T10).

### 3.2. Chọn motion/pose và invalidation

`motion_ids()` lấy IDs từ bundled/user motion directories, trừ `motion_quality.json.blocked`, cache theo directory mtimes. `resolve_motion_path()` ưu tiên user motion dưới VSL_DATA_DIR khi có rồi bundled. Không mở user motion trong task này.

`motion_clip()` cache theo ID bằng lru_cache; `sign_description()` merge bundled rồi user descriptions theo file mtimes. `letter_clips()` cache theo file mtime. NLP exact/phrase caches dựa identity của loaded entries; compounds được cache riêng. Sau cập nhật resource, bảo trì cần review invalidation hoặc restart theo quy trình được giao, không hứa hot reload toàn hệ thống.

```mermaid
flowchart TD
    A["Input phrase"] --> B["NLP exact headword and same-sign alias"]
    B --> C["Selected lexicon entry and primary video"]
    C --> D{"Available nonblocked motion"}
    D -->|Yes| E["motion_id; active clip; user file before bundled"]
    E --> J{"Fetch has usable keyframes?"}
    J -->|Yes| M["Play Robot motion"]
    J -->|No| K["Per-step hand pose or REST"]
    D -->|No| F{"Permitted robot_pose_key"}
    F -->|Yes| G["Static or configured hand pose"]
    F -->|No| P{"isTempSpell step predicate?"}
    P -->|Yes| H["Temporary spelling"]
    P -->|No| K
    C -->|Eligible primary video, missing motion, Robot mode| I["Optional browser extraction and motion learn"]
    I -->|Success| E
    I -->|Failure| P
```

T02/T03/T06/T07; sơ đồ gộp caller branches cho dễ tra cứu. **REV-15:** temp spelling cần type khác fingerspelling, không motion_id, không pose_key và spell không rỗng. Fetch fail khi step vẫn có motion_id đi qua per-step pose/REST behavior, không tự đánh vần; learning failure không tự xóa hay tạo các fields này. Đây là clarification trong tài liệu, không sửa fallback code.

### 3.3. Bổ sung/cập nhật mục từ

Quy trình bảo trì hiện có: xác định headword/entry identity, nguồn/region/variants và keys; cập nhật source catalog/curated mappings hoặc lexicon có kiểm soát; nếu tái sinh lexicon dùng G builder trong task riêng. Builder có thể ghi lại generated data; **không chạy ở DEV-DOC-06**, gói L không chứa đầy đủ builder.

Sau thay đổi, kiểm exact lookup vs dictionary by_key, phrase priority/proper-noun/compound behavior, primary video và no_south, pose permission, motion file/quality/clip/description và cache. Thêm lexicon entry không tự thêm neuron SSTCN hoặc template DTW; các liên kết nhận diện giữ contract tại chương 06/07. Không thêm sstcn_index tùy ý vào checkpoint hiện hữu.

## 4. Motion và pose formats

### 4.1. Ba dạng dữ liệu cần phân biệt

| Dạng | Keys/shape/units | Producer → consumer |
| --- | --- | --- |
| Raw landmarks | `id,fps,dur,frames`; mỗi frame `p`27 numbers cho 9 pose joints, `l/r`63 cho 21 hand joints hoặc null. Browser pack world xyz×1000, rounded integers; dur seconds | motionLearner.extract hoặc import raw → motion_learn/retarget |
| Packed motion JSON | `id,fps,dur,layout_version=1,active,hand_coverage,frames`; frames[N][69] góc radians. Optional head_frames/tongue/sync_video được format reader hỗ trợ | retarget → motions/<ID>.json → frames_to_keyframes |
| API keyframes | `id,fps,duration_ms,video_duration_ms,sync_video,tongue,hand_coverage,active,source,keyframes`; keyframe t seconds với named body/arm/wrist/finger fields | GET motion → Robot sampleMotion/applyKeyframe |

Raw pose order trong browser là landmark indices **0, 11, 12, 13, 14, 15, 16, 23, 24**; không phải SSTCN 75 joints/image-normalized xyz. Không gửi SSTCN tensor hoặc DTW features vào motion learn.

T05 `FINGER_CHANNELS/LAYOUT` tính ra **69 packed channels**:3 torso +33 right +33 left. Comment `SIDE_CHANNELS #31` không khớp biểu thức; không dùng comment đó làm schema.

| Block / thứ tự mỗi side | Số channels | Named keyframe field |
| --- | ---: | --- |
| Arm xyz; forearm xyz; twist; wrist xyz | 10 | right/leftArm, Forearm, Twist, Wrist |
| Thumb cmc_xyz, mcp_xyz, ip_x | 7 | right/leftFingers.thumb |
| Index, middle, ring, pinky:mcp_x, pip_x, dip_x, spread_z | 16 | right/leftFingers.<finger> |
| Torso trước hai sides | 3 | body.torso; body.head mặc định[0, 0, 0], optional head_frames riêng |

`frames_to_keyframes()` lấy t=round(i/fps, 3), duration_ms=round(N/fps×1000), video_duration_ms=round(dur×1000). Active là khoảng seconds, mặc định[0, N/fps]; sync_video mặc định true. Frame cuối ở(N−1)/fps, khác duration=N/fps. Reader không là validator/migrator tổng quát cho layout_version lạ, row sai width hoặc fps 0; file malformed có thể làm GET 500.

Ví dụ **bundled** `D0489.json`:32 rows, width 69, fps 8, dur 3.879, active[.6, 3.025]; API duration theo công thức 4000ms, video_duration3879ms. Letter A dùng clip riêng[1.125, 2.25] từ letter_clips. Không đồng nhất full motion, active sign segment và letter-hold clip.

### 4.2. Retarget, learning và import

T06 `retarget(raw,smooth=True,fit_fingers=False)` chuyển world landmarks vào body frame/robot scale, ước lượng wrist/palm/finger orientation, arm IK, forearm twist/Euler channels; fill/interpolate missing segments và đưa đầu/cuối về rest, smoothing rồi round 3 decimals. Active segment được lấy từ wrist displacement với segmentation/gap rules của code. Kết quả là xấp xỉ động học, cần kiểm bằng dữ liệu/video, không chứng minh sign linguistically correct.

Current retarget source L/G IDENTICAL, import NumPy và `backend.models.rotation.Rotation`; không suy dependency SciPy chỉ từ comment cũ trong motion_format. Read-only GET format không gọi retarget. Không chạy conversion/extraction trong task.

Browser learner ở Robot mode tìm video_id chưa có motion_id, seek video ở target 16fps, max 600 frames, fps điều chỉnh khi clip dài. Holistic VIDEO +HandLandmarker IMAGE bổ sung missing hand qua wrist proximity; pack timestamps tăng và raw fields như bảng. L dùng vendored models/WASM; G URLs là CDN/Google, difference tại mục 7. Learner queue serialize calls và dedup promise theo video ID.

API `LearnRequest` mặc định fps 8, dur 0; `learn()` kiểm ID1..40 alnum/_/-, frames4..600 và p/l/r lengths/types. Raw file được ghi **trước** retarget/hand-coverage rejection; gate max(left, right) coverage>=.15 mới lưu motion. Không coi kiểm lengths/types này là kiểm finite/range/provenance đầy đủ. Description failure không chặn motion success. Writer dùng .part/replace và clear motion_clip cache; storage roots ở chương 03.

`POST /api/motion/import` nhận form field data=base64(gzip(JSON list raw)), xử lý tối đa 400 items qua cùng learn path, không là upload packed motion JSON. Không gọi các endpoints có writes này để “kiểm tra tài liệu”.

Text translation và motion learning là hai bước khác nhau: backend text conversion chỉ tạo sequence; **UI Robot có thể tự khởi động learning và ghi resource** khi thiếu motion, update items rồi replay từ ký hiệu vừa học. Đây không là train/fine-tune neural model.

### 4.3. Static poses và missing resource

Robot `handPoses.js.HAND_POSES` có body/right-left arms/forearms/wrists/fingers, palmTwist, optional isDynamic/keyframes; `getHandPoseByGloss()` strip ALPHA_, resolve aliases rồi fallback REST. Backend `vsl_dictionary` metadata và frontend HAND_POSES không phải cùng file/schema.

Robot ưu tiên inline motion object có keyframes, rồi async motion_id. Trong lúc chờ vẫn dùng permitted pose hoặc temp spelling. Motion fetch fail không tự bảo đảm chuyển sang spelling nếu step đã có motion_id: temp-spell predicate yêu cầu **không motion_id/pose_key**. Cuối cùng fallback pose/REST phụ thuộc step fields; video mẫu không tự thay thế mọi render error.

## 5. Avatar và animation

### 5.1. Robot: procedural rig và clock

T07 Robot tạo Three.js groups/geometry cho torso/head, hai shoulder → elbow → twist → wrist → hand chains và finger joints. Không dùng Mixamo skeleton. `applyKeyframe()` gắn named channels vào currentPose; `sampleMotion()` clamp đầu/cuối và nội suy số/array/object tuyến tính bằng lerpDeep. Sau đó spring/smoothDamp đưa rotations đến targets, mirror signs cho tay trái; twist ưu tiên explicit sideTwist, palmTwist rồi orientation fallback.

Motion clock dùng Three.Clock elapsed×speed, clamp vào active. Có freezeAt numeric; video sync chỉ áp khi truyền videoElRef đúng ID, video đang play/ready và sync_video không false. **TextToSignVisualizer commonProps hiện không truyền videoElRef**, nên không gọi tính năng video-sync là default của Text-to-Sign.

Khi UI pause, Robot vẫn có thể lặp motion sau active end+.7s để xem kỹ; temp spelling/dynamic pose dùng intervals riêng. UI tạm dừng chuyển step không có nghĩa đóng băng toàn renderer. playKey/currentStep/speed đổi sẽ reset motion selection/cancel late fetch; next step nối qua smoothing, currentPose không bị xóa mọi channel tức thì.

Unmount hủy requestAnimationFrame, ResizeObserver và listeners, dispose geometries/screen texture/tongue material/renderer. Đây là cleanup path đọc được, không là memory-leak test hoặc bảo đảm mọi GPU resource đã được nghiệm thu.

### 5.2. Mixamo: asset, bone targets và interpolation

T08 `loadAvatarScene()` cache promise GLTFLoader `/models/avatar.glb`, scale chiều cao 2.7, recenter x/z; clone skinned scene cho mỗi instance. Traverse skinned skeleton bones, tạo map names/rest positions/shoulder bind quaternions. `getMixamoBoneName()` bỏ namespace/prefix mixamorig và aliases Clavicle/UpperArm/LowerArm; `findMixamoBone()` tìm normalized/legacy name. Unknown bone bị skip, không có automatic retarget rig tùy ý.

T09 adapter tạo targets `{bone,rot:[x,y,z],pos?:[x,y,z]}`, rot là Euler radians. Rest/letters/diacritic/tone/J/Z actions đến từ configured source; saved pose overrides dùng localStorage key `mixamo-hand-pose-overrides` cho allowed symbols, browser state chưa được audit nội dung.

`createMixamoPlayback()` biến sourceSequence thành supported fingerspelling symbols. Renderer không dùng Robot motion_id/69-channel format. `resolveVietnameseSign()` tạo pose/motion/keyframes actions; hasNextStep bỏ trailing REST để nối dấu/ký hiệu. Trong action keyframes, t là normalized progress 0..1, **khác t seconds của Robot motion API**.

`sampleKeyframes/interpolateTargets()` dùng quaternion slerp từ Euler XYZ và linear position; sampleActionQueue chọn action theo duration seconds. Render dùng performance.now và exponential easing `1-exp(-deltaSeconds×16)`, apply bone quaternion, có RightHand position offset và shoulder bind reset khi pose không ghi shoulder.

Selection/currentStep/currentIndex/isPlaying changes tạo lại queue; render clock không được gate toàn bộ bằng isPlaying. Speed prop của Robot không được Mixamo component nhận; parent timer giữ thời lượng đủ cho configured avatar actions. Không mô tả hai renderer có cùng pause/speed/timing semantics.

Reset-to-rest xóa queue và đặt rest targets; load failure hiện thông báo để chọn Robot, không tự động đổi renderer. Cleanup hủy RAF/observer/listeners, dispose controls/skeletons và shared geometry/material/texture theo active instance count; runtime stability chưa kiểm.

Local asset `app/dist/models/avatar.glb`:GLB 2, 39605948 bytes, SHA-256 `fc8604acd00529f115591a48679b1d3124a363b48a68d3f5c8310c87dc523a2f`; metadata 67 nodes, 1 skin, 2 animations. Đọc metadata không render asset. Component đang điều khiển bones bằng target queue, không chứng minh hai embedded animation clips được dùng cho signs hoặc asset đổi tùy ý vẫn chạy đúng.

```mermaid
flowchart TD
    A["Selected step and renderer"] --> B{"Robot or Mixamo"}
    B -->|Robot| C["Fetch named keyframes or resolve hand pose"]
    C --> D["Sample seconds; lerpDeep; spring joint targets"]
    B -->|Mixamo| E["Expand supported symbols; load and clone GLB"]
    E --> F["Map bones; pose or trajectory action queue"]
    F --> G["Sample normalized keyframes; quaternion slerp"]
    D --> H["Three.js animation frame and camera"]
    G --> H
    H --> I["Step change / reset / unmount cleanup"]
```

T07/T08/T09; parent scheduler T11 chọn step độc lập renderer clocks. Sơ đồ không là bằng chứng animation/motion equivalence.

## 6. Scheduling, video/media và fallbacks

T11 visualizer mặc định Robot, speed 1.25. `handleTranslate` dùng sequence version để bỏ response cũ; `playFrom` tăng playKey, đổi view reset index/pause. Parent timeout dùng clip length+250 nếu có, nếu không temp-spell count×550+300, nếu không duration_ms/default 1400, rồi chia speed; Avatar lấy max với tổng action durations phù hợp. Backend total_duration_ms vì vậy không là playback wall-clock contract.

T10 dictionary modal dùng **primary QIPEDC video** qua SmoothVideo; `mediaUrl()` rewrite URL thành `/api/media/videos/<ID>.mp4`. Backend video_cache ưu tiên cache hiện có/user → bundled rồi tải khi thiếu, có faststart và Range support; chi tiết status/error tại chương 04. Không gọi URL hay diagnostics trong task.

SmoothVideo bắt đầu proxy URL, nếu chưa ready sau 3500ms hoặc proxy error thì thử URL gốc; nếu tiếp tục lỗi hiện retry. Retry thêm query timestamp, poster/loading state đi riêng. L có thông báo offline/network chi tiết hơn source G; không coi G UI copy là exact Portable behavior. Video fallback này nằm ở dictionary/media component, không là auto fallback từ Mixamo animation sang video.

Browser model/media assets sẵn không bảo đảm cả chức năng offline:cached motion/GLB có đường local, nhưng missing videos vẫn cần nguồn mạng; voice transcription có dependency browser/service riêng. Khi API mất, offline client spelling là logic riêng với metadata rõ ràng, không giả định dictionary/motion playback đầy đủ.

## 7. Frontend compatibility evidence

LB=`app/dist/assets/index-Dm3ci2eu.js`, SHA-256 **`b971ccf77e2b01860fdb71e53306e074f126d352525f7e402d3b8f16d5c6b2d3`**. Offsets dưới là ký tự Unicode zero-based trong đúng artifact này; minified names không là source map hoặc stable API.

| G source / scope đối chiếu với LB | Compatibility | LB evidence / giới hạn |
| --- | --- | --- |
| `api.convertTextToVSL/clientSideTextToSign/fetchMotion` | BEHAVIOR_MATCHED cho request, offline spelling và motion cache path | `cr`253756; `Hn`244827; fallback marker251070. Không suy cả api.js giống |
| `TextToSignVisualizer`:renderer selection, step scheduler, robot-only learning | BEHAVIOR_MATCHED cho các nhánh nêu | `Zw`1321504; timer 1323550..1324300; learning 1324300..1325300 |
| Toàn TextToSignVisualizer / speech UI | PARTIALLY_MATCHED | L có speech network/offline message branches khác G; không dùng G để khẳng định exact error UI |
| `RobotSigner3D`:sample/temporary spell/motion precedence/clocks | BEHAVIOR_MATCHED cho scope đã đọc | `iS`1199344, `aS`1199618, `oS`1199715; motion sync 1209420..1210800, selection 1212160..1213310 |
| `MixamoPoseAdapter`:symbol expansion/actions/bone naming | BEHAVIOR_MATCHED cho các helpers nêu | `pw`1298455, `mw`1298555; actions/bone names 1298650..1300737 |
| `MixamoAvatarSigner`:GLB/clone/bone map/action sampling/render/cleanup | BEHAVIOR_MATCHED cho các nhánh nêu | `bw`1300737, `Sw`1301127, `Tw`1302044, `Ew`1302209; render/cleanup 1306460..1308250 |
| `motionLearner`:extraction/queue/POST | PARTIALLY_MATCHED tổng module; behavior matched trong extract/pack/submit | `Vw`1314707, `Gw`1316005, POST 1317188. Asset URLs DIFFERENT:G CDN/Google, L vendor; không claim remote model bytes equivalent |
| `SmoothVideo`:proxy → direct → retry | BEHAVIOR_MATCHED cho fallback chain; PARTIALLY_MATCHED tổng component | `Qw`1344247, `3500`1344534; failure message L khác G |
| Exact source/build mapping; visual correctness, rig coverage, framerate, cleanup under faults | UNVERIFIED | Chưa build/render/runtime tests; Git commit không là Portable release provenance |

Backend NLP, motion_format, retarget_motion được checksum đối chiếu IDENTICAL L/G; lexicon và motion_learn DIFFERENT về storage/path behavior, nên nội dung runtime dùng L. Chỉ đọc chọn lọc source/resources liên quan, không audit lại toàn bộ repository.

## 8. Developer maintenance guide

Các bước dưới là hướng dẫn định vị và kiểm tra **khi có task sửa riêng**, không thực hiện mutations/tests ở DEV-DOC-06.

| Muốn thay đổi / triệu chứng | Kiểm tra file/symbol đầu tiên | Phụ thuộc và cases cần kiểm sau thay đổi |
| --- | --- | --- |
| Sửa normalize/phrase/stopword | T02 `text_to_vsl_glosses,_resolve,headword_keys,_compound_len` | NFC/NFD, punctuation, phrase chứa stopword, compound/proper noun, consecutive duplicate gloss; không sửa bảng unused rồi kỳ vọng runtime đổi |
| Thêm từ/alias/region | T03/T04 lexicon/source catalog, builder và exact_index | Stable entry ID, primary vs variants, no_south, rank/keys, cache; check word lookup và dictionary requestText path |
| Chữ có dấu/unknown spelling sai | T02 split_syllable, _spell_items, letter_clips; T09 symbol adapter; T11 offline fallback | Backend tone omission vs temp ASCII/offline vs Mixamo tone expansion; repeated letters, unsupported chars, numbers, words dài |
| Thay motion/clip | T05 LAYOUT, frames_to_keyframes; motion JSON; letter_clips, motion_quality | 69-channel order, radians, fps>0, finite values, active/clip bounds, head optional; Robot t seconds khác Avatar normalized t |
| Học/import motion không thành công | T06 browser motionLearner, LearnRequest, motion_learn.learn, retarget | Packed world landmarks 9+21+21, frame 4..600, coverage, NumPy/rotation, media/CORS/root writable; raw có thể đã ghi trước reject |
| Sửa Robot/body/finger animation | T07 RobotSigner 3D/handPoses | Named channels/left mirror/twist/REST, async late fetch, step transition, playKey, speed, pause-loop; camera reset khác pose reset |
| Thay GLB/sửa Avatar | T08/T09 loadAvatarScene, bone map, adapter/actions | Bone names/hierarchy/bind rotations, clone/shared disposal, unsupported target, marks/J/Z; asset existence không là acceptance |
| Không có video/motion | T03 resource selectors, T10 mediaUrl/video_cache/SmoothVideo, T11 fetchMotion | Primary QIPEDC/region/blocked, proxy → direct retry, HTTP 404/502/Range; fetchMotion cache có thể giữ null cho non-OK đến reload |
| Stale lexicon/clip/pose | Backend caches mục 3; frontend motion/letter promises; adapter localStorage | Review invalidation/restart/reload, không mở user storage trong audit; đổi JSON không tự hot reload mọi consumer |
| Timing/caption khác animation | T11 parent timer và T07/T08 renderer clocks | Clip vs metadata duration, speed, remaining step timeout, selection while loading; pause không đồng nghĩa freeze toàn 3D |

G package.json khai báo React/Three.js/Vite phục vụ development; renderer dùng Three.js trực tiếp với addons, không suy exact LB dependency versions từ Git manifest. L có compiled frontend, thiếu exact source/build provenance; muốn sửa Portable frontend cần xác lập source/build mapping và release validation riêng.

Cases trên là **đề xuất kiểm thử bảo trì**, chưa chạy hoặc tạo test mới. Runtime/visual acceptance nên kiểm empty/unknown/marked text, resource missing, rapid selection/network failure, two renderers và unmount/reopen khi được giao DEV-DOC-07; không mở rộng thành nghiên cứu NLP/animation/training trong chương này.

## 9. Evidence register và handoff

| ID | Relative source reference tại baseline đã nêu | Symbols / scope |
| --- | --- | --- |
| T01 | [L/app.py](../../app/backend/app.py) | TextToSignRequest, convert_text_to_sign, get_motion, LearnRequest, learn_motion, import_raw_motions; contract chương 04 |
| T02 | [L/text_to_vsl.py](../../app/backend/nlp/text_to_vsl.py) | text_to_vsl_glosses, exact_index, _resolve, _usable, _compound_len, _vocab_item, _letter_item, _spell_items, split_syllable, letter_clips |
| T03 | [L/lexicon.py](../../app/backend/models/lexicon.py), [vsl_dictionary.py](../../app/backend/models/vsl_dictionary.py), [lexicon data](../../app/backend/data/vsl_lexicon.json) | norm_key, gloss_of, load_lexicon, robot_pose_key, motion_id_of, motion_ids, resolve_motion_path, motion_clip, sign_description |
| T04 | [G/build_lexicon.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/build_lexicon.py), [source catalog](../../app/backend/data/sources/qipedc_dictionary.json), [compounds](../../app/backend/data/sources/vi_compounds.txt) | build, split_region, primary/variants/IDs/links; GIT_ONLY builder, không chạy |
| T05 | [L/motion_format.py](../../app/backend/models/motion_format.py), [D0489.json](../../app/backend/data/motions/D0489.json), [letter_clips.json](../../app/backend/data/letter_clips.json) | FINGER_CHANNELS, SIDE_CHANNELS, LAYOUT, frames_to_keyframes; numeric metadata đọc offline |
| T06 | [L/motion_learn.py](../../app/backend/models/motion_learn.py), [retarget_motion.py](../../app/backend/training/retarget_motion.py), [rotation.py](../../app/backend/models/rotation.py), [describe_signs.py](../../app/backend/training/describe_signs.py), [G/motionLearner.js](../../../SIGN8/SIGN_LANGUAGE/src/services/motionLearner.js) | learn, _valid_frames, retarget, extract, learnMotion; không gọi extraction/writes |
| T07 | [G/RobotSigner3D.jsx](../../../SIGN8/SIGN_LANGUAGE/src/components/RobotSigner3D.jsx), [handPoses.js](../../../SIGN8/SIGN_LANGUAGE/src/utils/handPoses.js) | sampleMotion, lerpDeep, applyKeyframe, isTempSpell, getHandPoseByGloss; LB comparison mục 7 |
| T08 | [G/MixamoAvatarSigner.jsx](../../../SIGN8/SIGN_LANGUAGE/src/components/MixamoAvatarSigner.jsx), [Local avatar.glb](../../app/dist/models/avatar.glb) | loadAvatarScene, interpolateTargets, sampleActionQueue, render/reset/cleanup; GLB metadata only |
| T09 | [G/MixamoPoseAdapter.js](../../../SIGN8/SIGN_LANGUAGE/src/utils/MixamoPoseAdapter.js) | createRestPose, getPoseForSymbol, resolveVietnameseSign, createMixamoPlayback, getMixamoBoneName, findMixamoBone |
| T10 | [G/SmoothVideo.jsx](../../../SIGN8/SIGN_LANGUAGE/src/components/SmoothVideo.jsx), [VSLDictionaryExplorer.jsx](../../../SIGN8/SIGN_LANGUAGE/src/components/VSLDictionaryExplorer.jsx), [App.jsx](../../../SIGN8/SIGN_LANGUAGE/src/App.jsx), [L/video_cache.py](../../app/backend/models/video_cache.py) | videoOf, primary media, requestText, ensure_cached, faststart, read_range |
| T11 | [G/TextToSignVisualizer.jsx](../../../SIGN8/SIGN_LANGUAGE/src/components/TextToSignVisualizer.jsx), [api.js](../../../SIGN8/SIGN_LANGUAGE/src/services/api.js), [package.json](../../../SIGN8/SIGN_LANGUAGE/package.json), [LB](../../app/dist/assets/index-Dm3ci2eu.js) | handleTranslate, playFrom, scheduler, robot-only learning, convertTextToVSL, clientSideTextToSign, fetchMotion, mediaUrl; selective compatibility |

Maintenance ưu tiên contracts/selection trước chỉnh animation. Các giới hạn AI rebuild từ chương 09 giới hạn cam kết reproduction/runtime. Final audit đã phân loại REV-12..16 tại [Status](DOCUMENTATION_STATUS.md#review-disposition-rev-01rev-20); không mở rộng nghiên cứu training hoặc sửa animation. Git links theo [layout và pinned-revision fallback](README.md#workspace-và-git-links). Owner APPROVED ngày 2026-12-05 trong phạm vi tài liệu.

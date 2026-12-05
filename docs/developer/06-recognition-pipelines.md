# 06 — Recognition Pipelines

Trạng thái: **APPROVED** · Task: **DEV-DOC-04** · Đối chiếu: **2026-12-04 (Asia/Saigon)**.

Rà soát nội bộ: **DEV-DOC-08** · [coverage/review dispositions](DOCUMENTATION_STATUS.md#final-audit-dev-doc-08) · Owner APPROVED ngày **2026-12-05 (Asia/Saigon)** trong phạm vi tài liệu.

Đọc nhanh: mục 2–4 và 8–11 cho modes, gates và acceptance. Mục 5–6 là đặc tả DTW chuyên sâu; không cần đọc lại phép tính khi chỉ sửa API/UI. [Models](07-models-and-ai-resources.md), [troubleshooting](10-testing-and-diagnostics.md).

## 1. Evidence boundary và thuật ngữ

Local App là đối tượng chính. **L/**, **G/**, **LB**, commit và SHA-256 được định nghĩa tại [Source Compatibility Reference](00-source-baseline.md#source-compatibility-reference). Git `main` tại `c83ae5d41cb029fddef206959f549df7de826d81` cung cấp frontend source trong phạm vi BEHAVIOR_MATCHED; không là exact build provenance. Backend đọc chủ yếu từ L; sáu file lõi IDENTICAL được lưu checksum ở baseline. Source recognition không được thay bằng metrics, README claims hoặc test assertions của Git.

Nội dung dưới đây là **VERIFIED — source/artifact tĩnh**, trừ suy luận về độ bền được gắn INFERRED. Không gọi App/model/matcher, không đọc personal data, không chạy test suite hoặc generator. Kiến trúc/weights tại [chương07](07-models-and-ai-resources.md), training/index preparation tại [chương09](09-data-preparation-and-training.md). Quy tắc evidence/compatibility/lifecycle độc lập tại [Specification](DOCUMENTATION_SPEC.md).

| Bước | Trách nhiệm | Ví dụ |
| --- | --- | --- |
| Segmentation | Chọn đoạn thời gian, onset/tail, complete/preview | Frontend `handleMotionAndSequence()` |
| Gating | Xét dữ liệu có đủ điều kiện nhận diện | Motion, tracking, minimum frames, synthetic-pose guard |
| Recognition | Sinh nhãn/ứng viên và score | Geometry, static head, SSTCN, DTW |
| Validation | Nhãn/reference có thuộc phạm vi cho phép | `word_scope`, topic, region/video provenance |
| Confirmation | Quyết định phát token/speech | Temporal votes, completion, frontend consensus/manual selection |

Prediction, candidate, similarity, probability, backend confirmed và subtitle commit là các khái niệm khác nhau. Score DTW không được hiệu chuẩn như softmax SSTCN; không so chúng như xác suất đúng có cùng ý nghĩa (R01–R09).

## 2. Recognition modes và không gian lớp

| Mode/path | Input và preprocessing | Classifier/matcher | Validation và confirmation |
| --- | --- | --- | --- |
| `letters` landmark API | Hand `[21,3]`, primary từ multi_hands trước; static feature 72 khi cần | `VSLAlphabetClassifier.classify_detailed()` ưu tiên geometry; head 22 chỉ khi NO_MATCH/UNKNOWN; diacritic FSM | Allowed alphabet 29; conflict/invalid không tự chuyển sang head; temporal votes, camera hold, release/exit guard, token replacement/TTS |
| `digits` landmark API | Hand `[21,3]`, timestamp seconds; không dùng SSTCN | `VSLDigitClassifier` cho 0..9, detector 10, zero fallback | Chỉ digits; detector 10 có buffer/cooldown riêng; temporal votes cho 0..9, camera hold; output 10 có thể thay token 1 |
| `words`, `live_words=true` sequence API | `[T,75,3]`; motion gate, QIPEDC feature variants; SSTCN có điều kiện | DTW/tier/recovery; conditional SSTCN ambiguity tie-break hoặc fallback; QIPEDC corroboration | Scope/video/topic, quality, completion; backend thường không chốt token; frontend votes/manual/duplicate handling |
| `words`, non-live sequence API | Minimum length → motion gate → SSTCN; API thường chọn last 30 | `predict_sequence()` | Scope/SSTCN quality guards; `confirm=True`, backend cooldown; UI vẫn xét response |
| General/compatibility landmark | `sentence`, None hoặc landmark words; hand geometry/feature 72 | Dual-hand rules → single geometry; legacy `letters_numbers` có digit arbitration; MLP nếu weights hợp lệ | Legacy letter filtering/masking, ensemble, temporal confirmation; không phải live words DTW path |
| Practice | Recording của entry/video đã chọn | `qipedc_practice.compare_recording()` | Chấm selected reference; không là tìm toàn vocabulary và không có cùng live acceptance |

Sự tồn tại nhánh compatibility là LEGACY nhưng còn reachable; exposure UI ngoài letters/digits/words chưa được khẳng định. Mode tên `words` ở landmark API không biến một frame thành SSTCN sequence (R01/R02).

| Không gian | Input / output | Mapping và giới hạn |
| --- | --- | --- |
| Static head 22 | 72 features → 22 base letters | `STATIC_CLASSES_22=[A,B,C,D,E,G,H,I,K,L,M,N,O,P,Q,R,S,T,U,V,X,Y]`; không có 7 chữ có dấu; caller chỉ cho một phần output làm fallback |
| MLP 84 | 72 features → 84 logits | `sign_model.CLASSES`:27 historical alphabet +56 vocabulary +NEUTRAL; không là alphabet 29 của UI hoặc SSTCN 102 |
| SSTCN historical 102 | `B×3×30×75` → 102 logits | `SIGN_DICT_102`:29 letters indices 0..28, 10 digits 29..38, 63 words 39..101; UNKNOWN index 102 là sentinel, không thêm một logit |

### 2.1. Static classification và temporal acceptance

Static feature 72 =63 wrist-centered xyz/palm-scale coordinates +4 pair distances (thumb–index, index–middle, thumb–middle, thumb–pinky) +5 boolean extension states. `palm_scale=distance3D(P0,P9)`; nếu <1e-5 hoặc không finite dùng 1. Shift/scale xử lý point thiếu/nonfinite về 0. `finger_curl=clip(1-dist(TIP,MCP)/(dist(TIP,PIP)+dist(PIP,MCP)),0,1)`. `extract_dual_hand_features()` **trả feature của primary**, kèm dual_meta; không concatenate thành 144 chiều. Geometry classifier có các feature/rules riêng; không gọi mọi normalized vector là DTW features (R02/R03).

Letters: geometry MATCH hợp lệ thắng head. Head fallback tập `{A,D,E,O}` floor `.70`; supplemental `{G,H,K,M,N,P,Q,R,U,X}`, K/Q/R floor`.75`, còn lại`.70`, constructor có override. Có loop guard chặn A khi `d_TI<=.30 && d_TW<=1.05`, và mirror retry có điều kiện cho G/H quanh wrist. Head MATCH không đủ nếu output ngoài tập cho phép; CONFLICT/INVALID_INPUT không đi vào NO_MATCH fallback (R02/R04).

FSM nối 5 nhóm `A→Ă/Â`, `E→Ê`, `O→Ô/Ơ`, `U→Ư`, `D→Đ`; states IDLE → BASE_CANDIDATE → BASE_STABLE → DIACRITIC_CANDIDATE → DIACRITIC_CONFIRMED → COOLDOWN, có transient/competing-label paths. Caller đặt base stable>=3 frame và .10s, search<=1.50s/35 frames; circumflex lift `.032` camera stream, `.020` nhánh khác. FSM dùng chuyển động so baseline và các finger metrics, không phải head có 29 lớp. Khi confirm dấu, có thể thay base token cuối cùng cùng session/trial trong 2.5s; TTS base A/E/O/U/D được giữ chờ release/dấu. Không suy ra mọi token được phát âm ngay lúc confirmed (R02/R05).

Temporal voting dùng history chứa `(sign,confidence)`, chỉ đếm phiếu đủ recognizer threshold mặc định`.70`; `vote_req=max(1,(window+1)//2)`. Letters/digits thông thường window 7 → 4 phiếu; pilot hoặc modes khác window 10 → 5. **Camera batch clone mặc định gán window 10** trước `_predict_landmarks_impl()`, nên không mô tả mọi camera stream là 4/7. Explicit constructor/attribute có thể thay cửa sổ. Camera letters còn cần cùng shape/confidence được giữ >=`.21s`, digits 0..9 dùng`.28s`; diacritic có nhánh ngoại lệ. H/K/I/U/T/S/P/Q/O/R/X có history pruning khi nhãn rõ; không phải vote thuần túy trên lịch sử bất biến (R02).

Digits: classifier geometry dùng distances/palm ratios, curls và angles (độ), trả MATCH/NO_MATCH/CONFLICT/INVALID. Zero có nhánh riêng, không đồng nghĩa static alphabet O là chữ số. Detector 10 dùng angle `atan2(indexTIP.x-indexMCP.x, -(indexTIP.y-indexMCP.y))`, unwrap span>=40°, >=4 frames, duration>=.30s trong tối đa 1.20s, cooldown 1.5s; observing từ 20°. Ba ngón ngoài phải tucked theo distance/wrist-indexMCP scale<=.88. Recognized 7 reset detector 10; đang observing có thể hoãn 1; detected 10 có thể replace 1 gần đó thay append 10. Không dùng digit_aggregator như đường active của digits này (R02/R06).

General/legacy ensemble: dual rule>=.85 thắng, sau đó selected geometry>=.85, sau đó MLP>`.6`, rồi fallback geometry/confidence. Letter filter mask logits>=27 và kiểm label allowlist; `letters_numbers` còn cho digits 1..9. **Ở legacy arbitration cho 1/2/6, `expected_sign==digit_sign` có thể tác động lựa chọn**, dù comment tổng quát nói expected_sign chỉ để logging. Không mở rộng nhận định “ground truth không vào classifier” sang nhánh compatibility này; chưa thay source hoặc kiểm thử ảnh hưởng (R02).

```mermaid
flowchart LR
    I["Landmark request"] --> M{"Mode"}
    M -->|"letters"| A["Geometry then gated head22"]
    A --> F["Diacritic FSM and allowed29"]
    M -->|"digits"| D["Digit geometry / zero fallback / temporal10"]
    M -->|"general or legacy"| G["Dual and geometry / conditional MLP84"]
    F --> V["Branch-specific votes, hold and release"]
    D --> V
    G --> V
    V --> O["Prediction and optional token / TTS event"]
```

Căn cứ R01–R06; không mô tả sequence API trong sơ đồ này. Mermaid chưa render.

## 3. Preprocessing và quality/motion gates

### 3.1. Preprocessing riêng theo pipeline

| Pipeline | Thực hiện | Orientation/missing/temporal |
| --- | --- | --- |
| Static hand | Wrist-centered, 3D palm scale P0 → P9; feature 72 và geometry features | Không có body normalization hoặc resample 30; mirror retry chỉ nhánh có điều kiện |
| Historical SSTCN | V1: raw image-normalized xyz; sanitize nonfinite; trim có điều kiện; resample 30 | Không mặc định body-centric v2. Legacy words 102 có reflect single-left khi right không hiện và left xuất hiện>=60% frames |
| SSTCN v2 support | `normalize_sequence_tjc_v2()` khi checkpoint metadata version>=2 | Zero lower pose 23..32; center theo shoulders/frame, chia median 2D shoulder width/sequence, fallback one shoulder/pose/all-valid mean và span; missing zero giữ zero |
| QIPEDC live | `_visible_clip` → `_fill_short_gaps(...extended=True)` → body normalize → active hands → mouth/y scale → feature 28 → variant 24 | y/aspect trước body normalization; unilateral left reflect; observed masks và trim penalties; các reference có mirrored variants riêng |
| QIPEDC practice | `_visible_clip` → gap repair không extended → body normalize → 30 **nearest-index samples** | Wrist xy +palm-normalized shape; z shape×.4; mirror/either_hand đổi reference. Không dùng feature 28/live index distance |
| Personal references | `save_reference()` kiểm finite 10..180 và motion, gọi live `_variants()` | Lưu features/observed/penalties trong NPZ theo profile/entry; không fine-tune weights hoặc dùng pipeline SSTCN v2 tự động |

Body normalization tính valid trước khi trừ tâm, chỉ transform joints có dữ liệu. Center shoulder midpoint 3D nếu đủ hai vai; scale median shoulder width **2D** trên sequence, fallback median XY span hoặc 1, floor 1e-4. “Body-centric” không có nghĩa camera rotation/viewpoint invariant. QIPEDC sửa y về image-width units nhưng z vẫn là giá trị tracker; không dựng hệ đo 3D vật lý chung giữa pose và hand (R03/R07/R08).

### 3.2. Gates và đại lượng

Ký hiệu `P_q` là percentile q theo thời gian; `H[t,h]` là tracked-hand mask: cả vai 11/12 có nonzero xyz, shoulder XY span>1e-4 và wrist global 33/54 nonzero xyz. “Observed” ở live features sau repair có thể bao gồm reconstructed joints; “measured” giữ mask trước repair (R07/R08).

| Gate / symbol | Đại lượng và threshold (unit) | Pass/fail / reason |
| --- | --- | --- |
| `_visible_clip()` | Array finite `[T,75,3]`, T>=4; >=4 frames `H.any` | Trim ngoài first..last valid; fail → ValueError, gate chuyển `insufficient_landmarks` |
| `analyze_live_words()` motion | Với từng hand>=4 tracked frames, >=4 wrist y<=.78 trong body units; `E=mean_j \|\|P95(hand_j.xy)-P5(hand_j.xy)\|\|2` | E>=.08 nếu median wristY<=.55 và n>=6, nếu không E>=.16; ít nhất một tay pass |
| Static-hold rejection | Raised subset>=8; steps=max displacement joints 0/8/12; `stillFrac=mean(step<.012)`; raised extent cùng công thức E | Nếu stillFrac>=.75 và raised E<.11, không cho side đó tạo motion; fallback low-motion vẫn được xét |
| `_has_low_signing_motion()` | >=8 tracked waist frames y∈[.62, 1.40]; >=4 adjacent fingertip max steps>=.025; whole-hand extent>=.20 và wrist-relative tip articulation>=.13 | Cho waist-level articulated motion vượt raised requirement; mọi khoảng cách là body units, steps mỗi adjacent frame |
| Gate outcome | Có side motion hoặc low-signing motion | Không → `no_motion`; có → `motion_detected`; timestamps bị bỏ trong helper này, không là vận tốc/s |
| API minimum length | Non-live min 12 khi allowShort, còn lại 30; live SSTCN short min 12 **chỉ khi body flag is True**, nếu không 30 | Short non-live early NEUTRAL; live chưa đủ fallback length có thể vẫn DTW hoặc candidate |
| SSTCN synthetic pose | Default shoulders allclose với `[.65,.45]/[.35,.45]` atol 1e-3; hoặc reported engine hands/source fallback; hoặc>=25 active pose joints meanXY std<1e-4 | Fail `hands_fallback_pose_blocked`; kiểm trên arr đã resample 30 |
| SSTCN missing pose/hands | Whole-pose zero>n//2; hoặc cả hai hand groups zero ở toàn bộ n frames | `holistic_pose_missing` / `both_hands_missing`; không nhầm “thiếu một tay” là fail toàn bộ |
| Live `_variants()` raised | Wrist bodyY<=.70 nếu hai ends low, nếu không threshold 1.12; query raised count<6 cần low-signing articulation | Fail `hands_never_raised_into_signing_space`; reference có điều kiện khác |
| Live active-hand selection | Movement=mean joint norm(P95−P5) trên seen XY; >=.065 khi median wristY<=.55, nếu không>=.075; >=.23*max(sideMovement); passive wristY>.85 bị loại khi phía kia raised<=.70 | Không active → variants fail; trace string `no_active_hand_below_0.09` là marker cũ, **không phải threshold hiện hành .09** |
| Live tracking coverage | Query >=7 tracked selected-hand frames, coverage>=.70 giữa first..last; reference>=4, coverage>=.35 | `too_few_tracked_frames_<7` / `low_tracking_coverage_<0.70`; trace names không encode hết reference exception |
| Missing partner guard | `_has_untracked_raised_hand()` cần>=8 single frames; plausible second wrist>=max(8, .70*visibleFrames), normalized shoulder-relative partner P90−P10 norm>=.12 | Fail status `lost_hand_during_interaction`; chi tiết geometry ở đoạn dưới |
| Interaction loss | `lost_hand_during_interaction`: >=2 close-pair frames, >=8 visible sau first pair, pair coverage<.60 | Có thể chặn SSTCN fallback sau DTW miss; không là mọi hand dropout |
| Scope | Allowed IDs, class mapping, topic và eligible QIPEDC video | Invalid → `scope_rejected`, reason cụ thể từ `word_scope`; không tự chọn runner-up ngoài contract |
| Practice coverage | Hand-any mean>=.65; nếu mọi references yêu cầu hai tay (`raised-both ratio>=.60`) thì query pair ratio>=.35 | `tracking_gaps` / `missing_both_hands`; matched nếu distance<=.28 |

Missing-partner geometry dùng isotropic XY: shoulder span>=.08; observed hand cách pose wrist gần nhất<=.30 span; partner x∈[.03, .97], y>=.03/aspect; cả hai wrists<=shoulderY+.32 span, height difference<=.38 span, gap∈[.35, 1.55]span. Motion partner đo sau trừ shoulder center/chia span. Interaction-loss close pair là gap<=.85 shoulder width; release segmentation riêng dùng shoulderY+.80 width×aspect và ba released frames liên tiếp. Các helpers này không nhận diện từ cụ thể (R08).

Live active selection còn xét measured tracks: nếu cả hai active nhưng measured pair<3 và side ngắn hơn `<max(5,ceil(.20*maxMeasured))`, bỏ side ngắn. Có thể ép bilateral khi cả hai obs>=2 **và** sustained (`minObs>=max(6,int(.24*T))`, max median wristY<=.70) hoặc clasp (`minObs>=4`, measured pair>=3 có gap<=.72 ở>=3 frames), đồng thời measured pair>=2. Không diễn giải trace `bilateral_forced_by_2frame_rule` thành “chỉ cần bất kỳ hai frame có tay thứ hai” (R08).

### 3.3. Gap repair và resampling

Backend `_fill_short_gaps()` copy và chia y cho aspect. Vai gap nội bộ<=3 frames được linear interpolate. Hand gap<=2 có thể linear; nếu có pose wrist nonzero/raised suốt gap thì interpolate wrist path kèm endpoint wrist error và hand shape; giới hạn pose-gap 2 ở practice/motion gate, **12 ở live `_variants(...extended=True)`**. Tip spike>`.65*medianShoulderWidth` tính từ MCP được thay bằng `DIP+(DIP-PIP)`. Extended còn tái tạo leading/trailing passive hand khi pose displacement<=.12 shoulder width và anchor error<=.22 width; tail có half-angle rotation clamp±.40 rad. Không có timer ms tương đương những frame limits này (R07/R08).

SSTCN linear resample dùng `linspace(0,T-1,30)` và interpolation; timestamps cùng length thì target times đều giữa first/last, `searchsorted`, weights clip[0, 1]. Nếu first/last không tăng dùng index resample; **không có semantic validator bắt mọi timestamp nội bộ tăng** ở sequence request. Short trimming trước resample khi allowShort và T>=14: giữ min 12, cắt tối đa 6 tail frames zero hands hoặc wrist dy>.015/frame (pose fallback y>.4); comment “acceleration” không đúng với phép đo first difference. Practice/live `_variants` dùng nearest-index sampling, không cùng interpolation này (R02/R03/R07/R08).

## 4. SSTCN inference contract

`recognize_sequence()` gọi `predict_sequence()` khi nhánh length/gate cho phép; live QIPEDC match có thể trả trước. Model loader mặc định `sign_sstcn_attention_model.pth`, SHA-256 `2a8ddcc4d06c4f23aa7910caf77371848034dcdf8f4749d134c5894764cf9697`, metadata historical, preprocessing fallback **v1**. V2 chỉ khi metadata checkpoint yêu cầu; không gán reconstructed candidate metrics cho historical (R01/R02/R09).

1. Chuyển float32, nhận `[T,75,3]`, `[T,225]` và một số reshape compatibility theo số phần tử. Error text “T>=4” không là effective minimum: thực tế min 12/30 trước inference. Shape sai trả inner `success:false`; nonfinite được sanitize0.
2. Trim tail có điều kiện, resample 30; words kiểm synthetic pose/missing tracking sau resample. Đây có thể làm zero mask khác raw frames.
3. V1 giữ raw xyz; historical words 102 single-left reflection swap semantic joints và x → 1−x chỉ với present joints. V2 body normalize theo metadata. Tensor float32 **`1×3×30×75`** trên model device.
4. Forward logits trước scope-index selection. Softmax trên **toàn bộ output classes**, sau đó chọn allowed indices/top-k<=5; **không renormalize trong allowed subset**. Words yêu cầu selected top 1 cũng là global argmax; class ngoài scope thắng không được thay bằng allowed runner-up có confidence được nâng giả.
5. `allowed_sstcn_word_indices()` kết hợp checkpoint mapping, eligible IDs, topic và override scope. Không eligible → NEUTRAL/scope_rejected. Đủ threshold và global winner mới resolve/validate result scope. `top_k` có thể vẫn tồn tại khi sign NEUTRAL; API lọc tiếp top-k.
6. `confirm=True` và nhãn khác last hoặc elapsed>`cooldown_sec` mặc định 1.2s mới append backend token. Live gọi confirm=False; frontend chốt riêng. Catch exception trả `{success:false,error}` trong outer API có thể vẫn HTTP 200/`success:true`.

Historical labels 0..101 không là toàn bộ allowed vocabulary; approval/video provenance có thể loại một số word classes. Không suy ra102 lớp là 102 từ nhận diện hiệu quả. `UNKNOWN/index=num_classes` là reject sentinel. Mapping/architecture/weights tại [chương07](07-models-and-ai-resources.md).

## 5. DTW 28D feature specification

### 5.1. Baseline và notation

`FEATURE_DIM=28` **mỗi tay**, `FRAMES=24`. Bundled index: uni `(4695,24,1,28)`, bi `(19096,24,2,28)` float16; observed bool tương ứng bỏ trục 28. Runtime feature generation float32. Schema:

```text
qipedc-geometry-v5/24/28/0.36,0.54,0.56,0.96,0.36,0.12,0.24
```

Comment layout còn ghi v3 nhưng **`index_feature_schema()` và artifact là v5**. Legacy 14D loader chỉ là compatibility path, không dùng để đặc tả index này (R08).

Ký hiệu bên dưới định nghĩa đúng các primitive trong `_compute_hand_features()`:

- `P_j`: joint hand j trong **body-normalized** coordinates sau gap repair; `m=mean(bodyPose9,10).xy` là mouth anchor.
- `s_y=clip(median(-m_y)/.45,.78,1.45)` khi mouth landmarks hợp lệ và median span>.15, còn lại 1. `Q(v)=v*[1,1/s_y]` chỉ áp dụng XY position/contour/velocity, không tất cả 3D shape channels.
- `w=Q(P0.xy-m)`; `t=Q(median(P4,P8,P12,P16,P20).xy-m)`. Đây là **coordinate-wise median**, dù biến/comment dùng “mean/centroid”.
- `p2=max(.04, ||P9.xy-P0.xy||, .55*median_tip ||Ptip.xy-P0.xy||)`; `p=max(p2,||P9-P0||3D)`.
- `e_v=unit(P9-P0)`, `e_u=unit((P5-P17)-dot(P5-P17,e_v)*e_v)`, `e_n=cross(e_u,e_v)`; norms<=1e-4 cho zero axis. Bilateral anatomical left normal được nhân−1. Unilateral left đã reflect x trước bước này.
- `u_j=clip(dot((Pj-P0)/p,e_u),-2,2)`, `v_j=clip(dot((Pj-P0)/p,e_v),-2,2)`.
- `V(a)` là masked adjacent-difference average, temporal smoothing `.25/.50/.25` ở interior và clip±.30; chi tiết sau bảng.

Tất cả 28 output của hand bị mask về 0 khi `observed=false`. Unit là **không thứ nguyên**; “body/mouth XY” nghĩa shoulder-normalized, thêm y scale, không phải pixels/mét. “Palm ratio” nghĩa đã chia p; “per sample” velocity không là m/s. Trọng số là hệ số nhân feature trước distance, **không phải phần trăm đóng góp**.

### 5.2. Feature index 0..27

Mỗi dòng là giá trị **đã nhân weight lưu trong index**. `H` trong source column là `_compute_hand_features()` ở R08; contour/velocity được `_variants()` tính lại sau resample 24, ký hiệu `V24`.

| Index | Tên / nhóm | Landmark và công thức output | Hệ tọa độ / unit / normalization | Missing / source |
| ---: | --- | --- | --- | --- |
| 0 | wrist x | `.36*w.x`, P0−mouth | Body/mouth XY, dimensionless, shoulder scale | hand mask → 0; H |
| 1 | wrist y | `.36*w.y` | Như 0, chia thêm s_y | hand mask → 0; H |
| 2 | median fingertip x | `.54*t.x`, tips 4/8/12/16/20 | Body/mouth XY, dimensionless | hand mask → 0; H |
| 3 | median fingertip y | `.54*t.y` | Như 2, chia thêm s_y | hand mask → 0; H |
| 4 | wrist contour x | `.56*(w.x-median_seen(w.x))` | Window-centered body/mouth units | Chỉ seen frames góp median; H/V24 |
| 5 | wrist contour y | `.56*(w.y-median_seen(w.y))` | Window-centered, y/s_y | Như 4; H/V24 |
| 6 | fingertip contour x | `.56*(t.x-median_seen(t.x))` | Window-centered body/mouth units | Như 4; H/V24 |
| 7 | fingertip contour y | `.56*(t.y-median_seen(t.y))` | Window-centered, y/s_y | Như 4; H/V24 |
| 8 | wrist velocity x | `.96*V(w.x)` | Displacement/sample trên normalized 24 time | Adjacent pairs cần observed; H/V24 |
| 9 | wrist velocity y | `.96*V(w.y)` | Như 8, y/s_y | Như 8; H/V24 |
| 10 | fingertip velocity x | `.96*V(t.x)` | Như 8 | Như 8; H/V24 |
| 11 | fingertip velocity y | `.96*V(t.y)` | Như 8, y/s_y | Như 8; H/V24 |
| 12 | palm axis e_v.x | `.36*e_v.x`, P9−P0 | Body XYZ unit direction, dimensionless | Degenerate axis → 0; hand mask; H |
| 13 | palm axis e_v.y | `.36*e_v.y` | Như 12, không chia s_y | Như 12; H |
| 14 | palm axis e_v.z | `.36*e_v.z` | Như 12 | Như 12; H |
| 15 | palm normal e_n.x | `.36*e_n.x`, orthogonalized P5−P17 × e_v | Body XYZ direction; bilateral left sign correction | Degenerate basis → 0; H |
| 16 | palm normal e_n.y | `.36*e_n.y` | Như 15 | Như 15; H |
| 17 | palm normal e_n.z | `.36*.78*e_n.z` | Như 15; **additional Z factor .78** | Như 15; H |
| 18 | thumb lateral | `.12*u_4` | Palm-local basis, /p, clip±2 | Hand mask; H |
| 19 | thumb longitudinal | `.12*v_4` | Palm-local basis, /p, clip±2 | Hand mask; H |
| 20 | index longitudinal | `.12*v_8` | Palm-local basis, /p, clip±2 | Hand mask; H |
| 21 | other fingertips longitudinal | `.12*median(v_12,v_16,v_20)` | Palm-local basis, /p, clip±2 | Hand mask; H |
| 22 | index extension | `.24*clip((\|\|P8-P0\|\|-\|\|P6-P0\|\|)/p,-.60,.90)` | 3D palm ratio, rotation/reflection invariant primitive | Hand mask; H |
| 23 | middle extension | `.24*clip((\|\|P12-P0\|\|-\|\|P10-P0\|\|)/p,-.60,.90)` | Như 22 | Hand mask; H |
| 24 | ring extension | `.24*clip((\|\|P16-P0\|\|-\|\|P14-P0\|\|)/p,-.60,.90)` | Như 22 | Hand mask; H |
| 25 | pinky extension | `.24*clip((\|\|P20-P0\|\|-\|\|P18-P0\|\|)/p,-.60,.90)` | Như 22 | Hand mask; H |
| 26 | thumb openness | `.24*clip(.35*(d46-.45)+.25*(d45-.50)+.20*(d49-.65)+.30*dir_u,-.60,1)` | `d4j=\|\|P4-Pj\|\|3D/p`; `dir_u=dot(P4-P2,e_u)/\|\|P4-P2\|\|` | direction norm<=1e-4 → 0; hand mask; H |
| 27 | finger spread | `.24*.80*clip(median(\|\|P8-P12\|\|,\|\|P12-P16\|\|,\|\|P16-P20\|\|)/p,0,1.50)` | 3D palm ratio, dimensionless | Hand mask; H |

Hand presence là mask theo group/wrist, không phải validity riêng của từng finger. Một finger lỗi vẫn có thể tác động median/orientation/state; gap repair và geometry guards giảm một số trường hợp, không bảo đảm sửa mọi point. Nếu mouth thiếu, source vẫn lấy trung bình 9/10 và s_y fallback; không có cơ chế suy lại mouth anchor đầy đủ trong feature function.

`_masked_velocity(a,o)`: adjacent step `d_i=a[i+1]-a[i]` chỉ khi cả hai masks true; mỗi sample lấy trung bình những adjacent steps hợp lệ tới nó (đầu/cuối có một); interior được smooth `.25*prev+.5*current+.25*next`, mask output rồi clip±.30. Sau nearest resample 24, `_variants()` dựng lại positions từ first 4 weighted features, recompute median contour và velocity. Vì vậy velocity là signed displacement trong normalized duration 24, không chia delta timestamp và không trực tiếp cùng đơn vị `maxWristSpeed` frontend (R08).

### 5.3. Variants, observed masks và penalties

Sau active-hand/tracking gates ở mục 3, mouth anchor/y scale được tính. Query bilateral có thể mask trailing passive hand nếu >=6 low/stationary tail frames và>=6 paired frames trước đó, height-gap/active-tail conditions đạt; không coi mọi two → one tail là mất tracking. Unilateral chỉ giữ tracked frames; bilateral giữ span first..last và per-hand masks. Unilateral left nhân x−1 cho hands/mouth trước feature computation (R08).

| Variant rule | Implementation / penalty |
| --- | --- |
| Query basic trims | Start/end cuts `{0,floor(U/6)}` kết hợp nếu còn>=4; penalty `.020` nếu có cut, không cộng `.020` hai lần cho hai ends |
| Reference trims | Start cuts `{0,floor(U/12)}`, end 0; compact reference chỉ 0; studio-transit trimmed variant có thể thêm penalty 0 |
| Query active trims | `_active_motion_trims()` chọn motion bursts từ weighted position differences và padding; thêm variant chưa có, penalty`.012`; thresholds chi tiết ở mục 6.3 |
| Resample | Mỗi trim lấy 24 nearest indices bằng `rint(linspace(start,U-end-1,24))`; observed lấy cùng indices |
| Bilateral reference mirror | Đổi thứ tự hands và nhân vector `REFLECT_X`28D; duplicate observed, tile penalties |
| Unilateral query mirror | Khi >=8 seen, tip x span>=.22: thêm x-reflected variants với penalty gốc+`.022` |
| Reference/query penalties | Cộng sau normalized DTW và phase/path penalties; không biểu diễn uncertainty như probability |

`REFLECT_X` đổi dấu các X trong 0..11 và e_v.x/e_n.x ở 12/15; giữ các palm-local/finger-state channels. Đây là transform source cho feature space, không thay bằng quy tắc mirror hình học tổng quát không kiểm chứng. Hai tay được giữ thành trục H=2, distance tính trên hand correspondence và masks; không flatten thành một hand 56D rồi chia đôi tùy ý.

## 6. DTW matching algorithm

### 6.1. Index, eligibility và coarse screening

`index_path()` chọn seed env → cache/practice → bundled seed trong điều kiện default cache; kiểm `_compatible_index()` trước chọn. Index có `feature_schema` phải khớp chính xác string hiện tại; không schema chỉ chấp nhận legacy 14D. `_load_index_cached(path,mtime)` đọc với `allow_pickle=False`, các bucket có IDs/features/observed/penalties/var_to_entry/coarse; float16 được chuyển float32 theo nhu cầu. Source có `_expand_legacy_features()` nhưng bundled baseline không đi qua legacy 14D (R08; storage precedence tại [chương03](03-configuration-and-storage.md)).

Bucket H=1/2 được chọn theo query active hands. Loader còn `_project_idle_waist_bilateral_to_uni()` tạo view unilateral từ bilateral idle/passive hand; vì vậy raw array count trong NPZ không phải count mọi runtime bucket sau transform. Tạo thêm contour/core/relative coarse views, squared norms, priority_sub; không ghi lại NPZ trong loader. Query/extra references qua `_index_feature_view()` để theo view legacy/current tương ứng; index hiện tại giữ feature 28 (R08).

Eligibility từ `word_scope`: non-word/fingerspelling hoặc historical index<39 bị loại; QIPEDC video ID `D/W+digits` không suffix (Nationwide) hoặc N (South) đủ điều kiện, B/T hoặc GT chưa verified bị loại; aliases cần seed provenance. Live allowed scope là `(indexed IDs ∪ builtins) ∩ eligible word entries`, thêm extra được validate và topic/category filter theo caller; topic không có eligible words trả empty set, không tự quay toàn vocabulary. API không dùng `include_pending_gt_sstcn=True` cho camera words. Index ID có mặt chưa đủ chứng minh candidate eligible (R01/R10).

`_coarse_pool()` reshape 24 thành 6 bins×4 frames, mean theo observed trong mỗi bin, denominator floor 1. Stage 1 tính Euclidean norm trên weighted features, mean bins/hands rồi cộng query/reference penalties; lấy min theo query variants và reference variants mỗi entry. Chọn tối đa 24 **entries** bằng argpartition, không phải24 reference variants hoặc top 24 softmax. Coarse không dùng full pairwise observation penalty của DTW; nó chỉ sàng lọc và có thể loại candidate trước exact scoring. Nếu allowed entries<=24, dùng tất cả. Các recovery branches có thể union thêm candidates từ transformed coarse views (R08).

`_score_templates()` chỉ score cùng hand count, gom tối đa 16 entries/batch và 96 template variants khi có thể (entry đầu có thể vượt 96); tính min reference variants cho từng query variant, rồi ranking entry dùng min query variants. Không lấy average mọi template của một từ (R08).

### 6.2. Local cost, recurrence và distance aggregation

Cho query variant a, reference variant b, hand h, frame i/j; `f` đã nhân base weights và có thể nhân branch weights. Đặt `o`=observed, `K=sum_h(o_s && o_r)`, `X=sum_h(o_s XOR o_r)`:

```text
L(i,j) = [sum_h 1[both observed]*min(||f_s(i,h)-f_r(j,h)||2,3)
          + .10*X] / max(1,K) + .70*1[K=0]

D(0,0)=0, các ô ngoài biên=+infinity                         [closed mode]
D(i,j)=min(D(i-1,j-1)+L(i,j), D(i-1,j), D(i,j-1)) + L(i,j)
       =min(Ddiag+2L, Dup+L, Dleft+L)
d_DTW=D(24,24)/(2*24), chỉ cập nhật |i-j|<=7

distance(a,b)=d_DTW + phasePenalty(a,b) + pathPenalty(a,b)
              +queryCutPenalty(a)+referenceCutPenalty(b)
entryDistance=min_{a,b của entry} distance(a,b)
```

Cost dùng Euclidean norm, không squared distance tổng và không chia 28. Shared hands được mean qua K; mismatch phạt ngay cả khi reference/query chỉ một bên có hand. Khi không shared, có extra`.70` (và XOR penalty nếu có); **hai phía cùng missing không được miễn cost** trong live matcher. Đây khác practice `_distance()` ở mục 7 (R08).

Open mode dùng band `|i-j|<=9`; initialize `D(0,j0)=j0*2*.22`, j0=0..5, còn cột 0 ngoài origin vẫn infinity. Kết thúc lấy `min_{j1=19..24}(D(24,j1)+(24-j1)*2*.22)/(48)`. Chỉ cho skip tối đa 5 **reference** lead/trailing frames, query vẫn phải đi hết 24; không là unrestricted subsequence DTW hoặc cho phép bỏ mọi đoạn giữa (R08).

| Phase mode | Penalty / weighting thực tế |
| --- | --- |
| `full` | Dùng channels `[1,3,4..27]` cho start 2/end 2 frames. Với mỗi cặp frame có hand chung: norm clip 3, max qua hands rồi min qua các cặp start/end. Start penalty=`min(.16,.45*max(0,startMismatch-.34))`; end=`min(.36,.90*max(0,endMismatch-.28))` |
| `none` | Không thêm phase/path penalty; vẫn closed DTW band 7 và cut penalties |
| `open` | Open DTW band 9 như trên; không full start/end penalty |
| `finger_end` | End query 2/reference 3, dims 12..27; mask shared, max hands/min frame pairs; penalty`.85*max(0,endFingerMismatch-.38)` |
| `signing_path` | Nhân `UNILATERAL_PHASE_WEIGHTS` trước local cost, thêm end-finger penalty và path penalty. Path 8 gồm median first 5/end 5 tipXY, end−start, P90−P10. Penalty=`sum(max(0,abs(pathS-pathR)-[.14,.20,.18,.24,.17,.24,.18,.25])*[.125,.05] repeated4)` |
| `bilateral_spacing` | Dùng relative features; thêm end-finger penalty và`.60*mean(max(0,abs(gapProfileS-gapProfileR)-.12))`; profile là P20/P50/P80 inter-tip gap, chỉ hợp lệ khi>=8 paired samples |

Mask trong phase penalty dùng zero cho cặp không có chung hand trước reduction; vì vậy thiếu overlap có thể làm phase penalty nhỏ, được bù bằng local cost/tracking guards ở nơi khác. Không khẳng định phase check tự xác nhận đủ mọi pha cử chỉ (R08).

Relative transform trừ `.85*interHandMean` **chỉ first 4 position channels**, sau đó nhân `HAND_SHAPE_WEIGHTS=.78*[.55,.30,.55,.30,.75,.75,.85,.85,.95,.95,1.05,1.05,1.45×10,1.65×6]`. Contour/velocity/shape vẫn giữ. Boundary transform repeat `[.80,.40,1.35]` cho `[4,8,16]` dimensions. Phase repeat `[.65,.50,.35,1.23]` cho `[4,4,4,16]`, positions y indices 1/3 nhân thêm`.64`. Contour và core branches có vectors riêng trong source; **base weights vẫn đã áp dụng trước các vectors này** (R08).

### 6.3. Ranking, tiers và recovery branches

`_evaluate_tier()` rank ascending distance, cần best nằm trong threshold **và** cách runner-up đủ separation; một candidate không có runner dùng điều kiện tương ứng branch. `match_live_words()` có thể chạy priority/common trước full vocabulary, rồi `finish()` xử lý unilateral core/phase, bilateral spacing/boundary và personal examples. Không chỉ là “top 1 DTW <.36” (R08).

| Branch | Điều kiện/threshold quan trọng | Acceptance hoặc rejection |
| --- | --- | --- |
| Ordinary unilateral | Common max`.36` (gap>=.075 nâng`.39`); rare`.275` (gap>=.075 nâng`.35`) | Separation theo best d: <=.18 → .015, <=.24 → .026, .24<d<.30 nội suy tới.045, còn lại.045 |
| Ordinary bilateral | Common max`.52`; rare`.44`, rare gap>=.085 nâng`.50` | Separation d<=.24 → .035, .24..38 nội suy tới.075, >=.38 → .075; weak overlap có thể chặn dù range/gap đạt |
| Priority best vs rare runner | Best<=.28 uni hoặc.40 bi | Min separation có thể hạ tới.015 uni/.025 bi; đây là ưu tiên vocabulary, không thêm feature |
| Weak overlap | Bi rare hoặc best>.35: repaired paired<10 hoặc min obs<10; best>.35 và raw pair<3 cũng weak. Uni rare best>.22 cần raw maxObs>=12 | Trace `bilateral_too_few_paired_frames`/`unilateral_rare_too_short`, tiếp recovery nếu phù hợp |
| Unilateral contour | >=16 observed, excursion>=.16; distance max.28 common/.19 rare; sep.028 nếu d<=.20, còn lại.038 | Rare cần>=2 agreed trims; full/no-phase trajectory<=.48 common/.36 rare; trả hand_shape, có thể cần manual |
| Bilateral shared-height align | Ordinary out-of-range nhưng best<=.85, paired sampled>=8 và raw>=5 | Shift bodyY tối đa±.45 shoulder units, penalty`.10*abs(shift)`; giữ X/spacing; dùng range/gap của tier, không unrestricted translation |
| Bilateral hand shape | Paired>=12; clasp special có thể>=7; max.36 common/.26 rare, nếu paired<15 hạ<=.24 trừ clasp | Separation.045, có nhánh.032/.020; rare>=2 agreed trims; full trajectory consistency<=.60 common/.48 rare, raw pair<3 siết<=.35 |
| Unilateral core | Completed; measured dominant>=10, paired<=max(3, .15*dominant); core weights +open DTW | Thường d<=.18, margin>=.050, open path<=.47; rare d<=.16, margin>=.055, path<=.36; decisive common có thể d<=.24 với margin.040/.055 và path<=.40 |
| Core corroborates contour | Cùng entry, completed, core d<=.24, margin>=.022, path<=.52 | Bỏ yêu cầu manual của contour bằng method `unilateral_core`; nếu không, hand_shape giữ `requires_user_confirmation` |
| Unilateral phase/retime | Completed core không đủ; dùng signing_path, trimmed refs, hỗ trợ nhiều variants và vertical-zone guard | Common max.32/sep.018; rare.24/sep.030 (decisive rare max.30); retimed<=.35, margin>=.016 và>=3 supported variants. Common full-DTW agreement có nhánh phase<=.375 |
| Bilateral spacing | Completed, raw paired>=max(18, .80*visible); core paired window>=.80 | Relative DTW d<=.35, gap>=.035 và>=3 support variants, winner phải có trong trajectory refs |
| Boundary trajectory | Completed weak bi; raw pair>=max(16, .50*visible), hoặc slow-camera>=12 với positive gaps<=220ms và sum>=700ms | Weighted finger-end DTW<=.29; gap>=.028 với>=2 supports hoặc>=.023 với>=3 consistent; trimmed improvement>=.030; late-acquisition branch riêng yêu cầu>=3 full-trajectory supports |
| Incomplete bilateral | Weak result mà reference không asymmetric (reference min paired ratio không<=.65) | Có thể giữ match nhưng `requires_user_confirmation=True`, không tự nhận đủ tracking |
| Personal | Cùng hand count; d<=.40 chỉ gợi ý, accept d<=.22 và margin>=.075 | Support count số examples d<=.22; <2 yêu cầu manual. Không override conflicting strong auto result similarity>=.85 |

Trong tier arbitration: nếu không priority bucket hoặc allowed set<=40, dùng full bucket với common thresholds. `vocab_scope=common` chỉ dừng sau tier 1 khi đi nhánh hai-tier; không được hiểu như global filter trong mọi helper path. Tier 2 override cần cải thiện thường`.03`, rare so với matched tier 1 cần`.055`; full-vocab close rival có thể suppress tier 1 thành ambiguity. `_evaluate_tier()` out-of-range/no_candidates có thể trả None; ambiguity giữ top<=3 trong range, không bắt buộc gọi SSTCN ngay (R08).

`_match_result()` chuyển distance thành `round(max(0,1-calibrated),3)`, trong đó **bilateral method trajectory** dùng `calibrated=.72*d`, các method khác dùng d. Trace top-candidates nhiều chỗ vẫn ghi `1-d`, vì vậy không mặc định trace similarity bằng confidence final. Không có học calibration probability trong helper này.

`_active_motion_trims()` dùng first 4 **weighted position channels**, max norm adjacent differences qua hands; peak>=.020, active>=max(.015, .14*peak), ít nhất 2 steps; bounds padding một đầu/ba cuối, giữ>=8 frames. Bilateral trim không bỏ>=50% paired hoặc làm hand có>=4 obs còn<4. Burst gaps>=4 active-index steps cho best/tail alternatives, kiểm energy trước/sau (`.25/.35`) và length constraints; không trim mọi khoảng đứng yên hoặc bỏ một pha mạnh tùy ý (R08).

### 6.4. Ví dụ số tổng hợp

Ví dụ **offline arithmetic**, rút 24 xuống 3 samples để minh họa recurrence, một observed hand, một weighted scalar channel; mọi mask true, không penalties/phase. Không chạy matcher/model, không là sign hoặc benchmark. Query `[0,.1,.3]`, reference `[0,.2,.4]`:

```text
Local cost L:             DP D (bỏ hàng/cột boundary):
0.0  0.2  0.4            0.0  0.2  0.6
0.1  0.1  0.3            0.1  0.2  0.5
0.3  0.1  0.1            0.4  0.3  0.4

D(3,3)=.4; normalized distance=.4/(2*3)=.0666667.
Nếu thêm query penalty .020 và ref penalty .012: total=.0986667.
ordinary similarity=round(1-total,3)=.901.
```

Nếu một frame pair không có shared hand và chỉ một bên observed, local cost=.10+.70=.80; cả hai missing cost=.70. Đây là minh họa khác biệt mask, không phải chỉnh matrix trên. Giá trị`.901` không là 90.1% accuracy hoặc bằng chứng backend/frontend sẽ accept.

### 6.5. Khả năng và giới hạn từ công thức

**INFERRED:** body center/shoulder scale giảm translation/scale chung; contour giảm offset; palm ratios giảm hand-size; variants 24 và DTW band hỗ trợ một phần speed changes; open boundary giảm unmatched reference edges. Relative-hand, bounded height alignment và retiming giúp một số framing/hold differences. Các suy luận này không thay kiểm thử trên signer mới.

Không có bất biến hoàn toàn với perspective/camera rotation, khác biên độ thực, trajectory khác, finger articulation khác hoặc occlusion kéo dài. Absolute mouth-relative zones, motion gates, band/skip limits, finger/phase penalties vẫn cố ý giữ khác biệt; đổi phong cách có thể vừa giảm distance với từ khác vừa fail gate. Nearest 24 có thể mất pha ngắn; coarse top 24 có thể bỏ đúng entry. Chưa đo accuracy, robustness hoặc latency trên Portable.

## 7. Reference lifecycle: live, practice và personal

```mermaid
flowchart LR
    V["Source video and metadata"] --> E["Landmark extraction"]
    E --> N["NPY sequence references"]
    N --> F["Live feature variants: V x 24 x H x 28"]
    F --> I["pack_index: NPZ with schema and buckets"]
    I --> M["Live query matching"]
    N --> P["Practice wrist / shape features at 30 samples"]
    C["Explicit labeled calibration recording"] --> PF["Profile-scoped feature NPZ"]
    PF --> M
```

Căn cứ `G/backend/training/build_qipedc_live_index.py`, L `qipedc_live`, `qipedc_practice`, `personal_words`; generator chỉ là GIT_ONLY source, contract output đã đối chiếu, chưa chạy. Sơ đồ không chứng minh source video/training provenance hoặc bitwise rebuild (R07/R08/R11/R12).

| Resource | Contract và lookup | Khác biệt cần giữ |
| --- | --- | --- |
| Live index | `live_index.npz`: schema +uni/bi IDs, features, observed, penalties, var_to_entry, coarse; generator còn sources arrays | Lookup chọn candidate compatible, không merge index; runtime tạo transformed views |
| NPY references | Canonical `v3_<video>.npy`, supplemental sources/provenance | Có 21 bundled references trùng Git theo audit; không phải toàn bộ source NPY đã tạo 3240 IDs trong index |
| Practice | Ưu tiên cached v6 crop/full, rồi v5, rồi canonicalv 3; nếu thiếu cần prepare/extraction | Practice dùng 30 samples, normalized wrists và shape, không dùng live index 28D |
| Personal | Profile/entry NPZ `features/observed/penalties`, tối đa 5 newest files/entry được loader lấy | Chỉ load cho live completed request có calibration_profile và allowed scope; chưa có schema field trong personal NPZ; thay feature contract cần xem cache/migration riêng |

**REV-09 — xác minh tĩnh trong DEV-DOC-05:** personal NPZ không có feature_schema/version gate; shape 28D giống nhau vẫn có thể khác weighted feature/normalization semantics. Fingerprint bytes và path/mtime cache không thay semantic compatibility. [Chương09](09-data-preparation-and-training.md) có migration/rebuild/rollback checklist; chưa đọc hoặc đổi profile data.

Practice `_distance()`: local cost mean shared hands của`.65*wristDistance+.35*mean21JointShapeDistance`, cộng`.28*XORcount` và`.35` khi không shared nhưng ít nhất một observed. Cả hai missing không thêm term này. DP band 8, diagonal 2c/ngang-dọc c, normalize bằng tổng số observed-any steps của query+reference; nếu 0 → infinity. So các cuts `{0,U//10,U//5}` hai ends, penalty`.15*(start+end)/U`; mirror/either_hand swap và reflect reference. Matched nếu min distance<=`.28`, similarity=`max(0,1-d)` làm tròn 3. Không gán live thresholds/bilateral`.72` calibration cho practice (R07).

`prepare_reference()` thử dual extraction cropped/full và active-window options, rồi Python Holistic fallback khi cần; ghi NPY mới có side effect nhưng **không thực hiện trong task**. Runtime Local thiếu Python MediaPipe theo baseline, nên không cam kết nhánh prepare video mới chạy được. Seed/reference sẵn là đường khác.

`G/.github/workflows/qipedc-index-retry.yml` merge bỏ `feature_schema` và `*_sources`; output 28D không schema không đáp ứng `_compatible_index()` hiện tại. Ghi rủi ro rebuild cho DEV-DOC-05/07, không chạy hoặc sửa workflow. `pack_index()` hiện tại có schema đúng không chứng minh workflow cũ hoặc toàn bộ extraction recipe tái tạo bundled index (R08/R12).

## 8. Hybrid decision logic và epoch boundary

`recognize_sequence()` không chạy DTW/SSTCN song song cố định. Non-live words và live words có thứ tự khác. Bảng theo Local `app.py` (R01):

| Điều kiện | Hành động / output | Lease và bước tiếp |
| --- | --- | --- |
| Non-live length<12/30 theo allowShort | Early NEUTRAL, không model | Trước lease |
| Non-live words motion gate fail | Early NEUTRAL, `motion_detected:false` | Trước lease |
| Live motion+allowed candidates | Chạy QIPEDC match trên last 140; completed mới truyền timestamps/personal refs | Matcher ngoài session lease |
| Live no eligible scope | `no_eligible_candidates`; không DTW | SSTCN sau đó vẫn chịu scope; không đồng nghĩa mọi path cùng early-return |
| DTW miss và status không matched/ambiguous/no_eligible | Kiểm `lost_hand_during_interaction` | Có thể đổi thành tracking rejection |
| Completed weak shape match similarity<.72 | Defer match thành suggestion; thử tiếp SSTCN nếu đủ gate/length | Không áp dụng cho mọi DTW match |
| DTW `word_matched` | Validate result scope; valid → QIPEDC data `confirmed:false,new_token:null`; invalid → scope-rejected NEUTRAL | **Early return trước lease/epoch compare**, bỏ SSTCN |
| DTW ambiguous, active, đủ 12/30 và có suggested entry mapped SSTCN | Tie-break SSTCN last 30 hoặc short sequence, threshold `max(.62,float(req.threshold or .70)-.08)`, `confirm=False` | Có lease/epoch check nếu recognizer hỗ trợ; tie result phải nonneutral và entry nằm trong ambiguous IDs |
| Ambiguous không tiebroken; missing_tracking; no motion; live short fallback chưa đủ | Early NEUTRAL; có thể trả suggestions/manual candidates | Không chạy final SSTCN; tie-break trước đó có thể đã chạy |
| Fallback qua được | Partial live/non-live thường last 30; **completed live giữ full submitted sequence** trước trim/resample 30 | Lease/epoch compare → `predict_sequence(confirm=not live_words)` |
| SSTCN output | API lọc top-k và final scope; invalid → NEUTRAL và clear token/TTS fields | Không coi model threshold pass là validation cuối |
| Valid SSTCN live | `corroborate_sstcn_entry(window,aspect,entry,completed)` | Fail → NEUTRAL, `fallback_blocked`, reason `sstcn_uncorroborated_by_qipedc` |
| Backend error | Handler exception → HTTP 500; capacity → 503; predictor catch → inner successfalse | Frontend kiểm outer/inner failure; không chốt caption |

Tie-break success **chỉ cho đi tiếp**, không trả tie_res trực tiếp: request có thể gọi SSTCN lần nữa với threshold req.threshold và sequence selection khác. Vì vậy diagnostic “SSTCN skip” của final return không chứng minh chưa từng có ambiguity tie-break. Không suy ra DTW và SSTCN luôn chỉ chạy một lần (R01).

Corroboration trả true ngay khi thiếu entry ID, không active index hoặc ID không nằm index; đây là **không có indexed check áp dụng**, không phải đã đối chiếu reference. Khi có reference: query variants phải hợp lệ và cùng bucket; tipY zone lệch>.25 reject, `phase none` min distance phải<=.48 uni/.60 bi; full<=.72/.82 thì pass. Nếu chưa pass full, cần completed và>=8 real observed frames rồi open<=.40/.50. Không có một threshold chung `.72` cho mọi loại confidence (R08).

**REV-11:** giữ test **CORROBORATION-NO-CHECK** cho DEV-DOC-07: tách no-entry/no-index/not-indexed trả true khỏi indexed pass, invalid variants/bucket và indexed reject. True ở nhóm đầu chỉ nghĩa gate không veto; không gọi đó là đo được corroboration. Checkpoint dynamic metadata còn gặp index 39/legacy scope restrictions, được đối chiếu tại chương 07; loader thành công chưa đủ xác nhận words integration.

Epoch: landmark/camera và nhánh SSTCN/tie-break lấy lease rồi so `req.sentence_epoch < _sentence_clear_epoch`; null bỏ compare, epoch tương lai không tự advance server. Motion/length/DTW early returns có thể chưa lease. Client generation/window check vẫn cần, và runtime race sau lease/SSTCN còn cần kiểm riêng. Clear retry không idempotent vì server đặt `max(previous+1,requested)`; failed client clear có thể trả success true thiếu acknowledgement. Các điểm này được lưu REV-02/03/04, không sửa code trong DEV-DOC-04.

```mermaid
flowchart TD
    R["Sequence request: resolve identity and mode"] --> L{"Live words?"}
    L -->|"no"| N["Minimum length; words motion gate"]
    N --> S["Lease / epoch then SSTCN"]
    L -->|"yes"| G["Motion, scope and conditional DTW"]
    G --> D{"DTW accepted?"}
    D -->|"valid strong match"| Q["Early QIPEDC response without global lease"]
    D -->|"miss / deferred shape / ambiguity"| T["Tracking and length; optional SSTCN tie-break"]
    T -->|"blocked"| X["NEUTRAL and possible suggestions"]
    T -->|"allowed"| S
    S --> V["Scope and live corroboration"]
    V --> F["Frontend final acceptance"]
    Q --> F
```

R01/R02/R08; source branches gộp để đọc, không biểu diễn mọi error. Mermaid chưa render.

## 9. Final recognition acceptance, subtitles và TTS

Frontend source G đã đối chiếu LB cho scope guard/confirmation từ audit; DEV-DOC-04 kiểm bổ sung batch/manual paths. `sign` hiển thị có thể là candidate trong khi chưa có token. `sentence` backend không là canonical live subtitle vì live DTW/SSTCN thường không append server tokens (R01/R13/R14).

| Nhánh | Điều kiện chốt và tác động |
| --- | --- |
| Instant letters/digits | Bỏ `backend_error` trước xử lý. Lọc regex đúng mode. Caption chỉ khi `confirmed && new_token && sign!=NEUTRAL`; digits bỏ prefix “Số ”, có replacement. TTS theo `tts_speak` và event ID, không đọc mọi prediction |
| Non-live sequence | Initial token=`confirmed && nonneutral && validWord ? new_token : null`; caller vẫn kiểm mode/generation, outer/inner errors |
| Live QIPEDC | Reset token local; `isValidWordRecognitionData` reject scope flags, GT/gt-, NEUTRAL. Phải final flush và không requires_user_confirmation. Single-shot floor hand_shape.72, two-hand.62, khác.65; nếu không strong, cần>=2 cùng entry votes và confidence>=.76 hand_shape/.70 khác |
| Live SSTCN | Không requires_user_confirmation; final flush và (`votes>=2 && (elapsedMotion>=500ms \|\| confidence>=.85)` hoặc `!requires_live_consensus && confidence>=max(UI threshold,.85)`). Không chỉ đếm hai model windows bất kỳ |
| Duplicate | Cùng sign với `lastCommittedToken` trong **<2600ms** bị bỏ ở live auto QIPEDC và SSTCN; quiet/reset có thể xóa marker. Không là server cooldown chung hoặc durable dedup |
| Manual suggestions | Backend `_manual_word_candidates()` chỉ score numeric .60..1, validate scope, dedup normalized word, tối đa 5; frontend còn scope/suggestion filters. Chọn tay append/replace selected caption, `automatic:false`, reset recognition generation/buffers và cooldown 550ms |
| Post-commit | Xóa votes/pending, lưu lastCommitted token/time, giữ newer frames theo timestamps; không tự xóa toàn bộ frame của cử chỉ tiếp theo |
| TTS | Instant `speakConfirmedEvent` dedup event IDs tối đa 256 ở client; live/manual gọi speech theo accepted token nếu bật. Base letter TTS có thể delayed hoặc phát khi release; chưa có exactly-once guarantee qua network/restart |

`requires_user_confirmation` chặn auto commit ngay cả khi confidence cao. Frontend manual choice là hành động local, không tự thành backend ground truth/training/calibration write. UI threshold state mặc định`.65` không ghi đè mọi gate, head threshold, DTW distance hoặc recognizer temporal threshold`.70` (R02/R13).

Live shape chưa completed có thể tăng templateVotes nhưng vẫn chờ completion. Strong single-shot khi final flush không đòi hai votes; đừng mô tả mọi acceptance là “2 phiếu”. `requires_live_consensus` có thể hạn chế nhánh single-shot, không phải mọi response đều có field đó. CurrentResult khác caption list; prediction xuất hiện ở HUD chưa chứng minh subtitle/TTS đã commit.

```mermaid
flowchart LR
    R["Response"] --> E["Errors, generation, mode, live window and scope checks"]
    E --> I{"Instant or live?"}
    I -->|"instant"| B["Backend confirmed and new_token"]
    I -->|"live"| C["Completion, branch votes and score floors"]
    C --> U{"User confirmation required?"}
    U -->|"yes"| M["Validated suggestions and manual selection"]
    U -->|"no"| D["2600 ms duplicate check"]
    B --> O["Subtitle append / replace"]
    D --> O
    M --> O
    O --> T["Optional TTS with branch-specific dedup"]
```

Sơ đồ theo R13/R14, không là runtime trace. Non-live sequence dùng backend confirmation như bảng. Mermaid chưa render.

## 10. Parameter register và modification dependencies

Chi tiết feature weights/index tại mục 5, branch thresholds ở mục 6 và capture/buffer parameters trong [chương05](05-camera-and-landmarks.md). Bảng này chỉ rõ override, đơn vị và phụ thuộc; không có một confidence knob điều khiển toàn pipeline.

| Parameter | Value / unit | Source / mode | Override | Effect và dependencies |
| --- | --- | --- | --- | --- |
| Capture / tier plan | ideal 960×720/30FPS; maxDim 512/480/384; interval 22/26/32ms | G Camera/AdaptivePerf +LB; mọi camera | Browser constraints/code | Callback density, aspect, frame-based gates; không cam kết inference FPS |
| Standard/live window | 30 step 6; live 4200ms/140frames; payload 40 | G Camera+LB | Code | Segmentation, query context, frame-based gate limits |
| Short sequence | API/predictor min 12 hoặc 30frames | L app/recognizer | Body flag trước env `VSL_ALLOW_SHORT_SEQUENCES`; live fallback cần explicit True | Trim/resample; finalFlush không tự bảo đảm đủ 12 |
| Motion extent | .08/.16 body units | `analyze_live_words`; words | Code | Raised/waist guards và tracking masks |
| UI sequence threshold | .65 score default | G Camera/api+LB | UI state / request threshold | SSTCN threshold, frontend high-conf threshold; không DTW max distance |
| Recognizer temporal threshold | .70 default | L recognizer; landmarks | Constructor/attribute | Valid votes, shape hold, history pruning |
| Head floors | Base.70; K/Q/R.75, các supplemental khác.70 | L recognizer; letters | Constructor dict/fallback_base_threshold | Chỉ NO_MATCH/UNKNOWN, allowed sets và geometry guards |
| Temporal window/votes | 7 → 4; 10 → 5; camera batch mặc định 10 | `_effective_smoothing_window`, `_vote_threshold`, `predict_camera_frames` | Explicit window/attribute; pilot/camera branch | Không chuyển count thành duration; camera hold letters.21s/digits.28s độc lập |
| Backend SSTCN cooldown | 1.2s | `predict_sequence(confirm=True)` | Constructor | Cùng nhãn bị debounce; nhãn mới có thể confirm ngay |
| Digit 10 | 4frames, .30..1.20s, 40°, observing 20°, cooldown 1.5s | `Digit10DetectorConfig`; digits | Config object | Timestamp seconds, shape tucked, 1 replacement |
| Feature frame/dim | 24/28 per hand | `qipedc_live` | Code +schema revision | Rebuild index/personal refs, coarse layout và thresholds |
| Coarse/top/batch | 6bins/24entries; 16entries/96templates batches | `qipedc_live` | Code | Candidate recall, memory/latency; chưa benchmark |
| DTW band/skip | closed 7, open 9 samples; reference skip 5, cost.22 | `qipedc_live` | Code | Speed warp/entry-exit tolerance, distance distributions |
| Frontend QIPEDC floors | .72 shape/.62 bi/.65 other final; vote.76/.70 | G Camera+LB live | Code, method/hand_count | Score đã qua backend distance → similarity conversion |
| Frontend SSTCN high floor | max(UI threshold, .85) | G Camera+LB live | UI threshold/code | Single-shot chỉ khi không requires_live_consensus; còn completion/scope |
| Duplicate/manual cooldown | 2600ms/550ms | G Camera+LB live | Code/reset state | Scope window, quiet, manual reset/generation |
| Personal support | d<=.22, margin>=.075; 2examples tránh manual | `personal_words`, `_with_personal_examples` | Labeled sample input; code limits | Profile/allowed IDs, same feature version, no weights update |

Sửa feature extraction/weights/reflection/gap repair cần xét schema bump và tái tạo index theo recipe được review; chỉ sửa threshold không khắc phục mismatch contract. Sửa `FRAMES` ảnh hưởng coarse reshape, band/DP normalization và index shapes. Sửa class mapping ảnh hưởng scope và global-winner check; số lớp không được suy từ dictionary count. Không thực hiện các thay đổi đó trong task này.

## 11. Failure analysis và dữ liệu cần kiểm tra

Các bước sau là kế hoạch chẩn đoán cho task runtime riêng; không yêu cầu thu thập dữ liệu cá nhân hoặc coi lỗi đã tái hiện.

| Dấu hiệu | Evidence/log cần xem | Nguyên nhân có cơ sở / cách xác minh khi được phép |
| --- | --- | --- |
| Mất tracking/landmark nhảy | Raw handedness/pose wrists, bridge flags, recognition zeros, active backend/delegate, observed/measured counts | Assignment crossover, duplicate boxes, occlusion hoặc reacquisition reset; so raw → filtered → payload, không chỉ overlay |
| Cử chỉ nhanh bị reset | `buffer_reset`, flush reason, span/count/timestamps, poseWristsRaised, pending queue | Frame-count limits không theo ms, short burst không đủ gate, old response reset; replay timeline với generation/window identity |
| Motion gate reject | `diagnostic.motion_gate`: extent, threshold, raw/filled counts, raised frames và low-signing branch | Thiếu 4 valid frames, low wrist/static hold hoặc articulation chưa đủ; tính lại E/P95−P5 trên input đã chuẩn hóa |
| DTW nhầm từ gần nhau | schema/hash, bucket/tier, top distances/gap, match_method, phase/core/boundary trace và selected video | Wrong hand-count, phase cut, coarse exclusion, finger/zone mismatch hoặc threshold; so đúng variants/reference, không chỉ final similarity |
| SSTCN fallback bị chặn | `fallback_blocked`, `blocked_reason`, engine metadata, pose std, raw length, scope exclusions, corroboration | Synthetic pose, majority missing pose, chưa explicit short, ambiguity hoặc QIPEDC không corroborate; theo decision table, không giảm threshold chung |
| Prediction có nhưng không subtitle | `confirmed/new_token`, requires_user_confirmation/live_consensus, finalFlush, votes, duplicate marker, generation/window/topic | Candidate/HUD không phải commit; old response, scope reject, pending manual hoặc cooldown; đối chiếu cả frontendDecision và backend response |
| Đổi phong cách ký nhận sai | Motion extent, signing zone, amplitude, finger states, path/phase distances, top candidates theo signer-independent samples | DTW không viewpoint/style invariant; historical SSTCN distribution chưa chứng minh phù hợp; kiểm riêng gate/matcher/confirmation thay gán mọi lỗi cho model |
| Chữ/số giữ yên không phát lặp | Camera temporal state, release markers, last_confirmed, event IDs | Chủ đích chống lặp, cần release; số 10 observing có thể hoãn 1; không xem mọi frame có prediction là event mới |
| Clear xong xuất hiện kết quả cũ | Local epoch/generation, clear ack, lease/early-return branch và request order | REV-02/03/04 race/retry/failed ack; cần concurrency/network-fault test riêng, chưa sửa trong tài liệu |

Diagnostics code có source trong L và tests trong G, nhưng không bật logger/call handlers trong audit. Log dự kiến chứa metadata/raw sequences phải được thu trong phạm vi có phép, với fixtures không nhạy cảm. Test suite đã tìm thấy không đồng nghĩa đã chạy với Portable hoặc kết quả mới đã pass.

## 12. Verification limits, corrections và references

Các điểm kỹ thuật đã làm rõ: median fingertips thay “centroid mean”; normalZ thêm`.78`; velocity per 24-sample displacement; closed band 7/open 9 và diagonal 2cost; bilateral trajectory similarity có`.72`; practice 30 khác live 24; camera batch có default 10-frame temporal window; metadata expected_sign có legacy arbitration exception; không có global lease/epoch cho mọi recognition request.

Không chạy inference/matcher/test suite, không tải models hoặc source videos, không chứng minh accuracy/robustness/timing. Synthetic DP example là phép tính minh họa độc lập; AST/checksum/NPZ headers kiểm tĩnh, không load model. Mermaid chỉ kiểm cấu trúc, **chưa render**; final audit không có renderer sẵn ở những vị trí đã kiểm. Security/clear và các cases khác ở [regression backlog](10-testing-and-diagnostics.md#6-regression-và-acceptance-backlog), vẫn NOT RUN.

| ID | Source tương đối / symbol | Evidence scope |
| --- | --- | --- |
| R01 | [L/app.py](../../app/backend/app.py): `recognize_landmarks`, `recognize_sequence`, `_manual_word_candidates`, `_lease_for_client` | Source chính API orchestration, early returns/epoch và payload branches; app.py DIFFERENT với Git về storage |
| R02 | [L/recognizer.py](../../app/backend/vision/recognizer.py): `_predict_landmarks_impl`, `predict_sequence`, `predict_camera_frames`, `_effective_smoothing_window`, `_vote_threshold`, `_camera_shape_stable`, `_update_gesture_release_and_tts` | Source chính preprocessing/inference/temporal state; không lấy Git storage config thay Local |
| R03 | [L/feature_extractor.py](../../app/backend/vision/feature_extractor.py), [L/skeleton_norm.py](../../app/backend/vision/skeleton_norm.py) | IDENTICAL G counterparts theo SHA-256 baseline; static 72, v1/v2/reflection/resampling |
| R04 | [L/alphabet_classifier.py](../../app/backend/vision/alphabet_classifier.py), [L/alphabet_static_head.py](../../app/backend/models/alphabet_static_head.py), [L/sign_model.py](../../app/backend/models/sign_model.py) | Geometry/static 22/MLP 84 class spaces và callers; không coi docstring invariance/accuracy là test |
| R05 | [L/diacritic_state_machine.py](../../app/backend/vision/diacritic_state_machine.py) | `BASE_GROUPS`, FSM states/update/transient/competing và motion features |
| R06 | [L/digit_classifier.py](../../app/backend/vision/digit_classifier.py), [L/digit_10_detector.py](../../app/backend/vision/digit_10_detector.py) | `classify_detailed`, `Digit10DetectorConfig`, `update`; thresholds/units |
| R07 | [L/qipedc_practice.py](../../app/backend/vision/qipedc_practice.py): `_tracked_hands`, `_visible_clip`, `_fill_short_gaps`, `_features`, `_distance`, `analyze_live_words`, `compare_recording` | IDENTICAL; quality/motion gates, practice 30 và repair |
| R08 | [L/qipedc_live.py](../../app/backend/vision/qipedc_live.py): `_compute_hand_features`, `_variants`, `_variant_distances`, `_score_templates`, `_stage1_candidates`, `_evaluate_tier`, `match_live_words` và helpers đã nêu | IDENTICAL; feature 28/index 24/DP/tiers/recovery/penalties/corroboration |
| R09 | [L/sstcn_model.py](../../app/backend/models/sstcn_model.py), [L/vsl_102_dictionary.py](../../app/backend/models/vsl_102_dictionary.py) | Loader/metadata, historical checkpoint default và mapping; model file chưa inference |
| R10 | [L/word_scope.py](../../app/backend/vision/word_scope.py): `allowed_live_word_ids`, `approved_live_word_ids`, `allowed_sstcn_word_indices`, `validate_word_result_scope`, `verify_reference_video_id` | IDENTICAL; eligibility, topic, GT and region guards |
| R11 | [L/personal_words.py](../../app/backend/vision/personal_words.py): `save_reference`, `load_references` | Source lifecycle được đọc; không đọc/ghi profile data |
| R12 | [G/build_qipedc_live_index.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/build_qipedc_live_index.py): `pack_index`, `main`; [G/retry workflow](../../../SIGN8/SIGN_LANGUAGE/.github/workflows/qipedc-index-retry.yml) | GIT_ONLY generator/workflow source tại commit baseline; contract được kiểm tĩnh, chưa chạy/reproduce |
| R13 | [G/CameraSignRecognizer.jsx](../../../SIGN8/SIGN_LANGUAGE/src/components/CameraSignRecognizer.jsx): `handleMotionAndSequence`, `handlePickWord`, instant response handling; [G/api.js](../../../SIGN8/SIGN_LANGUAGE/src/services/api.js) | BEHAVIOR_MATCHED selected branches với [LB](../../app/dist/assets/index-Dm3ci2eu.js): segmentation 394440, response~400000, instant 406800/409690, manual 412669; hash baseline |
| R14 | [G/wordScopeGuard.js](../../../SIGN8/SIGN_LANGUAGE/src/utils/wordScopeGuard.js), [G/ttsOrchestrator.js](../../../SIGN8/SIGN_LANGUAGE/src/utils/ttsOrchestrator.js) | Scope helpers đã đối chiếu audit; LB `Ji/Yi`~370351 và `speakConfirmedEvent`; [API contracts](04-api-and-session-contracts.md) ghi wrapper/TTS semantics |
| R15 | [L/word_debugger.py](../../app/backend/vision/word_debugger.py): `analyze_sequence_landmarks` | Synthetic-pose/nonzero/std/missing tests; storage DIFFERENT với G |

Source Git trong bảng thuộc commit `c83ae5d41cb029fddef206959f549df7de826d81`, link relative chỉ hoạt động khi cùng workspace layout. Bằng chứng chính Portable không phụ thuộc vào việc Git luôn có mặt. [Documentation Status](DOCUMENTATION_STATUS.md) quản lý blockers/review; DEV-DOC-04 ban đầu bàn giao IN_REVIEW; bộ tài liệu được Owner APPROVED ngày 2026-12-05 sau final audit DEV-DOC-08.

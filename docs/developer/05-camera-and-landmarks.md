# 05 — Camera and Landmarks

Trạng thái: **APPROVED** · Task: **DEV-DOC-04** · Đối chiếu: **2026-12-04 (Asia/Saigon)**.

Rà soát nội bộ: **DEV-DOC-08** · [coverage/review dispositions](DOCUMENTATION_STATUS.md#final-audit-dev-doc-08) · Owner APPROVED ngày **2026-12-05 (Asia/Saigon)** trong phạm vi tài liệu.

## 1. Phạm vi và bằng chứng

Đối tượng là Local App Portable. **L/** là gốc `VSL_Connect_AI_Portable`; **G/** là repository `SIGN8/SIGN_LANGUAGE`; **LB** là `L/app/dist/assets/index-Dm3ci2eu.js`. Git branch `main`, commit `c83ae5d41cb029fddef206959f549df7de826d81`; đây là revision bổ sung, **không phải exact build provenance của Portable**. Baseline, hashes và compatibility classifications được lưu tại [Source Compatibility Reference](00-source-baseline.md#source-compatibility-reference).

Các kết luận là **VERIFIED — đọc source/artifact tĩnh**, trừ chỗ ghi INFERRED/UNVERIFIED. Frontend source Git được dùng trong phạm vi **BEHAVIOR_MATCHED** với LB từ DEV-DOC-03.5 và các đối chiếu có chọn lọc tại mục 9. Không chạy webcam/App, không đo FPS/latency hoặc chứng minh runtime equivalence. Tên minified chỉ có nghĩa cùng scope và hash LB này; offset là **ký tự Unicode, zero-based**, không phải byte hay line number.

Các luồng camera là ACTIVE theo caller UI; recording/practice/calibration là OPTIONAL. Lifecycle này độc lập với compatibility và evidence status. Không dùng các comment “60 FPS”, “zero lag”, “<5ms” làm kết quả đo.

## 2. Camera initialization, engine và scheduling

### 2.1. Entry và lựa chọn tracker

`CameraSignRecognizer.startCamera()` đặt loading/reset trạng thái, tạo tracker, gọi `navigator.mediaDevices.getUserMedia()`, gắn `srcObject`, `await video.play()` rồi chạy vòng frame. Capture constraints là video width/height **ideal 960/720**, frameRate **ideal 30, max 30**, `audio:false`; browser chọn kích thước thực qua `videoWidth/videoHeight`. Đây là yêu cầu capture, không bảo đảm số frame inference hoặc HTTP mỗi giây (C01, C02).

| Khái niệm | Hành vi source | Không được đồng nhất |
| --- | --- | --- |
| `conversionMode` | UI letters/digits/words; mặc định letters, practice mặc định words | Không phải engine hoặc classifier backend |
| `recognitionMode` | Letters/digits dùng instant; words dùng sequence khi đổi mode | Không phải mọi mode đều dùng cửa sổ 30 frame |
| Requested engine | `trackerEngineRef`; hands hoặc holistic | Tên holistic có thể là Tasks dual-model, không nhất thiết `window.Holistic` |
| Active engine | `activeInstanceEngineRef`, instance `_engineType`; đồng bộ lại sau camera startup để xử lý đổi mode khi chờ permission | `_backend` và `_delegate` mô tả backend tracking khác engine request |
| Words requirement | Ép holistic; nếu tracker không có/không đúng engine, ngừng gửi frame và báo unavailable. `onHandsResultsFast()` bỏ frame words | Không tạo pose giả để cứu words |
| Stop/change mode | `stopCamera()` tăng generation và local epoch, dừng media tracks/rAF, close tracker, reset buffers/stabilizer; đổi mode/engine cũng vô hiệu hóa request cũ | Không chứng minh mọi request server đang chạy đã hủy |

`createTracker()` truyền `detailed:false`: Tasks pose dùng Lite và legacy Holistic dùng complexity 0. Nhánh Full tồn tại trong helper nhưng không là cấu hình camera mặc định tại caller này (C01, C03).

| Requested engine | Đường ưu tiên | Fallback / options đã đối chiếu |
| --- | --- | --- |
| hands | Tasks `HandLandmarker`, VIDEO, numHands=2 | GPU rồi CPU; detection/presence/tracking `.32/.28/.24` |
| holistic | Tasks HandLandmarker + PoseLandmarker, chạy hand detector mỗi lần send; pose có thể dùng cache | Hand `.30/.26/.22`; pose `.35/.30/.28`, numPoses=1; mỗi model thử GPU rồi CPU |
| hands khi Tasks lỗi | `window.Hands` | complexity 0, maxNumHands=2, detection `.35`, tracking `.25`; CPU/legacy_wasm |
| holistic khi Tasks lỗi | `window.Holistic`, optional standalone Hands rescue | `smoothLandmarks:false`, detection `.35`, tracking `.22`; rescue hands `.32/.22`, chỉ bổ sung tay thiếu và tránh duplicate |

Tasks timestamps dùng `round(performance.now())`, ép lớn hơn timestamp trước ít nhất 1 ms. `_delegate` của dual tracker chỉ là GPU khi cả hand và pose đều GPU; `_backend` lấy delegate hand nên có thể ghi `tasks_dual_gpu` trong khi pose CPU. Khi Tasks hoặc rescue lỗi, fallback/catch tùy nhánh; khi không có legacy library cần thiết sẽ throw. Không có bằng chứng delegate thực tế của máy đích (C03).

**Portable assets khác Web:** G dùng Tasks Vision 0.10.14 qua jsDelivr và models từ Google Storage (`/latest/`); legacy cũng CDN. LB dùng `/vendor/mediapipe/tasks-vision/vision_bundle.mjs`, `/wasm`, `/vendor/mediapipe/models/{hand_landmarker,pose_landmarker_lite,pose_landmarker_full}.task` và legacy `/vendor/mediapipe/{hands,holistic}/`. `L/app/dist/index.html` nạp script vendor. Không khẳng định downloaded models cùng byte với vendored models; cơ chế tải là DIFFERENT (C02, C03).

### 2.2. Frame scheduling và HTTP batching

`processCameraFrame()` dùng rAF; chỉ send khi video readyState>=2, không busy và đủ `minIntervalMs`. Chờ `tracker.send()` rồi mới thả busy và schedule vòng tiếp. Exception của một frame bị bỏ qua, không coi là camera đã đóng. Không thấy kiểm tra `video.currentTime` để loại mọi video frame trùng (C01).

`AdaptivePerfController` lấy elapsed của `tracker.send()`, clamp tối đa 250 ms; mẫu đầu gán EMA, sau đó `EMA=.82*old+.18*sample`. Hysteresis: high → balanced khi >28 ms, high/balanced → eco khi >46; balanced → high khi <21; eco → balanced khi <34 (C04).

| Tier | Canvas target max dimension | Pose cadence plan | Min send interval |
| --- | ---: | --- | ---: |
| high | 512 px | runPose=true | 22 ms |
| balanced | 480 px | counter%2==1 | 26 ms |
| eco | 384 px | counter%3==1 | 32 ms |

Counter tăng mỗi lần `nextFramePlan()` trong vòng rAF, kể cả lượt không thực hiện send. Vì vậy “stride 2/3” là lịch plan, không cam kết chính xác một pose inference trên mỗi 2/3 frame capture. Tasks dual cache pose khi skip; `syncPoseArmsWithLiveHands()` cập nhật wrist/pinky/index/thumb từ hand hiện tại, elbow dịch `.52` wrist delta nếu anchors hợp lệ. Legacy wrapper không thực thi pose-skip theo cùng cách (C01, C03, C04).

GPU-direct ngoài eco truyền `<video>` trực tiếp; canvas có kích thước mục tiêu không có nghĩa tracker đã nhận ảnh downscale. CPU/eco dùng `drawImage()` vào canvas giữ aspect ratio: `scale=min(1,targetMaxDim/max(videoWidth,videoHeight))`. Overlay canvas lấy kích thước video; canvas xử lý là đối tượng khác. Metadata `processing_resolution` hoặc `modelComplexity` không tự chứng minh model/input thực tế, nhất là GPU-direct và Tasks (C01, C03).

HTTP instant letters/digits dùng một request in-flight, gom **observed hands** thành `camera_frames` tối đa 16 pending frames, bỏ frame đầu nếu vượt cap; mỗi lần dispatch lấy `splice(0)`. Nếu mất observed hand >=180 ms, thêm một frame release rỗng. Khi pilot metadata provider hoạt động, không dùng batch camera path; đường non-batch có release sau hai callback mất tay và pending-release nếu đang chờ HTTP. Đây là batching ở HTTP boundary, khác busy flag của tracker và sequence window words (C01, C05).

```mermaid
flowchart TD
    A["startCamera: capture constraints"] --> V["Video stream and rAF"]
    V --> P["Adaptive plan, ready and busy checks"]
    P --> E{"Requested engine"}
    E -->|"hands"| H["Tasks HandLandmarker GPU then CPU"]
    E -->|"holistic for words"| D["Tasks hand and pose; cached pose on skip"]
    H -->|"Tasks unavailable"| LH["Legacy Hands"]
    D -->|"Tasks unavailable"| LD["Legacy Holistic and optional Hands rescue"]
    H --> O["Landmark callbacks"]
    D --> O
    LH --> O
    LD --> O
    O --> S["Stabilizer and recognition packaging"]
```

Sơ đồ gộp GPU/CPU và exception branches; cạnh theo `startCamera/createAcceleratedTracker` (C01/C03). Words dừng nếu không có holistic-capable instance. Mermaid chưa render.

## 3. Landmark contract, handedness và mirror

| Dữ liệu | Layout / type | Tọa độ, missing và áp dụng |
| --- | --- | --- |
| Raw tracker group | Pose 33 hoặc hand 21 object `{x,y,z,visibility?}` | Image-normalized output từ tracker; z giữ giá trị output, không đổi thành mét/world coordinates |
| Sequence frame | `[75,3]` số thực; pose indices **0..32**, left **33..53**, right **54..74** | Local hand index j ánh xạ `33+j` hoặc `54+j`; wrists global 33/54 |
| Pose anchors | Shoulders 11/12; elbows 13/14; wrists 15/16; mouth 9/10 | True pose trong holistic-capable path; visibility không được giữ trong HTTP `[x,y,z]` |
| Holistic extraction | `extract75KeypointsFromHolistic()` | Nhóm thiếu hoặc ngắn → 33/21 zero joints; số không finite → 0; finite → `round(v*10000)/10000`; không clamp tọa độ về [0, 1] |
| Hands-only synthetic frame | `extract75KeypointsFromHands()` | Pose mặc định (vai `[.65,.45]`, `[.35,.45]`...), wrist/elbow điều chỉnh từ hand; tay thiếu điền zero; không là pose đo thực |
| Instant request | Primary `[21,3]`, `multi_hands` gồm `{handedness,landmarks}` | Camera caller ưu tiên right rồi left; batch dùng observed streams, không coi hình overlay dự đoán là quan sát thật |
| Sequence request | `[T,75,3]`, timestamps cùng T khi có | Ví dụ T=40 là tối đa live HTTP payload; không phải mỗi sequence đều 40 hoặc có thời lượng cố định |
| `aspect_ratio` | width/height, dimensionless | Live/practice lấy processing canvas; calibration lấy video; backend QIPEDC chia y cho ratio trước body normalization |

Trong ảnh chưa mirror, x tăng về bên phải và y tăng xuống dưới; x/y là tọa độ theo kích thước ảnh, không phải pixels hay mét. Payload giữ z từ tracker; không có bước chuyển hand-relative depth thành một hệ world/depth đã hiệu chuẩn chung với pose. Tọa độ có thể ra ngoài [0, 1]; chỉ các nhánh prediction/clamp cụ thể mới giới hạn chúng. Khi preview bị lật bằng CSS, hướng hiển thị khác hệ payload (C01/C02/C08).

Ví dụ shape, **không phải dữ liệu ký hiệu**: `sequence[frame][joint][axis]`, `axis=0,1,2 ↔ x,y,z`; frame không thấy tay trái có `sequence[t][33:54]=zeros(21,3)`. Không giả định mọi point riêng lẻ có zero là “nhóm mất tracking”; các helper kiểm tra nhóm/wrist cụ thể (C01, C05; [preprocessing](06-recognition-pipelines.md#3-preprocessing-và-qualitymotion-gates)).

### 3.1. Assignment trong Tasks dual và legacy rescue

`assignHandsToAnatomicalSides()` dùng pose wrists 15/16 nếu hợp lệ (visibility>=.22), previous hand nếu còn trong 180 ms ở Tasks dual, và category làm prior. Gọi `d` là khoảng cách XY, `w=clip(.40*shoulderSpan,.055,.11)` hoặc `.075` nếu không có span hữu hạn. Cost cho side là pose distance (nếu side mất anchor thì `1.55w` khi phía kia có pose), cộng `.50` continuity distance (hoặc `.50w` nếu thiếu previous side). Category không khớp prior thêm `.035` khi có anchor hoặc `.35` nếu không; nếu không category/anchor thì dùng spatial prior quanh x=.5. So tổng hai cách gán cho hai hand (C03).

Category của Tasks trên video chưa lật được helper diễn giải theo selfie assumption: anatomical left kỳ vọng category `Right`, anatomical right kỳ vọng `Left`. Khi chỉ một detection, ưu tiên proximity pose duy nhất, continuity (`<=.60w`, cách side kia `>=1.7w`), rồi cost. Đây là logic source, chưa kiểm thử camera trái/phải thực tế.

`sameDetectedHand()` nhận duplicate khi wrist gap `<.040` và mean gap các MCP `[5,9,13,17] <.025`. Stabilizer còn kiểm duplicate collapse riêng: wrist `<.038`, mean tip gap 8/12/16 `<.045`; so khoảng cách tới pose wrists với margin `.015` để bỏ detection kém hơn. Không gộp hai cơ chế thành một threshold (C03, C06).

Hands-only callback dùng trực tiếp label `multiHandedness` làm Left/Right; không chạy anatomical assignment của dual tracker. Các nhánh không có cùng bảo đảm semantic side. Preview lật qua CSS là thao tác hiển thị; ảnh send lấy video/canvas chưa thấy lật pixel trong `startCamera`. Không suy ra việc preview mirror tự biến x trong payload thành `1-x`. Practice `mirror` là lựa chọn so reference; legacy SSTCN và live features có quy tắc reflection riêng ở chương 06 (C01–C03).

## 4. One Euro smoothing và state

`OneEuroPointSet.filter()` thực hiện dưới đây, áp dụng riêng từng joint và xyz; đây là thuật toán source, không viện dẫn một thư viện One Euro bên ngoài (C06).

```text
dt = clip((tsMs-prevTs)/1000, 1/120, .15)                 [s]
alpha(dt,c) = 1 / (1 + (1/(2*pi*max(c,1e-4)))/max(dt,1e-4))
d_raw = (x_current - x_previous_filtered) / dt
d_hat = alpha(dt,dCutoff)*d_raw + (1-alpha(dt,dCutoff))*prevDx
speed = hypot(d_hat.x,d_hat.y)
relativeSpeed = speed*.14/max(.015,distXY(P0,P9))         [hand-relative finger j>0]
cutoff = minCutoff + beta*(relativeSpeed or speed)
x_hat = alpha(dt,cutoff)*x_current + (1-alpha(dt,cutoff))*prevX
```

`relativeSpeed or speed` trên nghĩa lựa chọn theo nhánh, không phải phép OR boolean trong implementation. Cutoffs có vai trò tần số (s^-1); beta nhân tốc độ tọa độ của hệ đang dùng, không phải confidence/percentage. Derivative lấy so với **previous filtered value**, không phải raw frame trước. z được lọc cùng alpha nhưng speed chỉ lấy XY. Visibility được copy từ input, không tự low-pass (C06).

| Filter | minCutoff | beta | dCutoff | Hand-relative |
| --- | ---: | ---: | ---: | --- |
| pose | 1.8 | .25 | 1.2 | false |
| left/right hand | 2.0 | .58 | 1.4 | true |

Hand-relative mode trừ wrist hiện tại ở joints 1..20 trước lọc; joint 0 vẫn chứa wrist toàn cục. `reconstruct()` cộng wrist đã lọc trở lại các ngón, tránh các finger bị kéo giãn do lag translation khác nhau. State là `prevX/prevDx/prevTs`; lần đầu hoặc khác số joints khởi tạo, derivative zero. `reset()` xóa cả ba.

Hands-only nhận lại hand sau `missFrames>4` hoặc vắng `>220 ms` reset filter. Words stabilizer nhận lại hand sau `>6` hoặc `>350 ms` reset. Reset toàn stabilizer khi stop/mode/engine đổi theo callers; không cho rằng filter tiếp tục continuity xuyên mọi camera session (C01, C06).

## 5. Missing tracking và model/draw separation

| Cơ chế | Điều kiện/giới hạn thực tế | Output |
| --- | --- | --- |
| Pose reanchor | Có lastHand, lastPoseWrist; pose hiện tại visibility>=.22, khác zero và wrist trong signing height; visual limit chưa hết | Dịch last hand theo pose wrist delta, z delta×.5; xoay theo palm vector với góc `clip(.55*deltaAngle,-.42,.42)` radians khi vector lengths>.018 |
| Model pose bridge | Đồng thời `missFrames<=5`, elapsed<=260 ms | `modelHand=bridgedHand` ở output stabilizer; ngoài giới hạn chỉ còn draw |
| Kinematic bridge | Last hand; words yêu cầu wrist velocity magnitude>=.35; hands-only không có điều kiện speed này; đồng thời <=3 frame, <=140 ms | Damped velocity rigid translation, dùng cho model/draw |
| Ordinary visual bridge | <=10 frame **và** <=350 ms | Overlay tay dự đoán; không tự kéo dài model bridge |
| Clasp visual bridge | <=16 frame **và** <=560 ms, hai pose wrists raised và gap<=.72 shoulderWidth | Overlay dài hơn trong clasp/occlusion |

Pose signing height trong stabilizer là `shoulderY+.88*shoulderWidth`, khác frontend release guard `min(.93,shoulderY+.55*shoulderWidth)` với pose visibility>=.5 và x trong (.02, .98). Các threshold phục vụ mục đích khác nhau (C01, C06).

Kinematic prediction: `dt=clip((now-lastStep)/1000,1/120,.08)`, damping=`.72^missFrames`; dx/dy clamp ±.14, dz±.08. Wrist và các point XY được clamp [.005, .995]; giữ hình dạng tương đối qua translation nhưng clamp từng point có thể ảnh hưởng shape ở mép. Pose reanchor không dùng cùng clamp này. Khi hết visual window, xóa last hand/pose/palm/velocity và reset filter (C06).

**Ba lớp dữ liệu phải phân biệt:** raw observation → stabilizer model/draw outputs → recognitionResults của component. Trong live words (`recordPhase=idle`) hoặc recording words, component **thay modelLeft/modelRight bằng null khi cờ leftBridged/rightBridged true**. Extraction sau đó zero-pad nhóm tay. Vì vậy skeleton nhìn liên tục vẫn có thể tạo gap trong sequence; model bridge “5/260” không có nghĩa năm frame extrapolated luôn được đưa vào words recognition. Backend có cơ chế gap repair riêng với điều kiện khác (C01, C06).

Instant camera batching cũng lấy `diagMeta.observedHands`, tránh tính overlay kinematic là một phiếu quan sát. Non-batch/pilot cần đọc đúng caller; không áp dụng kết luận observed-only của batch cho mọi đường (C01).

```mermaid
flowchart LR
    R["Raw pose and hands"] --> S["HandTrackerStabilizer"]
    S --> D["drawLeft / drawRight"]
    D --> O["Overlay including bridges"]
    S --> M["modelLeft / modelRight and bridged flags"]
    M --> W{"Live or recording words?"}
    W -->|"yes: bridged hand becomes null"| Z["Extraction: missing hand becomes zeros"]
    W -->|"no: caller-specific model path"| X["Instant or other packaging"]
    Z --> B["Backend: measured masks and conditional repair"]
```

Căn cứ C01/C06 và QIPEDC helpers ở chương 06. Sơ đồ không biểu diễn mọi non-batch callback. Chưa render.

## 6. Sequence construction và segmentation

### 6.1. Đồng hồ, lengths và windows

| Giá trị | Nhánh / ý nghĩa | Không phải |
| --- | --- | --- |
| `SEQ_LEN=30` | Standard sequence đủ 30 frame thì gửi last 30 | Không phải FPS, không cố định 2 giây |
| `FRAME_STEP=6` | Standard dispatch bỏ 6 frame cũ, giữ overlap 24 | Không cam kết HTTP cách nhau 300 ms |
| `LIVE_QIPEDC_WINDOW_MS=4200` | Live words giữ rolling timestamps không cũ quá now−4200 | Không phải mọi cử chỉ dài 4.2 s |
| Live buffer cap 140 | Cùng lúc giới hạn count; shift cả frame và timestamp | Không bảo đảm chứa đủ 4.2 s |
| `LIVE_PAYLOAD_MAX_FRAMES=40` | Live HTTP downsample bằng index `round(k*(N-1)/(39))`, giữ hai đầu và cùng timestamps | Không phải resampling DTW 24 hay SSTCN 30 |
| Live preview readiness | >=14 frames, span>=850 ms; không có queued flush, đủ adaptive poll | Không chứng minh gesture đã complete |
| Adaptive poll | `clip(round(rttEma*1.4),320,1800)` ms; RTT EMA `.65*old+.35*clip(rtt,80,5000)` | Khác tracker cadence |

Words segmentation dùng `performance.now()` milliseconds. Instant timestamps dùng `getEpochSecondsNow()` và monotonic generator (epoch seconds; khi không tăng, dùng last+`1e-4` giây, tức 0.1ms). Tasks VIDEO timestamps là performance milliseconds riêng. Backend sequence resampling và boundary helper phải nhận đúng clock/unit của nhánh; không so timestamps này trực tiếp với epoch sau restart (C01, C05, C07).

### 6.2. Live words state transitions

`handleMotionAndSequence()` tách recording/practice/preparing trước live/standard. Recording giữ timeline kể cả zero hand groups; chuẩn bị 2 giây rồi record khoảng 3 giây bằng timers; callback count phụ thuộc frame thật. Practice gửi recording đến API practice, calibration gửi samples; không đi qua toàn bộ live acceptance (C01).

| Trigger / state | Điều kiện và tác động có bằng chứng |
| --- | --- |
| Motion onset | `maxWristSpeed>=.022` hoặc `maxFingerSpeed>=.020`; finger-only cần >=2 jitter frames; sau >=3 fastMotionFrames đặt hadFastMotion, mở lại flush flags. Các “speed” ở đây là displacement giữa callback trong normalized XY, **không chia thời gian** |
| Transitional movement | Wrist>=.014 xóa still; các finger jitter có bộ đếm; low motion sau hadFastMotion bắt đầu `stillSince` |
| Settled burst split | Burst mới sau settled flush và buffer>6 giữ tối đa 4 frame onset, xóa votes. Nếu chưa settled nhưng pause>=220 ms, buffer>=18 và span>=2050 ms, đánh dấu chained split |
| 2 → 1 hand | Đã paired>=10, singleAfterPair>=6, elapsed từ transition timestamp theo implementation>=300 ms, buffer>=16; possibleHandOcclusion không được tính single transition |
| 1 → 2 hand | Đã single>=10, pairAfterSingle>=6, buffer>=16 |
| Settled flush | hadFastMotion, có hands, chưa settledFlushed; still>=340 ms khi span>=1250 ms, nếu không >=420 ms |
| Released flush | Không hands, chưa releaseFlushed; từ lastHand>=500 ms nếu poseWristsRaised, nếu không >=140 ms |
| Flush outer guard | Không cooldown/token/template lock; cách flush trước>=420 ms khi settled, còn lại>=220; buffer>=10, span>=480 ms; phải có một trigger transition/burst/settled/released |
| Split/tail | Chained burst giữ 3..4 frame; hand transition giữ tail theo transition count; 1 → 2 thêm overlap 3. Previous segment gửi riêng, tail vẫn thuộc next segment |
| Hands absent reset | Nếu không đang final flush và vắng>500 ms: reset live state/buffers khi tay trở lại hoặc không còn inference; phản hồi cũ bị window identity check loại |
| Quiet response | `motion_detected===false` hai lượt liên tiếp: giữ tail liên quan response timestamps (mặc định 4, khi tìm được boundary giữ overlap 3), reset motion/votes/token state |

Số frame ở frontend flush có thể >=10 trong khi SSTCN short minimum là 12; một final flush không tự bảo đảm đủ mọi backend gate. Full raw sequence vẫn bị backend chọn nhánh, trim/resample và kiểm tra lại (C01; chương 06).

Standard sequence không live: allowShort cho phép release flush khi buffer>=12, span>=350 ms, >=3 missing callbacks, cách flush>=450 ms, không poseWristsRaised/inference/previous flush. Missing reset ở **20 callbacks** khi pose còn raised hoặc **8** khi không; các ước lượng ms trong comment không là timer. Standard short flush xóa buffer; standard full dispatch splice 6. Live giữ rolling window theo ms/count như bảng trên (C01).

### 6.3. Completion, queue và stale response

Live request gửi `gesture_complete=liveWords && finalFlushRequest`, `allow_short_sequences=allowShort && finalFlushRequest`; preview không tự bật short fallback. Khi HTTP bận, flush FIFO cap 3; vượt cap **bỏ oldest flush**, không bảo đảm giữ mọi gesture dù comment diễn đạt mạnh hơn. Preview chỉ giữ một pending job và nhường flush; finally gửi flush trước preview nếu generation/state/topic/scope vẫn phù hợp (C01, C05).

Response bị bỏ khi generation hoặc conversion mode đổi; live còn kiểm tra object identity của live state, topic và vocab scope. Sau commit, phần buffer có timestamp muộn hơn request được giữ (overlap tối đa 2) để response của segment trước không xóa segment tiếp theo; transition payload override có cách giữ tail riêng. Backend epoch validation không bao trùm mọi DTW early return; xem [hybrid decision](06-recognition-pipelines.md#8-hybrid-decision-logic-và-epoch-boundary) và REV-02/03/04 trong status.

```mermaid
flowchart TD
    F["Recognition frame and timestamp"] --> R{"Recording / practice?"}
    R -->|"record"| REC["Keep timeline including gaps; practice or calibration API"]
    R -->|"live words"| L["Rolling 4200 ms / 140 frames"]
    R -->|"standard sequence"| ST["30-frame window / step 6 or short release flush"]
    L --> G["Motion / still / release / hand-count segmentation"]
    G --> Q["Preview or final flush; queue and stale identity"]
    Q --> DS["Uniform index downsample to at most 40"]
    DS --> API["Sequence API with matching timestamps"]
    ST --> API
    API --> A["Backend gate / matcher / conditional SSTCN"]
    A --> C["Frontend acceptance; chapter 06"]
```

Sơ đồ các nhánh C01/C05; instant landmark path ở mục 2.2, không nằm trong sequence window này. Mermaid chưa render.

## 7. Modification impact

| Thay đổi | Phụ thuộc / nguy cơ có cơ sở | Kiểm chứng cần thiết khi được giao |
| --- | --- | --- |
| Tracker/backend/model assets | Handedness, pose cadence, visibility, relative z, num joints và fallback | Chạy riêng hands/dual/legacy, GPU/CPU; so raw và recognition payload, provenance/checksums |
| Resolution/aspect ratio | QIPEDC y/aspect repair, shape noise, GPU-direct khác canvas | Ghi kích thước video/canvas/input thật; kiểm camera gần/xa; không thay ngưỡng chỉ từ metadata |
| FPS/cadence | Frame-based smoothing/bridge/flush và cap queue khác timer ms | Kiểm fast gestures, low FPS, callback skips; lưu timestamps thay suy count thành giây |
| One Euro parameters | Lag/shape/velocity, motion onset và segmentation | So raw/filtered/bridged streams và số callback bị reset |
| Assignment/mirror | Left reflection, hand-count bucket, SSTCN legacy handedness | Một/hai tay, crossover, clasp, selfie preview và actual payload |
| Missing bridge | Model/draw separation, backend repaired observed masks | Kiểm sequence zeros khi overlay vẫn còn, internal/edge gaps riêng |
| Buffer/downsample | Onset/tail, context, queue pressure, minimum backend length | Gesture liên tiếp, slow server, queued flush overflow và stale responses |
| Timestamp/unit | DTW boundary slow-camera branch, SSTCN resample, digit 10/FSM | Giữ pairs frame/timestamp; epoch seconds khác performance ms; invalid/nonmonotonic timestamps |
| API metadata | `active_instance_engine`, `aspect_ratio`, epoch, camera session | Kiểm callers, request models và gate reject reasons; schema pass chưa là semantic pass |

## 8. Limits và diagnostics

Mất tracking/landmark nhảy cần so raw observation, assignment, filtered output, bridge flags và recognition zeros; overlay đẹp không chứng minh input tốt. Cử chỉ nhanh reset cần xem `end_of_gesture_flush`, `settled_burst_split`, `buffer_reset`, `request_pending_queued`, callback timestamps và `possibleHandOcclusion`. Chi tiết quality/motion gate, DTW và confirmation ở [Recognition Pipelines](06-recognition-pipelines.md).

Git có `tests/handTrackerStabilizer.test.js`, `tests/cameraFraming.test.js`, session/scope/TTS tests và `src/components/pilotProtocol.test.js`. Chỉ xác nhận source test tồn tại, **không chạy suite** hoặc lấy assertions làm kết quả Portable. Chưa render Mermaid; chưa kiểm permission/browser/driver, offline tracking, frame timing, multi-camera/race hoặc accuracy. Launcher source/exact frontend build provenance vẫn thiếu.

## 9. Evidence and compatibility references

Tất cả G references dưới đây thuộc commit tại mục 1. Đường link G dùng relative workspace layout; khi chỉ có gói Portable, link có thể vắng, nhưng L/LB vẫn là evidence chính. Offset được dùng để định vị đoạn đã đọc, không là mapping source map.

| ID | Source / symbol | Local evidence và scope |
| --- | --- | --- |
| C01 | [G/CameraSignRecognizer.jsx](../../../SIGN8/SIGN_LANGUAGE/src/components/CameraSignRecognizer.jsx): `startCamera`, `stopCamera`, `extract75KeypointsFromHolistic/Hands`, `onHandsResultsFast`, `onHolisticResultsFast`, `handleMotionAndSequence`, `handlePickWord` | BEHAVIOR_MATCHED phần camera/landmark/sequence; DEV-DOC-03.5 và kiểm chọn lọc mới: LB capture 382534, scheduling sau capture; extraction~380k; bridged exclusion 390640; pose/occlusion 392263; segmentation 394440; instant 406800; manual 412669 |
| C02 | [LB](../../app/dist/assets/index-Dm3ci2eu.js), [L/index.html](../../app/dist/index.html), [L/CSS](../../app/dist/assets/index-BuguWMxg.css) | SHA-256 LB `b971ccf77e2b01860fdb71e53306e074f126d352525f7e402d3b8f16d5c6b2d3`; vendor URLs 360974, tracking loader/options `Ri`, API wrappers `Un/Yn`; CSS `.camera-view>video,.camera-view>canvas` có `scaleX(-1)` |
| C03 | [G/fastVisionTracker.js](../../../SIGN8/SIGN_LANGUAGE/src/utils/fastVisionTracker.js): `createAcceleratedTracker`, `assignHandsToAnatomicalSides`, `sameDetectedHand`, `syncPoseArmsWithLiveHands` | BEHAVIOR_MATCHED algorithms/options: LB `Pi/Fi/Ii/Li/Ri` khoảng 361632 trở đi; asset URLs/errors DIFFERENT, lấy Portable từ C02 |
| C04 | [G/cameraFraming.js](../../../SIGN8/SIGN_LANGUAGE/src/utils/cameraFraming.js): `AdaptivePerfController`, `isSigningHandOccluded` | Kiểm bổ sung DEV-DOC-04: LB `Ki`369403, `nextFramePlan`369830, `Ui` sau tracker; EMA/tier/cadence và caller khớp |
| C05 | [G/api.js](../../../SIGN8/SIGN_LANGUAGE/src/services/api.js): `sendSequenceForRecognition`, `sendLandmarksForRecognition` | BEHAVIOR_MATCHED selected contracts; LB sequence 245884, landmark 250176, camera_frames409690; [API contracts](04-api-and-session-contracts.md) |
| C06 | [G/handTrackerStabilizer.js](../../../SIGN8/SIGN_LANGUAGE/src/utils/handTrackerStabilizer.js): `OneEuroPointSet`, `HandTrackerStabilizer`, `predictHandWithVelocity`, `reanchorHandToPose` | BEHAVIOR_MATCHED; LB `ii`353575, filters 356294, processHands 356704, model/draw 359511 |
| C07 | [G/pilotProtocol.js](../../../SIGN8/SIGN_LANGUAGE/src/components/pilotProtocol.js): `getEpochSecondsNow`, `createMonotonicTimestampGenerator` | LB `Qr`300085, generator `$r` và `+1e-4`300413, instant caller đã đối chiếu bổ sung; epoch seconds khác words ms |
| C08 | [L/recognizer.py](../../app/backend/vision/recognizer.py): `predict_camera_frames`; [L/qipedc_practice.py](../../app/backend/vision/qipedc_practice.py): `_fill_short_gaps` | Local source chính cho camera temporal state và backend missing-data repair; không dùng storage behavior của Git counterpart khác biệt |

Tiếp theo: [Recognition Pipelines](06-recognition-pipelines.md). Trạng thái và review notes: [DOCUMENTATION_STATUS.md](DOCUMENTATION_STATUS.md).

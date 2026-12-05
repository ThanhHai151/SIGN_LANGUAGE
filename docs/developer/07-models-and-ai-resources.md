# 07 — Models and AI Resources

Trạng thái: **APPROVED** · Task: **DEV-DOC-05** · Đối chiếu: **2026-12-04 (Asia/Saigon)**.

Rà soát nội bộ: **DEV-DOC-08** · [coverage/review dispositions](DOCUMENTATION_STATUS.md#final-audit-dev-doc-08) · Owner APPROVED ngày **2026-12-05 (Asia/Saigon)** trong phạm vi tài liệu.

## 1. Phạm vi và cách đọc bằng chứng

**L/** là Local App Portable, nguồn chính; **G/** là `SIGN8/SIGN_LANGUAGE`, branch `main`, commit `c83ae5d41cb029fddef206959f549df7de826d81`. Compatibility tham chiếu [Source Compatibility Reference](00-source-baseline.md#source-compatibility-reference). Git commit không xác định exact build provenance của Portable. Git links dùng layout và pinned-revision fallback tại [README](README.md#workspace-và-git-links); online availability vẫn UNVERIFIED (REV-10).

**VERIFIED — tĩnh** dưới đây nghĩa là đọc source, metadata, ZIP headers, pickle opcodes dưới dạng ký hiệu và SHA-256; không gọi `torch.load()`, không thực thi pickle, không import App/model, không inference. Shape trong checkpoint là metadata tensor; chưa xác minh tensor storage bằng model load. Learned parameter counts được cộng từ shape của weights/bias, loại BatchNorm running buffers; không dùng kích thước file làm số parameters. Metrics chỉ là bằng chứng archived/offline theo [chương09](09-data-preparation-and-training.md).

Lifecycle ACTIVE mô tả caller hiện hành; OPTIONAL là có điều kiện. Cả hai không chứng minh runtime thành công. Các scripts training G là GIT_ONLY, không mặc nhiên chạy được trong L.

## 2. Model inventory và callers

| Thành phần | Loại và architecture | Input → output/class space | Resource, loader và caller | Lifecycle, compatibility, kiểm chứng |
| --- | --- | --- | --- | --- |
| SSTCN_Attention | Learned: pointwise spatial Conv1d, separate hand self-attention, hai temporal Conv2d, mean pool, Linear | B×3×30×75 → B×K logits; mặc định K=102 | M01; `load_sstcn_model()` → recognizer sequence → API; default historical weights | ACTIVE có gate; core source L/G IDENTICAL; candidate GIT_ONLY; chưa load/infer |
| VSLStaticAlphabetHead | Learned MLP 72 → 64 → 32 → 22 với LayerNorm | Một hand feature 72D → 22 static pose logits | M02; `load_static_alphabet_head()`, recognizer letters/arbitration | OPTIONAL theo readiness/nhánh letters; bundled weights IDENTICAL L/G; chưa infer |
| VSLGestureNet | Learned residual MLP 72 → 128 → 2 residual blocks → 64 → 84 | Feature 72D → 84 logits, có NEUTRAL | M03; `get_trained_model()`, recognizer general/legacy ensemble | ACTIVE initialization; inference có điều kiện ở compatibility branch; không là engine words chính |
| Geometric alphabet | Rule-based, tests về góc, khoảng cách, finger state và orientation | Landmarks21×3, handedness/context → label/score; allowlists theo mode | M04; `alphabet_classifier.py`, helpers trong recognizer | ACTIVE letters/general; không có trainable weights hoặc calibrated probability |
| Digits active path | Rule-based geometric classifier, recognizer temporal logic và detector số 10 | Hand(s), state theo thời gian → digit/NEUTRAL, confidence/confirmation | M04; `digit_classifier.py`, `digit_10_detector.py`, recognizer | ACTIVE theo digits caller; legacy general có arbitration riêng; không dùng digit_aggregator trong path này |
| VSLSequentialDigitAggregator | Utility ghép chữ số qua hold/timeout, FSM riêng | Digit/confidence/timestamp → provisional/committed number | M04; `digit_aggregator.py`; G có module tests | Lifecycle App UNKNOWN: không tìm thấy import/caller trong L; không gán ACTIVE vì test file tồn tại |
| FingerspellingSequence | Learned Conv1d sequence classifier trong source; không có runtime loader đã xác định | sequence_features: [N, 72, 24] → model logits [N, K] | M12; `models/fingerspelling_sequence.py`; helpers select_dominant_hand, sequence_features | Lifecycle App UNKNOWN; không có App import/caller trong L; không phải SSTCN hoặc DTW geometry |
| Live DTW | Template matching, weighted28D/hand, 24 samples, coarse search +DTW +gates | T×75×3 +aspect/completed/scope → entry/distance/confidence/diagnostics | M05/M06; `qipedc_live`, index loader; hybrid sequence caller | ACTIVE words có điều kiện; index IDENTICAL L/G; distance không là softmax |
| Practice/personal references | Landmark template comparison / thêm feature exemplars, không cập nhật weights | Recording +reference/profile → score hoặc candidate support | M06/M07; `qipedc_practice`, `personal_words` | OPTIONAL; personal data không được đọc trong audit |
| MediaPipe task models | Learned upstream landmark detectors; architecture nội bộ không được audit | RGB image/video → hand 21, pose 33; holistic có các outputs khác theo adapter | M08; browser Tasks Vision/legacy tracker; Python ingest có dependency riêng | ACTIVE theo selected tracker/fallback; resource hashes xác minh, delegate/timing chưa kiểm |

Call graph, feature 72D, rule branches, DTW, confidence, temporal confirmation và fallback tại [chương06](06-recognition-pipelines.md); camera/delegates tại [chương05](05-camera-and-landmarks.md). Score từ geometric, neural softmax và DTW có ý nghĩa khác nhau; không cộng chúng thành một accuracy.

## 3. SSTCN_Attention theo implementation

Nguồn M01: `JointAttention`, `SSTCN_Attention.__init__/forward`. Đặt B=batch, T=30, J=75, C=3, K=classes; code forward nhận T từ tensor, còn preprocessing/runtime contract cung cấp 30. J order: pose 0..32, left hand 33..53, right hand 54..74. Dữ liệu là xyz, missing bằng 0. Mạng không nhận explicit missing mask.

| Stage / module | Operation thực tế | Shape ra | Parameters K=102 | Chức năng và giới hạn |
| --- | --- | --- | ---: | --- |
| Input reshape | B, C, T, J → B, T, C, J → (B×T), C, J | BT×3×75 | 0 | Mỗi frame đi qua spatial projection cùng weights |
| `spatial_conv` | Conv1d 3 → 128, kernel 1, bias | BT×128×75 | 512 | Trộn xyz tại từng joint, chưa trộn joints qua convolution |
| `spatial_bn`, ReLU, Dropout | BatchNorm1d 128; dropout p=.3 | BT×128×75 | 256 | BN chạy theo train/eval, affine learned; dropout tắt ở eval |
| `left_hand_attn` | Slice 33:54, permute BT×21×128; MultiheadAttention 128, 4 heads, batch_first; Q=K=V | BT×128×21 | 66048 | Self-attention giữa 21 joints tay trái trong cùng frame |
| `right_hand_attn` | Slice 54:75, separate module như trên | BT×128×21 | 66048 | Weights riêng tay phải; không có cross-hand attention module |
| Reassembly | Clone spatial feature, replace hai hand slices; pose slice giữ nguyên; reshape/permute | B×128×T×75 | 0 | Attention không xử lý pose; không có explicit residual cộng đầu vào attention |
| `temporal_conv1` | Conv2d 128 → 256, kernel(3, 1), padding(1, 0), stride 1, bias | B×256×T×75 | 98560 | Trộn thời gian lân cận tại mỗi joint |
| `temporal_bn1`, ReLU, Dropout 2d | BatchNorm2d 256, p=.3 | B×256×T×75 | 512 | Dropout 2d theo channel khi train |
| `temporal_conv2` | Conv2d 256 → 512, kernel(3, 1), padding(1, 0), stride 1, bias | B×512×T×75 | 393728 | Tăng channels và temporal context |
| `temporal_bn2`, ReLU, Dropout 2d | BatchNorm2d 512, p=.3 | B×512×T×75 | 1024 | Không đổi T/J |
| Global aggregation | Mean theo T rồi J | B×512 | 0 | Mean gồm cả vị trí missing đã qua mạng; không masked pooling |
| `fc_drop`, `fc` | Dropout.3; Linear 512 → K | B×K logits | 52326 | Classification head, chưa softmax |
| Inference caller | Recognizer `softmax(logits)`, ranking và scope/threshold/confirmation | K probabilities rồi result contract | 0 | Softmax toàn lớp trước selection; acceptance ở caller |

Tổng **679014 learned parameters**, 22 trainable tensors và 9 running buffers trong 31 state tensors. Công thức khi chỉ đổi K: **626688 +513×K**. MHA mỗi tay: in-proj 3×128×128 +bias 384 +out-proj 128×128 +bias 128 =66048. Hai temporal kernels 3 liên tiếp có receptive field 5 frames trên đường convolution (INFERRED từ kernel/stride); pooling vẫn tổng hợp toàn 30 frames.

```mermaid
flowchart TD
    A["B x 3 x 30 x 75"] --> B["Reshape BT x 3 x 75"]
    B --> C["Conv1d 1: 3 to 128; BN ReLU Dropout"]
    C --> D["Pose first33: unchanged spatial features"]
    C --> E["Left21: self attention 4 heads"]
    C --> F["Right21: separate self attention 4 heads"]
    D --> G["Scatter hand outputs; reshape B x 128 x 30 x 75"]
    E --> G
    F --> G
    G --> H["Temporal Conv2d 3x1: 128 to 256; BN ReLU Dropout2d"]
    H --> I["Temporal Conv2d 3x1: 256 to 512; BN ReLU Dropout2d"]
    I --> J["Mean time then joints: B x 512"]
    J --> K["Dropout; Linear 512 to K logits"]
    K --> L["Caller softmax; mapping; scope; acceptance"]
```

Không gán graph adjacency, graph convolution, dilation, depthwise convolution, positional encoding hoặc residual blocks của paper cho implementation này. MHA mặc định attention dropout 0; không có LayerNorm/residual wrapper quanh MHA. Residual blocks có ở VSLGestureNet, khác model.

## 4. Checkpoint identities và mục đích

### 4.1. File identity

Các paths L bắt đầu `app/backend/`; G bắt đầu `backend/`. H/RB/RL bên dưới chỉ là alias trong tài liệu.

| ID | File và nguồn | Byte | SHA-256 đầy đủ |
| --- | --- | ---: | --- |
| H | L/G `models/weights/sign_sstcn_attention_model.pth` | 8186546 | `2a8ddcc4d06c4f23aa7910caf77371848034dcdf8f4749d134c5894764cf9697` |
| RB | G `models/weights/sign_sstcn_reconstructed_model.pth` | 8196515 | `370c5edcadfbc2b0b2476b6fb7dfe7ca3d53f68f3a2fcb13036e5b7ebabf9fad` |
| RL | G `models/weights/sign_sstcn_reconstructed_last.pth` | 8196643 | `301dc6bcf0d282acf029ad9c8c921766de6da51d5167f7becafbba630ae319ec` |
| SA | L/G `models/alphabet_static_head_v1.pt` | 35544 | `cab8123e23ed41a6088ba1c6e80a8aaaa9a382663418cc669eacff834795c254` |
| ML | L/G `models/weights.pt` | 369179 | `6965b4ffd9eed45c10317f0cc4eff453470ea4552c081f18ea997d74365907be` |

H IDENTICAL giữa L/G; RB/RL là GIT_ONLY ở các weight locations được khảo sát. Không thay default bằng candidate trong task. Checkpoint baseline ngắn của reconstructed có evaluation artifacts nhưng không nằm trong ba SSTCN weight files trên; hash được ghi ở chương 09, không giả định có thể resume nó.

### 4.2. So sánh metadata đọc trực tiếp

| Contract | H historical default | RB reconstructed best | RL reconstructed last |
| --- | --- | --- | --- |
| Epoch field | 32; không có history để xác nhận trajectory | 10 zero-based; history 11 rows, report gọi epoch 11 | 11 zero-based; history 12 rows, report gọi epoch 12 |
| Architecture/state | 31 state tensors; fc 102×512; 679014 learned parameters; khớp architecture shapes đã đọc | Cùng shape/count; dropout config.3 | Cùng shape/count; dropout config.3 |
| Schema | Không có `schema_version` | 1 | 1 |
| Class mapping | Không lưu class_names; fallback runtime SIGN_DICT_102 | Đủ 102 class_names, đúng thứ tự CLASS_NAMES/SIGN_DICT_102[0..101] | Như RB |
| Preprocessing | Không lưu; loader mặc định v1; đây là runtime assumption, không xác nhận recipe gốc | Dict v1:3×30×75, float32, pose/left/right, normalized image xyz, zero missing, no normalization, linear resampling | Như RB |
| Optimizer | Có state và param_groups; loại/recipe gốc chưa đầy đủ | Có AdamW state theo run config | Có AdamW state theo run config |
| Scheduler / scaler | Không có | ReduceLROnPlateau factor.5, patience 3, last_epoch11; scaler 16384 | Scheduler last_epoch12; scaler 16384 |
| RNG | Không lưu | Torch CPU +CUDA RNG; không có Python/NumPy RNG keys | Như RB |
| Config/history/selection | Chỉ epoch, model_state_dict, optimizer_state_dict, loss —4 keys | run_config, history, best_score, bad_epochs0 | run_config, history, best_score, bad_epochs1 |
| Dataset identity | Không có manifest hash; training membership UNVERIFIED | Manifest SHA-256 `e3340c0d55b27dce703a1575d721c339c73609dc19ad730d616f027099fb3920` | Cùng hash |
| Evaluation association | Archived historical test hash khớp H; không gán 88.6620% cho H | Archived full test/validation hash khớp RB | Không có separate last metrics được dùng trong chương này; best metrics không tự áp dụng |
| Runtime selection | Mặc định hiện hành khi không có override | Candidate qua argument/env rõ ràng | Có thể load làm candidate, nhưng mục đích artifact là tiếp tục run |
| Resume readiness | Không thỏa current trainer schema/manifest/config checks; chỉ weights initialization có điều kiện | State phong phú nhưng resume từ best sẽ quay lại epoch 11; current CLI yêu cầu last+companion best | State phù hợp mục đích resume; thiếu prepared data và layout run; source drift, chưa kiểm thử |
| Reproduction | Recipe/split/environment gốc thiếu; không thể cam kết | Có metadata/report, thiếu raw/prepared ở checkout, archived source hashes khác current; không bitwise guarantee | Như RB |

Không coi `epoch=32` là 33 epochs đã được tái lập. Không coi H/RB/RL tương thích chỉ vì 102 classes; H không mang mapping/preprocessing tự mô tả. Run archived ghi commit `2543d0b7375d6b650e83186b87b0449d7877308b`, `git_dirty=true`; cả 5 source hashes ghi trong run_config khác source tại G hiện tại. Code hiện tại có architecture/state shapes tương thích không đồng nghĩa exact recipe đã tạo RB/RL. Chi tiết [training và readiness](09-data-preparation-and-training.md).

## 5. Loader, readiness và checkpoint compatibility

M01 `load_sstcn_model(weights_path=None,allow_untrained=...)`:

1. Lấy argument truthy, nếu không dùng `VSL_SSTCN_WEIGHTS`. Có override thì chỉ thử override, không tự thử default khi override hỏng; không override mới chọn bundled H. Relative override được mở theo cwd; caller nên cung cấp absolute path đã resolve để tránh chọn sai file.
2. Đọc storage về CPU bằng `torch.load(...,weights_only=True)`; lấy model_state_dict; K từ model_config rồi fc.weight rồi 102. Dựng model cùng dropout config trên device argument (mặc định cpu), strict `load_state_dict()`, `eval()`.
3. `get_preprocessing_version()` trả int version, thiếu/không hợp lệ fallback 1; loader chỉ nhận 1/2. Schema 2 không đồng nghĩa prep 2: unified/fine-tune vẫn có thể lưu schema 2/prep 1.
4. Khi có class_names: kiểm length=K. Nhánh legacy schema 1/K102/prep 1 kiểm đúng CLASS_NAMES và PREPROCESSING; nhánh này nằm trong điều kiện có class_names. H thiếu metadata không được xác nhận mapping bằng chính checkpoint.
5. `_attach_runtime_metadata()` gắn class_names, entry_ids, topic_map, word_class_indices; fallback SIGN_DICT_102/class_i, entries None, legacy topics và words 39..101 cho 102 classes. Entry/topic/word metadata từ checkpoint được lấy trong nhánh class_names tồn tại. Không dựa vào các trường lẻ khi thiếu mapping.
6. `_inspect_checkpoint_metadata()` tính hash và phân loại historical/reconstructed qua known hash hoặc filename+epoch heuristics; schema>=2 được gắn unified_v2. Nhãn này là heuristic nhận diện, không phải bảo đảm provenance/preprocessing/accuracy.
7. Exception được catch/log; fallback model random 102 có `has_weights=false`. Caller `allow_untrained=False` khiến lỗi được raise; startup App có thể không sẵn sàng. `has_weights=true` chỉ là load readiness, không chứng minh model phù hợp dữ liệu.

Recognizer chọn CUDA nếu `torch.cuda.is_available()`, nếu không CPU; chuyển model/device theo caller. Packaged CPU runtime của L và CUDA 13/torch2.12.0+cu130 của archived run là hai môi trường khác nhau. Browser GPU delegate MediaPipe không làm PyTorch có CUDA.

### 5.1. Mapping và scope không được thay thế bằng head size

| Mapping | Quy ước index/source | Chú ý |
| --- | --- | --- |
| SIGN_DICT_102 / CLASS_NAMES | M09; 0=A, 1=Ă, 2=Â; 0..28 letters; 29..38=Số 1..10; 39=Thời gian; 101=Bộ đội | CLASS_NAMES lấy đúng 0..101; `UNKNOWN=102` là sentinel ngoài 102 outputs, không là logits index |
| RB/RL class_names | Metadata đọc trực tiếp, 102 strings đúng legacy order | Có mapping rõ hơn H; không xác nhận dataset membership H |
| STATIC_CLASSES_22 | A, B, C, D, E, G, H, I, K, L, M, N, O, P, Q, R, S, T, U, V, X, Y | Không gồm Đ/diacritics; static pose classes không đồng nghĩa toàn bảng chữ cái VSL |
| VSLGestureNet.CLASSES | M03, 84:0..26 letters có F/J/W/Z, 27=XIN_CHAO, ..., 83=NEUTRAL | Khác order và semantics SSTCN; 83 trong SSTCN là Bố, không NEUTRAL |
| Dynamic unified/personal | checkpoint class_names +entry_ids +topic_map +word_class_indices | Cần đối chiếu lexicon, normalization nhãn/region và code scope; không dùng global legacy dictionary để decode tùy tiện |

Class ID là vị trí neuron; class name là nhãn ứng với vị trí. Entry ID là định danh mục từ lexicon, word label là text hiển thị/canonicalized, video ID là định danh clip nguồn. Một entry có thể nhiều videos/regions; nhiều classes có thể liên quan nhãn gần nhau. Lexicon metadata 3327 entries, SSTCN-linked 66, dictionary 4362 records, live index 3240 unique IDs và K102 là các đơn vị khác nhau.

Thay thứ tự class_names mà giữ nguyên fc rows làm nhãn dự đoán bị hoán vị; training labels, fc rows/bias, evaluator và runtime decode phải đổi cùng nhau. Same K không kiểm được lỗi này.

**Giới hạn dynamic mapping mới xác minh:** M10 `build_sstcn_word_scope()` vẫn lọc `39 <= idx < num_classes` và loại `LEGACY_GT_SSTCN_INDICES` theo index. Unified preparation ghi word_class_indices từ 0..K-1. Vì vậy metadata dynamic/v2 được loader hỗ trợ chưa bảo đảm words ở indices 0..38 hoặc các index legacy-reserved được runtime xét đúng. Cần acceptance test riêng trước tích hợp; không sửa nghiệp vụ trong DEV-DOC-05.

`validate_word_result_scope()` còn kiểm entry/video eligibility, non-word, region/topic/allowed IDs và pending GT, ngoài confidence model. `corroborate_sstcn_entry()==True` cũng có nhánh không có indexed check áp dụng (no entry/index/ID); không tự chứng minh DTW đồng thuận. REV-11 được mô tả tách biệt tại chương 06 và giữ case NOT RUN trong [chương10](10-testing-and-diagnostics.md#6-regression-và-acceptance-backlog).

### 5.2. Checklist tích hợp và rollback

Quy trình đề xuất, **chưa thực hiện**:

1. Lưu baseline hashes H/index/source; giữ nguyên bundled H, dùng candidate path riêng. Kiểm nguồn checkpoint tin cậy, metadata và dependency trước load; audit này không thực thi pickle.
2. Xác minh architecture/state keys/shapes, K và toàn bộ class order; đối chiếu head rows, training labels, entry IDs, topics/regions/word scope. Với dynamic models, giải quyết giới hạn index 39/legacy flags ở trên trước chấp nhận.
3. Kiểm preprocessing **version lẫn nội dung**: joint order, xyz/missing, frame length, reflection v1, normalization/resampling v2; không áp dụng v2 lên dữ liệu v1 đã train hoặc normalize hai lần.
4. Chuẩn bị môi trường và prepared evaluation dữ liệu độc lập có manifest; dùng evaluator thích hợp với mapping/preprocessing. Kiểm offline metrics, confusion classes và unknown/low quality ngoài model trước khi webcam acceptance.
5. Chọn candidate qua argument hoặc `VSL_SSTCN_WEIGHTS` bằng path resolved từ cwd của Backend; khởi động lại process trong đợt được phép. Theo dõi checkpoint hash/version/readiness; kiểm API/Frontend response fields, scope, raw/confidence, confirmation, epoch/session và fallbacks.
6. Kiểm case H default, RB candidate, invalid override, missing weights và schema/shape/mapping mismatch; latency/device và nhận diện người mới là kiểm riêng. Không cho metric test archived thay các kiểm này.
7. Rollback: bỏ override hoặc đặt lại path H đã lưu, restart và kiểm hash/readiness của H; giữ index/schema tương ứng. Không ghi đè H để tránh mất rollback. Nếu đổi index/personal features, rollback đồng bộ theo chương 09.

## 6. Hai learned static models

### 6.1. VSLStaticAlphabetHead

M02 forward: Linear 72 → 64 → LayerNorm 64 → LeakyReLU(.1) → Dropout(.15) → Linear 64 → 32 → LayerNorm 32 → LeakyReLU(.1) → Dropout(.15×.7=.105) → Linear 32 → 22 logits. `predict_feature()` mới softmax. Tổng **7670 parameters**, 10 state tensors. Metadata architecture string ghi dropout tầng hai.1 là mô tả làm tròn/khác code; runtime code .105, eval đều tắt dropout.

Loader thử weights_only=True với whitelist NumPy scalar/dtype qua safe_globals nếu có. Fallback weights_only=False cho PyTorch cũ bị giới hạn vào internal default path +known SHA-256; không là giấy phép load checkpoint tùy ý. Không gọi loader/fallback ở audit này. Loader standalone có thể trả head ngẫu nhiên khi thiếu file; recognizer kiểm file/readiness và bắt lỗi để `has_static_head=false`, tiếp tục rule/fallback theo nhánh.

Metadata SA: input 72/classes 22/seed 42, dataset_source `backend/data/alphabet_v2/datasets/vsl_alphabet_static_v2.npz`, total_training_samples551, training_epochs60, noise_std.005, scale[.98, 1.02], best_holdout_accuracy_pct84.31, created_at `2026-10-30T22:16:41+0700`. Đây là metadata/report, không phải accuracy vừa đo; không đủ chứng minh signer generalization.

G `train_alphabet_static_head.run_training()` hiện có: stratified per-class 80/20, seed 42+c, train-only feature noise/scale, batch 32, AdamW lr.003, wd.001, CE smoothing.05, cosine 60 epochs eta_min1e-5, best holdout state. Source thừa nhận cùng người ký. Có `allow_pickle=True` ở script đọc NPZ; task chỉ đọc numeric/string arrays với allow_pickle=False, không chạy script. Checkpoint không lưu optimizer/scheduler/RNG để full resume. Xem dataset/readiness chương 09.

### 6.2. VSLGestureNet

M03 input block Linear 72 → 128, LayerNorm 128, LeakyReLU(.1). Mỗi trong hai `ResidualBlock(128)`: Linear 128 → 128, LN, LeakyReLU, Dropout.15, Linear 128 → 128, LN; cộng input rồi LeakyReLU. Classifier Linear 128 → 64, LeakyReLU, Linear 64 → 84 logits. Tổng **90388 parameters**, 24 state tensors; residual có thật ở đây.

`get_trained_model()` dựng CPU/eval model, default ML, strict state_dict, `has_weights` flag; load exception/missing được log và flag false, caller quyết định fallback. Source gọi `torch.load(map_location=cpu)` không chỉ định weights_only, nên semantics phụ thuộc PyTorch version; không dùng loader này để khảo sát checkpoint chưa tin cậy. `recognizer` softmax/letters mask/arbitration ở general/legacy branch; không thay thế sequence model.

G `download_dataset.build_augmented_dataset()` sinh hand landmarks tổng hợp và class-specific geometric offsets, noise/rotation/scale; NEUTRAL là random landmarks. Nó ghi sources URLs vào metadata nhưng không fetch video trong function. `train_model.train()`: sample-random 80/20 sau augmentation, batch 64, AdamW.002/wd 1e-4, cosine 25epochs, save cuối state_dict. Không có signer/source split/seed recipe/checkpoint training metadata đầy đủ. Có code và dataset không tự chứng minh ML được tạo chính xác từ lần chạy nào.

## 7. AI resource register

Format/contracts của data mutable tại [chương03](03-configuration-and-storage.md); chỉ liệt kê format personal, không mở profile.

| Resource/path từ L root trừ khi ghi G | Format / contract / nguồn | Loader / thay đổi phụ thuộc |
| --- | --- | --- |
| H, SA, ML tại mục 4 | PyTorch ZIP; bundled runtime resources IDENTICAL G | M01/M02/M03; đổi architecture, mapping, preprocessing, dependency và acceptance cùng weights |
| G RB/RL và `sign_sstcn_reconstructed_model.json` | GIT_ONLY candidates +export metadata; manifest identity có trong checkpoint | SSTCN loader/current trainer; best dành selection/inference, last dành resume |
| `app/backend/models/vsl_102_dictionary.py`, `training/sstcn_data.py`, `models/alphabet_static_head.py`, `models/sign_model.py` | Source mappings 102/22/84; không là training samples | Model/evaluator/recognizer/lexicon; đổi order cần migration fc/labels |
| `app/backend/data/qipedc_reference/live_index.npz` | Bundled compressed NPZ v5, 33365307 bytes; SHA `c85ad330d3ecf5350d9b9ac888539bfc0b2cb474821e1b22b0f26cf9b40d3d89` | M05; env/cache/seed selection có thể thay bundled file; shape/schema/weights/coarse phải đồng bộ |
| `app/backend/data/qipedc_reference/*.npy`, `sources.json` | 21 landmark files/21 records, provenance alias video-entry; IDENTICAL G | M05/M06/generator; không đủ rebuild 3240 IDs; source changes cần re-extract/version |
| `app/backend/data/sources/qipedc_dictionary.json` | 4362 source records; catalog | Lexicon/generator eligibility, video IDs/region; không là loaded template count |
| `app/backend/data/vsl_lexicon.json` | 3327 entries, metadata common 804/linked 66/videos 6595 | `models/lexicon.load_lexicon()`; L storage/path behavior DIFFERENT G, dùng L |
| Personal NPZ, vị trí profile theo chương 03 | Runtime-generated `features,observed,penalties`; chưa schema field | M07; tối đa 5 newest/entry; không thay model weights; cần migration khi feature/weights/norm đổi |
| G `backend/data/sstcn/sources.json`, `splits.csv`, `dataset_summary.json` và archived manifest | Metadata nguồn, split, checksums; raw/prepared vắng tại paths khảo sát | Fetch/prep/train/evaluate; hash manifest phải gắn đúng checkpoint; xem chương 09 |
| `app/dist/vendor/mediapipe/models/*.task` | Bundled tasks-vision models ở bảng dưới; không là Python mediapipe package | Browser tracker M08; versions/URLs/delegates, asset serving và extraction phải được kiểm riêng |

| MediaPipe resource dưới vendor models | Byte | SHA-256 | Contract/reachability |
| --- | ---: | --- | --- |
| hand_landmarker.task | 7819105 | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` | Hand21 model cho Tasks; internal architecture chưa audit |
| pose_landmarker_lite.task | 5777746 | `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a` | Pose33 lite cho fast path |
| pose_landmarker_full.task | 9398198 | `4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad` | Pose33 detailed path có điều kiện |
| holistic_landmarker.task | 13683609 | `e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8` | Bundled resource; file tồn tại không chứng minh mọi tracker dùng nó; legacy Holistic package còn có assets riêng |

Tasks Vision package metadata 0.10.14 đã ghi trong baseline. G frontend/ingest URLs có thể trỏ Google/CDN/latest trong khi L dùng vendor; chưa tải hoặc đối chiếu remote model bytes. Python ingest cần dependencies riêng; browser asset có mặt không khắc phục thiếu Python mediapipe trong Portable.

## 8. Evidence register và phần chưa xác minh

| ID | Source/artifact tại revision đã nêu | Symbols / phạm vi |
| --- | --- | --- |
| M01 | [L/sstcn_model.py](../../app/backend/models/sstcn_model.py), [H](../../app/backend/models/weights/sign_sstcn_attention_model.pth), [G/RB](../../../SIGN8/SIGN_LANGUAGE/backend/models/weights/sign_sstcn_reconstructed_model.pth), [G/RL](../../../SIGN8/SIGN_LANGUAGE/backend/models/weights/sign_sstcn_reconstructed_last.pth) | JointAttention, SSTCN_Attention, load_sstcn_model, _inspect_checkpoint_metadata, _attach_runtime_metadata; safe opcode metadata/hash |
| M02 | [L/alphabet_static_head.py](../../app/backend/models/alphabet_static_head.py), [SA](../../app/backend/models/alphabet_static_head_v1.pt), [G/train_alphabet_static_head.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/train_alphabet_static_head.py) | Architecture, STATIC_CLASSES_22, load_static_alphabet_head, run_training |
| M03 | [L/sign_model.py](../../app/backend/models/sign_model.py), [ML](../../app/backend/models/weights.pt), [G/download_dataset.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/download_dataset.py), [G/train_model.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/train_model.py) | ResidualBlock, VSLGestureNet, CLASSES, get_trained_model, synthetic builder/train |
| M04 | [L/recognizer.py](../../app/backend/vision/recognizer.py), [alphabet_classifier.py](../../app/backend/vision/alphabet_classifier.py), [digit_classifier.py](../../app/backend/vision/digit_classifier.py), [digit_aggregator.py](../../app/backend/vision/digit_aggregator.py), [digit_10_detector.py](../../app/backend/vision/digit_10_detector.py) | Callers/model readiness/softmax/rule arbitration; chương 06 có branch detail |
| M05 | [L/qipedc_live.py](../../app/backend/vision/qipedc_live.py), [live_index.npz](../../app/backend/data/qipedc_reference/live_index.npz) | index_path, _compatible_index, _load_index_cached, _variants, match_live_words, corroborate_sstcn_entry |
| M06 | [L/qipedc_practice.py](../../app/backend/vision/qipedc_practice.py), [sources.json](../../app/backend/data/qipedc_reference/sources.json) | prepare_reference, compare_recording, reference lifecycle |
| M07 | [L/personal_words.py](../../app/backend/vision/personal_words.py) | save_reference, load_references; format inspection only |
| M08 | [G/fastVisionTracker.js](../../../SIGN8/SIGN_LANGUAGE/src/utils/fastVisionTracker.js), [camera/landmarks evidence](05-camera-and-landmarks.md) | Chỉ scope BEHAVIOR_MATCHED với LB; resource URLs DIFFERENT; vendor task file checksums mới ở mục 7 |
| M09 | [L/vsl_102_dictionary.py](../../app/backend/models/vsl_102_dictionary.py), [L/sstcn_data.py](../../app/backend/training/sstcn_data.py), [skeleton_norm.py](../../app/backend/vision/skeleton_norm.py) | SIGN_DICT_102, CLASS_NAMES, PREPROCESSING, get_preprocessing_version, v1/v2 |
| M10 | [L/word_scope.py](../../app/backend/vision/word_scope.py), [lexicon.py](../../app/backend/models/lexicon.py) | build_sstcn_word_scope, _resolve_sstcn_entry, LEGACY_GT_SSTCN_INDICES, validate_word_result_scope, load_lexicon |
| M11 | [G/run_config.json](../../../SIGN8/SIGN_LANGUAGE/docs/sstcn/evaluation/sstcn_reconstructed_full/run_config.json), [model_card.json](../../../SIGN8/SIGN_LANGUAGE/docs/sstcn/evaluation/sstcn_reconstructed_full/model_card.json) | Actual archived config/source hashes; khác source hiện tại, không full recipe |
| M12 | [L/fingerspelling_sequence.py](../../app/backend/models/fingerspelling_sequence.py) | Final audit source coverage: 72-channel features/24 samples, Conv1d stack +AdaptiveAvgPool1d6 +Linear head; không model load, inference hoặc training; weights/provenance/runtime readiness chưa xác minh |

Chưa xác minh model load trên Portable, runtime accuracy/latency, independent signers, exact historical training recipe, full reconstructed trajectory recovery, remote MediaPipe identities hoặc complete DTW rebuild. Không đổi weights/index/code. Readiness, commands chưa chạy, leakage và migration tại [chương09](09-data-preparation-and-training.md); review còn mở tại [status](DOCUMENTATION_STATUS.md).

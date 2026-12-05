# 09 — Data Preparation and Training

Trạng thái: **APPROVED** · Task: **DEV-DOC-05** · Đối chiếu: **2026-12-04 (Asia/Saigon)**.

Rà soát nội bộ: **DEV-DOC-08** · [coverage/review dispositions](DOCUMENTATION_STATUS.md#final-audit-dev-doc-08) · Owner APPROVED ngày **2026-12-05 (Asia/Saigon)** trong phạm vi tài liệu.

Đọc nhanh: readiness ở mục 6, commands chưa chạy ở mục 10. Mục 2–5/7–9 giữ data, archived metrics và index evidence chuyên sâu; đây là mô tả pipeline hiện có, không là nhiệm vụ nghiên cứu training.

## 1. Phạm vi bằng chứng và dataset availability

L/ là Local App chính thức; G/ là `SIGN8/SIGN_LANGUAGE`, branch main, commit `c83ae5d41cb029fddef206959f549df7de826d81`. Xem [Source Compatibility Reference](00-source-baseline.md#source-compatibility-reference). Training/preparation/evaluation/index scripts dưới đây thuộc **GIT_ONLY source** tại revision này; không là exact provenance của weights/index Portable. L/G default SSTCN, static/MLP weights và live index IDENTICAL. Architecture, loaders và checkpoint identities H/RB/RL/SA/ML tại [chương07](07-models-and-ai-resources.md).

**VERIFIED — tĩnh/offline:** source, numeric/string NPZ arrays với allow_pickle=False, ZIP/pickle opcodes dưới dạng ký hiệu, JSON/gzip manifest, CSV và SHA-256. Không thực thi pickle, App, webcam, inference, trainer, evaluator, generator hoặc test suite. Không download/cài dependencies/đọc personal samples. Kết quả archived là **reported**, kể cả source report dùng chữ “đã kiểm chứng”. Không coi lần đọc report này là chạy lại thí nghiệm.

| Dataset / mục đích | Hiện hữu ở paths đã khảo sát | Số liệu có bằng chứng | Thiếu / giới hạn provenance |
| --- | --- | --- | --- |
| MLP 84 synthetic | G `backend/data/vsl_dataset.npz`; L có dataset_metadata.json nhưng không có NPZ tại corresponding path | X 12600×72 float32, y 12600 int 64, classes 84; metadata 150/class | Builder tạo landmarks tổng hợp, không fetch URL trong sources. Không có signer/video gốc hay split manifest; chưa nối chính xác lần train ML với NPZ |
| Static22 | G `backend/data/alphabet_v2/datasets/vsl_alphabet_static_v2.npz` | X 551×72 float32, y 551 int 64, 22 classes; SA metadata 551 samples | Script nói dữ liệu thực/cùng signer; audit chỉ kiểm numeric/string arrays, không xác nhận danh tính signer/source clips hoặc independently reproduce 84.31% |
| Historical SSTCN H | H có weights, G legacy/report/evaluation artifacts | 102 outputs, epoch 32 metadata; không có class/prep/manifest trong H | Original train notebook/recipe/splits/video/signer/environment không đầy đủ; recovered dataset không chứng minh training membership H |
| Reconstructed legacy SSTCN | G sources.json, download_receipt, SHA256SUMS, classes, splits.csv, dataset_summary; archived full manifest.gz, run_config/history/metrics/predictions | 6 archives được metadata ghi tổng 1793877824 bytes; 47643 input skeleton files theo manifest accounting; kept 41645/102 classes | G `backend/data/sstcn/archives`, `raw`, `prepared` không có tại checkout. URLs/checksums có trong metadata, chưa xác minh availability hoặc actual archive bytes lại |
| Unified/v2 multisource | G ingest/harmonizer/preparer/trainer/Colab helper source | Dynamic K; manifest schema 2; prep 1 hoặc 2; split fields có signer nếu nguồn cung cấp | G `backend/data/vsl_unified/prepared` vắng; không có run/dataset đủ để công bố counts/accuracy; source license/identity cần xác minh theo từng nguồn |
| QIPEDC live/practice | L/G live_index +21 supplemental NPY +sources.json; dictionary/lexicon catalog | 3240 unique indexed IDs, 23791 feature variants; không là train/test samples | 21 NPY không đủ toàn bộ build inputs; catalog video counts không chứng minh local raw videos hiện hữu |
| Personal calibration | Có API/format/source, không mở dữ liệu profile | Không báo cáo sample/signer counts từ user data | Quyền sử dụng, provenance, split và compatibility cần xác nhận riêng khi có task dữ liệu |

NPZ identities đọc offline: G MLP **3043079 bytes**, SHA-256 `7273bbff38b3dee7e760177c308a8824c101a3fd061d683b1689fc1b8309523f`; G static **267504 bytes**, SHA-256 `0a254daadb4a5dee58d3b11b97071fa093ea2470df6e8a3d609b6d886bfc53b9`. Không đọc các object arrays hoặc metadata cá nhân.

`download_dataset.build_augmented_dataset()` sinh 21 hand joints theo prototypes/class offsets, NEUTRAL random, thêm Gaussian.015, rotation±15°, scale.9..1.1 rồi feature 72D. Metadata URLs Hugging Face/Kaggle/WLASL là **source references được ghi**, không chứng minh real-video training. Không dùng 12600/84 làm thống kê SSTCN. Không xác nhận người cung cấp/owner/license dataset chỉ từ hội thoại hoặc tên tài khoản URL (D01/D09).

## 2. Raw → prepared contracts

### 2.1. Fetch và extraction

D01 `fetch_sstcn_data`: đọc archive name/Drive ID/GitHub release URL/SHA; auto ưu tiên GitHub rồi Drive. Download Range có kiểm response, reject HTML/invalid ZIP, đối chiếu checksum, dùng .part rồi replace. `safe_extract()` kiểm path traversal, absolute/drive path và symlink, skip __MACOSX; giữ tree mỗi archive dưới `output/raw/<archive-stem>`. Ghi download_receipt với bytes/hash/retrieved_at/source_policy. Fetch source không chứng minh quyền sử dụng hoặc giải thích ai đã ký trong clip. Không gọi network ở audit.

D02 `prepare_sstcn` nhận numeric NPY hoặc legacy scalar object-array dict có `keypoints`, optional label. D03 `load_source()` dùng restricted NumPy unpickler whitelist cho legacy object format, không là generic allow_pickle=True; audit **không thực thi** path đó. Khi phục hồi thật cần kiểm nguồn tin cậy/format thay vì mở object tùy ý.

Video path hỗ trợ MP4/MOV/AVI/MKV/WEBM qua OpenCV +legacy MediaPipe Holistic; frame_stride mặc định 2, complexity 1, min_detection/min_tracking.5, RGB, 33 pose+21 left+21 right, missing groups bằng 0. Đây là implementation hiện có, không phải chứng cứ pipeline video gốc đã tạo H. Report G ghi isolated mediapipe 0.10.21; Portable thiếu Python mediapipe ở baseline khảo sát, browser vendor assets không thay dependency này.

D04 `ingest_videos` mở rộng nguồn folder/ViSign/QIPEDC/VSL400 qua folder/CSV adapters, ghi raw NPY 30×75×3 và `records.jsonl`: file, raw_label, source_name, group, video_id, signer_id nếu tìm thấy. Signer có thể từ metadata/filename; unknown không tự được định danh. Extraction có Holistic/Tasks fallback và dual full/crop helpers; Tasks URLs/model bytes không được coi giống L chỉ từ tên. Multi-view grouping giữ base clip/signers theo adapter; cần audit chất lượng record trước chia tập.

### 2.2. Canonicalization và preprocessing

| Contract | Legacy prepare_sstcn / v1 | Unified prepare_unified_dataset / v2 option |
| --- | --- | --- |
| Accepted skeleton | [T, 75, 3], [3, T, 75], [T, 225] | Canonical source skeleton; ingest records; optional legacy SSTCN/personal inputs |
| Validation | T>0, đúng 75 joints/3coords, numeric finite, không all-zero; embedded label phải khớp folder khi có | Canonicalization +label harmonizer, min-samples, dedup, split; review errors/report |
| Resampling/output | Linear resample 30 → float32[3, 30, 75] | Canonicalize 30 rồi normalize nếu prep 2 → float32[3, 30, 75] |
| Coordinates | MediaPipe image-normalized xyz; không shoulder normalization | `normalize_sequence_tjc_v2()`: zero lower body 23..32, per-frame upper-body center, sequence-median 2D shoulder width; fallback center/span nếu pose thiếu |
| Missing | Zero ở extraction; interpolation giữa frame missing/present có thể tạo intermediate coordinates | V2 normalization giữ all-zero input joints bằng 0; resampling trước đó vẫn có giới hạn nội suy missing |
| Labels | Folder sign_NNN hoặc embedded integer 0..101; legacy class_mapping cố định | NFC/normalization, synonyms, lexicon match, region handling; dynamic class_keys/class_names/entry_ids/topics |
| Metadata | Schema 1, CLASS_NAMES102, PREPROCESSINGv1, seed, val_fraction, files/hashes, samples | Schema 2, prep 1 hoặc 2, class metadata/topics/harmonization report, source/signer/split_group |

V2 center ưu tiên midpoint hai shoulders, một shoulder, mean upper pose hoặc mean valid joints. Scale lấy median shoulder width, nếu không có lấy fallback spans, nếu không 1, clamp eps. Không nên gọi mọi fallback là invariance chính xác với camera/perspective. V1 runtime có reflection legacy-left-hand cho words theo checkpoint; đây là runtime compatibility path, không tự áp v2 hoặc mirror augmentation lên training. Chi tiết coordinate contracts tại [chương06](06-recognition-pipelines.md).

D04 `LabelHarmonizer` dùng norm_key/synonyms, by_key/unaccent match và region từ suffix/BNT video/explicit fields; mặc định có thể tách `entry::region`; topics từ lexicon/category/keywords. Quy tắc string không chứng minh hai signs là tương đương ngôn ngữ. Unified sort class_keys, giữ class đủ min_samples mặc định 2, ghi word_class_indices0..K-1. **Runtime word scope vẫn có index 39/legacy restrictions**, xem chương 07 trước dùng model dynamic.

Prepared outputs gồm `sequences.npy` [N, 3, 30, 75]float32, `labels.npy` [N]int 64, `classes.json`, `manifest.json`; unified thêm topics/harmonization_report. Legacy dùng staging memmap/tempdir rồi swap; không chạy các writes này. D03 `load_prepared()` dùng allow_pickle=False/mmap, kiểm shapes/rows/labels/file hashes khi manifest có, schema 1 exact legacy mapping/prep và schema 2 valid mapping/prep. Manifest sample row/source/hash cho phép truy ngược **file nguồn được ghi**; không tự truy ra signer/video gốc khi metadata thiếu.

```mermaid
flowchart TD
    A["Recovered archives or raw videos"] --> B["Fetch receipt and source hashes"]
    B --> C["Skeleton NPY or video extraction"]
    C --> D["Canonical finite nonzero T x 75 x 3; resample30"]
    D --> E["Legacy labels 0..101 and raw-coordinate v1"]
    D --> F["Unified harmonizer; optional body-centric v2"]
    E --> G["Dedup and group-aware split; exclude held-out offline augmentations"]
    F --> G
    G --> H["sequences labels classes manifest; optional topics"]
    H --> I["Loader checks hashes mapping shape and coverage"]
    I --> J["Train-only online augmentation if enabled"]
```

## 3. Splits, duplicates và offline leakage audit

### 3.1. Legacy reconstructed algorithm

D02/D03: filename `sign_XXX_vid_YY_ZZ` cho label, group `label/sign_XXX_vid_YY`, augmentationZZ; `00` được code coi original. test/test_set path cố định test. Non-test groups có cùng(label, sequence hash) được union/reconcile, giữ original group vào source_group. Exact hash trùng test sẽ quarantine cả corresponding non-test group/siblings; dedup ưu tiên test rồi nguồn khác, conflicting-label hash gây lỗi.

Chia **sau khi dữ liệu đã có offline augmentation**: per-label original(augmentation 0) groups sorted rồi shuffle seed 42; số val groups max 1, min(G-1, round(.15×G)); tất cả siblings đi cùng group. Sau chia, loại augmentation!=0 trong val/test. Đây là group-aware split trên recovered filename convention, không phải lịch sử split gốc H. Train online augmentation (nếu bật) mới áp dụng sau split.

Trainer kiểm train hash disjoint cả val/test và group disjoint train-val; **không kiểm group-disjoint train-test**. Group tên test có thể restart numbering, không suy signer từ YY.

### 3.2. Manifest identity và kết quả tính lại offline

Nguồn D05 archived `dataset_manifest.json.gz`, đọc gzip JSON không load model. SHA-256 trên **bytes manifest sau giải nén**:
`e3340c0d55b27dce703a1575d721c339c73609dc19ad730d616f027099fb3920`, khớp RB/RL. Không dùng hash file.gz thay hash này.

| Split | Kept rows | Original theo augmentation=0 | Offline augmented | Classes represented | Unique(label, group) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 38818 | 7562 | 31256 | 102 | 4384 |
| Validation | 1407 | 1407 | 0 | 102 | 799 |
| Test | 1420 | 1420 | 0 | 102 | 1420 |
| Tổng | 41645 | 10389 | 31256 | 102 | Không cộng groups giữa splits để suy số signer/video gốc |

Accounting kiểm lại: **47643 −129 duplicates −5869 excluded evaluation augmentations =41645**; rejected 0, excluded_test_overlap_groups0 trong manifest. Row indices/labels consistent. “Original” là convention augmentation 0 trong manifest, không chứng minh 10389 independent raw videos hay signers.

G `splits.csv`:41645 rows, fields row/source/label/group/source_group/augmentation/split/sha 256; SHA-256 `9371b556f564639ec985fb61ee97f621f790180862e553d5228ba976b10d62b9`. dataset_summary ghi sequence-array hash `c6cf7cf6db048ffe13c3cdc0deb26c0c2b82798899809054fc20257282824db7`, labels-array hash `2cdb36dfffc6c7c481b620fb7e3ae785cab8e587f6135d7d1e5f489bf0bc219e`; arrays vắng nên **chưa rehash actual prepared tensors**.

| Key kiểm intersection | Train–val | Train–test | Val–test | Diễn giải đúng phạm vi |
| --- | ---: | ---: | ---: | --- |
| sha 256 sequence | 0 | 0 | 0 | Không có exact sequence hash overlap trong manifest; không loại gần trùng/source overlap |
| (label, group) | 0 | 1174 | 234 | Test IDs có thể restart numbering; collision không tự là leakage, cũng không chứng minh source independence |
| (label, source_group), chỉ rows có field | 0 | 0 | 0 | source_group có ở 40225 train+val rows, **không có ở 1420 test rows**; số 0 liên quan test là thiếu field, không là bằng chứng disjoint |
| signer_id | UNVERIFIED | UNVERIFIED | UNVERIFIED | 0/41645 rows có signer_id; không kiểm được signer-independent |

Với fallback source_group → group, số unique groups train 4410, val 803, test 1420; khác reconciled group counts, cần giữ cả hai khi trace aliases. Exact sample independence ở mức hash được kiểm; source independence với external test và signer independence vẫn **UNVERIFIED**. Không dùng augmentation noise/rotation để thay thế nhiều người ký thực.

### 3.3. Unified split

D04: hash sau canonicalization/normalization để dedup; duplicate cross-label được giữ class đầu và ghi duplicate thay vì legacy error — cần review harmonization conflicts trước train. Split components union (source_name, clip, group) và known(source_name, signer, signer_id) xuyên classes; fixed-test components được giữ. Greedy assignment cố bao phủ classes/targets với ít nhất một train component/class, không bảo đảm exact stratification fractions. Held-out offline aug bị loại.

Known signer grouping có thể giúp tránh overlap **trong source namespace**; missing signer hoặc cùng người có ID khác giữa sources không tự được nối. Cần signer identity audit/multiview mapping và per-class coverage trước gọi signer-independent. Min 2 samples/class không đồng nghĩa có đủ 3 independent groups để train/val/test; trainer có thể reject thiếu coverage.

MLP `train_model` split sample-random 80/20 sau synthetic augmentation, không seed/source/signer grouping. Static `train_alphabet_static_head` per-class seeded 80/20, train noise/scale sau split, source mô tả cùng người ký; không gọi đó là held-out signer evaluation.

## 4. Online và offline augmentation

Archived full run ghi **augment=false**; 38818 train rows đã gồm 31256 offline augmented rows. Không gán KVSL online transforms cho run này hoặc H khi config không ghi.

D06 `SequenceDataset` chỉ augment train khi flag bật, seed theo(seed, epoch, row), num_workers0 trong trainer. Profile legacy: rotation±.12 **radian**, scale.95..1.05, Gaussian std.003 quanh(.5, .5, 0), restore missing rồi temporal shift±2. Profile kvsl dùng `apply_kvsl_augmentations()` theo thứ tự dưới. Các ranges là **caller composition thực tế**, không lấy helper defaults rộng hơn.

| KVSL transform trên [3, T, 75] | Probability | Parameter/công thức trong composer | Missing/giới hạn |
| --- | ---: | --- | --- |
| Uniform scale | .7 | s~U(.85, 1.18) v2; (.92, 1.08) v1; p'=center+s(p-center) | Center 0 v2, (.5, .5, 0) v1; restore zeros |
| XY rotation | .7 | θ~U(±14°) v2, ±8° v1; XY rotation quanh center | Restore zeros; giả định rotation nhỏ giữ nhãn |
| Translation | .5 | delta xyz~U(±.06) v2, ±.03 v1; delta_z×.5 | Restore zeros; image/body units khác nhau |
| Inter-hand shift | .4 | Independent hand delta±.035 v2/±.015 v1, z×.5; update pose wrist/elbow bằng 2-link IK | Restore missing, giữ arm lengths trong XY theo helper; không bảo đảm sign semantic/anatomy 3D |
| Time stretch | .6 | rate U(.80, 1.25); rate>=1 compress length max 6, round(T/rate) và random edge-pad; rate<1 crop max 6, round(T×rate) rồi stretch | Linear interpolation **không restore original missing mask**, có thể lấp joint giữa missing/present frames |
| Temporal shift (elif) | .24 unconditional | Chỉ nếu stretch không chọn và lần draw mới<.6; shift integer±3, edge-clipped indices | .4×.6=.24, không là.6 độc lập; neither=.16 |
| Gaussian noise | .6 | std.012 v2/.004 v1 | Restore missing zeros |
| Joint dropout | .35 | Mỗi(T, J) có p_drop=.06, zero cả 3channels | Tạo missing mới; không thay nhãn nếu thông tin còn đủ — assumption |
| Hand occlusion | .25 | Chỉ khi cả hai tay từng present; chọn tay.5, zero span 2..5 frames tại T 30 | Giữ pose; không mô phỏng mọi occlusion thật |

Sau transforms có nan_to_num. Không horizontal mirror trong composer vì chirality có thể đổi nghĩa. Claims docstring “preserve missing strictly” cần giới hạn theo từng transform; temporal interpolation thay temporal support. Augmentation giả định deformation nhỏ vẫn cùng sign, cần inspect/refine bằng dữ liệu thật; không là robustness measurement.

Personal fine-tune `CalibrationDataset` repeat mặc định 8:rep 0 gốc, rep>0 KVSL theo seed/epoch/index. Static head augment trực tiếp feature 72D với noise.005, scale.98..1.02; khác skeleton-space KVSL. Các augmented rows không là signer mới.

## 5. SSTCN trainer và archived run

D07 `train_sstcn.train/run_epoch` dùng load_prepared, dynamic classes/topic metadata; assert train/val nonempty, class coverage trừ allow-partial-classes cho development, hash/group checks mục 3. Tạo SSTCN theo K/dropout. Seed Python/NumPy/Torch, CUBLAS_WORKSPACE_CONFIG=:4096:8, cuDNN deterministic true/benchmark false và deterministic algorithms. Chúng giảm nondeterminism trong phạm vi hỗ trợ, không tự bảo đảm reproducibility xuyên code/hardware/version.

| Parameter | Current CLI default tại G revision | Archived full run_config thực sự ghi |
| --- | --- | --- |
| Data/output | backend/data/sstcn/prepared; output required | backend/data/sstcn/prepared; backend/runs/sstcn_reconstructed_full |
| Epoch budget / batch | 40 /8 | 12 /32 |
| LR / weight decay / dropout | .001 / .0001 / .3 | .001 / .0001 / .3 |
| Seed / patience / threads | 42 /8 /4 | 42 /5 /4 |
| Device / AMP | auto /false | cuda /true |
| Online augmentation | false; profile legacy | false; các profile/class-balanced/smoothing mới không có trong archived config |
| Loss | CrossEntropy; class-balanced false, label-smoothing 0 | Không gán option mới vào historical config; archived recipe có source hashes riêng |
| Scheduler | plateau; cosine optional | Archived checkpoint chứa ReduceLROnPlateau factor.5, patience 3 |
| Init / resume / partial | None /None /false | None /None /false: report train từ random initialization |
| Environment | Phụ thuộc runtime hiện tại | Python 3.12.3, NumPy 2.2.6, Torch 2.12.0+cu130, CUDA 13, RTX 3050Ti Laptop GPU |

Optional class-balanced weights là inverse-square-root train frequency, normalize mean 1; label smoothing chỉ train. Validation CE không weighted/smoothing. AdamW, clip grad norm 1; AMP/autocast+GradScaler chỉ CUDA enabled. Plateau mode min, val_loss, factor.5, patience 3; cosine T_max=epoch budget, eta_min=lr×.01. Epoch sampling dùng Torch generator seed+epoch, train shuffle, val không shuffle; no online augmentation val/test.

Best chọn tuple **(val_accuracy, −val_loss)** lexicographic, không chỉ val_loss. Improvement reset bad_epochs, ngược lại tăng; stop khi bad_epochs>=patience. LAST ghi mỗi epoch; BEST chỉ improvement. `save_checkpoint()` temporary replace. Checkpoint schema 1 cho đúng legacy 102/v1, else 2; lưu model/optimizer/scheduler/scaler, history, best/bad, run_config, manifest, class/prep, torch/cuda RNG. History CSV/learning curves được xuất; **cuối trainer tự evaluate best trên val/test**, nên chạy train command cũng có evaluation/output writes.

```mermaid
flowchart TD
    A["Load prepared; mapping hash split coverage checks"] --> B["Initialize model or weights-only init"]
    B --> C["Create optimizer scheduler scaler"]
    C --> D["Optional resume restores states and epoch"]
    D --> E["Epoch-seeded sampler and train-only augmentation"]
    E --> F["Train CE; backward; clip; optimizer step"]
    F --> G["Validation no augmentation; loss accuracy"]
    G --> H["Scheduler; compare accuracy then negative loss"]
    H --> I["Save last; best if improved; history and RNG"]
    I --> J{"Budget or patience reached"}
    J -->|No| E
    J -->|Yes| K["Evaluate best on val and test; export artifacts"]
```

Archived full config/model card/history tại D05/D07 ghi commit `2543d0b7375d6b650e83186b87b0449d7877308b`, git_dirty=true. Cả **5/5** recorded source hashes (train_sstcn, sstcn_model, evaluate_sstcn, sstcn_data, prepare_sstcn) khác current G. Hash file hiện tại khớp Portable ở một số core modules không khôi phục patch dirty cũ. Không coi chạy current defaults là reproducing RB.

D07 `colab_train_sstcn.create_gpu_bundle()` đóng prepared files, required sequences/labels/classes/manifest, topics/report optional; **không bundle code/dependencies/toolchain/source identity**. Printed recipe 60 epochs, batch 32, KVSL, class-balanced, smoothing.1, cosine, patience 10, AMP là đề xuất unified, không là config đã tạo RB/RL. Không thực hiện upload/notebook trong DEV-DOC-05.

## 6. Resume, fine-tune và reproduction

**Resume** tiếp tục state của cùng run; **fine-tune** dùng learned weights với data/objective mới và optimizer/run mới; **reproduction** cần định nghĩa phạm vi: tạo lại architecture/recipe, tái đạt metric trong tolerance hay bitwise trajectory. Không đánh đồng ba việc.

### 6.1. Current resume checks

CLI bắt resume resolved path đúng `<output>/last.pth`, output có companion `best.pth`; không resume thì output có nội dung bị reject. Phải cùng manifest hash/class_names, so config **seed, batch_size, dropout, lr, weight_decay, amp, augment**. Restore model/optimizer/scheduler/scaler, Torch/CUDA RNG, history, best_score, bad_epochs, start=epoch+1; epochs là **tổng budget** phải vượt resumed epoch.

Chưa so đầy đủ augment-profile, scheduler type, class-balanced, smoothing, threads/dependency versions và không lưu Python/NumPy RNG states. Per-item augmentation/sampler re-seed giúp một phần, không chứng minh restore mọi stochastic state. Optimizer chứa moments/step, scheduler chứa LR progression/patience, scaler chứa AMP scale; thiếu chúng làm trajectory thay đổi dù weights/epoch giống.

RL có states phù hợp mục đích, nhưng current G `backend/runs/sstcn_reconstructed_full` vắng. Cần phục hồi verified RL thành last.pth và RB thành best.pth trong layout run được review, matching prepared dataset+config/source/environment; không tự copy ở task này, không gọi copy hai file là full resume. H thiếu schema/manifest/classes/scheduler/scaler/RNG, không qua current resume contract.

### 6.2. Weights initialization và personal fine-tune

`--init-from` exclusive resume: nếu checkpoint class_names bằng active mapping thì strictload toàn model; nếu khác/thiếu, bỏ fc và load backbone strict=False. Vì H thiếu class_names, init-from H có thể reset head dù K vẫn 102. Không tự kiểm preprocessing đầy đủ trong path này; caller cần xác minh data contract và intended transfer.

D08 `finetune_personal`: load base metadata/preprocessing, canonical samples, normalize v2 nếu base yêu cầu; harmonize không split regions; append classes khi cần, copy old fc rows, new rows random, dropout.25. Replay optional per-class<=4 nhưng không kiểm đầy đủ replay manifest/hash/mapping/prep; cần audit trước dùng.

Trainable prefixes temporal_conv2, temporal_bn2, fc; các params khác freeze, nhưng `model.train()` vẫn có thể cập nhật running stats của BatchNorm layers đã freeze weights. Defaults 15epochs, batch 16, AdamW 3e-4/wd 1e-4, CE smoothing.05, clip 1, repeat 8. Không held-out validation/best selection; final train_accuracy trong checkpoint là training fit, không generalization. Output schema 2, class/entry/topic/word/prep metadata và model_state, không optimizer/scheduler/scaler/RNG/run manifest cho full resume.

### 6.3. Reproducibility/readiness matrix

VERIFIED trong bảng là source/artifact hiện hữu, **mọi operation chưa thực thi**.

| Operation | Required / available artifacts | Missing hoặc blocker | Code/command; expected output | Readiness / bước tiếp |
| --- | --- | --- | --- | --- |
| Train SSTCN từ đầu | Trainer+architecture+mapping available; cần verified prepared tensors/manifest | Raw/prepared vắng; source drift archived run | C02/C04; new run, best/last/history+eval | Có code, chưa ready chạy; phục hồi data/provenance/môi trường |
| Resume H | Có H model+optimizer | Thiếu metadata/schema/dataset/scheduler/scaler/RNG/recipe; current resume reject | Không có full-resume command hợp lệ cho H; C05 chỉ weights init | Không full resume; thiết kế transfer run mới nếu được giao |
| Resume reconstructed | RL+RB, run metadata available | Thiếu prepared/layout/source patch/environment; incomplete config/RNG guarantees | C06 sau restoration; last, best/history mới | Có path có điều kiện; chưa verified trajectory |
| Fine-tune | Base+mapping, có trainer init-from/personal | Data mới/replay provenance, held-out signers, scope dynamic | C05/C07; new checkpoint | Code supported, không coi calibration train acc là acceptance |
| Evaluate checkpoint | Weights+reports/evaluator available | Prepared data vắng; prep/mapping compatibility phải kiểm | C08; metrics/predictions/confusion/per_class | Chưa chạy; archived metrics không là webcam test |
| Tạo practice reference | Có 21 seed NPY, API+prepare_reference source | New video/dependencies/Python mediapipe và extraction provenance | D10/API POST prepare; cache NPY/reference response | Dùng seed/new extraction khác readiness; không có dedicated CLI được xác nhận |
| Rebuild live index | Builder/current schema/index/catalog available | Complete videos/NPYs+source identities/toolchain thiếu | C09; candidate NPZ | Không bitwise rebuild-ready; staged output và audit trước replace |
| Thêm từ mới | Lexicon/dictionary+eligibility, video/ref hoặc labeled dataset | Region/label/source rights/quality, scope/version acceptance | D04/D10; C03/C09 theo template hoặc learned path | Thêm DTW entry không tự thêm SSTCN neuron; train thêm class cần mapping/head cùng đổi |
| Tích hợp model mới | Loader override/checklist chương 07 | Dynamic scope restrictions, dependencies/acceptance | Override sau review; health/hash/response contracts | Metadata load không đủ acceptance; giữ H rollback |
| Personal format migration | save/load source hiện có | Không schema gate/migration tool; không mở user data | Không CLI migration được xác nhận; checklist mục 9 | Cần versioned design+consent/data plan khi được giao; chưa sửa |

## 7. Evaluation và metric-to-checkpoint association

D09 `evaluate_sstcn.evaluate/metrics_from_confusion`:load prepared, no augmentation, strict weights load, argmax toàn classes, top-k min(5, K), float32 CE. Confusion matrix rows=true, cols=pred; precision_c=TP/column_sum, recall_c=TP/row_sum, F1=2PR/(P+R), undefined đặt 0. Accuracy=trace/N; macro mean trên K classes kể cả support 0, weighted F1 theo true support. Xuất metrics.json, per-class, predictions.csv, confusion NPY/CSV/PNG. Đây là **classifier evaluation**, không có live scope/DTW/quality/confirmation/reject pipeline.

| Archived evaluation / split / run | Checkpoint, data identity, prep | N | Accuracy / top 5 (%) | Macro P/R/F1 | Weighted F1 |
| --- | --- | ---: | --- | --- | ---: |
| historical_test /test | H hash chương 07; manifest `ac0de2be89bb5270e598fbfbb851a32cbd5ad02b219b4819089686cb70bcd4b3`; v1 fallback; training membership H unverified | 1420 | 86.6197 /98.2394 | .896571/.866817/.859422 | .859082 |
| reconstructed_full /test | RB hash chương 07; manifest e334…3920 khớp RB; schema 1/prep 1 | 1420 | 88.6620 /99.5070 | .907942/.885190/.883727 | .884439 |
| reconstructed_full /validation | Cùng RB+full manifest, prep 1; selected best epoch 10 metadata | 1407 | 85.7854 /98.6496 | .872381/.856803/.854117 | .856137 |
| reconstructed_baseline /test | Checkpoint hash `e67e5ff733251ee5f9c4d5f965ae06ee539c00bf522ee1199871264d0bd91795`; manifest `ccf7303b641852aea1d48059cebb6132d377dd9762728eae467d9878f9d0c299`; v1, short baseline report | 1420 | 25.1408 /59.5070 | .266524/.250323/.213570 | .214389 |

**Offline CSV recount trong DEV-DOC-05, không inference:** historical 1230/1420, full-test 1259/1420, full-val 1207/1407 đúng accuracies JSON. Historical/full-test có cùng 1420 unique sequence hashes **cùng thứ tự** và cùng true_index từng row; source strings khác prefix/path. Vì vậy có cơ sở so accuracy trên cùng hashed test examples dù full-dataset manifest hash khác. Chênh **29 đúng thêm, +2.0423 điểm phần trăm** không chứng minh signer independence, absence of original-H training overlap hoặc runtime Portable cải thiện tương ứng. Không tính lại precision/F1 từ model; các giá trị P/R/F1 trên vẫn là archived JSON.

RB trainer best_score val.8571428571428571 khác float32 evaluator.8578535891968728; G STATUS nêu trainer AMP vs final float32. Ghi rõ hai con số/nguồn, không sửa report để khớp. RL không tự hưởng metrics RB.

Historical claims 93.87% README, 85.77% trong report cũ/weightedF 1.8487 và 91.02% validation image được G STATUS thảo luận là không cùng evaluation protocol/identity. DEV-DOC-05 đọc STATUS/archived JSON, không tái trích DOCX hoặc đo lại các claims đó; không dùng chúng làm acceptance threshold. Report nói 58 tests đã chạy trước đây là historical report, không phải suite đã chạy trong task này hoặc trên L.

Failure review cần xem off-diagonal classes, source groups/region, camera preprocessing và low-confidence; không giảm threshold chỉ để nâng classifier top 1. QIPEDC self-evaluation dùng chính nguồn/templates là retrieval diagnostic, không là test generalization trên signer mới hoặc end-to-end subtitle accuracy.

D09 `predict_sstcn` canonicalizes raw input nhưng không áp v2 normalization theo checkpoint, decode bằng global CLASS_NAMES102. Không trình bày nó như universal prediction CLI cho dynamic/v2 checkpoints; có thể sai nhãn hoặc index. Evaluator dynamic có checkpoint names, nhưng prepared input phải đúng prep/mapping; không mặc nhiên bảo đảm mọi model/data pair được semantic validation.

## 8. DTW reference → live index generation

Feature 28D/hand, FRAMES 24, weights, variants/masks/penalties và distance formulas tại [chương06](06-recognition-pipelines.md). Không dùng practice 30 hay SSTCN 30 thay live 24. Index không là learned model checkpoint.

D10 `build_qipedc_live_index`:

1. `select_entries(scope,include_variants=True)` dùng lexicon/word eligibility, allowed Nationwide/South, regions/video aliases; include DEFAULT_WORDS trong policy. Optional sync-dictionary có network/catalog writes, không chạy ở task này.
2. Reuse seed `v3_<video>.npy` hoặc cache/practice; canonical Holistic extraction nếu thiếu. Dual Tasks full/crop views ưu tiên current Tasks version rồi cached v6/v5/v4 helpers; hybrid giữ canonical và dual theo policy. `--scope all` có thể extract cả dictionary videos trong khi pack chỉ eligible live entries; `--limit` là subset, không full rebuild.
3. Download thiếu videos, extract workers, cache pose-only/missing cases; Tasks dual IMAGE full 800p/adaptive 512×384 crop có retry wider crop khi hand visibility giảm. Existing canonical NPY không tự sinh lại dual crop views nếu thiếu video.
4. `live_reference_items()` +`supplemental_live_references()` tạo(entry_id, npy_path); sources.json chỉ nhận allowed entry/video pair và path basename. Reference provenance là filename/alias, không tự là raw-video content hash.
5. `pack_index()` group theo entry, dedup paths, load allow_pickle=False; `_variants(arr,1.0,reference=True,compact_reference=...)`; compact crop chỉ khi entry đã có variants và path kết thúc_crop.npy. Skip invalid/unrecognized files; bucket theo 1/2 hands. Số variants khác số clips/entries.
6. Concatenate features/observed/penalties; ID index mỗi bucket; var_to_entry int 32 lặp theo số variants; source filename per variant. `_coarse_pool()` reshape 24 thành 6bins×4 và observed-masked mean, max denominator 1.
7. Ghi schema, compressed NPZ temporary rồi replace. Protect-existing chỉ khi main output resolve đúng DEFAULT_OUTPUT: reject nếu mất ID hiện có; không kiểm quality/metrics/bitwise equality. Source dùng `os.fchmod`, portability Windows của generator chưa được chạy kiểm.

```mermaid
flowchart TD
    A["Dictionary and lexicon: eligible entry-video pairs"] --> B["Cached or downloaded source videos"]
    B --> C["Canonical Holistic and optional Tasks full/crop NPY"]
    C --> D["Supplemental source aliases; entry and NPY pairs"]
    D --> E["Reference variants: 24 samples, 28D per hand"]
    E --> F["Unilateral bucket"]
    E --> G["Bilateral bucket"]
    F --> H["Features observed penalties IDs mapping sources"]
    G --> H
    H --> I["Observed masked coarse 6 bins; exact feature schema"]
    I --> J["Candidate NPZ; ID coverage and compatibility review"]
    J --> K["Atomic promotion only after validation; retain baseline"]
```

### 8.1. Current NPZ contract

Producer của các bucket fields là `pack_index()`; consumer chính `_load_index_cached()` và `_indexed_references/_stage1_candidates` trong qipedc_live; sources phục vụ provenance/audit. Shapes/dtypes **đã đọc từ bundled artifact**, không generator execution.

| Key | Shape uni / bi | Dtype uni / bi | Producer → consumer; semantic meaning |
| --- | --- | --- | --- |
| feature_schema | scalar | <U 59 | index_feature_schema → _compatible_index; exact representation identity |
| uni_ids / bi_ids | (988, ) / (2272, ) | <U 32 / <U 43 | pack_index → bucket IDs; 20 IDs nằm cả hai buckets, union 3240 |
| uni_features / bi_features | (4695, 24, 1, 28) / (19096, 24, 2, 28) | float16 | reference variants → DTW feature templates |
| uni_observed / bi_observed | (4695, 24, 1) / (19096, 24, 2) | bool | variant masks → masked distance/coarse pooling |
| uni_penalties / bi_penalties | (4695, ) / (19096, ) | float16 | variant penalties → distance scoring adjustment |
| uni_var_to_entry / bi_var_to_entry | (4695, ) / (19096, ) | int 32 | pack local ID index → variant-to-entry lookup; not global class ID |
| uni_coarse / bi_coarse | (4695, 6, 1, 28) / (19096, 6, 2, 28) | float16 | observed-masked pooling → coarse candidate search |
| uni_sources / bi_sources | (4695, ) / (19096, ) | <U 25 | input NPY basename → provenance tracing; not loader admission field |

Exact schema:
`qipedc-geometry-v5/24/28/0.36,0.54,0.56,0.96,0.36,0.12,0.24`.
Current index 33365307 bytes, SHA-256 `c85ad330d3ecf5350d9b9ac888539bfc0b2cb474821e1b22b0f26cf9b40d3d89`. Full rebuild cần toàn entry/video selection snapshot, complete canonical/dual NPYs hoặc videos+extractors/model bytes, crop/version/options, source aliases, feature code/schema và deterministic packaging policy. Không chỉ cần 21 bundled NPY.

Offline artifact audit DEV-DOC-05: đủ 15 keys, finite features/coarse/penalties, var_to_entry trong bounds/monotonic và bao phủ từng ID, đúng variant/mask/source lengths. Tính masked pooling 6×4 từ stored features/masks rồi cast float16 cho **max absolute difference 0 ở cả hai coarse buckets**. Đây là kiểm consistency NPZ hiện hữu, không chạy generator/matcher hoặc xác nhận raw-video provenance.

Thêm một reference cần entry/video đủ eligibility, source NPY đúng 75×3 representation và extraction/aspect provenance, variants đúng feature contract; builder thường pack lại selected set vào candidate. Chỉ build subset rồi thay default sẽ mất IDs, protect_existing có thể reject. Thêm entry DTW không tạo/negotiate lớp neural mới.

## 9. Index/personal compatibility và migration

D10/D11 `_compatible_index()`: có feature_schema thì phải exact current string; thiếu schema chỉ nhận **legacy 14D**. Legacy expansion zero-fills extra dimensions và adjusts representation qua helper, không tương đương reference 28D đã extract thật. Chưa schema 28D không được xem là current v5.

G `qipedc-index-build.yml` và `qipedc-index-retry.yml` là workflow source, historical branch/dispatch/options không là proof đã tạo bundled index. **Retry merge giữ IDs/features/observed/penalties/var_to_entry/coarse nhưng bỏ feature_schema và *_sources**. Với 28D, thiếu schema khiến current loader reject. Thiếu sources là mất provenance, không tự là loader rejection vì loader không yêu cầu sources. Không gộp hai lỗi này thành một.

D11 `personal_words.save_reference()` lưu features/observed/penalties và filename fingerprint từ bytes của cả ba arrays; `load_references()` chọn tối đa 5 newest/entry, cache theo path/mtime. **Không có feature_schema/preprocessing version gate**. Khi thay feature extraction, weights hoặc normalization, cùng shape 28D vẫn có thể được so với semantics khác và âm thầm sai. Fingerprint không cho biết semantic version; index admission gate không bảo vệ personal NPZ. Đây là REV-09; không đọc/migrate user data trong task.

Checklist migration/rebuild/rollback đề xuất, chưa thực hiện:

1. Pin feature order/weights/normalization/FRAMES/schema, extractor/model bytes/source selection; archive current index hash và resource metadata. Nếu đổi semantics nhưng giữ shape, vẫn đổi schema.
2. Build candidate ngoài active path với đầy đủ inputs; kiểm ID retention/eligibility, masks, finite values, shapes, dtypes, var_to_entry bounds/order, coarse consistency và sources coverage; stamp đúng schema bằng producer sau audit, không chỉ thêm string để qua gate.
3. Review retry merge giữ exact matching schema và sources hoặc rebuild current producer; không mix buckets/schema/weights khác nhau. Schema cùng string không thay checksum/provenance.
4. Personal format cần schema/version và explicit load policy; missing schema phải có legacy identification/migration hoặc re-record. Không thể invert weighted features để bảo đảm tái tạo raw landmarks đầy đủ; ưu tiên re-extract từ approved raw hoặc re-record.
5. Validate loader compatibility và actual runtime trong task được phép, including migration rejection/mixed profiles/cache invalidation; path/mtime caching có thể cần restart. Kiểm retrieval/false positives trên dữ liệu độc lập, không self-eval alone.
6. Promote candidate atomically sau review, giữ index cũ và personal representation tương ứng; rollback cả feature code/index/personal version đồng bộ. Không để code cũ đọc profile đã đổi semantics.

## 10. Developer commands — chỉ xác minh cú pháp theo source

**Tất cả lệnh dưới đây CHƯA CHẠY/CHƯA KIỂM THỬ.** Chúng dành cho đợt thực hiện được giao riêng, sau khi giải quyết readiness. Cwd là **G root**, `python` là interpreter môi trường phát triển đã chuẩn bị, không mặc nhiên dùng Portable runtime. Placeholder trong dấu <> phải được thay bằng path/dataset thật đã xác minh; không tạo dữ liệu giả. Chọn output mới ngoài resources đang active. Không dùng Shell multiline kiểu Bash trong PowerShell.

| ID | Source-confirmed command template | Expected output / prerequisites |
| --- | --- | --- |
| C01 | `python -m backend.training.fetch_sstcn_data --sources backend/data/sstcn/sources.json --output "<RECOVERY_ROOT>" --source auto --extract` | Network download/write archives/raw/receipt; chỉ khi được giao recovery, kiểm checksum/license |
| C02 | `python -m backend.training.prepare_sstcn --input "<RECOVERED_RAW_ROOT>" --output "<NEW_PREPARED_DIR>" --val-fraction 0.15 --seed 42 --frame-stride 2` | sequences/labels/classes/manifest; legacy object/video dependencies cần review |
| C03 | `python -m backend.training.ingest_videos --input-dir "<APPROVED_VIDEO_DIR>" --output "<NEW_INGEST_DIR>" --source folder --frame-stride 2` | NPY+records.jsonl; folder adapter không tự biết signer; thêm CSV/nguồn adapter khi có |
| C04 | `python -m backend.training.train_sstcn --data "<VERIFIED_PREPARED_DIR>" --output "<NEW_RUN_DIR>" --epochs 40 --batch-size 8 --lr 0.001 --weight-decay 0.0001 --dropout 0.3 --seed 42 --patience 8 --device cpu` | Current default-like new run; không archived reproduction; cuối tự eval best |
| C05 | `python -m backend.training.train_sstcn --data "<VERIFIED_PREPARED_DIR>" --output "<NEW_TRANSFER_RUN_DIR>" --init-from "<TRUSTED_BASE_CHECKPOINT>" --epochs 40` | Weights transfer, new optimizer/head policy mục 6; check class/prep trước |
| C06 | `python -m backend.training.train_sstcn --data "<MATCHING_PREPARED_DIR>" --output "<RESTORED_RUN_DIR>" --resume "<RESTORED_RUN_DIR>/last.pth" --epochs 40 --batch-size 32 --lr 0.001 --weight-decay 0.0001 --dropout 0.3 --seed 42 --patience 5 --threads 4 --device cuda --amp` | Chỉ sau verified last/RB companion/layout/data/config/environment restoration; resume checks không đủ bảo đảm bitwise |
| C07 | `python -m backend.training.finetune_personal --base-checkpoint "<TRUSTED_BASE_CHECKPOINT>" --personal-dir "<APPROVED_CALIBRATION_DIR>" --output "<NEW_PERSONAL_CHECKPOINT>" --replay-data "<COMPATIBLE_PREPARED_DIR>" --epochs 15 --batch-size 16 --lr 0.0003 --repeat 8 --seed 42` | Personal checkpoint, train fit only; phải có data authorization/replay checks riêng |
| C08 | `python -m backend.training.evaluate_sstcn --checkpoint "<TRUSTED_CHECKPOINT>" --data "<COMPATIBLE_PREPARED_DIR>" --output "<NEW_EVAL_DIR>" --split test --batch-size 8 --device cpu` | metrics/predictions/confusion/per_class; classifier-only, không webcam |
| C09 | `python -m backend.training.build_qipedc_live_index --scope all --output "<CANDIDATE_INDEX_NPZ>" --extractor hybrid --dual-scope all` | Có thể download/extract/write caches; full inputs/deps/Windows portability chưa verified; candidate NPZ chỉ sau audit |
| C10 | `python -m backend.training.prepare_unified_dataset --source-dir "<VERIFIED_INGEST_DIR>" --output "<NEW_UNIFIED_PREPARED_DIR>" --preprocessing-version 2 --min-samples 2 --val-fraction 0.15 --test-fraction 0.10 --seed 42` | Dynamic schema 2/classes/topics/manifest/report; review signer components and runtime scope first |
| C11 | `python -m backend.training.colab_train_sstcn --data "<VERIFIED_UNIFIED_PREPARED_DIR>" --bundle "<NEW_GPU_BUNDLE_ZIP>"` | ZIP+printed recipe; không bundle source/dependencies, không tự reproduce hoặc deploy |

Practice path không có dedicated CLI được xác nhận trong khảo sát này. API source là `POST /api/qipedc/practice/{entry_id}/prepare?video_id=<ELIGIBLE_VIDEO_ID>` gọi `prepare_reference()`, có thể download/extract/cache khi thiếu. Request/response/eligibility ở [chương04](04-api-and-session-contracts.md); đây là mô tả contract, chưa gửi HTTP.

## 11. Evidence register và handoff

| ID | Source/artifact G tại commit đã nêu, trừ L ghi rõ | Symbols / bằng chứng |
| --- | --- | --- |
| D01 | [fetch_sstcn_data.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/fetch_sstcn_data.py), [sources.json](../../../SIGN8/SIGN_LANGUAGE/backend/data/sstcn/sources.json), [dataset_summary.json](../../../SIGN8/SIGN_LANGUAGE/backend/data/sstcn/dataset_summary.json) | fetch, safe_extract, archive provenance/checksums/counts; không download |
| D02 | [prepare_sstcn.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/prepare_sstcn.py) | Sample identity, reconcile_groups, dedup/grouped_split, prepared writer |
| D03 | [sstcn_data.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/sstcn_data.py), [L/skeleton_norm.py](../../app/backend/vision/skeleton_norm.py) | load_source, canonical_sequence, load_prepared, SequenceDataset, PREPROCESSING, v2 normalization |
| D04 | [prepare_unified_dataset.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/prepare_unified_dataset.py), [label_harmonizer.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/label_harmonizer.py), [ingest_videos.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/ingest_videos.py) | Labels/records/extraction/dynamic mapping/dedup/_assign_splits |
| D05 | [archived full manifest.gz](../../../SIGN8/SIGN_LANGUAGE/docs/sstcn/evaluation/sstcn_reconstructed_full/dataset_manifest.json.gz), [splits.csv](../../../SIGN8/SIGN_LANGUAGE/backend/data/sstcn/splits.csv), [STATUS](../../../SIGN8/SIGN_LANGUAGE/docs/sstcn/STATUS.md) | 41645-row audit, source_group missing test, archived context |
| D06 | [augmentations.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/augmentations.py), [sstcn_data.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/sstcn_data.py) | apply_kvsl_augmentations, helpers, legacy augmentation/call probabilities |
| D07 | [train_sstcn.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/train_sstcn.py), [colab_train_sstcn.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/colab_train_sstcn.py), [run_config.json](../../../SIGN8/SIGN_LANGUAGE/docs/sstcn/evaluation/sstcn_reconstructed_full/run_config.json) | CLI/defaults, init/resume, train/checkpoint/selection, source-hash drift |
| D08 | [finetune_personal.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/finetune_personal.py) | CalibrationDataset, finetune_personal, freeze/replay/head/metadata limitations |
| D09 | [evaluate_sstcn.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/evaluate_sstcn.py), [predict_sstcn.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/predict_sstcn.py), [MLP builder](../../../SIGN8/SIGN_LANGUAGE/backend/training/download_dataset.py), [MLP trainer](../../../SIGN8/SIGN_LANGUAGE/backend/training/train_model.py), [static trainer](../../../SIGN8/SIGN_LANGUAGE/backend/training/train_alphabet_static_head.py) | Classifier metrics/decode limits; synthetic and static data protocols |
| D09a | [historical metrics](../../../SIGN8/SIGN_LANGUAGE/docs/sstcn/evaluation/sstcn_historical_test/metrics.json), [full test metrics](../../../SIGN8/SIGN_LANGUAGE/docs/sstcn/evaluation/sstcn_reconstructed_full/test/metrics.json), [full val metrics](../../../SIGN8/SIGN_LANGUAGE/docs/sstcn/evaluation/sstcn_reconstructed_full/validation/metrics.json), [short baseline metrics](../../../SIGN8/SIGN_LANGUAGE/docs/sstcn/evaluation/sstcn_reconstructed_baseline/test/metrics.json) | Metric-to-checkpoint/manifest identities |
| D09b | [historical predictions](../../../SIGN8/SIGN_LANGUAGE/docs/sstcn/evaluation/sstcn_historical_test/predictions.csv), [full test predictions](../../../SIGN8/SIGN_LANGUAGE/docs/sstcn/evaluation/sstcn_reconstructed_full/test/predictions.csv), [full val predictions](../../../SIGN8/SIGN_LANGUAGE/docs/sstcn/evaluation/sstcn_reconstructed_full/validation/predictions.csv) | Offline correct-count/hash/true-label comparisons, không inference |
| D10 | [build_qipedc_live_index.py](../../../SIGN8/SIGN_LANGUAGE/backend/training/build_qipedc_live_index.py), [build workflow](../../../SIGN8/SIGN_LANGUAGE/.github/workflows/qipedc-index-build.yml), [retry workflow](../../../SIGN8/SIGN_LANGUAGE/.github/workflows/qipedc-index-retry.yml), [L/practice](../../app/backend/vision/qipedc_practice.py), [L/API](../../app/backend/app.py) | select_entries, live_reference_items, pack_index, _coarse_pool, reference preparation |
| D11 | [L/qipedc_live.py](../../app/backend/vision/qipedc_live.py), [personal_words.py](../../app/backend/vision/personal_words.py), [live_index](../../app/backend/data/qipedc_reference/live_index.npz) | index_feature_schema, _compatible_index, legacy expansion, personal save/load and metadata-only audit |

Readiness này áp dụng khi được giao task reproduction/evaluation riêng: cần verified prepared/raw, archived dirty source patch, identity và compatible inputs trước cam kết tái lập. Index cần complete input inventory và migration policy, không chỉ script. [Chương10](10-testing-and-diagnostics.md#6-regression-và-acceptance-backlog) giữ cases LEGACY-EXPECTED, CORROBORATION-NO-CHECK, IDX-RETRY, dynamic mapping/personal schema ở NOT RUN. Final audit không lặp dataset/math audit hoặc mở nghiên cứu training; trạng thái, review và known limitations tại [Status](DOCUMENTATION_STATUS.md).

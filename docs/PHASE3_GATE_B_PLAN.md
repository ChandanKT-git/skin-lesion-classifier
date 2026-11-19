# Phase 3 Gate B plan: CutPaste-3Way / EfficientNet-B4 / Gaussian density

Date: 2026-11-17. **Final Gate B revision; awaiting explicit Gate C authorization. Planning/documentation only.**

The reviewer accepts CutPaste-3Way self-supervision, **EfficientNet-B4 only**, the selected 1,792-dimensional pooled backbone representation (documented below), Gaussian density, raw square-root Mahalanobis scores and exact class-specific AID weights with separate probabilities. This is an approved reconstruction architecture, not identification of the target authors' exact implementation. Training/preprocessing/resource policies below remain explicit proposals. This document authorizes no implementation, checkpoint download/load, training, scoring or experiment. The revision removes the purposeless inner holdout, separates original CutPaste settings from the reconstruction, and makes bounded smoke execution independent of the full schedule.

## 1. Initialization and checkpoint

Use the repository's existing torchvision 0.26.0 implementation and the explicit enum `EfficientNet_B4_Weights.IMAGENET1K_V1`, never the movable DEFAULT alias. The official artifact is `https://download.pytorch.org/models/efficientnet_b4_rwightman-23ab8bcd.pth`. Load the full pretrained state strictly before removing its ImageNet classifier, then initialize only the new surrogate head with an explicit seed. Do not initialize from any ISIC classifier or other fold's detector. No silent random-weight fallback if the artifact is absent or fails verification.

Gate C would resolve/download once, calculate and persist the **full SHA-256**, record source URL/enum/library versions and verify checkpoint loading. The filename's short hash is not a substitute for that full identity. No full file hash is claimed at Gate B, and no matching artifact was found in the standard local checkpoint directory inspected during planning. Pretraining is an explicit proposal; the approved backbone alone did not prescribe it. [Torchvision model documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b4.html), [versioned implementation](https://github.com/pytorch/vision/blob/v0.26.0/torchvision/models/efficientnet.py).

## 2. Input preprocessing and CutPaste-3Way

Original training RGB images only; no MedSAM masks, white-filled backgrounds, lesion crops, image-dependent calibration or learned global image statistics. Proposed deterministic scoring transform: PIL RGB conversion, **direct square 380×380 bicubic resize** retaining the complete field of view, tensor values /255, RGB means `(0.485,0.456,0.406)` and stds `(0.229,0.224,0.225)`. No random augmentation, center crop or test-time augmentation for density fitting/scoring. Reject unreadable/nonfinite/incorrect-shape inputs instead of silently skipping them.

This deliberately uses B4's nominal 380px input and pretrained normalization, but **not** the weight preset's shorter-edge-384/center-crop-380 geometry. It also differs from the cited benchmark's 224px/mean-std-0.5 setup. The whole-field square resize, distortion and normalization changes are explicit reconstruction assumptions; they must have unique preprocessing identities. [Official preprocessing preset](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b4.html).

For training, resize first, apply shared whole-image ColorJitter with brightness/contrast/saturation/hue 0.1, then create three views from the same base image:

| Surrogate label | View and proposed parameters |
|---|---|
| 0 | Base image without a pasted patch; shared color jitter is allowed. |
| 1 | Normal CutPaste: area fraction uniform `[0.02,0.15]`; log-uniform aspect ratio `[0.3,1/0.3]`; rounded patch dimensions; random source/destination in the same image; patch ColorJitter 0.1. |
| 2 | Scar CutPaste: width uniform `[2,16]` pixels, height `[10,25]` pixels; patch ColorJitter 0.1; rotation uniform `[-45,45]` degrees, expanded RGBA patch, alpha-mask paste at a valid random destination. Pin PIL's rotation/resampling/coordinate-rounding semantics to the cited implementation. |

Keep the scar dimensions in absolute pixels, as in the cited code; **do not silently scale them from 224 to 380**. Their smaller relative area at 380px is an assumption to review. No foreign-image patches, lesion-mask constraints, extra flips, MixUp, CutMix or additional augmentations. All views receive the same final tensor normalization. One source image always remains associated with its own three views.

Pin a source revision/content hash for the relevant [CutPaste classes](https://github.com/caiyu6666/MedIAnomaly/blob/main/ssl/two_stage/anatpaste.py) before implementation. Adapt only the focused normal/scar/3-way subset, retaining MIT attribution; do not vendor its unrelated anatomical segmentation routines, duplicate class definitions or extra dependencies. Test view-label order and reproducible randomness. The objective is mean three-class cross-entropy over all views, not a clinical-class classifier or contrastive loss. [Cited training loop](https://github.com/caiyu6666/MedIAnomaly/blob/main/ssl/two_stage/run_training.py).

## 3. Feature extractor and surrogate head

Use `features → AdaptiveAvgPool2d(1) → flatten` from EfficientNet-B4, before the pretrained classifier/dropout. This produces **1,792 features per image**. Keep the B4 architecture fixed; assert the dimension from the constructed classifier's input metadata and verify it with a real forward test at Gate C. Do not replace the backbone or reduce input resolution automatically on OOM.

Precise torchvision 0.26.0 tensor mapping, derived by reading source only:

| Tensor/path | Expected shape for N RGB 380px inputs | Meaning |
|---|---|---|
| Input | `(N,3,380,380)` | Declared whole-image transform |
| `features[7]` output | `(N,448,12,12)` | Last MBConv group, before final channel expansion |
| `features[8]`, also final `features` output | `(N,1792,12,12)` | Final 1×1 convolution + BatchNorm + SiLU; 4×448 channels |
| `avgpool` | `(N,1792,1,1)` | Average over each channel's spatial grid |
| `flatten(start_dim=1)` | `(N,1792)` | Selected detector representation h |
| Float64 L2 feature transform | `(N,1792)` | `u=h/||h||_2`, used by GDE |

For channel c, `h[n,c] = sum(F[n,c,:,:])/(H_f*W_f)`. Spatial dimensions are expected from the versioned stride/padding rules, not measurements made at Gate B; assert actual shapes and average-pooling equality during the authorized forward test. The 1,792-channel count is preserved independently of spatial size. Do not accidentally include classifier dropout, ImageNet logits or the surrogate projection.

**Relationship to original CutPaste level-7:** Section 4.3/Table 3 explicitly distinguish **Pool** from **Level-7** features. This plan selects the final pooled representation, corresponding to the Pool branch conceptually; it does **not** claim to reproduce the paper's separately reported best level-7 representation/result. A numeric level label is not a portable PyTorch module index: `features[7]` is a concrete 448-channel endpoint here, whereas this plan uses the post-`features[8]` 1,792-vector. The paper does not give a sufficient endpoint-name mapping to assert a TensorFlow/Keras-level-7 ↔ torchvision equivalence. Record the exact module path, tensor shape, pooling and feature-normalization identity, rather than calling the selected vector “level-7.” No technical incompatibility with the selected representation has been established; no feature substitution is proposed. [Original CutPaste Section 4.3/Table 3](https://ar5iv.labs.arxiv.org/html/2104.04015), [versioned torchvision source](https://github.com/pytorch/vision/blob/v0.26.0/torchvision/models/efficientnet.py).

Proposed training head: `Linear(1792,512) → BatchNorm1d → ReLU → Linear(512,128) → BatchNorm1d → ReLU → Linear(128,3)`. This adapts the cited projection-head pattern to B4. Density uses the **1,792-dimensional backbone output**, not the 128-dimensional projection, three-way logits, ImageNet outputs or intermediate spatial maps. No PCA or dimensionality-reduction fit is proposed. [Versioned B4 feature/pooling path](https://github.com/pytorch/vision/blob/v0.26.0/torchvision/models/efficientnet.py), [cited head structure](https://github.com/caiyu6666/MedIAnomaly/blob/main/ssl/two_stage/model.py).

## 4. Gaussian density and covariance regularization

After SSL training, use the final eval-mode checkpoint to extract features from the **unaugmented permitted training originals**. Compute features in FP32; convert to float64 and explicitly L2-normalize each vector before fitting/scoring. For each image independently, `u_i = h_i / sqrt(sum_d h_i[d]^2)` across its 1,792 feature coordinates; never normalize across images, a batch or a class. Both Gaussian fitting (mean and covariance) and every Mahalanobis query use this same normalized representation. This is a declared reconstruction assumption, not a verified specification of the target paper. The resulting score is a Mahalanobis distance on L2-normalized features and must not be described as the distance on unnormalized backbone features; no second scoring method is introduced. This is feature preprocessing, not normalization of anomaly scores. Reject zero/nonfinite feature norms. Fit a separate class mean and full **1,792×1,792 Ledoit-Wolf shrinkage covariance**, using CPU float64 and `assume_centered=False`, `store_precision=False`, `block_size=1000`.

With centered empirical covariance S and dimension d=1792:

`Sigma = (1-alpha) * S + alpha * (trace(S)/d) * I`.

The estimator learns alpha only from that class's permitted training features. Record alpha, mean, covariance, Cholesky factor, sample count, feature identity and diagnostics. Use Cholesky solves rather than an explicit inverse. No extra epsilon ridge, PCA, diagonal approximation, score standardization or covariance tuning against held-out images. Reject fewer than two fit samples, collapsed/degenerate covariance, nonfinite parameters or factorization failure with an explicit diagnostic; do not silently introduce a fallback estimator. The AID math module can independently support a singleton class, but that does not make a singleton Gaussian fit valid. [LedoitWolf definition](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html), [cited Gaussian branch](https://github.com/caiyu6666/MedIAnomaly/blob/main/ssl/two_stage/density.py).

## 5. Exact raw score and direction

For normalized feature u and fitted class parameters `(mu_j, Sigma_j)`:

`A_i^j = sqrt((u_i - mu_j)^T * Sigma_j^-1 * (u_i - mu_j))`.

If `Sigma_j = L_j L_j^T`, evaluate the equivalent norm `||solve(L_j, u_i-mu_j)||_2` in float64. This avoids negative quadratic-form roundoff without clipping scores. **Larger means more anomalous relative to that class**, not medically more severe. The output is a raw distance, not a probability, squared distance, KDE score, negative log likelihood or surrogate softmax probability. No score reversal, division by standard deviation, min/max rescaling, temperature or clipping. Feature L2 normalization and density shrinkage are explicit parts of this proposed score definition. [Cited evaluation](https://github.com/caiyu6666/MedIAnomaly/blob/main/ssl/two_stage/eval.py).

## 6. Per-tail-class models and training schedule

Train seven independent detectors per outer fold: MEL, BCC, BKL, AKIEC, SCC, VASC and DF. Each starts from the **same ImageNet initialization**, with its own seeded head, optimizer and density. Never carry learned weights/BatchNorm state from another class/fold. Potential full coverage is 35 detectors, **not a launch request**.

### Original CutPaste versus this reconstruction

The original paper's **Appendix A.4**, rather than MedIAnomaly CLI defaults or an unofficial implementation, is the reference for its B4 fine-tuning schedule:

| Setting | Original CutPaste B4 report | Proposed ISIC2019 reconstruction |
|---|---|---|
| Head-only phase | 10 epochs, lr=0.03 | 20 logical epochs, head lr=0.03 |
| Fine-tuning phase | 64 epochs, lr=0.0001 | 80 logical epochs, backbone lr=0.003, head lr=0.03; declared cosine decay |
| Batch | Reported batch size 24 | 2 originals/6 views per microbatch; accumulation 8 = 16 originals/48 views per update |
| BatchNorm | Layers kept frozen | Backbone running statistics frozen; affine parameters train after warm-up; projection BN trains |
| Framework/setup | TensorFlow/Keras-guided fine-tuning | Explicit torchvision ImageNet-V1 initialization and declared PyTorch recipe |

Appendix A.4 does not clarify original-image versus augmented-view batch accounting. Do not assert its “24” equals our source-image batch. It refers unstated hyperparameters to A.1; that section describes 256px inputs and SGD settings. Our 380px geometry is a separately declared proposal, not an inferred original B4 experiment setting. The paper's 256-update epoch convention is reported in A.3; “logical epoch” in this plan is always explicitly defined in configuration. [Original CutPaste Appendix A.1–A.4](https://ar5iv.labs.arxiv.org/html/2104.04015).

**Justification and limits of 20/80:** the earlier proposal inherited a 20-epoch freeze/100-epoch total convention from the inspected MedIAnomaly code and used a smaller backbone learning rate than the head to limit disturbance of pretrained features. A longer head warm-up could stabilize the randomly initialized head before adapting B4 to each lesion class; 80 subsequent epochs provide a fixed, reproducible adaptation budget. These are hypotheses and engineering provenance, **not empirical evidence for 20/80**. No finding establishes that 20 beats 10, that 80 beats 64, or that backbone lr=0.003 is safer/better than the original 0.0001. The proposed backbone rate is 30 times that original rate, and head/BN/batch policies differ too. Keep the proposal visibly labelled `reconstruction_20_80`, not `original_cutpaste`. A named original-schedule reference option may be configured, but no alternative is selected or run automatically and it would not by itself establish full-method parity. Do not justify 20/80 as a speed saving over 10/64: it has more updates under the same epoch convention.

Proposed target training configuration, to be approved:

| Setting | Proposal |
|---|---|
| Base training seed | 21; class/fold seed `21 + 1000*outer_fold + 100*canonical_class_index`. Fold seed remains the approved 21 independently. |
| Total target schedule | 100 logical epochs × 256 optimizer updates = 25,600 updates per detector; this is a fixed-update convention, not one pass over a dataset. |
| Data selection during SSL | Uniform seeded shuffled cycles through that class's fit IDs, with fresh CutPaste views per presentation. **No AID weighting during detector training.** |
| Warm-up | First 20 logical epochs: freeze the whole B4 backbone and train only the surrogate head, SGD lr 0.03. Keep frozen backbone in eval mode, including stochastic depth. |
| Fine-tuning | Remaining 80 epochs: train all backbone/head parameters except frozen backbone running-stat buffers. Head lr 0.03, backbone lr 0.003, cosine decay per optimizer update to 0 over those 20,480 updates. |
| Optimizer | SGD, momentum 0.9, weight decay 3e-5, no Nesterov; update learning-rate/step counters only on a successful optimizer update. |
| Normalization state | Keep pretrained backbone BatchNorm running mean/variance frozen in both phases; allow its affine parameters to train after warm-up. Projection-head BatchNorm learns during SSL and is frozen by eval mode for scoring. |
| Stochastic behavior | Default B4 feature stochastic-depth setting in fine-tuning only; remove ImageNet classifier/dropout with that classifier. No added dropout. All stochastic paths disabled for density/scoring. |
| Checkpoint selection | Fixed final successful update, not best validation/test anomaly performance. Checkpoint all training/resume state and at each logical-epoch boundary. No score-driven early stopping. |

### Self-supervised source-image selection

For each tail-class/fold detector, start from the canonically image-ID-sorted permitted fit membership (or explicitly scoped smoke membership). Generate a seeded random permutation and consume every ID once **without replacement within that pass**. At exhaustion, independently reshuffle the complete same membership and continue. This is shuffled cycling, not independent weighted or replacement draws; recurrence is allowed across pass boundaries, including inside a microbatch that straddles a boundary. Do not drop the final partial pass or restart the stream at logical-epoch or warm-up boundaries. Reject empty membership. A small class cycles as many times as needed; its members are not padded with synthetic IDs or replaced by images from another partition.

At the proposed two originals per microbatch and eight accumulated microbatches per optimizer attempt, each attempt consumes 16 original-image presentations. With no AMP-skipped steps, 256 successful updates consume 4,096 presentations per logical epoch. Skipped attempts consume their presentations and fresh augmentations but do not increment the successful-update counter; continue within the explicit attempt/wall-time budget, and record actual counts. Never replay a skipped batch implicitly or describe the epoch as one dataset pass. This selection policy is an explicit reconstruction assumption and is separate from the downstream AID sampler.

Each presentation is a keyed record `(image_id, class, fold, presentation_index)` producing exactly three associated views: original/base label 0, normal CutPaste label 1 and scar CutPaste label 2. Both patch variants use that same original image. Preserve the key and view label through stacking/collation; recurrent presentations receive fresh reproducible augmentation seeds rather than cached views.

Use explicit root seeds with deterministically derived, independent class/fold/order/augmentation streams (stable derivation, never Python's process-randomized hash). Derive augmentation seeds from the presentation key so worker scheduling/prefetch cannot change the consumed views. Persist ordered-membership identity, current pass/permutation and cursor, next presentation index, order-generator state, all model/training RNG states, and successful/attempt/microbatch counters alongside optimizer/scheduler/scaler state. Resume from the last committed optimizer-attempt boundary, with no pending accumulation; prefetched-but-unconsumed records must not advance the committed cursor. Checkpoints at such boundaries permit exact data-stream replay under the declared deterministic runtime; reject incompatible membership/configuration on resume. Planned tests cover complete-pass coverage, tiny-class wrapping, epoch carry-over, view-key/label alignment, seed determinism, worker-count independence, AMP-skip consumption and uninterrupted-versus-resumed sequences. No training or replay test is executed at Gate B.

**Full-schedule feasibility accounting:** 100×256 = 25,600 successful optimizer updates per detector; 7×5×25,600 = **896,000** updates for 35 detectors, with additional attempted updates possible if AMP skips occur. At the proposed accumulation/batch, that represents 14,336,000 source-image presentations and 43,008,000 augmented views, not that many unique images. Wall time is unmeasured. Treat this only as a research configuration: no full detector, fold sweep or full-data scoring is authorized by Gate B, by a future smoke success, or by the existence of this configuration.

The B4 optimizer groups, warm-up/decay schedule, frozen backbone BatchNorm statistics, batch policy and fixed final checkpoint are **engineering assumptions**, not target-paper or original-CutPaste schedule claims. A short smoke schedule must be tagged as such and cannot be presented as the full target schedule or scientifically validated detector.

**All training parameters are configurable in the new Phase 3 configuration:** schedule name, warm-up/fine-tuning lengths, successful updates per logical epoch, optimizer type/parameter groups/lrs/momentum/decay/Nesterov, decay schedule/endpoints, normalization-buffer and affine policies, head structure, stochastic-depth/dropout settings, CutPaste ranges/jitter/rotation/resampling, preprocessing, seed/RNG streams, source-image batch, accumulation, precision/scaler settings, workers/prefetch, checkpoint interval, resume state, mode, stage and all hard image/update/attempt caps. Default gradient clipping is `none`; it may not be silently enabled. Strict schema validation rejects contradictory counts and all-effective-backbone-freeze configurations when fine-tuning is requested. Configurability is not permission to substitute the fixed B4/1,792 representation or silently change 380px resolution. Any methodological override creates a distinct immutable config/identity and must be reviewed when outside the approved plan. Learned Ledoit-Wolf shrinkage is estimated from fit data, not a test-tuned training hyperparameter.

**Head class NV:** no anomaly detector, fake score or class median. Keep a separate head-membership artifact; pass every allowed NV image once to the sampler. Unit sampling weights for the head are a sampler policy, not formula-derived AID weights. The reusable math functions still support arbitrary scored classes, but this detector plan only creates finite score records for the seven applicable tails. This is the proposed resolution of the earlier all-class-statistics ambiguity.

## 7. Approved folds and permitted data

Read `data/processed/isic2019/fold_manifest.csv` as authoritative. Verify its SHA-256 against the approved identity and require exact one-to-one image-ID/class joins with the training loader. Verify known-lesion, connected-group and exact-hash separation without reconstructing assignments. **Do not call `make_splits`, `assign_folds` or the full pipeline runner.**

For outer fold k, the research fit membership is **every approved training-manifest row with `test_fold != k`**, retaining each image's approved class and duplicate/conflict flags. **No inner holdout is proposed.** There is no checkpoint-selection, early-stopping or hyperparameter-calibration purpose for one in this plan, so reserving approximately 10% would discard permitted training data without justification. Its removal restores all those outer-training samples; exact total/per-class counts must be reported from the manifest, not approximated as 80% or 72% of the global class count.

For tail j, `N_fit(k,j) = count(test_fold != k and class == j)` and `N_head(k) = count(test_fold != k and class == NV)`. Fit each tail detector/density on all its eligible images and compute its medians/probabilities on that same complete fit set for a research run. Sampling must use only these permitted members. Do not reconstruct fold assignments, strip flagged duplicates, infer lesion IDs, relabel conflicts or introduce a new split.

The separately capped smoke uses an explicitly named **subset of permitted outer-training IDs**, solely to validate execution under the requested resource limit; it is not an inner validation set or the research training membership. Persist full eligible counts, the subset and parent fit-set hash; label all smoke checkpoints/statistics/weights accordingly. Never promote smoke scores into a full-fit cache or acceptance claim.

Only fit IDs may participate in SSL, normalization updates, density fit, raw-score statistics, medians, weights or sampling. Model/class identity and fit-membership hash travel with every artifact. Load original images from the explicit training partition; no official-test image/label loader is used by Phase 3. If a later approved protocol introduces an actual inner-validation purpose, first define its membership/usage; a reduced fit set requires new detectors, density, statistics and cache identities. Do not reuse a detector fitted on those future validation samples as if it had excluded them. That later decision is not implemented or pre-authorized here.

## 8–9. AID medians, exact weights and probabilities

For each applicable tail class, using raw scores of **that class's permitted fit images only**:

`median_j = median(raw_scores_j)`

`raw_AID_weight_i = exp(-abs(raw_score_i - median_j))`

`sampling_probability_i = raw_AID_weight_i / sum(raw_AID_weight_j)`.

Keep all three quantities separately named/persisted. Class-statistics records contain counts, raw-score range/quantiles, median, diagnostic dispersion, weight range/sum and probability checks; diagnostic standard deviation never changes the formula. Even-sized medians use the midpoint of the middle pair with safe arithmetic, not the mean of all scores. Validate finite inputs, complete expected membership, no duplicates, positive finite weights, positive probabilities and a valid classwise sum.

Float64 underflow or overflow is an explicit failure with diagnostic distances/log-weights and affected IDs. Never insert epsilon floors or rescale scores to obtain valid weights. Extreme-score handling and any future higher-precision proposal require a separate evidence-based decision; no silent alternative formula. For the median-2 fixture `[1,2,2,3,4]`, weights must be `[exp(-1),1,1,exp(-1),exp(-2)]`.

## 10. Separate sampler and epoch policy

Let `N_head` be the number of **permitted NV fit IDs for this outer fold**, not 12,875 globally. One proposed AID sampler epoch contains each head image exactly once, plus **N_head independent weighted draws with replacement from each tail**. Classwise p is as above; concatenate indices and seed-shuffle, yielding exactly `8*N_head` positions. This formalizes the paper's tail repetition/balancing but replacement and epoch boundaries are engineering interpretations requiring approval. No guarantee that every tail image appears in an epoch; repeats/omissions are expected. No later OOD filtering or loss weighting is implemented here.

Sampler accepts only ID/label/partition/weight records and returns IDs/indices, never image-array copies. Reject duplicate IDs, unknown/disallowed IDs, missing weights, nonfinite/nonpositive weights, label mismatch, absent required classes and a zero head count. A configurable lower-level replacement flag may support testing/explicit alternative requests; sampling more unique examples than available without replacement must fail. The approved reconstruction's proposed top-level policy remains with-replacement. Derive independent class and final-shuffle RNG streams from `SeedSequence([seed, outer_fold, sampler_epoch, stream_tag])`, never Python's randomized string hash. Persist selected IDs, draw positions, policy, class counts and seeds. Save only requested sampler epochs.

## 11. Score schema, checkpoint and cache identity

One authoritative score record per `(image_id, class, outer_fold, detector_checkpoint_identity, preprocessing_identity, scoring_identity, fit_partition_identity)`, with finite raw score and role=`fit`. Keep class names canonical (AK→AKIEC) and explicit. Weights/probabilities join by these keys and carry the same identities; they must not rely on NumPy row order. Store the NV head list separately instead of populating score columns with fictional zeroes.

Reuse `ml/cache.py` for canonical identities, streaming content hashes, output verification, atomic markers and legacy preservation, **without changing that module**. New root: `runs/phase3/efficientnet_b4/<config_identity>/fold<k>/<class>/`. Fingerprint ordered source IDs/image bytes and labels; approved manifest and full outer-fit membership or explicitly scoped smoke subset; enum/initial/trained checkpoint content; exact feature endpoint/pooling/dimension; model/head definition; transform/CutPaste revision and settings; seed/schedule/microbatch/accumulation/BatchNorm/precision; feature dtype/L2 transform; fitted density/shrinkage/Cholesky; raw score definition; math/sampler implementation and policy; relevant libraries/runtime. Include execution stage, hard budgets and smoke/research mode: smoke artifacts must never satisfy research cache identities.

Resolve/hash the initialization once per run and reuse its immutable request descriptor across classes; trained class checkpoints receive their own hashes. New runs verify content rather than trust mtime-only memoization. Resume checkpoints include parameters, normalization buffers, optimizer, scheduler, GradScaler, successful-update count, sampler/data-cycle position and RNG/augmentation state. Use deterministic per-presentation augmentation seeds derived from image ID/seed/presentation index to make worker scheduling irrelevant to replay. No stage is valid without all required outputs/hashes. Legacy DINO scores/checkpoints or config-only entries are never accepted as B4 caches; preserve unverified entries under the **new** root as cache history, never delete or migrate Phase 2 outputs.

## 12. RTX 3050 strategy and execution bounds

Propose **microbatch=2 originals → 6 views**, gradient accumulation=8, effective optimizer batch=16 originals/48 views. Scale each equal-sized microbatch loss by 1/8; do not retain eight graphs. Use CUDA FP16 autocast plus GradScaler for SSL, FP32 parameters/momentum; FP32 eval/inference without autocast for feature extraction, initially batch=4 unaugmented images. CPU float64 density fitting/scoring uses triangular solves and bounded query chunks. Projection-head BatchNorm sees six views, **not** the accumulated batch; this is not equivalent to the upstream 64-original batch. Frozen backbone running statistics address small batches as a declared assumption, not a hidden equivalence claim.

Load one B4/class detector at a time. Stream PIL images; CPU augmentation, initially two workers, bounded prefetch and pinned transfers where useful. Store compact features on disk/CPU with IDs, not full dataset image tensors in RAM or GPU. A 1792-square float64 matrix alone is about 24.5 MiB; density fit needs additional matrices/features, so report actual CPU memory too. No existing performance benchmark validates this B4 recipe on the RTX 3050 yet.

After Gate C authorization, first probe **fine-tuning-mode** peak memory (not just frozen warm-up). If necessary, test non-reentrant activation checkpointing with RNG preservation and gradient-parity checks. Microbatch=1/accumulation=16 is an explicit profiled fallback with a different config identity and head-BatchNorm behavior, not an unreported adjustment. If the recipe still does not fit, report and seek review; do not substitute a backbone, lower resolution, change density dimensions or alter the equation. Record AMP-skipped updates; repeated instability fails the run instead of silently replacing precision/methodology.

### Independent bounded stages, only after explicit Gate C authorization

Every stage requires an explicit stage selection, fold, allowed ID/class list and hard budgets. There is **no `all` stage, implicit stage chaining, automatic missing-model training, fold loop or promotion from smoke to research**. Research training/scoring are disabled in the smoke entry points. A smoke configuration with 64 IDs must never inherit the 100-epoch/25,600-update research loop. No stage below is authorized for execution during Gate B.

| Stage | Proposed hard bounds and actions | Required output / stop condition |
|---|---|---|
| S0 — checkpoint loading | One initialization artifact, one B4 model, zero images, zero optimizer updates. Verify full file SHA-256, strict pretrained load and declared feature/head metadata. | `checkpoint_identity.json`, load report; fail on missing/mismatched weights. Never initialize a random substitute. Stop after verification. |
| S1 — forward/backward memory probe | One requested tail; one microbatch of 2 permitted originals/6 views; one forward/backward in full fine-tuning mode; **zero optimizer steps**. Exercise frozen backbone BN policy, gradient flow, AMP and 380px input. | Finite loss/gradient report and runtime/peak allocated/reserved VRAM/free-memory snapshots against a configured device budget; no OOM. Discard probe model/state before training. This does not establish optimizer-state peak memory. Stop after that batch. |
| S2 — training-update smoke | Default one requested tail, **2 successful optimizer updates maximum**, at most 4 optimizer-step attempts; 1 head-only update then 1 fine-tuning update in a separately named smoke schedule. Microbatch=2 and accumulation=8 remain explicit. | Short-trained B4 checkpoint, resume/RNG state, loss/skip/update counters and optimizer-mode peak-memory report. Test phase transition without executing 20 research epochs. Stop at the caps, or fail if two successful updates cannot be reached within four attempts. |
| S3 — features/Gaussian scoring smoke | Requires the exact S2 artifact; never triggers training. Default one class, at most 8 existing smoke images; FP32 batched 1792-features, float64 L2/GDE, raw scores. | Feature/ID cache, fitted density with SPD/Cholesky diagnostics, finite aligned scores, score/schema round-trip report. Missing checkpoint, invalid membership or numerical failure stops the stage. |
| S4 — AID/sampler integration | Requires explicit supplied score/density artifacts and NV membership. For an all-eight-class real-data smoke, require seven previously requested tail artifacts; no fake scores or implicit extra training. One sampler epoch only, at most 64 output positions when smoke `N_head=8`. | Class medians, untouched raw weights, separate probabilities and keyed sample-ID plan. Verify 8 head IDs once, 8 with-replacement draws per tail and no forbidden IDs. No model training or later-phase workflow. Stop after integration report. |

An expanded real-data smoke is a **separate explicitly requested invocation scope**, not automatic continuation: one outer fold, at most 8 permitted IDs per class (64 IDs total), at most 7 tail models ×2 successful updates = **14 updates total**, at most 28 optimizer-step attempts total, and at most **56 tail images scored**. NV contributes membership only, not an anomaly model or mandatory image inference. S1 uses IDs from the same bounded pool. First-tail resource failure prevents any expansion. One-class S2/S3 success does not certify all-class S4 integration; without all seven valid artifacts, report the missing prerequisite rather than synthesize it.

Record unique IDs, actual decoded images, source-image presentations, augmented views, attempted/successful/skipped updates, feature/scoring counts, seeds, elapsed time and CPU/GPU memory **per stage**, and declare which scopes remain untested. S2 memory accounting includes optimizer state and accumulation; inference and density fit receive their own measurements. Bound attempts and operator-requested wall time as well as successful updates so repeated AMP overflows cannot create an unbounded loop. A successful smoke establishes operational interfaces only, not converged detector quality or full-data feasibility. The 896,000-update research recipe and full-dataset scoring require separate explicit approval and resource review.

## 13. Leakage, reproducibility and test plan

Before any future execution, save protected Phase 1/2 source/config/cache/artifact hashes; verify unchanged afterward. Require disjoint outer-training/outer-test connected groups and hashes; research fit membership is **exactly the full outer-training allowlist**, with no inner validation reservation. Smoke membership must be a declared subset with a parent manifest identity. Cross-fold/class-trained feature caches are invalid even for the same image ID. Enforce that all source/fit/calibration IDs belong to the training partition; test with forbidden official-test IDs and inaccessible official-test paths. No augmentation distribution, density, median, checkpoint choice or sampler frequency may be learned from held-out images.

Tests after implementation:

- **Transforms:** three correct surrogate labels; same-image source; ranges/placement/rotation; deterministic per-presentation seeds, worker-count/resume replay; correct 380px RGB tensors and normalization. Guard input corruption and view-ID alignment.
- **Model:** B4-only enum and strict checkpoint/round-trip validation; real feature dimension 1792 and head dimensions; train/freeze/unfreeze/BatchNorm/drop-path behavior; gradient flow to B4 after warm-up; FP32 batched feature parity; no replacement-backbone smoke shortcuts. A named untrained B4 fixture may be used for cheap structural unit tests, never represented as pretrained validation.
- **Density:** hand-calculable distances; agreement of Cholesky and explicit quadratic form on well-conditioned toy data; Ledoit-Wolf high-dimension/low-count behavior; raw-score direction; class isolation; persisted parameters/batch consistency; zero-norm, singleton, collapsed and nonfinite failure paths.
- **AID:** the median-2 example, distinct-class medians, even/odd sizes, singleton math, missing classes, empty arrays, NaN/Inf, tiny/extreme differences and underflow; separate exact raw weights and normalized probabilities. No score/std behavior accepted as Eq. 4.
- **Sampler:** keyed joins/shuffled records, missing/duplicate/invalid/zero weights, fixed/different seeds, head-once and tail target counts, replacement semantics, expected weighted frequencies using nonflaky checks, zero head count, and rejection of held-out/official-test IDs. No image tensors copied.
- **Cache/integration:** image/checkpoint/implementation/config/partition changes, missing/corrupt output and legacy miss; checkpoint/resume/feature/probability/sampler identities; real original images through short-trained B4 → persisted scores → exact AID → ID sampler; ensure per-tail models really differ in fitted identity. Label smoke results operational, not scientifically trained-detector validation.
- **Regressions/quality:** existing Phase 1 and Phase 2 tests and the complete repository suite with the existing real-data mechanism; Ruff over source/tests and mypy over existing plus new source. Use the existing isolated experimental dependency mechanism only where needed by its optional tests; no dependency replacement. Do not run later-stage workflows outside their existing tiny regression fixtures.

### Explicit numerical acceptance tests

| Property | Required tests and behavior |
|---|---|
| Covariance positive definiteness | Known SPD, indefinite, nonsymmetric and singular toy matrices; identical-feature/zero-variance failure; finite Ledoit-Wolf output on `n<d` noncollapsed fixtures; correct shrinkage bounds `[0,1]`. Verify strictly positive eigenvalues on small fixtures. For the real full matrix, require finite/symmetric covariance and successful positive-diagonal Cholesky (an SPD certificate), without an unnecessary second full eigendecomposition. |
| Cholesky correctness | Require finite positive factor diagonal and `L@L.T` agreement with covariance (`rtol=1e-10`, `atol=1e-12` for controlled float64 tests). Compare triangular-solve scores against the explicit inverse/quadratic form only on well-conditioned toy fixtures. Deliberately broken/non-SPD inputs must fail; no jitter, eigenvalue clipping or silent alternative covariance. |
| Finite raw scores | Test shape/1792 alignment, finite nonnegative outputs, batch versus scalar parity, state round-trip, rejected NaN/Inf/zero-norm features, invalid factors and overflow diagnostics. Missing/duplicate image records are failures, not silently dropped rows. |
| Score direction | With fixed mean/covariance, hand-check zero-at-mean and increasing whitened distance. Include unit-norm query fixtures whose raw Mahalanobis distances differ; do **not** assume increasing pre-normalization feature magnitude changes the score, since L2 feature normalization intentionally removes magnitude. Verify score is distance, not its square, negative value, likelihood or classifier probability. |
| AID invalid values and underflow | The exact median-2 fixture; class separation; odd/even counts; valid singleton math; missing/empty classes; NaN/Inf; near-zero differences; finite differences large enough for float64 `exp` to underflow; overflow in difference/median arithmetic; and nonpositive/underflowed normalized probabilities. Fail with IDs/class/distance/log-weight diagnostics, preserving the equation. No floor, scale/temperature, clipping, weight deletion or zero-weight sampler acceptance. |
| Raw-weight preservation | Store authoritative float64 raw weights and separately named probabilities; test exact unchanged raw-array round-trip and keyed CSV round-trip at round-trip-safe precision. Prove normalization does not mutate raw scores/medians/weights, and that the sampler consumes the derived probabilities only. Invalid attempted calculations may be retained in an error diagnostic, never published as a valid successful weight cache. |

Small mathematical fixtures need no image model. Tests for singleton AID math do not authorize a singleton GDE fit. No pass is claimed for any of these tests before implementation.

Set Python/NumPy/Torch/CUDA seeds; disable cuDNN benchmarking, request deterministic algorithms, record backend/TF32/precision/library flags. Fail clearly on unsupported deterministic operations; do not silently switch to nondeterministic execution. Save CUDA/CPU RNG states and stateless augmentation keys. No claim of cross-device bitwise equality; require same-machine replay within recorded exact/tolerance rules and investigate mismatches.

## 14. Files and deliverables

**Create only after approval:** `ml/phase3/__init__.py`, `config.py` (separate immutable Phase 3 config), `partitions.py` (approved-manifest/fit-ID validation), `transforms.py` (single CutPaste/preprocess implementation), `model.py` (B4/head), `training.py` (bounded trainer/resume), `density.py` (fit/raw scoring), `records.py` (schema/persistence), `aid.py` (medians/weights/probabilities), `sampling.py` (ID sampler) and a thin `run.py` (orchestration). Keep functions focused; avoid classes/files that merely mirror one another. Reuse existing training loader/path resolution, class mapping and cache primitives read-only; a later implementation review can combine tiny helpers when that improves clarity without merging scientific responsibilities.

Add focused `tests/test_phase3_{partitions,transforms,model,training,density,aid,sampling,records,cache,integration}.py`; the training tests include stage-budget enforcement, no implicit research launch, freeze/unfreeze and bounded resume. Use existing data fixtures and explicitly requested bounded real-image tests. Outputs under the new Phase 3 root: resolved config/stage budgets, immutable full outer-fit and separately scoped smoke membership, source identity manifest, checkpoint load/memory reports, SSL checkpoint/resume state, aligned feature cache, density state/SPD diagnostics, `scores.csv`, `class_statistics.json`, authoritative float64 weights plus `weights.csv` with distinct raw/probability columns, NV membership, requested sample-ID plans, and stage validation/resource reports.

**Modify documentation only:** this plan, PROJECT_STATUS.md and a Phase 3 README section when implemented. No new core dependencies are currently proposed. **Preserve byte-for-byte:** approved outer manifests/data; `ml/config.py`, `ml/anomaly.py`, segmentation/background/mask/cache code; existing Phase 2 production settings/caches/audits; existing diffusion/generation/classifier/orchestration. The Phase 3 CLI must not import/run later workflows. Do not extract/refactor the legacy diffusion sampler as part of this phase; the new ID sampler is the sole authoritative Phase 3 interface and legacy integration is deferred.

## Remaining assumptions needing this plan's approval

The architecture/1,792 pooled feature choice, raw square-root Mahalanobis score and exact AID/probability distinction are accepted. Raw anomaly scores remain unscaled; no score-calibration step is introduced. Remaining explicit assumptions are ImageNet-V1 artifact/implementation choice; direct 380px whole-field geometry/ImageNet normalization; MedIAnomaly-style jitter/patch implementation and unscaled scar sizes; 512→128 surrogate head details; L2 feature preprocessing and Ledoit-Wolf numerical settings; the heuristic 20/80/differential-rate schedule (not original CutPaste); frozen backbone running statistics versus trainable affine parameters; microbatch/accumulation/AMP and final-checkpoint policy; tail-only scoring/NV membership; replacement/head-once/sampler epoch; deterministic runtime/error tolerances and explicitly capped smoke budgets. **There is no inner holdout.** All training parameters are configurable, but method/backbone/representation or unapproved geometry changes cannot occur automatically. Runtime/memory feasibility and scientific quality remain unmeasured.

## Gate C acceptance and stop criteria

Gate C may begin only after explicit authorization of this revision and its intended bounded stages. Passing S0–S4 requires verified B4 initialization; documented 1792 endpoint/shape; finite gradients in requested training stages; stage caps enforced including failure/overflow paths; resource-budget compliance; separate class/fold identities; valid SPD/Cholesky/raw scores; exact raw AID weights plus separate valid probabilities; correct sampler counts, alignment, seeds and exclusions; tested persistence/cache/resume; required unit/integration/Phase 1/2 regressions and static checks; and unchanged protected source/data/artifacts. Report each stage PASS/FAIL/BLOCKED with measured counts; unsupported or unrun scopes remain explicit.

An operational smoke pass is **not** approval of converged anomaly scoring, full research training, full-dataset score coverage or Phase 3 scientific reproduction. Any failed numerical, memory, checkpoint or leakage criterion stops dependent stages; missing artifacts never trigger hidden work. Full research execution remains separately gated even if all bounded tests pass. No later diffusion, synthetic generation, OOD filtering or classifier training is included.

**Stop at Gate B.** Wait for explicit Gate C authorization. This revision changes planning documents only: no source code, models, weights, training, scoring, experiments or new validation execution. No runtime/test success is claimed. Phase 4 and later phases remain unauthorized.

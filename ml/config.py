"""Single source of every constant. Values not given by the paper are tagged UNSPECIFIED."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

# ISIC2019 ground-truth column -> paper name. Ordered |c1| >= ... >= |cM| (paper Sec. 3 counts).
CLASSES: tuple[str, ...] = ("NV", "MEL", "BCC", "BKL", "AK", "SCC", "VASC", "DF")
PAPER_NAMES: dict[str, str] = {"AK": "AKIEC"}
PAPER_COUNTS: dict[str, int] = {
    "NV": 12875, "MEL": 4522, "BCC": 3323, "BKL": 2624, "AK": 867, "SCC": 628, "VASC": 253, "DF": 239,
}
PAPER_N = 25331
FOLD_SEED = 21  # Fixed reproducibility seed; selected independently of model performance and test results.

# Paper Tables 1-2, reference column only (never written as our results).
PAPER_TABLE2: dict[str, dict[str, float]] = {
    "MRE Without Ensembling": dict(MEL=.694, NV=.753, BCC=.792, AK=.604, BKL=.527, DF=.611, VASC=.876, SCC=.561),
    "Ours without filtering": dict(MEL=.759, NV=.762, BCC=.864, AK=.709, BKL=.655, DF=.897, VASC=.969, SCC=.772),
    "Ours": dict(MEL=.7583, NV=.793, BCC=.882, AK=.724, BKL=.668, DF=.880, VASC=.965, SCC=.745),
}
PAPER_TABLE1: dict[str, dict[str, float]] = {
    "MRE Without Ensembling": dict(bma=.677, f1=.700, sensitivity=.677, specificity=.956),
    "Ours without filtering": dict(bma=.800, f1=.760, sensitivity=.800, specificity=.963),
    "Ours": dict(bma=.802, f1=.780, sensitivity=.802, specificity=.965),
}

# Hub checkpoints (verified to exist + licence in Phase 0).
SD_INPAINT_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"  # CreativeML OpenRAIL-M, external pretraining
MEDSAM_ID = "wanglab/medsam-vit-base"  # Apache-2.0
DINO_ID = "facebook/dinov2-small"  # Apache-2.0; DEVIATION: user-requested replacement for Gessert EfficientNet


@dataclass(frozen=True)
class Config:
    data_root: Path = Path("data/raw/isic2019")
    out: Path = Path("runs")
    seed: int = 0
    fold_seed: int = FOLD_SEED
    n_folds: int = 5  # paper
    val_frac: float = 0.1  # decision B
    gen_res: int = 256  # UNSPECIFIED IN PAPER - default chosen (4 GB VRAM)
    cls_res: int = 224  # UNSPECIFIED IN PAPER - default chosen (DINOv2 native)
    # MedSAM: UNSPECIFIED IN PAPER - box prompt from Otsu dark-region bbox, central box fallback
    sam_box_margin: float = 0.1
    sam_batch_size: int = 2  # MedSAM inference batch; default fits the documented 4 GB GPU.
    medsam_checkpoint: str = MEDSAM_ID  # Hub ID or local directory; content is fingerprinted before cache reuse.
    medsam_revision: str = "main"  # Resolved to exact local files before production inference.
    # Inpainting diffusion
    noise_background: bool = True  # decision D: paper-literal noisy z_d (independent noise, see diffusion.py)
    class_tokens: int = 1  # UNSPECIFIED IN PAPER - default chosen
    class_hidden: int = 512  # UNSPECIFIED IN PAPER - default chosen
    lora_rank: int = 16  # DEVIATION (decision E, approved): LoRA on UNet attention, theta_c full
    diff_lr: float = 1e-4  # UNSPECIFIED IN PAPER - default chosen
    diff_steps: int = 20000  # UNSPECIFIED IN PAPER - default chosen
    diff_batch: int = 8  # UNSPECIFIED IN PAPER - default chosen
    sample_steps: int = 50  # UNSPECIFIED IN PAPER - DDIM, default chosen
    gen_batch: int = 8
    max_syn_per_class: int | None = None  # None = paper count max(0, |c1|-|cj|)
    # Anomaly (MedIAnomaly two-stage density on frozen self-supervised features)
    anomaly_norm: str = "std"  # UNSPECIFIED IN PAPER - scores divided by per-class std before Eq. 4
    gammas: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    # Classifier
    cls_lr: float = 2e-5  # UNSPECIFIED IN PAPER - default chosen
    cls_epochs: int = 15  # UNSPECIFIED IN PAPER - default chosen, early stop on val BMA
    cls_batch: int = 32  # UNSPECIFIED IN PAPER - default chosen
    feat_batch: int = 64
    workers: int = 2
    boot_iters: int = 10000  # decision G
    tiny: bool = False  # random tiny models, no downloads (tests / smoke run only)
    folds: tuple[int, ...] = field(default=(0, 1, 2, 3, 4))

    def key(self, *names: str) -> str:
        """Hash of the named fields: a stage's cache key changes only when its inputs do."""
        d = asdict(self)
        blob = json.dumps({n: str(d[n]) for n in sorted(names)})
        return hashlib.sha1(blob.encode()).hexdigest()[:12]

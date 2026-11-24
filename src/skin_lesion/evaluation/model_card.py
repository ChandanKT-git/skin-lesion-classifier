"""Versioned Markdown model card built from the pooled OOF report and training metadata."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from skin_lesion.exceptions import ConfigError

CLASS_NAMES = {
    "mel": "Melanoma",
    "bcc": "Basal cell carcinoma",
    "akiec": "Actinic keratosis / intraepithelial carcinoma",
    "bkl": "Benign keratosis-like lesion",
    "df": "Dermatofibroma",
    "nv": "Melanocytic nevus",
    "vasc": "Vascular lesion",
}

REQUIRED_SECTIONS = (
    "## 1. Model Details & Versioning",
    "## 2. Intended Use",
    "## 3. Out-of-Scope Use",
    "## 4. Training Data & Representation Gaps",
    "## 5. Pooled OOF Cross-Validation Results",
    "## 6. Calibration",
    "## 7. Known Biases & Label Noise",
    "## 8. Pooled CV Performance vs. Deployed Checkpoint",
)

REQUIRED_REPORT_KEYS = (
    "class_order",
    "sample_count",
    "per_class_recall",
    "per_class_precision",
    "per_class_f1",
    "per_class_support",
    "macro_f1",
    "confusion_matrix",
    "ece_before_temperature_scaling",
    "ece_after_temperature_scaling",
)

DISCLAIMER = (
    "**Research prototype — not a certified diagnostic device.** Outputs are triage-support "
    "signals for dermoscopic images only and must not be used to diagnose, rule out, or "
    "delay treatment of any skin condition. A qualified clinician must review every case."
)


def _fmt(value: Optional[float], digits: int = 3) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def _pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{100.0 * float(value):.1f}%"


class ModelCardGenerator:
    """Writes a versioned Markdown model card from OOF metrics and config hash."""

    def __init__(self, high_risk_classes: Sequence[str] = ("mel", "bcc", "akiec")):
        self.high_risk_classes = list(high_risk_classes)

    # ------------------------------------------------------------------ validation
    @staticmethod
    def _validate(metrics_report: Mapping[str, Any], metadata: Mapping[str, Any]) -> None:
        missing = [k for k in REQUIRED_REPORT_KEYS if k not in metrics_report]
        if missing:
            raise ConfigError(f"OOF evaluation report is missing keys: {missing}")
        for key in ("model_version", "config_hash", "backbone_name"):
            if not metadata.get(key):
                raise ConfigError(f"Model card metadata is missing '{key}'")

    # ------------------------------------------------------------------ sections
    def _details(self, md: Mapping[str, Any]) -> List[str]:
        fold = md.get("deployed_fold_idx")
        lines = [
            "## 1. Model Details & Versioning",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Model version | `{md['model_version']}` |",
            f"| Architecture | `{md.get('architecture') or md['backbone_name']}` |",
            f"| Class count | {md.get('n_classes', 'n/a')} |",
            f"| Input | {md.get('input_size', 'n/a')}×{md.get('input_size', 'n/a')} · {md.get('preprocessing_description') or 'preprocessing details unavailable'} |",
            f"| Class imbalance strategy | `{md.get('imbalance_strategy') or 'Unavailable'}` |",
            f"| Config SHA-256 | `{md['config_hash']}` |",
            f"| Deployed bundle fold | {'n/a' if fold is None else f'Fold {fold}'} |",
            f"| Cross-validation | {md.get('n_folds') if md.get('n_folds') is not None else 'Unavailable'} outer folds, `StratifiedGroupKFold` grouped on `lesion_id` |",
            f"| Card generated | {md.get('generated_at') or datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} |",
            "",
        ]
        if md.get("oof_run_scope") and md["oof_run_scope"] != "full_five_fold":
            lines += [
                f"> ⚠️ OOF scope is `{md['oof_run_scope']}`: metrics below do not cover the full dataset.",
                "",
            ]
        return lines

    @staticmethod
    def _intended_use(class_order: Sequence[str], input_size: Optional[int]) -> List[str]:
        mapped_classes = ", ".join(f"`{name}`" for name in class_order)
        return [
            "## 2. Intended Use",
            "",
            DISCLAIMER,
            "",
            f"- **Purpose:** research into dermoscopy triage support — ranking {len(class_order)} configured lesion classes ({mapped_classes}), "
            "flagging high-risk classes (`mel`, `bcc`, `akiec`) independently of the top-1 class, and "
            "marking low-confidence cases as *inconclusive* for clinician review.",
            "- **Users:** researchers and clinicians evaluating screening-support workflows under supervision.",
            f"- **Inputs:** a single dermoscopic image of one lesion; accepted dimensions and formats are enforced by the configured quality gate{f' (minimum {input_size}×{input_size})' if input_size else ''}.",
            "",
        ]

    @staticmethod
    def _out_of_scope(class_order: Sequence[str]) -> List[str]:
        return [
            "## 3. Out-of-Scope Use",
            "",
            "- Clinical (non-dermoscopic) close-up photographs and smartphone photos without a dermatoscope.",
            "- Any non-dermoscopic, histopathology, or whole-body images.",
            f"- Lesion types outside the configured {len(class_order)} classes ({', '.join(class_order)}) (e.g. squamous cell carcinoma beyond Bowen's disease, "
            f"Merkel cell carcinoma, mucosal or nail lesions) — the model will still force one of {len(class_order)} labels.",
            "- Paediatric populations and anatomical sites under-represented in HAM10000.",
            "- Autonomous diagnosis, treatment decisions, or replacing biopsy.",
            "",
        ]

    def _training_data(self, report: Mapping[str, Any]) -> List[str]:
        support = report["per_class_support"]
        total = sum(int(v) for v in support.values()) or 1
        lines = [
            "## 4. Training Data & Representation Gaps",
            "",
            f"HAM10000 dermoscopy dataset (CC BY-NC 4.0), {report['sample_count']} images evaluated out-of-fold.",
            "",
            "| Class | Description | OOF evaluation support | Share |",
            "|---|---|---:|---:|",
        ]
        for cls in report["class_order"]:
            n = int(support.get(cls, 0))
            lines.append(f"| `{cls}` | {CLASS_NAMES.get(cls, cls)} | {n} | {_pct(n / total)} |")
        lines += [
            "",
            "**Known representation gaps:**",
            "",
            "- **Skin tone:** Fitzpatrick skin type is not recorded. Images come mainly from Austrian and "
            "Australian clinics and predominantly depict lightly pigmented skin; performance on darker skin "
            "tones is unknown and likely worse.",
            "- **Class imbalance:** `nv` dominates; `df` and `vasc` have very few lesions, so their metrics "
            "have wide confidence intervals.",
            "- **Demographics & sites:** age, sex and body site are recorded but were not used for training "
            "or stratified evaluation; subgroup performance has not been audited.",
            "- **Multiple images per lesion:** splits are grouped by `lesion_id` to prevent leakage, but the "
            "effective sample size is the number of lesions, not images.",
            "",
        ]
        return lines

    def _results(self, report: Mapping[str, Any], ci: Mapping[str, Any]) -> List[str]:
        matrix = report["confusion_matrix"]
        order = report["class_order"]
        total = sum(sum(float(value) for value in row) for row in matrix)
        specificity = {}
        for i, cls in enumerate(order):
            tp = float(matrix[i][i])
            fp = sum(float(matrix[row][i]) for row in range(len(order)) if row != i)
            fn = sum(float(matrix[i][col]) for col in range(len(order)) if col != i)
            tn = total - tp - fp - fn
            specificity[cls] = tn / (tn + fp) if tn + fp else None
        lines = [
            "## 5. Pooled OOF Cross-Validation Results",
            "",
            "Metrics pool every image's prediction from the fold in which it was held out (out-of-fold). "
            "95% CIs use a lesion-grouped percentile bootstrap.",
            "",
            "| Class | Recall (sensitivity) | 95% CI | Precision | Specificity | F1 | Support |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for cls in report["class_order"]:
            interval = ci.get(cls) or {}
            ci_text = (
                f"{_fmt(interval.get('lower'))}–{_fmt(interval.get('upper'))}"
                if interval.get("lower") is not None
                else "n/a"
            )
            label = f"**`{cls}`** ⚠️" if cls in self.high_risk_classes else f"`{cls}`"
            lines.append(
                f"| {label} | {_fmt(report['per_class_recall'].get(cls))} | {ci_text} | "
                f"{_fmt(report['per_class_precision'].get(cls))} | {_fmt(specificity.get(cls))} | {_fmt(report['per_class_f1'].get(cls))} | "
                f"{report['per_class_support'].get(cls, 0)} |"
            )

        hr_recalls = [report["per_class_recall"].get(c) for c in self.high_risk_classes]
        hr_recalls = [r for r in hr_recalls if r is not None]
        lines += [
            "",
            f"- **Mean high-risk recall** ({', '.join(self.high_risk_classes)}): "
            f"{_fmt(sum(hr_recalls) / len(hr_recalls) if hr_recalls else None)}",
            f"- **Macro F1:** {_fmt(report['macro_f1'])} · **Weighted F1:** {_fmt(report.get('weighted_f1'))}",
        ]
        mel_nv = report.get("mel_nv_confusion") or {}
        if mel_nv:
            lines.append(
                f"- **Melanoma ↔ nevus confusion:** {_pct(mel_nv.get('mel_to_nv_rate'))} of melanomas predicted "
                f"as nevus; {_pct(mel_nv.get('nv_to_mel_rate'))} of nevi predicted as melanoma."
            )
        hr90 = (report.get("high_risk_vs_benign_sensitivity_at_90_specificity") or {}).get("pooled_outer_test")
        if hr90:
            lines.append(
                f"- **High-risk vs. benign at the inner-validation 90%-specificity threshold:** "
                f"sensitivity {_fmt(hr90.get('sensitivity'))}, outer-test specificity {_fmt(hr90.get('specificity'))}."
            )

        lines += ["", "**Confusion matrix** (rows = true class, columns = predicted):", ""]
        order = report["class_order"]
        lines.append("| true \\ pred | " + " | ".join(f"`{c}`" for c in order) + " |")
        lines.append("|---|" + "---:|" * len(order))
        for cls, row in zip(order, report["confusion_matrix"]):
            lines.append(f"| `{cls}` | " + " | ".join(str(int(v)) for v in row) + " |")
        lines.append("")
        return lines

    @staticmethod
    def _calibration(report: Mapping[str, Any], md: Mapping[str, Any]) -> List[str]:
        temps = md.get("fold_temperatures") or {}
        bin_label = f"{md['ece_bins']} equal-width bins" if md.get("ece_bins") is not None else "equal-width bins; bin count unavailable"
        lines = [
            "## 6. Calibration",
            "",
            "Post-hoc temperature scaling: a scalar *T* > 0 fitted per fold by minimizing NLL on the inner "
            "validation split (never on the outer test fold).",
            "",
            f"- **Deployed bundle temperature:** T = {_fmt(md.get('temperature'), 4)}",
        ]
        if temps:
            lines.append(
                "- **Per-fold temperatures:** "
                + ", ".join(f"fold {k}: {_fmt(v, 4)}" for k, v in sorted(temps.items(), key=lambda kv: int(kv[0])))
            )
        lines += [
            f"- **ECE before scaling (pooled OOF, {bin_label}):** {_fmt(report['ece_before_temperature_scaling'], 4)}",
            f"- **ECE after scaling (pooled OOF, {bin_label}):** {_fmt(report['ece_after_temperature_scaling'], 4)}",
            "",
        ]
        return lines

    @staticmethod
    def _biases(class_order: Sequence[str]) -> List[str]:
        return [
            "## 7. Known Biases & Label Noise",
            "",
            "- **Ground truth is mixed:** roughly half of HAM10000 lesions are histopathology-confirmed; the "
            "rest rely on follow-up, expert consensus, or confocal microscopy. Labels for benign classes "
            "(especially `nv` and `bkl`) are noisier than pathology-confirmed malignancies.",
            "- **Acquisition bias:** images come from a small number of clinics and dermatoscopes; colour, "
            "lighting, rulers, ink markings, and hair can act as spurious cues.",
            "- **Prevalence shift:** HAM10000 class frequencies do not match primary-care or screening "
            "populations, so precision and predictive values will differ in deployment.",
            f"- **Closed-set assumption:** every input is assigned one of {len(class_order)} configured classes; unfamiliar lesions are "
            "not detected as out-of-distribution beyond the low-confidence *inconclusive* flag.",
            "",
        ]

    @staticmethod
    def _cv_vs_deployed(md: Mapping[str, Any]) -> List[str]:
        fold = md.get("deployed_fold_idx")
        vm = md.get("deployed_validation_metrics") or {}
        thresholds = md.get("high_risk_thresholds") or {}
        lines = [
            "## 8. Pooled CV Performance vs. Deployed Checkpoint",
            "",
            "- **Sections 5–6 report the procedure, not the served file.** They pool out-of-fold predictions "
            f"from {md.get('n_folds') if md.get('n_folds') is not None else 'an unavailable number of'} separately trained fold models.",
            f"- **The served bundle is a single fold model ({'n/a' if fold is None else f'fold {fold}'}).** "
            "It was chosen on inner-validation data only: maximize mean high-risk recall subject to mean "
            "high-risk specificity ≥ 0.80, ties broken by macro F1. Its own outer-test performance is part "
            "of the pooled results but is not reported separately as an unbiased estimate.",
        ]
        if vm:
            lines.append(
                "- **Deployed fold inner-validation metrics:** "
                + ", ".join(f"{k} = {_fmt(v)}" for k, v in vm.items() if isinstance(v, (int, float)))
            )
        if thresholds:
            lines.append(
                "- **Deployed decision thresholds:** "
                + ", ".join(f"`{k}` ≥ {_fmt(v)}" for k, v in thresholds.items())
                + f"; global inconclusive cutoff {_fmt(md.get('global_confidence_threshold'))}."
            )
        lines.append("")
        return lines

    # ------------------------------------------------------------------ public API
    def generate(self, metrics_report: Mapping[str, Any], metadata: Mapping[str, Any]) -> str:
        self._validate(metrics_report, metadata)
        ci = metrics_report.get("per_class_recall_95_ci") or {}
        lines: List[str] = [
            f"# DermaAI Skin Lesion Classifier v{metadata['model_version']}",
            "",
            f"> {DISCLAIMER}",
            "",
        ]
        lines += self._details(metadata)
        lines += self._intended_use(metrics_report["class_order"], metadata.get("input_size"))
        lines += self._out_of_scope(metrics_report["class_order"])
        lines += self._training_data(metrics_report)
        lines += self._results(metrics_report, ci)
        lines += self._calibration(metrics_report, metadata)
        lines += self._biases(metrics_report["class_order"])
        lines += self._cv_vs_deployed(metadata)
        return "\n".join(lines).rstrip() + "\n"

    def write(self, metrics_report: Mapping[str, Any], metadata: Mapping[str, Any], path: Union[str, Path]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.generate(metrics_report, metadata), encoding="utf-8")
        return target


def build_metadata(
    config: Mapping[str, Any],
    config_hash: str,
    cv_summary: Optional[Mapping[str, Any]] = None,
    bundle: Optional[Any] = None,
) -> Dict[str, Any]:
    """Assembles card metadata from config, cv_summary.json and (optionally) the served bundle."""
    cv_summary = dict(cv_summary or {})
    cv_config_matches = bool(cv_summary.get("config_hash") and cv_summary.get("config_hash") == config_hash)
    folds = cv_summary.get("folds") or []
    deployed = cv_summary.get("deployed_fold_idx")
    deployed_fold = next((f for f in folds if f.get("fold_idx") == deployed), {})
    if bundle is not None:
        bundle_fold = bundle.metadata.get("deployment_fold")
        deployed = bundle_fold
        deployed_fold = next((f for f in folds if f.get("fold_idx") == deployed), {}) if deployed is not None else {}
    md: Dict[str, Any] = {
        "model_version": cv_summary.get("model_version"),
        "config_hash": cv_summary.get("config_hash") or config_hash,
        "backbone_name": config.get("model", {}).get("backbone_name"),
        "input_size": config.get("model", {}).get("input_size"),
        "n_classes": len(config.get("model", {}).get("class_order") or []),
        "architecture": config.get("model", {}).get("backbone_name"),
        "preprocessing_description": None,
        "imbalance_strategy": config.get("training", {}).get("imbalance_strategy"),
        "ece_bins": config.get("evaluation", {}).get("ece_bins") if cv_config_matches else None,
        "n_folds": cv_summary.get("n_folds_executed"),
        "oof_run_scope": cv_summary.get("oof_run_scope"),
        "deployed_fold_idx": deployed,
        "fold_temperatures": {str(f["fold_idx"]): f.get("temperature") for f in folds if "fold_idx" in f},
        "temperature": deployed_fold.get("temperature"),
        "high_risk_thresholds": deployed_fold.get("high_risk_thresholds"),
        "global_confidence_threshold": deployed_fold.get("global_confidence_threshold"),
        "deployed_validation_metrics": {
            k: deployed_fold[k]
            for k in ("high_risk_recall_mean", "high_risk_specificity_mean", "macro_f1")
            if k in deployed_fold
        },
    }
    if bundle is not None:
        config_matches_bundle = bool(config_hash and config_hash == bundle.config_hash)
        md.update({
            "model_version": bundle.model_version,
            "config_hash": bundle.config_hash,
            "backbone_name": bundle.backbone_name,
            "input_size": bundle.input_size,
            "n_classes": len(bundle.class_order),
            "architecture": bundle.backbone_name,
            "preprocessing_description": ", ".join(
                f"{key}={value}" for key, value in bundle.preprocessing_config.items()
            ) or None,
            "imbalance_strategy": md["imbalance_strategy"] if config_matches_bundle else None,
            "temperature": bundle.temperature,
            "high_risk_thresholds": dict(bundle.high_risk_thresholds),
            "global_confidence_threshold": bundle.global_confidence_threshold,
            "deployed_fold_idx": bundle.metadata.get("deployment_fold"),
            "deployed_validation_metrics": dict(
                bundle.metadata.get("validation_metrics")
                or {
                    k: deployed_fold[k]
                    for k in ("high_risk_recall_mean", "high_risk_specificity_mean", "macro_f1")
                    if k in deployed_fold
                }
            ),
        })
    return md

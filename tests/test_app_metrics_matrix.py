import copy
import json

import numpy as np
import pytest

from skin_lesion.app.pages.metrics import (
    DISPLAY_CLASS_ORDER, _confusion_heatmap, confusion_matrix_data,
)
from skin_lesion.app.services import ROOT


def _current_report():
    for rel_path in [
        ROOT / "artifacts" / "baseline" / "reports" / "oof_evaluation.json",
        ROOT / "artifacts" / "reports" / "oof_evaluation.json",
    ]:
        if rel_path.is_file():
            return json.loads(rel_path.read_text(encoding="utf-8"))
    pytest.skip("Repository OOF evaluation artifact is not present.")


def test_confusion_matrix_matches_oof_report_and_has_all_classes():
    report = _current_report()
    labels, raw_display, row_percent, normalized_consistent = confusion_matrix_data(report)

    assert labels == ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    assert set(labels) == set(report["class_order"])
    index = [report["class_order"].index(label) for label in labels]
    expected = np.asarray(report["confusion_matrix"])[np.ix_(index, index)]
    np.testing.assert_array_equal(raw_display, expected)
    assert int(raw_display.sum()) == report["sample_count"]
    assert normalized_consistent is True
    np.testing.assert_allclose(row_percent.sum(axis=1), np.full(7, 100.0))


def test_normalized_matrix_is_recomputed_from_changed_raw_counts():
    report = copy.deepcopy(_current_report())
    source_row = report["class_order"].index("akiec")
    report["confusion_matrix"][source_row][source_row] -= 1
    report["confusion_matrix"][source_row][report["class_order"].index("bcc")] += 1

    labels, percent, _, saved_consistent = confusion_matrix_data(report, normalized=True)
    assert labels == DISPLAY_CLASS_ORDER
    assert saved_consistent is False
    assert percent[0, 0] < 100
    assert np.isclose(percent[0].sum(), 100.0)


def test_matrix_rejects_missing_or_wrong_class_mapping():
    report = _current_report()
    report["class_order"] = report["class_order"][:-1]
    with pytest.raises(ValueError, match="seven class labels"):
        confusion_matrix_data(report)


def test_heatmap_has_blue_scale_cell_annotations_and_hover_values():
    report = _current_report()
    _, raw, percent, _ = confusion_matrix_data(report)
    figure = _confusion_heatmap(raw, percent, normalized=False)

    assert len(figure.layout.annotations) == 49
    colors = {annotation.font.color for annotation in figure.layout.annotations}
    assert "#FFFFFF" in colors and "#102A43" in colors
    assert "Row-normalized:" in figure.data[0].hovertemplate
    assert figure.data[0].colorscale[-1][1] == "#1E3A8A"
    assert len(figure.layout.shapes) == 7

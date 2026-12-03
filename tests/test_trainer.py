import copy
import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from skin_lesion.exceptions import TrainingError

from skin_lesion.training.trainer import (
    DEFAULT_CLASS_ORDER,
    DINOv2Trainer,
    compute_class_weights,
    create_oversampling_sampler,
    log_class_distribution,
)


@pytest.fixture
def mock_train_df():
    """Generates a synthetic metadata DataFrame with known class imbalance."""
    data = {
        "image_id": [f"ISIC_{i:04d}" for i in range(100)],
        "dx": (
            ["nv"] * 65  # majority
            + ["bkl"] * 15
            + ["mel"] * 10
            + ["bcc"] * 5
            + ["akiec"] * 3
            + ["vasc"] * 1
            + ["df"] * 1
        ),
    }
    return pd.DataFrame(data)


@pytest.fixture
def synthetic_dataloaders():
    """Provides small fast dataloaders for testing the training loop."""
    torch.manual_seed(42)
    # 16 train samples, 8 val samples with shape [3, 224, 224]
    x_train = torch.randn(16, 3, 224, 224)
    y_train = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 4, 5], dtype=torch.long)
    train_dataset = TensorDataset(x_train, y_train)
    # attach labels attribute for trainer convenience
    train_dataset.labels = y_train.tolist()

    x_val = torch.randn(8, 3, 224, 224)
    y_val = torch.tensor([0, 1, 2, 3, 4, 5, 6, 4], dtype=torch.long)
    val_dataset = TensorDataset(x_val, y_val)
    val_dataset.labels = y_val.tolist()

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

    return train_loader, val_loader


def test_compute_class_weights_inverse_frequency(mock_train_df):
    """Verify minority classes receive proportionally higher inverse-frequency weights."""
    weights = compute_class_weights(mock_train_df, class_order=DEFAULT_CLASS_ORDER)

    assert isinstance(weights, torch.FloatTensor)
    assert len(weights) == 7
    # Mean of normalized weights should be ~1.0
    assert torch.mean(weights).item() == pytest.approx(1.0, abs=1e-4)

    # Class indices: nv=5, mel=4, df=3
    nv_idx = DEFAULT_CLASS_ORDER.index("nv")
    mel_idx = DEFAULT_CLASS_ORDER.index("mel")
    df_idx = DEFAULT_CLASS_ORDER.index("df")

    # Minority 'df' (1 sample) must have higher weight than 'mel' (10 samples) and 'nv' (65 samples)
    assert weights[df_idx] > weights[mel_idx]
    assert weights[mel_idx] > weights[nv_idx]


def test_compute_class_weights_input_validation():
    """Verify input validation for class weights calculation."""
    # Missing column
    df = pd.DataFrame({"wrong_col": [1, 2, 3]})
    with pytest.raises(ValueError, match="Column 'dx' not found"):
        compute_class_weights(df, label_col="dx")

    # Empty data
    with pytest.raises(ValueError, match="empty dataset"):
        compute_class_weights([])


def test_log_class_distribution(mock_train_df, caplog):
    """Verify class distribution calculation and minority warning emission."""
    import logging

    with caplog.at_level(logging.WARNING):
        counts = log_class_distribution(mock_train_df, split_name="train", warn_threshold=5)

    assert counts["nv"] == 65
    assert counts["df"] == 1
    assert counts["vasc"] == 1
    # 'df' and 'vasc' have 1 < 5 samples, should trigger warning
    assert "Minority class 'df'" in caplog.text or "Minority class 'vasc'" in caplog.text


def test_create_oversampling_sampler(mock_train_df):
    """Verify sampler assigns higher sampling weights to minority classes."""
    labels = mock_train_df["dx"].tolist()
    sampler = create_oversampling_sampler(labels, class_order=DEFAULT_CLASS_ORDER)

    assert sampler.num_samples == len(labels)
    assert sampler.replacement is True
    weights = list(sampler.weights)

    # nv=65 samples, df=1 sample
    # Sample weight for df should be 65x that of nv
    df_sample_idx = labels.index("df")
    nv_sample_idx = labels.index("nv")
    assert weights[df_sample_idx].item() > weights[nv_sample_idx].item()
    assert weights[df_sample_idx].item() == pytest.approx(65.0 * weights[nv_sample_idx].item(), rel=1e-3)


@pytest.mark.parametrize(
    "labels_input",
    [lambda values: values, pd.Series, lambda values: np.asarray(values)],
    ids=["list", "series", "numpy-array"],
)
def test_oversampling_sampler_supports_sequences_with_expected_weights(labels_input):
    labels = ["nv", "nv", "mel", "bcc"]
    sampler = create_oversampling_sampler(
        labels_input(labels),
        class_order=DEFAULT_CLASS_ORDER,
    )

    assert isinstance(sampler, WeightedRandomSampler)
    assert sampler.num_samples == len(labels)
    assert sampler.replacement is True
    weights = sampler.weights.tolist()
    assert weights == pytest.approx([0.5, 0.5, 1.0, 1.0])


@pytest.mark.parametrize(
    ("strategy", "expected_weighted", "oversample"),
    [("plain_ce", False, False), ("weighted_ce", True, False),
     ("weighted_ce_oversample", True, True)],
)
def test_train_fold_uses_configured_imbalance_strategy(
    strategy, expected_weighted, oversample, monkeypatch
):
    train_labels = ["nv", "nv", "mel", "bcc"]
    train_df = pd.DataFrame({"dx": train_labels})
    dataset = TensorDataset(torch.zeros(4, 2), torch.tensor([5, 5, 4, 1]))
    sampler = create_oversampling_sampler(train_labels) if oversample else None
    train_loader = DataLoader(dataset, batch_size=2, sampler=sampler)
    val_loader = DataLoader(TensorDataset(torch.zeros(2, 2), torch.tensor([4, 5])), batch_size=2)
    trainer = DINOv2Trainer(device="cpu")
    model = torch.nn.Linear(2, 7)
    seen = {}

    def capture_epoch(_model, _loader, criterion, _optimizer):
        seen["criterion"] = criterion
        return 0.0

    trainer._train_one_epoch = capture_epoch
    trainer._evaluate = lambda *_: (
        1.0, np.zeros((2, 7)), np.full((2, 7), 1 / 7), np.array([4, 5])
    )
    trainer.train_fold(
        train_loader, val_loader, model=model,
        train_df=train_df if expected_weighted else None,
        imbalance_strategy=strategy, epochs=1,
    )

    criterion = seen["criterion"]
    assert (criterion.weight is not None) is expected_weighted
    assert isinstance(train_loader.sampler, WeightedRandomSampler) is oversample
    assert not isinstance(val_loader.sampler, WeightedRandomSampler)
    if expected_weighted:
        expected = compute_class_weights(train_df)
        assert torch.allclose(criterion.weight, expected)


@pytest.mark.parametrize("strategy", ["weighted_ce", "weighted_ce_oversample"])
def test_weighted_strategy_requires_training_labels(strategy):
    loader = DataLoader(TensorDataset(torch.zeros(2, 2), torch.tensor([0, 1])), batch_size=2)
    trainer = DINOv2Trainer(device="cpu")
    with pytest.raises(TrainingError, match="requires training labels"):
        trainer.train_fold(
            loader, loader, model=torch.nn.Linear(2, 7),
            imbalance_strategy=strategy, epochs=1,
        )


def test_trainer_training_loop_execution(synthetic_dataloaders, mock_train_df):
    """Verify train_fold executes forward/backward passes, updates weights, and returns best checkpoint."""
    train_loader, val_loader = synthetic_dataloaders
    trainer = DINOv2Trainer(
        learning_rate=1e-3,
        epochs=2,
        patience=2,
        imbalance_strategy="weighted_ce",
        device="cpu",
    )

    model = trainer.initialize_model(pretrained=False)
    initial_weights = copy.deepcopy(model.head.weight.data)

    trained_model, best_record = trainer.train_fold(
        train_loader=train_loader,
        val_loader=val_loader,
        fold_idx=0,
        model=model,
        train_df=mock_train_df,
        epochs=2,
        pretrained=False,
    )

    # Weights must have been updated
    assert not torch.equal(trained_model.head.weight.data, initial_weights)

    # Best record must contain validation artifacts
    assert "metrics" in best_record
    assert "high_risk_recall_mean" in best_record
    assert "val_logits" in best_record
    assert "val_probs" in best_record
    assert "val_labels" in best_record
    assert best_record["val_logits"].shape == (8, 7)
    assert best_record["val_probs"].shape == (8, 7)
    assert len(best_record["val_labels"]) == 8


def test_early_stopping_trigger(synthetic_dataloaders):
    """Verify early stopping triggers when validation does not improve."""
    train_loader, val_loader = synthetic_dataloaders
    trainer = DINOv2Trainer(
        learning_rate=1e-4,
        epochs=10,
        patience=2,  # Stop after 2 non-improving epochs
        imbalance_strategy="plain_ce",
        device="cpu",
    )

    model = trainer.initialize_model(pretrained=False)

    trained_model, best_record = trainer.train_fold(
        train_loader=train_loader,
        val_loader=val_loader,
        fold_idx=0,
        model=model,
        epochs=10,
        pretrained=False,
    )

    # Because patience is 2, it should stop well before 10 epochs
    best_epoch = best_record.get("epoch", 1)
    assert best_epoch <= 6


def test_run_imbalance_ablation(synthetic_dataloaders, mock_train_df):
    """Verify ablation runner evaluates all 3 strategies and returns comparative metrics."""
    train_loader, val_loader = synthetic_dataloaders
    trainer = DINOv2Trainer(device="cpu")

    def loader_factory(strat: str):
        if strat == "weighted_ce_oversample":
            labels = train_loader.dataset.tensors[1].tolist()
            sampler = create_oversampling_sampler(labels)
            return DataLoader(train_loader.dataset, batch_size=4, sampler=sampler)
        return train_loader

    results = trainer.run_imbalance_ablation(
        train_loader_factory=loader_factory,
        val_loader=val_loader,
        train_df=mock_train_df,
        fold_idx=0,
        epochs=1,
        pretrained=False,
    )

    assert set(results.keys()) == {"plain_ce", "weighted_ce", "weighted_ce_oversample"}
    for strat, res in results.items():
        assert "high_risk_recall_mean" in res
        assert "high_risk_specificity_mean" in res
        assert "macro_f1" in res
        assert "satisfies_constraint" in res


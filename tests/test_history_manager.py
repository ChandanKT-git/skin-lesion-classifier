from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from skin_lesion.dataclasses import PredictionResult
from skin_lesion.exceptions import PersistenceError
from skin_lesion.persistence.history import (
    HistoryManager,
    build_history_manager,
    run_startup_retention_cleanup,
)

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


@pytest.fixture
def paths(tmp_path):
    return {
        "database_path": str(tmp_path / "db" / "history.db"),
        "image_storage_dir": str(tmp_path / "images"),
        "retention_days": 90,
    }


@pytest.fixture
def history(paths):
    mgr = build_history_manager(paths)
    mgr.register_model_bundle(
        SimpleNamespace(model_version="0.1.0", backbone_name="dinov2_vits14", config_hash="h", temperature=1.2),
        "artifacts/baseline/bundles/model_bundle.pth",
    )
    yield mgr
    mgr.repository.db.close()


def make_result(cls="mel", conf=0.7, version="0.1.0"):
    probs = {c: (conf if c == cls else (1 - conf) / 6) for c in CLASSES}
    return PredictionResult(
        predicted_class=cls,
        confidence=conf,
        class_probabilities=probs,
        is_inconclusive=False,
        risk_flags=["mel"],
        model_version=version,
        config_hash="h",
    )


def image():
    return Image.fromarray(np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8))


def _row_count(history):
    return history.repository.count_predictions()


def test_no_consent_writes_nothing(paths, history):
    images_dir = history.image_store.storage_dir
    before_files = set(images_dir.iterdir())
    assert history.save_prediction(make_result(), image(), consent_given=False) is None
    outcome = history.save_prediction_fail_soft(make_result(), image(), consent_given=False)
    assert outcome.status == "skipped_no_consent"
    assert set(images_dir.iterdir()) == before_files
    assert _row_count(history) == 0


@pytest.mark.parametrize("truthy_but_not_true", [1, "yes", [True]])
def test_consent_must_be_exactly_true(history, truthy_but_not_true):
    assert history.save_prediction(make_result(), image(), consent_given=truthy_but_not_true) is None
    assert _row_count(history) == 0


def test_no_db_or_files_created_until_consent(tmp_path):
    """Building the manager creates the schema, but no predictions or images exist."""
    cfg = {"database_path": str(tmp_path / "h.db"), "image_storage_dir": str(tmp_path / "img"), "retention_days": 90}
    mgr = build_history_manager(cfg)
    assert list((tmp_path / "img").iterdir()) == []
    assert mgr.count_history() == 0
    mgr.repository.db.close()


def test_consented_save_persists_everything(history):
    rec = history.save_prediction(make_result(), image(), consent_given=True)
    assert rec is not None
    assert history.image_store.exists(rec.image_storage_key)
    assert rec.retention_expires_at - rec.created_at == timedelta(days=90)
    loaded = history.list_history()
    assert [r.prediction_id for r in loaded] == [rec.prediction_id]
    assert loaded[0].probabilities["mel"] == pytest.approx(0.7)
    events = history.repository.list_audit_events(rec.prediction_id)
    assert events[0]["event_type"] == "saved"
    assert history.load_image(loaded[0]).size == (32, 32)


def test_failed_db_insert_removes_written_image(history):
    with pytest.raises(PersistenceError):
        history.save_prediction(make_result(version="unregistered"), image(), consent_given=True)
    assert history.image_store.list_keys() == set()
    assert _row_count(history) == 0


def test_fail_soft_returns_error_status(history):
    outcome = history.save_prediction_fail_soft(make_result(version="unregistered"), image(), True)
    assert outcome.status == "error"
    assert outcome.error
    assert outcome.record is None


def test_fail_soft_when_database_unavailable(history):
    history.repository.db.close()
    history.repository.db.database_path = history.image_store.storage_dir  # a directory: cannot open
    outcome = history.save_prediction_fail_soft(make_result(), image(), True)
    assert outcome.status == "error"


def test_delete_record_removes_rows_and_image(history):
    rec = history.save_prediction(make_result(), image(), True)
    assert history.delete_record(rec.prediction_id) is True
    assert not history.image_store.exists(rec.image_storage_key)
    assert _row_count(history) == 0
    assert history.delete_record(rec.prediction_id) is False


def _backdate(history, prediction_id, days):
    old = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    with history.repository.db.transaction() as conn:
        conn.execute(
            "UPDATE predictions SET retention_expires_at = ? WHERE prediction_id = ?", (old, prediction_id)
        )


def test_cleanup_purges_expired_records_and_images(history):
    old = history.save_prediction(make_result(), image(), True)
    fresh = history.save_prediction(make_result("nv"), image(), True)
    _backdate(history, old.prediction_id, 1)

    assert history.cleanup_expired_records() == 1
    remaining = [r.prediction_id for r in history.list_history()]
    assert remaining == [fresh.prediction_id]
    assert not history.image_store.exists(old.image_storage_key)
    assert history.image_store.exists(fresh.image_storage_key)


def test_cleanup_reconciles_orphan_files(history):
    kept = history.save_prediction(make_result(), image(), True)
    orphan = history.image_store.save(image())  # file without a DB row
    report = history.run_retention_cleanup()
    assert report.orphan_files_deleted == 1
    assert report.expired_deleted == 0
    assert not history.image_store.exists(orphan)
    assert history.image_store.exists(kept.image_storage_key)


def test_startup_hook_runs_cleanup(paths, history):
    old = history.save_prediction(make_result(), image(), True)
    _backdate(history, old.prediction_id, 5)
    report = run_startup_retention_cleanup(paths)
    assert report is not None and report.expired_deleted == 1


def test_startup_hook_never_raises(tmp_path):
    bad = {"database_path": str(tmp_path), "image_storage_dir": str(tmp_path / "i"), "retention_days": 90}
    assert run_startup_retention_cleanup(bad) is None


def test_retention_days_must_be_positive(history):
    with pytest.raises(ValueError):
        HistoryManager(history.repository, history.image_store, retention_days=0)


def test_build_persistence_shares_connection_and_respects_env_override(tmp_path, monkeypatch):
    from skin_lesion.persistence.history import build_persistence

    override_db = tmp_path / "override" / "env_skin.db"
    monkeypatch.setenv("DERMAAI_DB_PATH", str(override_db))
    cfg = {
        "database_path": str(tmp_path / "default.db"),
        "image_storage_dir": str(tmp_path / "imgs"),
        "retention_days": 90,
    }
    auth_cfg = {
        "demo_accounts_enabled": True,
        "pbkdf2_iterations": 2_000,
    }
    services = build_persistence(cfg, auth_cfg)
    try:
        assert services.db is services.history.repository.db
        assert services.db is services.users.db
        assert services.db.database_path == override_db
        assert services.users.get_by_username("demo_doctor") is not None
        assert services.users.get_by_username("demo_reviewer") is not None
    finally:
        services.db.close()

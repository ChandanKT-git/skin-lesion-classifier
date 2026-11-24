import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from skin_lesion.dataclasses import HistoryRecord
from skin_lesion.exceptions import PersistenceError
from skin_lesion.persistence.connection import SQLiteConnectionManager
from skin_lesion.persistence.repository import PredictionRepository

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


@pytest.fixture
def repo(tmp_path):
    mgr = SQLiteConnectionManager(tmp_path / "t.db")
    mgr.initialize_schema()
    r = PredictionRepository(mgr)
    r.register_model_version({
        "model_version": "0.1.0",
        "backbone_id": "dinov2_vits14",
        "config_hash": "abc",
        "bundle_path": "artifacts/baseline/bundles/model_bundle.pth",
        "temperature": 1.3,
    })
    yield r
    mgr.close()


def make_record(pid="p1", cls="mel", conf=0.6, created=None, inconclusive=False, expires=None, version="0.1.0"):
    created = created or datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)
    probs = {c: (conf if c == cls else (1 - conf) / 6) for c in CLASSES}
    return HistoryRecord(
        prediction_id=pid,
        model_version=version,
        created_at=created,
        predicted_class=cls,
        confidence=conf,
        inconclusive=inconclusive,
        risk_flags=["mel"] if cls == "mel" else [],
        quality_gate_passed=True,
        probabilities=probs,
        image_storage_key=None,
        retention_expires_at=expires or created + timedelta(days=90),
    )


def test_register_model_version_is_idempotent(repo):
    repo.register_model_version({
        "model_version": "0.1.0", "backbone_id": "x", "config_hash": "other",
        "bundle_path": "y", "temperature": 2.0,
    })
    row = repo.db.get_connection().execute("SELECT config_hash FROM model_versions").fetchall()
    assert [r[0] for r in row] == ["abc"]


def test_register_model_version_requires_fields(repo):
    with pytest.raises(PersistenceError):
        repo.register_model_version({"model_version": "x"})


def test_insert_and_get_round_trip(repo):
    rec = make_record()
    repo.insert_prediction(rec, audit_details={"consent_given": True})
    loaded = repo.get_prediction("p1")
    assert loaded.predicted_class == "mel"
    assert loaded.risk_flags == ["mel"]
    assert loaded.created_at == rec.created_at
    assert loaded.retention_expires_at == rec.retention_expires_at
    assert loaded.probabilities == pytest.approx(rec.probabilities)
    events = repo.list_audit_events("p1")
    assert [e["event_type"] for e in events] == ["saved"]
    assert events[0]["details"] == {"consent_given": True}


def test_unknown_model_version_violates_foreign_key(repo):
    with pytest.raises(PersistenceError):
        repo.insert_prediction(make_record(version="9.9.9"))
    assert repo.count_predictions() == 0


def test_insert_is_atomic_when_probabilities_invalid(repo):
    rec = make_record()
    rec.probabilities["mel"] = 1.5  # violates CHECK constraint
    with pytest.raises(PersistenceError):
        repo.insert_prediction(rec)
    assert repo.get_prediction("p1") is None
    n = repo.db.get_connection().execute("SELECT COUNT(*) FROM prediction_probabilities").fetchone()[0]
    assert n == 0


def test_audit_event_type_validated(repo):
    repo.insert_prediction(make_record())
    with pytest.raises(PersistenceError):
        repo.record_audit_event("p1", "hacked")
    repo.record_audit_event("p1", "viewed", {"by": "ui"})
    assert [e["event_type"] for e in repo.list_audit_events("p1")] == ["viewed"]


def test_audit_event_requires_existing_prediction(repo):
    with pytest.raises(PersistenceError):
        repo.record_audit_event("ghost", "viewed")


def test_list_predictions_filters_and_pagination(repo):
    base = datetime(2026, 11, 1, tzinfo=timezone.utc)
    repo.insert_prediction(make_record("a", "mel", 0.9, base))
    repo.insert_prediction(make_record("b", "nv", 0.3, base + timedelta(days=1), inconclusive=True))
    repo.insert_prediction(make_record("c", "nv", 0.8, base + timedelta(days=2)))

    assert [r.prediction_id for r in repo.list_predictions()] == ["c", "b", "a"]
    assert [r.prediction_id for r in repo.list_predictions(limit=1, offset=1)] == ["b"]
    assert [r.prediction_id for r in repo.list_predictions({"predicted_class": "nv"})] == ["c", "b"]
    assert [r.prediction_id for r in repo.list_predictions({"min_confidence": 0.5})] == ["c", "a"]
    assert [r.prediction_id for r in repo.list_predictions({"max_confidence": 0.5})] == ["b"]
    assert [r.prediction_id for r in repo.list_predictions({"inconclusive": True})] == ["b"]
    assert [r.prediction_id for r in repo.list_predictions({"risk_only": True})] == ["a"]
    assert [r.prediction_id for r in repo.list_predictions({"search": "0.1.0"})] == ["c", "b", "a"]
    assert [r.prediction_id for r in repo.list_predictions({"search": "b"})] == ["b"]
    window = {"start_date": base + timedelta(hours=12), "end_date": base + timedelta(days=1, hours=12)}
    assert [r.prediction_id for r in repo.list_predictions(window)] == ["b"]
    assert repo.count_predictions({"predicted_class": "nv"}) == 2


def test_list_rejects_unknown_filter_and_bad_paging(repo):
    with pytest.raises(PersistenceError):
        repo.list_predictions({"sql": "1=1"})
    with pytest.raises(PersistenceError):
        repo.list_predictions(limit=0)


def test_delete_cascades(repo):
    repo.insert_prediction(make_record(), audit_details={})
    repo.record_audit_event("p1", "viewed")
    assert repo.delete_prediction("p1") is True
    conn = repo.db.get_connection()
    for table in ("predictions", "prediction_probabilities", "audit_events"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    assert repo.delete_prediction("p1") is False


def test_list_expired(repo):
    past = datetime.now(timezone.utc) - timedelta(days=100)
    repo.insert_prediction(make_record("old", created=past, expires=past + timedelta(days=90)))
    repo.insert_prediction(make_record("new", created=datetime.now(timezone.utc)))
    assert [pid for pid, _ in repo.list_expired()] == ["old"]

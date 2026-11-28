"""Unit and integration tests for VisualRAGIndex: cosine search, lesion_id deduplication, counterfactuals, and OOD."""

import numpy as np
from PIL import Image
import pytest

from skin_lesion.inference.visual_rag import VisualRAGIndex, l2_normalize


@pytest.fixture
def sample_rag_index(tmp_path):
    # Create 6 records across 4 unique lesions in 8-d embedding space
    # Lesion L_mel_1 has TWO serial images (IMG_1 and IMG_2) nearly identical to query
    raw_embeddings = np.array(
        [
            [1.00, 0.05, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],  # IMG_1 (L_mel_1, mel) - highest sim
            [0.99, 0.08, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],  # IMG_2 (L_mel_1, mel) - duplicate lesion!
            [0.92, 0.30, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],  # IMG_3 (L_mel_2, mel)
            [0.85, 0.50, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],  # IMG_4 (L_nv_1, nv)
            [0.20, 0.95, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],  # IMG_5 (L_bcc_1, bcc)
            [0.00, 0.00, 1.00, 0.00, 0.00, 0.00, 0.00, 0.00],  # IMG_6 (L_bkl_1, bkl)
        ],
        dtype=np.float32,
    )
    img_dir = tmp_path / "ham_imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    for i in range(1, 7):
        Image.new("RGB", (32, 32), color=(i * 20, 100, 150)).save(img_dir / f"IMG_{i}.jpg", format="JPEG")

    return VisualRAGIndex(
        embeddings=raw_embeddings,
        image_ids=[f"IMG_{i}" for i in range(1, 7)],
        lesion_ids=["L_mel_1", "L_mel_1", "L_mel_2", "L_nv_1", "L_bcc_1", "L_bkl_1"],
        dx=["mel", "mel", "mel", "nv", "bcc", "bkl"],
        dx_type=["histo", "histo", "histo", "follow_up", "histo", "consensus"],
        age=[62.0, 62.0, 55.0, 35.0, 71.0, 48.0],
        sex=["male", "male", "female", "female", "male", "male"],
        localization=["back", "back", "lower extremity", "trunk", "face", "chest"],
        oof_predicted_class=["mel", "mel", "nv", "nv", "bcc", "bkl"],
        oof_confidence=[0.88, 0.84, 0.52, 0.91, 0.79, 0.73],
        oof_fold=[0, 0, 1, 2, 3, 4],
        backbone_id="test_dinov2_lora",
        image_dirs=[img_dir],
        ood_similarity_floor=0.60,
    )


def test_l2_normalize_produces_unit_vectors():
    mat = np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32)
    normed = l2_normalize(mat)
    norms = np.linalg.norm(normed, axis=1)
    np.testing.assert_allclose(norms, np.ones(2), atol=1e-6)


def test_query_deduplicates_serial_images_of_same_lesion_and_computes_counterfactual(sample_rag_index):
    query_vec = np.array([1.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    probs = {"mel": 0.65, "nv": 0.25, "bcc": 0.06, "bkl": 0.04}

    res = sample_rag_index.query(
        query_embedding=query_vec,
        predicted_class="mel",
        class_probabilities=probs,
        k=3,
        deduplicate_lesions=True,
    )

    # IMG_2 must be skipped because it shares lesion_id L_mel_1 with IMG_1
    assert [n.image_id for n in res.neighbors] == ["IMG_1", "IMG_3", "IMG_4"]
    assert len({n.lesion_id for n in res.neighbors}) == 3
    assert res.agreement_count == 2  # IMG_1 and IMG_3 are 'mel'
    assert res.agreement_ratio == pytest.approx(2.0 / 3.0)
    assert res.has_high_risk_neighbor is True
    assert res.high_risk_neighbor_classes == ["mel"]
    assert res.is_ood_low_density is False

    # OOF correctness metadata on neighbors
    assert res.neighbors[0].oof_correct is True   # IMG_1: GT=mel, OOF=mel
    assert res.neighbors[1].oof_correct is False  # IMG_3: GT=mel, OOF=nv

    # Counterfactual neighbor should be the closest 'nv' (second-highest probability class)
    assert res.counterfactual_target_class == "nv"
    assert res.counterfactual_neighbor is not None
    assert res.counterfactual_neighbor.image_id == "IMG_4"
    assert res.counterfactual_neighbor.dx == "nv"


def test_ood_low_density_warning_and_save_load_roundtrip(sample_rag_index, tmp_path):
    # Query along orthogonal axis 7 where all indexed records have 0.0 weight
    ood_query = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    res = sample_rag_index.query(ood_query, predicted_class="nv", k=2)
    assert res.top_similarity == pytest.approx(0.0, abs=1e-6)
    assert res.is_ood_low_density is True

    # Save and reload from disk
    saved_path = sample_rag_index.save(tmp_path / "rag" / "test_index.npz")
    reloaded = VisualRAGIndex.load(saved_path, image_dirs=sample_rag_index.image_dirs)
    assert reloaded.num_records == sample_rag_index.num_records
    assert reloaded.embed_dim == sample_rag_index.embed_dim
    assert reloaded.backbone_id == "test_dinov2_lora"
    loaded_img = reloaded.load_neighbor_image("IMG_1")
    assert loaded_img is not None and loaded_img.size == (32, 32)


def test_real_ham10000_visual_rag_index_artifact_and_service_embedding_integration():
    from pathlib import Path
    from skin_lesion.app.services import get_prediction_service, get_visual_rag_index

    rag_index = get_visual_rag_index()
    assert rag_index is not None
    assert rag_index.embed_dim == 384
    assert rag_index.num_records >= 200
    assert set(rag_index.dx.tolist()) == {"akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"}

    # Verify PredictionService captures 384-d last_embedding on a real HAM10000 image
    sample_id = str(rag_index.image_ids[0])
    img_path = rag_index.resolve_image_path(sample_id)
    assert img_path is not None and img_path.is_file()

    service = get_prediction_service(track_id="lora")
    result = service.predict(img_path)
    assert service.last_embedding is not None
    assert service.last_embedding.shape == (384,)

    rag_res = rag_index.query(
        query_embedding=service.last_embedding,
        predicted_class=result.predicted_class,
        class_probabilities=result.class_probabilities,
        k=3,
        deduplicate_lesions=True,
        exclude_exact_self_match=True,
    )
    assert len(rag_res.neighbors) == 3
    assert len({n.lesion_id for n in rag_res.neighbors}) == 3
    assert all(n.image_id != sample_id for n in rag_res.neighbors)
    assert rag_res.counterfactual_neighbor is not None

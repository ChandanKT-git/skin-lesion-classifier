from typing import List, Optional

from PIL import Image

from skin_lesion.dataclasses import HistoryRecord, PredictionResult


class HistoryManager:
    def __init__(self, repository, image_store, retention_days: int = 90):
        self.repository = repository
        self.image_store = image_store
        self.retention_days = retention_days

    def save_prediction(
        self, result: PredictionResult, image: Image.Image, consent_given: bool
    ) -> Optional[HistoryRecord]:
        raise NotImplementedError

    def list_history(
        self,
        class_filter: Optional[str] = None,
        min_confidence: Optional[float] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[HistoryRecord]:
        raise NotImplementedError

    def delete_record(self, prediction_id: str) -> bool:
        raise NotImplementedError

    def cleanup_expired_records(self) -> int:
        raise NotImplementedError

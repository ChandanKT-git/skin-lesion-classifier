from typing import List, Optional

from skin_lesion.dataclasses import HistoryRecord


class PredictionRepository:
    def insert_prediction(self, record: HistoryRecord) -> str:
        raise NotImplementedError

    def insert_probabilities(self, prediction_id: str, probs) -> None:
        raise NotImplementedError

    def list_predictions(
        self, filters=None, limit: int = 50, offset: int = 0
    ) -> List[HistoryRecord]:
        raise NotImplementedError

    def delete_prediction(self, prediction_id: str) -> bool:
        raise NotImplementedError

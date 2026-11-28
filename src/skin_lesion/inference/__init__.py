__all__ = ["QualityGate", "DecisionPolicy", "PredictionService", "VisualRAGIndex"]


def __getattr__(name: str):
    if name == "QualityGate":
        from .quality_gate import QualityGate
        return QualityGate
    if name == "DecisionPolicy":
        from .decision_policy import DecisionPolicy
        return DecisionPolicy
    if name == "PredictionService":
        from .prediction_service import PredictionService
        return PredictionService
    if name == "VisualRAGIndex":
        from .visual_rag import VisualRAGIndex
        return VisualRAGIndex
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

class SkinClassifierError(Exception):
    """Base exception for all Skin Lesion Classifier errors."""


class DataLoadError(SkinClassifierError):
    """Raised when HAM10000 dataset loading, parsing, or path resolution fails."""


class SplitIntegrityError(SkinClassifierError):
    """Raised when lesion_id leakage is detected between train, val, or test splits."""


class TrainingError(SkinClassifierError):
    """Raised when model training, convergence, or checkpoint saving fails."""


class InferenceError(SkinClassifierError):
    """Raised when forward inference, tensor processing, or scoring fails."""


class QualityGateError(InferenceError):
    """Raised when an uploaded image fails quality, blur, dimension, or format validation."""


class PersistenceError(SkinClassifierError):
    """Raised when SQLite operations or image file-system storage fails."""


class ConfigError(SkinClassifierError):
    """Raised when configuration validation or hash verification fails."""


class AuthenticationError(SkinClassifierError):
    """Raised when username/password authentication fails or an account is temporarily locked."""


class AuthorizationError(SkinClassifierError):
    """Raised when an authenticated user attempts an action outside their role or ownership scope."""


class DuplicateUserError(PersistenceError):
    """Raised when registering a username that already exists (case-insensitive)."""

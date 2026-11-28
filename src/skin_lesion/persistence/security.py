"""Standard-library PBKDF2-HMAC-SHA256 password hashing and credential validation."""

import base64
import hashlib
import hmac
import re
import secrets

ALGORITHM = "pbkdf2_sha256"
DEFAULT_ITERATIONS = 600_000
MIN_ITERATIONS = 1_000
SALT_BYTES = 16
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128
UNUSABLE_PASSWORD_PREFIX = "!"

_USERNAME_RE = re.compile(r"^[a-z0-9_.-]{3,32}$")


def validate_username(username: str) -> str:
    """Normalizes (strips and lower-cases) and validates a username."""
    if not isinstance(username, str):
        raise ValueError("Username must be a string.")
    normalized = username.strip().lower()
    if not _USERNAME_RE.match(normalized):
        raise ValueError(
            "Username must be 3-32 characters using only lowercase letters, digits, '.', '_', or '-'."
        )
    return normalized


def validate_password(password: str, min_length: int = MIN_PASSWORD_LENGTH) -> None:
    """Validates password length bounds (8..128 characters by default)."""
    if not isinstance(password, str):
        raise ValueError("Password must be a string.")
    effective_min = max(1, int(min_length))
    if len(password) < effective_min:
        raise ValueError(f"Password must be at least {effective_min} characters long.")
    if len(password) > MAX_PASSWORD_LENGTH:
        raise ValueError(f"Password must not exceed {MAX_PASSWORD_LENGTH} characters.")


def hash_password(password: str, iterations: int = DEFAULT_ITERATIONS) -> str:
    """Hashes a password with a fresh 16-byte salt using PBKDF2-HMAC-SHA256.

    Encoded format: ``pbkdf2_sha256$<iterations>$<salt_b64>$<hash_b64>``.
    """
    validate_password(password, min_length=1)
    iters = int(iterations)
    if iters < MIN_ITERATIONS:
        raise ValueError(f"PBKDF2 iterations must be at least {MIN_ITERATIONS}.")
    salt = secrets.token_bytes(SALT_BYTES)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters)
    salt_b64 = base64.b64encode(salt).decode("ascii")
    dk_b64 = base64.b64encode(dk).decode("ascii")
    return f"{ALGORITHM}${iters}${salt_b64}${dk_b64}"


def verify_password(password: str, encoded: str) -> bool:
    """Constant-time verification of ``password`` against an encoded PBKDF2 hash.

    Returns False for any unusable hash (starting with ``!``), malformed strings,
    or oversized password inputs.
    """
    if not isinstance(password, str) or not isinstance(encoded, str):
        return False
    if not encoded or encoded.startswith(UNUSABLE_PASSWORD_PREFIX):
        return False
    if len(password) > MAX_PASSWORD_LENGTH:
        return False
    parts = encoded.split("$")
    if len(parts) != 4:
        return False
    alg, iter_str, salt_b64, dk_b64 = parts
    if alg != ALGORITHM:
        return False
    try:
        iters = int(iter_str)
        if iters < MIN_ITERATIONS:
            return False
        salt = base64.b64decode(salt_b64.encode("ascii"), validate=True)
        expected_dk = base64.b64decode(dk_b64.encode("ascii"), validate=True)
    except Exception:
        return False
    if not salt or not expected_dk:
        return False
    candidate_dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iters,
        dklen=len(expected_dk),
    )
    return hmac.compare_digest(candidate_dk, expected_dk)


def needs_rehash(encoded: str, target_iterations: int = DEFAULT_ITERATIONS) -> bool:
    """Returns True if an encoded password hash uses a different algorithm or iteration count."""
    if not isinstance(encoded, str) or encoded.startswith(UNUSABLE_PASSWORD_PREFIX):
        return False
    parts = encoded.split("$")
    if len(parts) != 4 or parts[0] != ALGORITHM:
        return True
    try:
        return int(parts[1]) != int(target_iterations)
    except ValueError:
        return True

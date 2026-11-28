"""Unit tests for password hashing, constant-time verification, and credential validators."""

import pytest

from skin_lesion.persistence.security import (
    ALGORITHM,
    MAX_PASSWORD_LENGTH,
    hash_password,
    needs_rehash,
    validate_password,
    validate_username,
    verify_password,
)


def test_hash_password_encoding_and_unique_salts():
    h1 = hash_password("correct-horse-battery", iterations=2_000)
    h2 = hash_password("correct-horse-battery", iterations=2_000)
    assert h1 != h2
    parts = h1.split("$")
    assert len(parts) == 4
    assert parts[0] == ALGORITHM
    assert parts[1] == "2000"


def test_verify_password_accepts_correct_and_rejects_wrong_or_tampered():
    encoded = hash_password("DermaSecure#2026", iterations=2_000)
    assert verify_password("DermaSecure#2026", encoded) is True
    assert verify_password("DermaSecure#2027", encoded) is False

    # Tamper with the digest payload
    alg, iters, salt, dk = encoded.split("$")
    tampered = f"{alg}${iters}${salt}${'A' * len(dk)}"
    assert verify_password("DermaSecure#2026", tampered) is False


@pytest.mark.parametrize(
    "bad_encoded",
    [
        "!",
        "!demo_account",
        "",
        "not-a-hash",
        "bcrypt$2000$abcd$efgh",
        "pbkdf2_sha256$10$abcd$efgh",  # below MIN_ITERATIONS
        "pbkdf2_sha256$notanint$abcd$efgh",
        "pbkdf2_sha256$2000$***$***",
    ],
)
def test_verify_password_never_accepts_unusable_or_malformed_hashes(bad_encoded):
    assert verify_password("any_password_123", bad_encoded) is False


def test_password_length_bounds_enforced():
    with pytest.raises(ValueError, match="at least 8"):
        validate_password("short7!")
    with pytest.raises(ValueError, match=str(MAX_PASSWORD_LENGTH)):
        validate_password("x" * (MAX_PASSWORD_LENGTH + 1))

    encoded = hash_password("valid_password_123", iterations=2_000)
    assert verify_password("x" * (MAX_PASSWORD_LENGTH + 5), encoded) is False


def test_username_normalization_and_validation():
    assert validate_username("  Dr.Smith_01-A ") == "dr.smith_01-a"
    for invalid in ["ab", "a" * 33, "bad space", "user@domain", "root/admin", ""]:
        with pytest.raises(ValueError):
            validate_username(invalid)


def test_needs_rehash_detects_iteration_changes():
    encoded = hash_password("DermaSecure#2026", iterations=2_000)
    assert needs_rehash(encoded, target_iterations=2_000) is False
    assert needs_rehash(encoded, target_iterations=4_000) is True
    assert needs_rehash("!", target_iterations=2_000) is False

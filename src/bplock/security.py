"""PIN hashing/verification and anonymous device identifier hashing."""

import hashlib
import hmac
import os


_PBKDF2_ALGORITHM = "pbkdf2_sha256"
_PBKDF2_ITERATIONS = 200_000
_SALT_BYTES = 16
_DEVICE_ID_HEX_LEN = 16


def hash_pin(pin: str, salt: bytes | None = None) -> str:
    """Hash a PIN using salted PBKDF2-HMAC-SHA256."""
    salt_bytes = os.urandom(_SALT_BYTES) if salt is None else salt
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        pin.encode("utf-8"),
        salt_bytes,
        _PBKDF2_ITERATIONS,
    )
    return f"{_PBKDF2_ALGORITHM}${_PBKDF2_ITERATIONS}${salt_bytes.hex()}${digest.hex()}"


def verify_pin(pin: str, stored_hash: str) -> bool:
    """Verify a candidate PIN against a stored PBKDF2-HMAC-SHA256 hash in constant time."""
    if not isinstance(stored_hash, str):
        return False
    parts = stored_hash.split("$")
    if len(parts) != 4:
        return False
    algo, iter_str, salt_hex, digest_hex = parts
    if algo != _PBKDF2_ALGORITHM:
        return False
    try:
        iterations = int(iter_str)
        if iterations <= 0:
            return False
        salt_bytes = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except ValueError:
        return False

    actual = hashlib.pbkdf2_hmac(
        "sha256",
        pin.encode("utf-8"),
        salt_bytes,
        iterations,
    )
    return hmac.compare_digest(actual, expected)


def hash_device_id(raw_os_identifier: str, salt: str) -> str:
    """Derive a deterministic 16-char anonymous device identifier via HMAC-SHA256."""
    digest = hmac.new(
        salt.encode("utf-8"),
        raw_os_identifier.encode("utf-8"),
        "sha256",
    ).hexdigest()
    return digest[:_DEVICE_ID_HEX_LEN]

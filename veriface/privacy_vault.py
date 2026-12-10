"""2-Factor Non-Invertible URP-IoM cancelable vault, AES-GCM SQLite store, and PIN fallback."""

from __future__ import annotations

import hashlib
import hmac
import os
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from scipy.fft import dct

from veriface.schemas import VaultMode


@dataclass(frozen=True)
class EnrolledTemplate:
    user_id: str
    salt_version: int
    enrolled_at_utc: str
    policy_hash: str


def derive_user_seed(
    user_id: str,
    client_secret: str,
    server_pepper: bytes,
    salt_version: int,
) -> bytes:
    """Derive a transient 2-factor HKDF seed; never persisted on disk in two_factor_urp_iom."""
    if not client_secret:
        raise ValueError("client_secret must be non-empty for two-factor URP-IoM.")
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=f"veriface:v{salt_version}:{user_id}".encode(),
        info=b"veriface-urp-iom-v2",
    )
    return hkdf.derive(server_pepper + client_secret.encode("utf-8"))


def compute_urp_iom(
    embedding: np.ndarray,
    seed: bytes,
    num_tables: int = 128,
    window_size: int = 8,
) -> np.ndarray:
    """Compute discrete Uniformly Random Permutation Index-of-Max rank hash (non-invertible)."""
    vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
    dim = int(vec.shape[0])
    if dim < 64 or not np.all(np.isfinite(vec)):
        raise ValueError("Expected finite embedding with dim >= 64.")

    # Orthogonal DCT spreads skewed embeddings across all dimensions without altering angles.
    spread = dct(vec, type=2, norm="ortho").astype(np.float32)
    seed_int = int.from_bytes(seed[:16], "big")
    rng = np.random.default_rng(seed_int)
    indices = rng.integers(0, dim, size=(num_tables, window_size))
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(num_tables, window_size))
    projected = spread[indices] * signs
    return np.argmax(projected, axis=1).astype(np.uint8)


def iom_similarity(template_a: np.ndarray, template_b: np.ndarray) -> float:
    """Normalized discrete collision rate in [0.0, 1.0] across URP-IoM tables."""
    if template_a.shape != template_b.shape or template_a.size == 0:
        return 0.0
    return float(np.mean(template_a == template_b))


class FallbackVerifier:
    """Constant-time PBKDF2-HMAC-SHA256 non-biometric fallback (GDPR Art. 9 freely-given)."""

    def __init__(self) -> None:
        self._pin_records: dict[str, tuple[bytes, bytes]] = {}

    def has_pin(self, user_id: str) -> bool:
        return user_id in self._pin_records

    def register_pin(self, user_id: str, pin: str) -> None:
        if len(pin) < 4:
            raise ValueError("Fallback PIN must be at least 4 characters.")
        salt = os.urandom(16)
        digest = hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), salt, 120_000)
        self._pin_records[user_id] = (salt, digest)

    def verify_pin(self, user_id: str, pin: str) -> bool:
        record = self._pin_records.get(user_id)
        if record is None:
            return False
        salt, expected_digest = record
        candidate = hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), salt, 120_000)
        return hmac.compare_digest(candidate, expected_digest)


def _resolve_32byte_secret(explicit: bytes | None, env_var: str) -> bytes | None:
    """Resolve an explicit 32-byte key or derive 32 bytes deterministically from an env secret."""
    if explicit is not None:
        return explicit
    raw_env = os.environ.get(env_var, "").strip()
    if not raw_env:
        return None
    if len(raw_env) == 64:
        try:
            return bytes.fromhex(raw_env)
        except ValueError:
            pass
    return hashlib.sha256(raw_env.encode("utf-8")).digest()


class PrivacyVault:
    """Encrypted SQLite store holding only AES-GCM wrapped discrete URP-IoM indices."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        vault_key: bytes | None = None,
        server_pepper: bytes | None = None,
        vault_mode: VaultMode = VaultMode.TWO_FACTOR_URP_IOM,
        match_threshold: float = 0.28,
        num_tables: int = 128,
        window_size: int = 8,
    ) -> None:
        self.vault_mode = vault_mode
        self.match_threshold = match_threshold
        self.num_tables = num_tables
        self.window_size = window_size
        resolved_key = _resolve_32byte_secret(vault_key, "VERIFACE_VAULT_KEY")
        resolved_pepper = _resolve_32byte_secret(server_pepper, "VERIFACE_SERVER_PEPPER")
        self._aesgcm = AESGCM(resolved_key or AESGCM.generate_key(bit_length=256))
        self._server_pepper = resolved_pepper or os.urandom(32)

        target = ":memory:" if db_path is None else str(db_path)
        self._conn = sqlite3.connect(target, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS enrolled_templates (
                user_id TEXT PRIMARY KEY,
                salt_version INTEGER NOT NULL,
                iom_indices_enc BLOB NOT NULL,
                enrolled_at_utc TEXT NOT NULL,
                policy_hash TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def enroll(
        self,
        user_id: str,
        embedding: np.ndarray,
        client_secret: str,
        consent_granted: bool,
        salt_version: int = 1,
    ) -> EnrolledTemplate:
        if not consent_granted:
            raise PermissionError(
                "Explicit biometric consent (GDPR Art. 9(2)(a)) is required prior to enrollment."
            )

        seed = derive_user_seed(user_id, client_secret, self._server_pepper, salt_version)
        iom = compute_urp_iom(embedding, seed, self.num_tables, self.window_size)
        nonce = os.urandom(12)
        aad = f"{user_id}:v{salt_version}".encode()
        ciphertext = self._aesgcm.encrypt(nonce, iom.tobytes(), aad)
        blob = nonce + ciphertext

        enrolled_at = datetime.now(UTC).isoformat()
        policy_hash = hashlib.sha256(
            f"{self.vault_mode}:{self.num_tables}:{self.window_size}".encode()
        ).hexdigest()[:16]

        self._conn.execute(
            """
            INSERT INTO enrolled_templates (
                user_id, salt_version, iom_indices_enc, enrolled_at_utc, policy_hash
            )
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                salt_version = excluded.salt_version,
                iom_indices_enc = excluded.iom_indices_enc,
                enrolled_at_utc = excluded.enrolled_at_utc,
                policy_hash = excluded.policy_hash
            """,
            (user_id, salt_version, blob, enrolled_at, policy_hash),
        )
        self._conn.commit()
        return EnrolledTemplate(
            user_id=user_id,
            salt_version=salt_version,
            enrolled_at_utc=enrolled_at,
            policy_hash=policy_hash,
        )

    def has_user(self, user_id: str) -> bool:
        """Return whether an encrypted biometric template exists for ``user_id``."""
        row = self._conn.execute(
            "SELECT 1 FROM enrolled_templates WHERE user_id = ? LIMIT 1",
            (user_id,),
        ).fetchone()
        return row is not None

    def verify(
        self,
        user_id: str,
        probe_embedding: np.ndarray,
        client_secret: str,
    ) -> tuple[bool, float]:
        row = self._conn.execute(
            "SELECT salt_version, iom_indices_enc FROM enrolled_templates WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if row is None:
            return False, 0.0

        salt_version = int(row[0])
        blob = bytes(row[1])
        if len(blob) < 28:
            return False, 0.0

        nonce, ciphertext = blob[:12], blob[12:]
        aad = f"{user_id}:v{salt_version}".encode()
        try:
            raw_indices = self._aesgcm.decrypt(nonce, ciphertext, aad)
        except Exception:
            return False, 0.0

        enrolled_iom = np.frombuffer(raw_indices, dtype=np.uint8)
        seed = derive_user_seed(user_id, client_secret, self._server_pepper, salt_version)
        probe_iom = compute_urp_iom(probe_embedding, seed, self.num_tables, self.window_size)
        sim = iom_similarity(enrolled_iom, probe_iom)
        return sim >= self.match_threshold, round(sim, 4)

    def rotate_user_salt(
        self,
        user_id: str,
        live_embedding: np.ndarray,
        old_client_secret: str,
        new_client_secret: str,
    ) -> EnrolledTemplate:
        """Opportunistically upgrade an authenticated user's template to salt_version + 1."""
        matched, _ = self.verify(user_id, live_embedding, old_client_secret)
        if not matched:
            raise PermissionError(
                "Cannot rotate biometric salt without valid prior authentication."
            )
        row = self._conn.execute(
            "SELECT salt_version FROM enrolled_templates WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        next_version = (int(row[0]) + 1) if row is not None else 2
        return self.enroll(
            user_id=user_id,
            embedding=live_embedding,
            client_secret=new_client_secret,
            consent_granted=True,
            salt_version=next_version,
        )

    def delete_user(self, user_id: str) -> bool:
        cur = self._conn.execute("DELETE FROM enrolled_templates WHERE user_id = ?", (user_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def close(self) -> None:
        self._conn.close()

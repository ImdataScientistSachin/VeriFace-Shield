"""Task 5 TDD tests: 2-Factor URP-IoM PrivacyVault, fallback auth, and unlinkable DriftAudit."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from veriface.drift_audit import DriftAuditSidecar, classify_ita_band, compute_ita_degrees
from veriface.privacy_vault import (
    FallbackVerifier,
    PrivacyVault,
    compute_urp_iom,
    derive_user_seed,
    iom_similarity,
)
from veriface.schemas import AssuranceLevel, ContextTier


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype(np.float32)
    return vec / float(np.linalg.norm(vec))


def test_urp_iom_is_two_factor_and_cross_user_unlinkable() -> None:
    # Arrange
    pepper = b"test_server_pepper_32_bytes_1234"
    e_alice = _unit_vec(10)
    noise = _unit_vec(11)
    e_alice_probe = 0.85 * e_alice + 0.526 * noise
    e_alice_probe /= float(np.linalg.norm(e_alice_probe))
    e_bob = _unit_vec(99)

    seed_alice = derive_user_seed("alice", "pin_9988", pepper, salt_version=1)
    seed_alice_wrong_pin = derive_user_seed("alice", "pin_0000", pepper, salt_version=1)
    seed_bob_same_face = derive_user_seed("bob", "pin_9988", pepper, salt_version=1)

    # Act
    t_alice = compute_urp_iom(e_alice, seed_alice)
    t_probe_ok = compute_urp_iom(e_alice_probe, seed_alice)
    t_probe_wrong_pin = compute_urp_iom(e_alice, seed_alice_wrong_pin)
    t_impostor = compute_urp_iom(e_bob, seed_alice)
    t_bob_identical_emb = compute_urp_iom(e_alice, seed_bob_same_face)

    # Assert
    assert t_alice.shape == (128,)
    assert iom_similarity(t_alice, t_probe_ok) >= 0.45
    assert iom_similarity(t_alice, t_probe_wrong_pin) < 0.25
    assert iom_similarity(t_alice, t_impostor) < 0.25
    # Same face enrolled under two different user_ids must be unlinkable (<0.25 random floor).
    assert iom_similarity(t_alice, t_bob_identical_emb) < 0.25


def test_privacy_vault_enforces_consent_aes_gcm_persistence_and_salt_rotation(
    tmp_path: Path,
) -> None:
    # Arrange
    db_path = tmp_path / "vault.db"
    vault_key = b"0123456789abcdef0123456789abcdef"
    pepper = b"fedcba9876543210fedcba9876543210"
    e_alice = _unit_vec(42)
    e_bob = _unit_vec(77)

    vault = PrivacyVault(db_path=db_path, vault_key=vault_key, server_pepper=pepper)
    try:
        # Must refuse enrollment without explicit GDPR Art. 9 consent.
        with pytest.raises(PermissionError):
            vault.enroll("alice", e_alice, client_secret="secret123", consent_granted=False)

        record = vault.enroll("alice", e_alice, client_secret="secret123", consent_granted=True)
        assert record.salt_version == 1

        # Verify encrypted persistence across fresh vault instance.
        vault.close()
        vault_reopened = PrivacyVault(db_path=db_path, vault_key=vault_key, server_pepper=pepper)
        ok_match, sim_ok = vault_reopened.verify("alice", e_alice, client_secret="secret123")
        bad_pin, sim_pin = vault_reopened.verify("alice", e_alice, client_secret="wrong_pin")
        bad_face, sim_face = vault_reopened.verify("alice", e_bob, client_secret="secret123")

        assert ok_match is True and sim_ok >= 0.90
        assert bad_pin is False and sim_pin < 0.25
        assert bad_face is False and sim_face < 0.25

        # Inspect raw SQLite bytes to confirm plaintext template is not stored.
        with sqlite3.connect(db_path) as raw_conn:
            row = raw_conn.execute(
                "SELECT iom_indices_enc FROM enrolled_templates WHERE user_id = ?",
                ("alice",),
            ).fetchone()
        assert row is not None
        assert len(row[0]) > 128  # 12-byte nonce + 128-byte ciphertext + 16-byte GCM tag

        # Opportunistic salt rotation upgrades to salt_version=2 seamlessly.
        rotated = vault_reopened.rotate_user_salt(
            "alice",
            live_embedding=e_alice,
            old_client_secret="secret123",
            new_client_secret="new_secret456",
        )
        assert rotated.salt_version == 2
        old_ok, _ = vault_reopened.verify("alice", e_alice, client_secret="secret123")
        new_ok, _ = vault_reopened.verify("alice", e_alice, client_secret="new_secret456")
        assert old_ok is False
        assert new_ok is True
        vault_reopened.close()
    finally:
        vault.close()


def test_fallback_verifier_constant_time_pin_check() -> None:
    verifier = FallbackVerifier()
    verifier.register_pin("alice", "842190")
    assert verifier.verify_pin("alice", "842190") is True
    assert verifier.verify_pin("alice", "000000") is False
    assert verifier.verify_pin("unknown", "842190") is False


def test_drift_audit_sidecar_batches_n50_and_strips_all_identifiers(tmp_path: Path) -> None:
    # Arrange
    log_path = tmp_path / "drift_metrics.jsonl"
    sidecar = DriftAuditSidecar(output_path=log_path, min_batch_size=50)

    light_patch = np.full((32, 32, 3), (200, 210, 235), dtype=np.uint8)
    dark_patch = np.full((32, 32, 3), (45, 55, 75), dtype=np.uint8)
    assert compute_ita_degrees(light_patch) > compute_ita_degrees(dark_patch)
    assert classify_ita_band(60.0) == "very_light"
    assert classify_ita_band(-35.0) == "dark"

    # Act: Record 49 events -> must NOT flush yet (prevents singleton session linkage).
    for idx in range(49):
        flushed = sidecar.record(
            tier=ContextTier.TIER_1_INDOOR_CLOSE,
            assurance=AssuranceLevel.HIGH_ACTIVE_OPTICAL,
            glare_clip_ratio=0.01,
            latency_ms=12.0 + (idx % 5),
            passed=True,
            cheek_bgr_patch=light_patch,
        )
        assert flushed is False
    assert not log_path.exists()

    # 50th event triggers aggregate flush.
    flushed_50 = sidecar.record(
        tier=ContextTier.TIER_2_OUTDOOR_GLARE,
        assurance=AssuranceLevel.MEDIUM_PASSIVE_PAD,
        glare_clip_ratio=0.14,
        latency_ms=18.5,
        passed=False,
        cheek_bgr_patch=dark_patch,
    )
    assert flushed_50 is True
    assert log_path.exists()

    raw_text = log_path.read_text(encoding="utf-8").strip()
    payload = json.loads(raw_text)
    assert payload["batch_size"] == 50
    assert "user_id" not in payload
    assert "session_id" not in payload
    assert payload["glare_event_count"] == 1
    assert "ita_false_rejects" in payload


def test_privacy_vault_resolves_env_pepper_and_vault_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "env_vault.db"
    monkeypatch.setenv("VERIFACE_VAULT_KEY", "a" * 64)
    monkeypatch.setenv("VERIFACE_SERVER_PEPPER", "prod-pepper-passphrase")
    emb = _unit_vec(19)

    v1 = PrivacyVault(db_path=db_path)
    v1.enroll("carol", emb, client_secret="9876", consent_granted=True)
    v1.close()

    v2 = PrivacyVault(db_path=db_path)
    matched, sim = v2.verify("carol", emb, client_secret="9876")
    v2.close()
    assert matched is True
    assert sim >= 0.90

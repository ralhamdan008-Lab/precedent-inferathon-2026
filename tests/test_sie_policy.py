from __future__ import annotations

import pytest

from sie.policy import assert_data_policy


def test_self_hosted_public_runtime_accepts_explicit_local_endpoint_without_credit_or_key(monkeypatch):
    from sie.policy import validate_inferathon_public_runtime

    monkeypatch.setenv("SIE_DEPLOYMENT_MODE", "self_hosted")
    monkeypatch.setenv("PRECEDENT_DATA_CLASSIFICATION", "public")
    monkeypatch.setenv("SIE_CONFIRM_SELF_HOSTED_LOCAL", "YES")
    monkeypatch.setenv("SIE_BASE_URL", "http://127.0.0.1:8080")
    monkeypatch.setenv("SIE_CHAT_BASE_URL", "http://127.0.0.1:8081")
    monkeypatch.setenv("SIE_TOOL_MODEL", "Qwen/Qwen3-0.6B")
    monkeypatch.delenv("SIE_CONFIRM_FREE_CREDITS", raising=False)
    monkeypatch.delenv("SIE_CONFIRM_GENERATION_FREE_CREDITS", raising=False)
    monkeypatch.delenv("SIE_API_KEY", raising=False)

    assert validate_inferathon_public_runtime(require_generation=True) == "self_hosted"


def test_self_hosted_public_runtime_requires_explicit_confirmation(monkeypatch):
    from sie.policy import validate_inferathon_public_runtime

    monkeypatch.setenv("SIE_DEPLOYMENT_MODE", "self_hosted")
    monkeypatch.setenv("PRECEDENT_DATA_CLASSIFICATION", "public")
    monkeypatch.setenv("SIE_BASE_URL", "http://localhost:8080")
    monkeypatch.setenv("SIE_TOOL_MODEL", "Qwen/Qwen3-0.6B")
    monkeypatch.delenv("SIE_CONFIRM_SELF_HOSTED_LOCAL", raising=False)

    with pytest.raises(RuntimeError, match="SIE_CONFIRM_SELF_HOSTED_LOCAL"):
        validate_inferathon_public_runtime(require_generation=True)


def test_self_hosted_public_runtime_rejects_non_loopback_endpoint(monkeypatch):
    from sie.policy import validate_inferathon_public_runtime

    monkeypatch.setenv("SIE_DEPLOYMENT_MODE", "self_hosted")
    monkeypatch.setenv("PRECEDENT_DATA_CLASSIFICATION", "public")
    monkeypatch.setenv("SIE_CONFIRM_SELF_HOSTED_LOCAL", "YES")
    monkeypatch.setenv("SIE_BASE_URL", "https://api.superlinked.com")
    monkeypatch.setenv("SIE_TOOL_MODEL", "Qwen/Qwen3-0.6B")

    with pytest.raises(PermissionError, match="explicit local SIE_BASE_URL"):
        validate_inferathon_public_runtime(require_generation=True)


def test_self_hosted_public_runtime_rejects_serverless_relay_model(monkeypatch):
    from sie.policy import validate_inferathon_public_runtime

    monkeypatch.setenv("SIE_DEPLOYMENT_MODE", "self_hosted")
    monkeypatch.setenv("PRECEDENT_DATA_CLASSIFICATION", "public")
    monkeypatch.setenv("SIE_CONFIRM_SELF_HOSTED_LOCAL", "YES")
    monkeypatch.setenv("SIE_BASE_URL", "http://localhost:8080")
    monkeypatch.setenv("SIE_TOOL_MODEL", "zai-org/GLM-5.3-Flash:relay")

    with pytest.raises(ValueError, match=":relay models"):
        validate_inferathon_public_runtime(require_generation=True)


def test_self_hosted_retrieval_ablation_does_not_require_generation_model(monkeypatch):
    from sie.policy import validate_inferathon_public_runtime

    monkeypatch.setenv("SIE_DEPLOYMENT_MODE", "self_hosted")
    monkeypatch.setenv("PRECEDENT_DATA_CLASSIFICATION", "public")
    monkeypatch.setenv("SIE_CONFIRM_SELF_HOSTED_LOCAL", "YES")
    monkeypatch.setenv("SIE_BASE_URL", "http://localhost:8080")
    monkeypatch.delenv("SIE_TOOL_MODEL", raising=False)

    assert validate_inferathon_public_runtime(require_generation=False) == "self_hosted"


def test_serverless_rejects_confidential_data_even_when_credits_exist(monkeypatch):
    monkeypatch.setenv("SIE_DEPLOYMENT_MODE", "serverless")
    monkeypatch.setenv("SIE_CONFIRM_FREE_CREDITS", "YES")
    monkeypatch.setenv("PRECEDENT_CONFIRM_SERVERLESS_SYNTHETIC_DATA", "YES")
    with pytest.raises(PermissionError, match="restricted to explicitly synthetic or public"):
        assert_data_policy(classification="confidential")


def test_serverless_requires_free_credit_and_synthetic_data_confirmations(monkeypatch):
    monkeypatch.setenv("SIE_DEPLOYMENT_MODE", "serverless")
    monkeypatch.setenv("PRECEDENT_CONFIRM_SERVERLESS_SYNTHETIC_DATA", "YES")
    monkeypatch.delenv("SIE_CONFIRM_FREE_CREDITS", raising=False)
    with pytest.raises(RuntimeError, match="free SIE credits"):
        assert_data_policy(classification="synthetic")


def test_self_hosted_confidential_processing_requires_owner_approval(monkeypatch):
    monkeypatch.setenv("SIE_DEPLOYMENT_MODE", "self_hosted")
    monkeypatch.setenv("SIE_CONFIRM_SELF_HOSTED_LOCAL", "YES")
    monkeypatch.delenv("PRECEDENT_APPROVE_CONFIDENTIAL_SELF_HOSTED", raising=False)
    with pytest.raises(PermissionError, match="owner approval"):
        assert_data_policy(classification="confidential")
    monkeypatch.setenv("PRECEDENT_APPROVE_CONFIDENTIAL_SELF_HOSTED", "YES")
    assert_data_policy(classification="confidential")


def test_self_hosted_synthetic_workload_needs_no_serverless_credit_confirmation(monkeypatch):
    monkeypatch.setenv("SIE_DEPLOYMENT_MODE", "self_hosted")
    monkeypatch.setenv("SIE_CONFIRM_SELF_HOSTED_LOCAL", "YES")
    monkeypatch.delenv("SIE_CONFIRM_FREE_CREDITS", raising=False)
    assert_data_policy(classification="synthetic")



def test_serverless_public_data_requires_its_own_explicit_confirmation(monkeypatch):
    monkeypatch.setenv("SIE_DEPLOYMENT_MODE", "serverless")
    monkeypatch.setenv("SIE_CONFIRM_FREE_CREDITS", "YES")
    monkeypatch.delenv("PRECEDENT_CONFIRM_SERVERLESS_PUBLIC_DATA", raising=False)
    with pytest.raises(PermissionError, match="public-only data handling"):
        assert_data_policy(classification="public")
    monkeypatch.setenv("PRECEDENT_CONFIRM_SERVERLESS_PUBLIC_DATA", "YES")
    assert_data_policy(classification="public")


def test_serverless_never_accepts_confidential_data_even_with_public_gate(monkeypatch):
    monkeypatch.setenv("SIE_DEPLOYMENT_MODE", "serverless")
    monkeypatch.setenv("SIE_CONFIRM_FREE_CREDITS", "YES")
    monkeypatch.setenv("PRECEDENT_CONFIRM_SERVERLESS_PUBLIC_DATA", "YES")
    with pytest.raises(PermissionError, match="confidential source code"):
        assert_data_policy(classification="confidential")

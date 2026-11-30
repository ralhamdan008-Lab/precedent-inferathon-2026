from __future__ import annotations

import pytest

from sie.client import SIEInferenceClient


class FakeDenseArray:
    """Minimal ndarray-like iterable, deliberately not a list or tuple."""

    def __init__(self, values):
        self._values = values

    def __iter__(self):
        return iter(self._values)


class FakeSIE:
    def __init__(self, *, encoded=None, extracted=None):
        self.encoded = encoded
        self.extracted = extracted

    def encode(self, *args, **kwargs):
        return self.encoded

    def extract(self, *args, **kwargs):
        return self.extracted


def allow_serverless(monkeypatch):
    monkeypatch.setenv("PRECEDENT_DATA_CLASSIFICATION", "synthetic")
    monkeypatch.setenv("PRECEDENT_CONFIRM_SERVERLESS_SYNTHETIC_DATA", "YES")
    monkeypatch.setenv("SIE_CONFIRM_FREE_CREDITS", "YES")


def test_encode_batch_accepts_ndarray_like_sdk_vector(monkeypatch):
    allow_serverless(monkeypatch)
    vector = FakeDenseArray([0.1, 0.2, 0.3])
    client = SIEInferenceClient(client=FakeSIE(encoded=[{"dense": vector}]))
    assert client.encode_batch(["synthetic text"]) == [[0.1, 0.2, 0.3]]


def test_encode_batch_rejects_non_finite_values(monkeypatch):
    allow_serverless(monkeypatch)
    client = SIEInferenceClient(client=FakeSIE(encoded=[{"dense": FakeDenseArray([0.1, float("nan")])}]))
    with pytest.raises(RuntimeError, match="non-finite"):
        client.encode_batch(["synthetic text"])


def test_extract_batch_fails_closed_on_item_error(monkeypatch):
    allow_serverless(monkeypatch)
    client = SIEInferenceClient(client=FakeSIE(extracted=[{"error": {"message": "model unavailable"}}]))
    with pytest.raises(RuntimeError, match="extract failed"):
        client.extract_batch(["synthetic text"], labels=["condition"])


def test_extract_batch_returns_entity_rows(monkeypatch):
    allow_serverless(monkeypatch)
    entities = [{"label": "condition", "text": "max 3 attempts"}]
    client = SIEInferenceClient(client=FakeSIE(extracted=[{"entities": entities}]))
    assert client.extract_batch(["synthetic text"], labels=["condition"]) == [entities]


def test_self_hosted_sdk_client_forbids_remote_fallback(monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setenv("SIE_DEPLOYMENT_MODE", "self_hosted")
    monkeypatch.setenv("PRECEDENT_DATA_CLASSIFICATION", "confidential")
    monkeypatch.setenv("PRECEDENT_APPROVE_CONFIDENTIAL_SELF_HOSTED", "YES")
    monkeypatch.setenv("SIE_API_KEY", "FAKE-KEY-FOR-TEST-ONLY")
    monkeypatch.setenv("SIE_BASE_URL", "http://localhost:8080")
    captured = {}

    class Client:
        def __init__(self, base_url, **kwargs):
            captured["base_url"] = base_url
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "sie_sdk", SimpleNamespace(SIEClient=Client))
    SIEInferenceClient()
    assert captured["remote"] == "forbid"
    assert captured["api_key"] == ""


def test_sie_client_rejects_change_classification_mismatch(monkeypatch):
    allow_serverless(monkeypatch)
    client = SIEInferenceClient(client=FakeSIE(encoded=[]), data_classification="synthetic")
    with pytest.raises(PermissionError, match="does not match the ChangeSet"):
        client.assert_data_policy(classification="confidential")


def test_sie_client_accepts_only_explicitly_confirmed_public_classification(monkeypatch):
    monkeypatch.setenv("SIE_DEPLOYMENT_MODE", "serverless")
    monkeypatch.setenv("PRECEDENT_DATA_CLASSIFICATION", "public")
    monkeypatch.setenv("PRECEDENT_CONFIRM_SERVERLESS_PUBLIC_DATA", "YES")
    monkeypatch.setenv("SIE_CONFIRM_FREE_CREDITS", "YES")
    client = SIEInferenceClient(client=FakeSIE(encoded=[]), data_classification="public")
    client.assert_data_policy(classification="public")
    with pytest.raises(PermissionError, match="does not match the ChangeSet"):
        client.assert_data_policy(classification="synthetic")

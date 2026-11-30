from __future__ import annotations

import math
import os
from typing import Any, Sequence

from sie.policy import assert_data_policy, deployment_mode


class SIEInferenceClient:
    """Small, configuration-driven wrapper around the verified SIE SDK surface."""

    def __init__(self, client: Any | None = None, *, data_classification: str | None = None) -> None:
        self.base_url = os.getenv("SIE_BASE_URL", "https://api.superlinked.com").rstrip("/")
        self.deployment_mode = deployment_mode()
        self.data_classification = (data_classification or os.getenv("PRECEDENT_DATA_CLASSIFICATION", "confidential")).strip().lower()
        self.api_key = None if self.deployment_mode == "self_hosted" else (os.getenv("SIE_API_KEY", "").strip() or None)
        self.timeout_s = float(os.getenv("SIE_TIMEOUT_S", "120"))
        self.provision_timeout_s = float(os.getenv("SIE_PROVISION_TIMEOUT_S", "900"))
        if self.timeout_s <= 0 or self.provision_timeout_s <= 0:
            raise ValueError("SIE timeouts must be positive")
        self.encode_model = os.getenv("SIE_ENCODE_MODEL", "BAAI/bge-m3")
        self.score_model = os.getenv("SIE_SCORE_MODEL", "Qwen/Qwen3-Reranker-0.6B")
        self.extract_model = os.getenv("SIE_EXTRACT_MODEL", "urchade/gliner_multi-v2.1")
        self.generate_model = os.getenv("SIE_GENERATE_MODEL", "").strip() or None
        if client is None:
            from sie_sdk import SIEClient
            # An explicit empty key opts out of SIE_API_KEY environment fallback in the SDK.
            client_options = {"api_key": "" if self.deployment_mode == "self_hosted" else self.api_key, "timeout_s": self.timeout_s}
            if self.deployment_mode == "self_hosted":
                # Fail closed: self-hosted inference must not spill to SIE Relay/upstreams.
                client_options["remote"] = "forbid"
            client = SIEClient(self.base_url, **client_options)
        self._client = client

    def encode_batch(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        self._assert_data_policy()
        items = [{"id": f"precedent-encode-{index}", "text": text} for index, text in enumerate(texts)]
        result = self._client.encode(
            self.encode_model, items, is_query=is_query,
            provision_timeout_s=self.provision_timeout_s,
        )
        results = result if isinstance(result, list) else [result]
        vectors: list[list[float]] = []
        for entry in results:
            dense = entry.get("dense") if isinstance(entry, dict) else None
            if dense is None:
                raise RuntimeError("SIE encode returned no dense vector")
            # The official SDK returns numpy.ndarray, not only Python lists/tuples.
            # Convert by iteration without forcing numpy as an application dependency.
            try:
                vector = [float(value) for value in dense]
            except (TypeError, ValueError) as exc:
                raise RuntimeError("SIE encode returned a malformed dense vector") from exc
            if not vector:
                raise RuntimeError("SIE encode returned an empty dense vector")
            if not all(math.isfinite(value) for value in vector):
                raise RuntimeError("SIE encode returned non-finite vector values")
            vectors.append(vector)
        return vectors

    def extract_batch(self, texts: Sequence[str], *, labels: list[str]) -> list[list[dict]]:
        if not texts:
            return []
        self._assert_data_policy()
        items = [{"id": f"precedent-extract-{index}", "text": text} for index, text in enumerate(texts)]
        result = self._client.extract(
            self.extract_model, items, labels=labels,
            provision_timeout_s=self.provision_timeout_s,
        )
        results = result if isinstance(result, list) else [result]
        extracted: list[list[dict]] = []
        for index, entry in enumerate(results):
            if not isinstance(entry, dict):
                raise RuntimeError(f"SIE extract returned a malformed result at index {index}")
            if entry.get("error"):
                raise RuntimeError(f"SIE extract failed for item {index}: {entry['error']}")
            entities = entry.get("entities", [])
            if not isinstance(entities, list) or any(not isinstance(item, dict) for item in entities):
                raise RuntimeError(f"SIE extract returned malformed entities at index {index}")
            extracted.append(entities)
        return extracted

    def rerank(self, query: str, items: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
        if not items:
            return []
        self._assert_data_policy()
        result = self._client.score(
            self.score_model, query={"text": query}, items=list(items),
            provision_timeout_s=self.provision_timeout_s,
        )
        scores = result.get("scores", []) if isinstance(result, dict) else []
        return list(scores)

    def generate(self, prompt: str, *, max_new_tokens: int = 512, temperature: float = 0.0) -> str:
        if not self.generate_model:
            raise RuntimeError("SIE_GENERATE_MODEL is not configured; generation model is not production-locked")
        self._assert_data_policy()
        if self.deployment_mode == "serverless" and os.getenv("SIE_CONFIRM_GENERATION_FREE_CREDITS", "").strip().upper() != "YES":
            raise RuntimeError("generation cost gate: verify free SIE credits and no paid billing before enabling generation")
        result = self._client.generate(
            self.generate_model, prompt, max_new_tokens=max_new_tokens,
            temperature=temperature, provision_timeout_s=self.provision_timeout_s,
        )
        text = result.get("text") if isinstance(result, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("SIE generate returned no text")
        return text.strip()

    def assert_data_policy(self, *, classification: str | None = None) -> None:
        selected = (classification or self.data_classification).strip().lower()
        if selected != self.data_classification:
            raise PermissionError(
                "SIE client data classification does not match the ChangeSet; create a separately configured client"
            )
        assert_data_policy(classification=selected, require_free_credits=True)

    def _assert_data_policy(self) -> None:
        self.assert_data_policy()

    def close(self) -> None:
        self._client.close()

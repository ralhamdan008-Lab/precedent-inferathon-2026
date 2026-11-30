from __future__ import annotations

import os
from urllib.parse import urlsplit


SERVERLESS_MODE = "serverless"
SELF_HOSTED_MODE = "self_hosted"


def deployment_mode() -> str:
    mode = os.getenv("SIE_DEPLOYMENT_MODE", SERVERLESS_MODE).strip().lower()
    if mode not in {SERVERLESS_MODE, SELF_HOSTED_MODE}:
        raise ValueError("SIE_DEPLOYMENT_MODE must be serverless or self_hosted")
    return mode


def assert_data_policy(*, classification: str | None = None, require_free_credits: bool = True) -> None:
    """Enforce PRECEDENT's data-handling and no-paid-use rules."""
    data_class = (classification or os.getenv("PRECEDENT_DATA_CLASSIFICATION", "confidential")).strip().lower()
    if data_class not in {"synthetic", "public", "confidential"}:
        raise ValueError("PRECEDENT data classification must be synthetic, public, or confidential")

    mode = deployment_mode()
    if mode == SERVERLESS_MODE:
        if data_class == "confidential":
            raise PermissionError(
                "SIE Serverless is restricted to explicitly synthetic or public data; "
                "confidential source code and documents must not be sent"
            )
        if data_class == "synthetic":
            confirmation = os.getenv("PRECEDENT_CONFIRM_SERVERLESS_SYNTHETIC_DATA", "").strip().upper()
            if confirmation != "YES":
                raise PermissionError("explicitly confirm synthetic-only data handling before SIE Serverless use")
        elif data_class == "public":
            confirmation = os.getenv("PRECEDENT_CONFIRM_SERVERLESS_PUBLIC_DATA", "").strip().upper()
            if confirmation != "YES":
                raise PermissionError("explicitly confirm public-only data handling before SIE Serverless use")
        if require_free_credits and os.getenv("SIE_CONFIRM_FREE_CREDITS", "").strip().upper() != "YES":
            raise RuntimeError("verify remaining free SIE credits and no paid billing before SIE Serverless use")
        return

    if os.getenv("SIE_CONFIRM_SELF_HOSTED_LOCAL", "").strip().upper() != "YES":
        raise RuntimeError("explicitly confirm local inference and model downloads with SIE_CONFIRM_SELF_HOSTED_LOCAL=YES")

    if data_class == "confidential" and os.getenv("PRECEDENT_APPROVE_CONFIDENTIAL_SELF_HOSTED", "").strip().upper() != "YES":
        raise PermissionError(
            "confidential processing requires owner approval after the self-hosted SIE boundary is reviewed"
        )


def validate_inferathon_public_runtime(*, require_generation: bool) -> str:
    """Validate the public-only Infer-a-thon path for Serverless or loopback SIE Local."""
    if os.getenv("PRECEDENT_DATA_CLASSIFICATION", "").strip().lower() != "public":
        raise PermissionError("the Infer-a-thon public-history path accepts public data only")

    mode = deployment_mode()
    if mode == SERVERLESS_MODE:
        if os.getenv("PRECEDENT_CONFIRM_SERVERLESS_PUBLIC_DATA", "").strip().upper() != "YES":
            raise PermissionError("explicit public-data consent is required before SIE Serverless use")
        if os.getenv("SIE_CONFIRM_FREE_CREDITS", "").strip().upper() != "YES":
            raise RuntimeError("verify sufficient free SIE credits and disabled paid billing before this run")
        if require_generation:
            if os.getenv("SIE_CONFIRM_GENERATION_FREE_CREDITS", "").strip().upper() != "YES":
                raise RuntimeError("verify free generation credits and disabled paid billing before tool-calling")
            if not os.getenv("SIE_API_KEY", "").strip():
                raise RuntimeError("SIE_API_KEY is required for SIE Serverless")
        return mode

    if os.getenv("SIE_CONFIRM_SELF_HOSTED_LOCAL", "").strip().upper() != "YES":
        raise RuntimeError("confirm local SIE compute and model downloads with SIE_CONFIRM_SELF_HOSTED_LOCAL=YES")

    base_url = os.getenv("SIE_BASE_URL", "").strip()
    parsed = urlsplit(base_url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise PermissionError("self-hosted public-agent traffic must target an explicit local SIE_BASE_URL")

    if require_generation:
        chat_base_url = os.getenv("SIE_CHAT_BASE_URL", "").strip() or base_url
        chat_parsed = urlsplit(chat_base_url)
        if (
            chat_parsed.scheme != "http"
            or chat_parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or chat_parsed.username is not None
            or chat_parsed.password is not None
            or chat_parsed.path not in {"", "/"}
            or chat_parsed.query
            or chat_parsed.fragment
        ):
            raise PermissionError("self-hosted chat traffic must target a local SIE_CHAT_BASE_URL")
        model = os.getenv("SIE_TOOL_MODEL", "").strip()
        if not model:
            raise RuntimeError("set SIE_TOOL_MODEL to a model served by the local SIE instance")
        if model.endswith(":relay"):
            raise ValueError("SIE :relay models are not accepted in self-hosted mode")
    return mode

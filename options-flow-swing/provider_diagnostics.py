"""Safe, structured diagnostics for market-data provider failures.

Only fixed category labels and summaries leave this module. Raw provider
messages are inspected for classification but are never returned or logged.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderFailureDiagnostic:
    """A safe diagnostic label for a failed market-data request."""

    category: str
    summary: str
    exception_type: str | None = None


_SUMMARIES = {
    "dns_network": "DNS, connection, or transport failure",
    "authentication": "provider authentication or cookie/crumb failure",
    "rate_limit": "provider rate limit or throttling",
    "empty_response": "provider returned an empty or unavailable data response",
    "invalid_data": "provider response was missing required fields or valid values",
    "stale_data": "provider data failed timestamp freshness checks",
    "provider_error": "unclassified provider error",
}


def diagnose_provider_failure(
    error: BaseException | str | None = None,
    *,
    reason: str | None = None,
) -> ProviderFailureDiagnostic:
    """Classify a provider failure without exposing its raw message.

    The raw text is used only for in-process matching. Callers should log the
    returned category, summary, and exception type, never the raw error.
    """
    exception_type = type(error).__name__ if isinstance(error, BaseException) else None

    try:
        error_text = str(error) if error is not None else ""
    except Exception:
        error_text = ""

    message = f"{exception_type or ''} {error_text} {reason or ''}".lower()

    # Check transport errors before cookie/crumb wording because Yahoo's
    # cookie/crumb fetch can itself fail due to DNS or connectivity.
    network_markers = (
        "dnserror",
        "dns",
        "name resolution",
        "getaddrinfo",
        "failed to resolve",
        "temporary failure in name resolution",
        "connectionerror",
        "connection reset",
        "connection refused",
        "connection aborted",
        "timed out",
        "timeout",
        "ssl error",
        "sslerror",
        "socket",
        "network is unreachable",
        "remote end closed",
    )
    rate_limit_markers = (
        "429",
        "too many requests",
        "rate limit",
        "rate-limit",
        "throttl",
    )
    authentication_markers = (
        "401",
        "403",
        "unauthorized",
        "forbidden",
        "authentication",
        "invalid crumb",
        "crumb",
        "cookie",
        "login required",
        "not authorized",
    )
    stale_markers = (
        "stale",
        "future-dated",
        "future timestamp",
        "unexpectedly in the future",
        "hours old",
        "freshness check",
    )
    invalid_markers = (
        "missing required",
        "missing close",
        "did not contain close",
        "without its own source timestamp",
        "invalid price",
        "invalid timestamp",
        "no valid close",
        "no valid closing",
        "schema",
        "malformed",
    )
    empty_markers = (
        "empty",
        "no data",
        "no price data found",
        "possibly delisted",
        "no rows",
        "no response",
        "no contracts returned",
    )

    if any(marker in message for marker in network_markers):
        category = "dns_network"
    elif any(marker in message for marker in rate_limit_markers):
        category = "rate_limit"
    elif any(marker in message for marker in authentication_markers):
        category = "authentication"
    elif any(marker in message for marker in stale_markers):
        category = "stale_data"
    elif any(marker in message for marker in invalid_markers):
        category = "invalid_data"
    elif any(marker in message for marker in empty_markers):
        category = "empty_response"
    else:
        category = "provider_error"

    return ProviderFailureDiagnostic(
        category=category,
        summary=_SUMMARIES[category],
        exception_type=exception_type,
    )

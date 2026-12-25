from __future__ import annotations

import logging
from typing import Any, Callable
from urllib.parse import urlparse

from ddgs import DDGS
from config import SOURCE_ALLOWLIST

logger = logging.getLogger(__name__)

SEARCH_DOMAIN_TIERS: tuple[tuple[str, tuple[str, ...]], ...] = tuple(SOURCE_ALLOWLIST.items())


def _is_allowed_domain(url: str, allowed_domains: tuple[str, ...]) -> bool:
    """Reject lookalike hosts such as ncbi.nlm.nih.gov.attacker.example."""
    try:
        host = (urlparse(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return False

    return any(
        host == domain or host.endswith("." + domain)
        for domain in allowed_domains
    )


def duckduckgo_medical_fallback(
    query: str,
    max_results: int = 5,
    timeout_seconds: int = 10,
) -> list[dict[str, str]]:
    """Find possible medical sources on the configured allowlist.

    NCBI domains are searched first. Only if no valid NCBI result is
    returned does the function broaden to configured health authorities.
    Search snippets are discovery hints, never sufficient medical evidence.
    """
    if not isinstance(query, str) or not query.strip():
        return []
    if max_results < 1 or timeout_seconds < 1:
        raise ValueError("max_results and timeout_seconds must be positive")

    client = DDGS(timeout=timeout_seconds)
    for tier_name, domains in SEARCH_DOMAIN_TIERS:
        try:
            site_filter = " OR ".join(f"site:{domain}" for domain in domains)
            search_query = f"{query.strip()} ({site_filter})"
            hits = client.text(
                search_query,
                region="in-en",
                safesearch="moderate",
                max_results=max_results,
                backend="duckduckgo",
            )

            validated: list[dict[str, str]] = []
            for hit in hits or []:
                url = str(hit.get("href") or hit.get("url") or "").strip()
                if not url or not _is_allowed_domain(url, domains):
                    continue

                validated.append(
                    {
                        "title": str(hit.get("title", "")),
                        "url": url,
                        "snippet": str(hit.get("body", "")),
                        "discovery_provider": "DuckDuckGo",
                        "domain_tier": tier_name,
                    }
                )

            if validated:
                return validated
        except Exception as exc:
            if "no results found" in str(exc).casefold():
                logger.info("DuckDuckGo returned no results for %s tier", tier_name)
            else:
                logger.warning("DuckDuckGo %s tier failed: %s", tier_name, exc)

    return []


def retrieve_with_fallback(
    query: str,
    ncbi_search_fn: Callable[[str], list[dict[str, Any]]],
) -> dict[str, Any]:
    """Call the app's existing NCBI search function, then use DDG if needed.

    Replace/pass `ncbi_search_fn` with your project's existing NCBI
    function. It should return a list of normalized NCBI records. In a
    production system, add a clinical relevance/freshness check before
    treating a non-empty result list as a successful NCBI retrieval.
    """
    if not isinstance(query, str) or not query.strip():
        return {"provider": None, "results": [], "needs_source_validation": True}

    try:
        ncbi_results = ncbi_search_fn(query)
        if ncbi_results:
            return {
                "provider": "NCBI",
                "results": ncbi_results,
                "needs_source_validation": True,
            }
    except Exception:
        logger.exception("NCBI search failed; invoking DuckDuckGo fallback")

    fallback_results = duckduckgo_medical_fallback(query)
    return {
        "provider": "DuckDuckGo" if fallback_results else None,
        "results": fallback_results,
        "needs_source_validation": True,
    }

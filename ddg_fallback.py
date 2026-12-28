from __future__ import annotations

import logging
import re
from typing import Any, Callable
from urllib.parse import urlparse

from ddgs import DDGS
from ddgs.exceptions import DDGSException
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


_STOP = {"what", "is", "are", "how", "much", "many", "should", "do", "does", "can", "the", "a", "an", "of", "for",
         "and", "or", "in", "on", "to", "my", "me", "i", "give", "some", "tell", "about", "please"}


def _search_terms(query: str) -> str:
    """A full sentence plus several site: filters often returns nothing; 3 to 8 keywords work better."""
    words = [w for w in re.findall(r"[A-Za-z0-9]+", query.lower()) if w not in _STOP]
    return " ".join(words[:8]) or query.strip()


def _text_search(client: Any, search_query: str, max_results: int) -> list[dict]:
    """Try DuckDuckGo first, then ddgs' automatic engine choice. 'No results' is normal, not an error."""
    for backend in ("duckduckgo", "auto"):
        try:
            hits = client.text(
                search_query,
                region="wt-wt",
                safesearch="moderate",
                max_results=max_results,
                backend=backend,
            )
            if hits:
                return list(hits)
        except DDGSException as exc:
            logger.info("ddgs backend=%s returned nothing or failed: %s", backend, exc)
    return []


def duckduckgo_medical_fallback(
    query: str,
    max_results: int = 5,
    timeout_seconds: int = 6,
) -> list[dict[str, str]]:
    """Find possible medical sources on the configured allowlist.

    Domains are searched in tier order; the first tier with a validated hit wins.
    Search snippets are discovery hints, never sufficient medical evidence.
    """
    if not isinstance(query, str) or not query.strip():
        return []
    if max_results < 1 or timeout_seconds < 1:
        raise ValueError("max_results and timeout_seconds must be positive")

    try:
        client = DDGS(timeout=timeout_seconds)
        terms = _search_terms(query)

        for tier_name, domains in SEARCH_DOMAIN_TIERS:
            site_filter = " OR ".join(f"site:{domain}" for domain in domains)
            hits = _text_search(client, f"{terms} ({site_filter})", max_results)

            validated: list[dict[str, str]] = []
            for hit in hits:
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
    except Exception:
        logger.warning("DuckDuckGo medical fallback failed", exc_info=True)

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
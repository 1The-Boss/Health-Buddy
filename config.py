DEFAULT_COUNTRY = "India"

EMERGENCY_NUMBERS = {
    "India": {"emergency": "112", "ambulance": "108", "crisis": "Tele-MANAS 14416"},
    "United States": {"emergency": "911", "crisis": "988"},
    "United Kingdom": {"emergency": "999", "crisis": "Samaritans 116 123"},
}

RETRIEVAL_MAX_DISTANCE = 0.5
RETRIEVAL_TOP_K = 3
CONTEXT_MAX_CHARS = 12_000

SOURCE_ALLOWLIST = {
    "ncbi": ("ncbi.nlm.nih.gov", "pubmed.ncbi.nlm.nih.gov"),
    "health_authorities": (
        "who.int",
        "cdc.gov",
        "nhs.uk",
        "nice.org.uk",
        "mohfw.gov.in",
        "icmr.gov.in",
    ),
}

REVIEW_WINDOWS_DAYS = {
    "emergency_numbers": 365,
    "source_terms": 365,
}

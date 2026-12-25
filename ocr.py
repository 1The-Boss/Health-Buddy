import xml.etree.ElementTree as ET
import re
import requests
import time
import os
from dotenv import load_dotenv

load_dotenv()
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

#Flag abnormal values in python
def flag(test):
    num = r"(\d+(?:\.\d+)?)"
    value = str(test.get("value", "")).replace(",", "").strip()
    ref = str(test.get("reference_range", "")).replace(",", "").strip()
    if re.fullmatch(num, value):
        v = float(value)
        if m := re.fullmatch(rf"{num}\s*(?:-|–|to)\s*{num}", ref):
            low, high = float(m[1]), float(m[2])
            return "low" if v < low else "high" if v > high else "normal"
        if m := re.fullmatch(rf"(<=|>=|<|>|≤|≥)\s*{num}", ref):
            op, limit = m[1], float(m[2])
            ok = {"<": v < limit, ">": v > limit,
                  "<=": v <= limit, "≤": v <= limit,
                  ">=": v >= limit, "≥": v >= limit}[op]
            return "normal" if ok else ("high" if op[0] in "<≤" else "low")
    printed = str(test.get("printed_flag", "")).strip().lower()
    return {"h": "high", "high": "high", "l": "low", "low": "low"}.get(printed, "unknown")

#Retrieving important medical information 

def get(url, params):
    time.sleep(0.8)  # stays under both services' rate limits
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    return response

def medlineplus(term):
    """Patient-friendly summary. No API key needed."""
    r = get("https://wsearch.nlm.nih.gov/ws/query",
            {"db": "healthTopics", "term": term, "retmax": 2})
    sources = []
    for doc in ET.fromstring(r.content).iter("document"):
        fields = {c.get("name"): "".join(c.itertext()) for c in doc.findall("content")}
        clean = {k: re.sub(r"<[^>]+>", " ", v) for k, v in fields.items()}
        sources.append({"source": "MedlinePlus",
                        "title": clean.get("title", "").strip(),
                        "url": doc.get("url"),
                        "attribution": "MedlinePlus, U.S. National Library of Medicine",
                        "text": clean.get("FullSummary", "")[:1500]})
    return sources

def pubmed(term):
    """Research abstracts from NCBI, using a broad PubMed search."""
    auth = {"api_key": os.environ["NCBI_API_KEY"],
            "email": os.environ["NCBI_EMAIL"],
            "tool": "report_explainer"}
    ids = get(f"{EUTILS}/esearch.fcgi", {
        # PubMed's automatic term mapping searches titles and abstracts. Avoid
        # title-only and review-only filters, which exclude useful patient topics.
        "db": "pubmed", "term": term,
        "retmax": 5, "sort": "relevance", "retmode": "json", **auth,
    }).json()["esearchresult"]["idlist"]
    sources = []
    for pmid in ids:
        text = get(f"{EUTILS}/efetch.fcgi", {
            "db": "pubmed", "id": pmid,
            "rettype": "abstract", "retmode": "text", **auth,
        }).text
        sources.append({"source": "PubMed",
                        "title": f"PubMed record {pmid}",
                        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                        "attribution": "PubMed, U.S. National Library of Medicine",
                        "text": text[:1500]})
    return sources

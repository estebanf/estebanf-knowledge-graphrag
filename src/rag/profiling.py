import json
import re
from dataclasses import dataclass

import requests

from rag import prompts
from rag.config import settings
from rag.domains import PROFILE_DOMAIN_DESCRIPTIONS

_SAMPLE_CHARS = 3000


@dataclass(frozen=True)
class DocumentProfile:
    structure_type: str
    heading_consistency: str
    content_density: str
    primary_content_type: str
    avg_section_length: str
    has_tables: bool
    has_code_blocks: bool
    domain: str


_DEFAULT_PROFILE = DocumentProfile(
    structure_type="unstructured",
    heading_consistency="none",
    content_density="uniform",
    primary_content_type="prose",
    avg_section_length="medium",
    has_tables=False,
    has_code_blocks=False,
    domain="general",
)


def profile_document(markdown: str) -> DocumentProfile:
    """Call OpenRouter to classify document structure. Returns default profile on any error."""
    if not settings.OPENROUTER_API_KEY:
        return _DEFAULT_PROFILE

    sample = markdown[:_SAMPLE_CHARS]
    payload = {
        "model": settings.MODEL_DOC_PROFILING,
        "messages": [{"role": "user", "content": prompts.DOCUMENT_PROFILING + sample}],
        "temperature": 0,
        "max_tokens": 256,
    }

    try:
        resp = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=30,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"].strip()
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
        data = json.loads(content)
        domain = data.get("domain")
        if not isinstance(domain, str) or domain not in PROFILE_DOMAIN_DESCRIPTIONS:
            domain = "general"
        return DocumentProfile(
            structure_type=data.get("structure_type", "unstructured"),
            heading_consistency=data.get("heading_consistency", "none"),
            content_density=data.get("content_density", "uniform"),
            primary_content_type=data.get("primary_content_type", "prose"),
            avg_section_length=data.get("avg_section_length", "medium"),
            has_tables=bool(data.get("has_tables", False)),
            has_code_blocks=bool(data.get("has_code_blocks", False)),
            domain=domain,
        )
    except Exception:
        return _DEFAULT_PROFILE

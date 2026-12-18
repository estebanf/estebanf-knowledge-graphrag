"""Automatic domain vocabulary and fallback behavior; no model requests."""
import json
from unittest.mock import MagicMock, patch

import pytest

from rag import metadata_extraction, profiling, prompts, jev_profiling
from rag.domains import DOMAIN_DESCRIPTIONS, PROFILE_DOMAIN_DESCRIPTIONS

NEW_DOMAINS = (
    "insurance", "manufacturing", "banking", "government", "ai",
    "digital_transformation", "automation", "cybersecurity", "cloud",
    "erp", "crm", "saas", "modernization",
)


def response_for(value):
    response = MagicMock()
    response.json.return_value = {"choices": [{"message": {"content": json.dumps(value)}}]}
    return response


def test_jev_uses_specific_subject_guidance_in_both_orderings():
    questions = jev_profiling.build_questions()
    for field in ("profile_domain", "metadata_domain"):
        a, b = [questions[f"{field}__{order}"] for order in ("a", "b")]
        assert "most relevant and specific" in a["instructions"]
        assert "dominant subject" in a["instructions"]
        assert "incidental" in a["instructions"]
        assert a["instructions"] == b["instructions"]
        assert list(a["criteria"]) == list(reversed(b["criteria"]))
        assert set(NEW_DOMAINS) <= set(a["criteria"])
        assert "technical" not in a["criteria"]


@pytest.mark.parametrize("domain", NEW_DOMAINS)
def test_jev_accepts_each_new_domain_in_both_classifications(domain):
    answers = {}
    for field, (_, options) in {**jev_profiling.PROFILE_CHOICES, **jev_profiling.METADATA_CHOICES}.items():
        winner = domain if field in ("metadata_domain", "profile_domain") else next(iter(options))
        for order in ("a", "b"):
            answers[f"{field}__{order}"] = {"choice": winner, "probabilities": {winner: 1.0}}
    classification = jev_profiling.classify_from_answers(answers, "document")
    assert classification.metadata_domain == domain
    assert classification.profile.domain == domain
    assert jev_profiling.profile_from_dict(jev_profiling.profile_to_dict(classification.profile)).domain == domain


@pytest.mark.parametrize("domain", NEW_DOMAINS)
def test_llm_fallback_accepts_each_new_domain(monkeypatch, domain):
    monkeypatch.setattr(metadata_extraction.settings, "OPENROUTER_API_KEY", "test")
    monkeypatch.setattr(profiling.settings, "OPENROUTER_API_KEY", "test")
    with patch("requests.post", return_value=response_for({"domain": domain})):
        assert metadata_extraction.extract_metadata("document")["domain"] == domain
        assert profiling.profile_document("document").domain == domain


@pytest.mark.parametrize("domain", ["technical", "unknown", None, ["ai"]])
def test_llm_fallback_cannot_reintroduce_removed_or_invalid_domains(monkeypatch, domain):
    monkeypatch.setattr(metadata_extraction.settings, "OPENROUTER_API_KEY", "test")
    with patch("requests.post", return_value=response_for({"domain": domain, "author": "Jane", "structure_type": "well-structured"})):
        metadata = metadata_extraction.extract_metadata("document")
        assert "domain" not in metadata
        assert metadata["author"] == "Jane"
        profile = profiling.profile_document("document")
        assert profile.domain == "general"
        assert profile.structure_type == "well-structured"


def test_llm_prompts_share_domain_catalog_and_specificity_guidance():
    for prompt, options in (
        (metadata_extraction._PROMPT, DOMAIN_DESCRIPTIONS),
        (prompts.DOCUMENT_PROFILING, PROFILE_DOMAIN_DESCRIPTIONS),
    ):
        assert "most relevant and specific" in prompt
        assert '"domain": "technical"' not in prompt
        assert "- technical:" not in prompt
        assert all(f"- {domain}:" in prompt for domain in options)
        assert "__PROFILE_DOMAINS__" not in prompt


def test_legacy_cached_profile_is_readable_without_offering_technical_again():
    profile = dict(vars(profiling._DEFAULT_PROFILE), domain="technical")
    assert jev_profiling.profile_from_dict(profile).domain == "technical"
    assert "technical" not in jev_profiling.PROFILE_CHOICES["profile_domain"][1]

"""Authenticated form contract: OpenAPI plus public, effective option defaults.

Only explicitly allowlisted settings are exposed. Never serialize Settings here.
"""
from copy import deepcopy

from fastapi import APIRouter, Request

from rag.answer_models import get_supported_answer_models
from rag.api.schemas import CommunityRequest, SearchRequest
from rag.config import settings

router = APIRouter(prefix="/api/interface", tags=["interface"])


def effective_defaults() -> dict:
    retrieval = {
        name: getattr(settings, f"RETRIEVAL_{name.upper()}")
        for name in (
            "seed_count", "result_count", "rrf_k", "entity_confidence_threshold",
            "first_hop_similarity_threshold", "second_hop_similarity_threshold",
        )
    }
    retrieval.update(source_ids=[], filters={}, trace=False)
    community = CommunityRequest(scope_mode="ids").model_dump()
    community["community_options"] = {
        name: getattr(settings, f"COMMUNITY_{name.upper()}")
        for name in community["community_options"]
    }
    community["retrieve_options"].update({k: v for k, v in retrieval.items() if k not in ("filters", "source_ids")})
    community["summarize_model"] = None
    models = get_supported_answer_models()
    return {
        "SearchRequest": SearchRequest(query="").model_dump(exclude={"query"}),
        "RetrieveRequest": retrieval,
        "RetrieveOptions": {k: v for k, v in retrieval.items() if k not in ("source_ids", "filters")},
        "AnswerRequest": {**retrieval, "model": next(m["id"] for m in models if m["default"])},
        "CommunityRequest": community,
        "CommunityOptions": community["community_options"],
        "ThemeRequest": {"model": settings.THEME_REPORT_MODEL or "deepseek-v4-pro"},
        "RegenerateThemeRequest": {"model": settings.THEME_REPORT_MODEL or "deepseek-v4-pro"},
    }


def _object(properties: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": properties, "required": required or []}


def _text(description: str, **kwargs) -> dict:
    return {"type": "string", "description": description, **kwargs}


@router.get("")
def interface_contract(request: Request) -> dict:
    """Field descriptions, constraints and effective defaults for web forms."""
    schema = deepcopy(request.app.openapi())
    # The web app authenticates once through the HttpOnly session cookie.
    # Do not turn the auth dependency's Bearer header into a query/form field.
    for methods in schema["paths"].values():
        for operation in methods.values():
            if isinstance(operation, dict) and "parameters" in operation:
                operation["parameters"] = [
                    parameter for parameter in operation["parameters"]
                    if not (
                        parameter.get("in") == "header"
                        and parameter["name"].lower() == "authorization"
                    )
                ]
    # These existing routes intentionally accept dictionaries. Describe their
    # known fields without changing their permissive HTTP contracts.
    schemas = schema["components"]["schemas"]
    schemas["ThemeRequest"] = _object({
        "run_id": _text("Completed community run to generate a theme report from."),
        "model": _text("Model used to generate the report. Omit to use the server default."),
    }, ["run_id"])
    schemas["RegenerateThemeRequest"] = _object({"model": schemas["ThemeRequest"]["properties"]["model"]})
    schemas["WorkingSetCreate"] = _object({
        "name": _text("Unique working set name."),
        "source_ids": {"type": "array", "items": {"type": "string"}, "default": [], "description": "Source identifiers to include in this working set."},
    }, ["name"])
    schemas["WorkingSetUpdate"] = _object(schemas["WorkingSetCreate"]["properties"])
    schemas["SavedAnswerCreate"] = _object({
        "question": _text("Question answered by this saved answer."),
        "answer": _text("Answer text to save."),
        "model": _text("Model that produced this answer.", default=""),
        "params": {"type": "object", "default": {}, "description": "Retrieval parameters to retain with the answer."},
        "evidence": {"type": "array", "default": [], "description": "Evidence passages retained as a snapshot.", "items": _object({key: _text(description) for key, description in {
            "source_id": "Source identifier.", "source_name": "Source display name.", "text": "Evidence passage text.",
        }.items()})},
    }, ["question", "answer"])
    for path, method, name in (
        ("/api/themes", "post", "ThemeRequest"),
        ("/api/themes/{report_id}/regenerate", "post", "RegenerateThemeRequest"),
        ("/api/working-sets", "post", "WorkingSetCreate"),
        ("/api/working-sets/{ws_id}", "patch", "WorkingSetUpdate"),
        ("/api/answers", "post", "SavedAnswerCreate"),
    ):
        schema["paths"][path][method]["requestBody"] = {
            "content": {"application/json": {"schema": {"$ref": f"#/components/schemas/{name}"}}},
            "required": name not in ("RegenerateThemeRequest",),
        }
    return {"schema": schema, "defaults": effective_defaults(), "models": get_supported_answer_models()}

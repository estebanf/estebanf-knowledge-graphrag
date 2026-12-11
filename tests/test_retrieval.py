from unittest.mock import MagicMock
import threading

import pytest

from rag.retrieval import (
    EntityCandidate,
    RetrievalCandidate,
    TraceLogger,
    _apply_expanded_chunk_text,
    _expand_chunk_texts,
    _expand_neighbor_contexts,
    _load_chunk_ids_for_entity,
    _load_seed_entities,
    aggregate_root_score,
    expand_seed_candidate,
    normalize_query_variants,
    retrieve,
    should_include_expanded_variant,
    weighted_reciprocal_rank_fusion,
)


class NullConnection:
    def __enter__(self):
        return object()

    def __exit__(self, *args):
        return False


def test_normalize_query_variants_drops_empty_and_duplicate_values():
    variants = normalize_query_variants(
        {
            "original": "What changed in the policy?",
            "hyde": "Hypothetical answer",
            "expanded": "What changed in the policy?",
            "step_back": "organizational policy",
            "decomposed": ["What changed in the policy?", "Who changed it?", ""],
        }
    )

    assert variants["original"] == "What changed in the policy?"
    assert variants["hyde"] == "Hypothetical answer"
    assert "expanded" not in variants
    assert "step_back" not in variants
    assert variants["decomposed"] == ["Who changed it?"]


def test_should_include_expanded_variant_examples():
    assert should_include_expanded_variant("insurance triage") is True
    assert should_include_expanded_variant("How to optimize broker submissions with agents") is False
    assert should_include_expanded_variant("Biggest challenges in manufacturing right now") is False


def test_weighted_reciprocal_rank_fusion_merges_by_chunk_id():
    dense = [
        RetrievalCandidate(chunk_id="chunk-1", chunk="alpha", source_id="s1", source_path="/a", source_metadata={}, score=0.9),
        RetrievalCandidate(chunk_id="chunk-2", chunk="beta", source_id="s1", source_path="/a", source_metadata={}, score=0.8),
    ]
    sparse = [
        RetrievalCandidate(chunk_id="chunk-2", chunk="beta", source_id="s1", source_path="/a", source_metadata={}, score=12.0),
        RetrievalCandidate(chunk_id="chunk-3", chunk="gamma", source_id="s2", source_path="/b", source_metadata={}, score=10.0),
    ]

    fused = weighted_reciprocal_rank_fusion(
        {"dense": dense, "sparse": sparse},
        rrf_k=60,
        weights={"dense": 1.0, "sparse": 0.5},
        score_floor=0.0,
    )

    assert [item.chunk_id for item in fused] == ["chunk-2", "chunk-1", "chunk-3"]
    assert fused[0].score > fused[1].score > fused[2].score


def test_aggregate_root_score_uses_component_weights_and_bonus():
    score = aggregate_root_score(
        root_score=0.8,
        first_hop_scores=[0.4, 0.6],
        second_hop_scores=[0.1, 0.2],
        root_weight=0.6,
        first_hop_weight=0.25,
        second_hop_weight=0.15,
        multi_path_bonus=0.05,
    )

    assert score == 0.6 * 0.8 + 0.25 * 0.6 + 0.15 * 0.2 + 0.05


def test_retrieve_emits_trace_and_returns_final_results(monkeypatch):
    traces: list[str] = []

    monkeypatch.setattr(
        "rag.retrieval.generate_query_variants",
        lambda query, trace_logger=None: (
            trace_logger.emit("generated query variants")
            or {
                "original": query,
                "hyde": "Synthetic answer",
                "decomposed": ["part one"],
            }
        ),
    )
    monkeypatch.setattr(
        "rag.retrieval.generate_insight_query_variants",
        lambda query, trace_logger=None: {},
    )
    monkeypatch.setattr(
        "rag.retrieval.run_first_stage_retrieval",
        lambda **kwargs: [
            RetrievalCandidate(
                chunk_id="chunk-1",
                chunk="Root chunk",
                source_id="source-1",
                source_path="/tmp/source-1.md",
                source_metadata={"kind": "report"},
                score=0.5,
            )
        ],
    )
    monkeypatch.setattr(
        "rag.retrieval.rerank_candidates",
        lambda query, candidates, top_n, trace_logger=None: [
            RetrievalCandidate(
                chunk_id="chunk-1",
                chunk="Root chunk",
                source_id="source-1",
                source_path="/tmp/source-1.md",
                source_metadata={"kind": "report"},
                score=0.95,
            )
        ],
    )
    monkeypatch.setattr(
        "rag.retrieval.expand_seed_candidate",
        lambda seed, query, source_ids, filters, entity_confidence_threshold,
               first_hop_similarity_threshold, second_hop_similarity_threshold,
               trace_logger=None, **kwargs: {
            "score": seed.score,
            "chunk": seed.chunk,
            "chunk_id": seed.chunk_id,
            "source_id": seed.source_id,
            "source_path": seed.source_path,
            "source_metadata": seed.source_metadata,
            "related": [],
            "_root_score": seed.score,
            "_first_hop_scores": [],
            "_second_hop_scores": [],
            "_multi_path_bonus": 0.0,
        },
    )
    monkeypatch.setattr(
        "rag.retrieval.finalize_root_results",
        lambda query, root_results, result_count, trace_logger=None: root_results,
    )
    monkeypatch.setattr("rag.retrieval.get_connection", lambda: NullConnection())
    monkeypatch.setattr("rag.retrieval._expand_neighbor_contexts", lambda conn, results: None)

    response = retrieve(
        query="what happened",
        source_ids=["source-1"],
        filters={"kind": "report"},
        seed_count=3,
        result_count=2,
        rrf_k=40,
        entity_confidence_threshold=0.8,
        first_hop_similarity_threshold=0.6,
        second_hop_similarity_threshold=0.7,
        trace=True,
        trace_printer=traces.append,
    )

    assert response["retrieval_results"][0]["chunk_id"] == "chunk-1"
    assert any("starting retrieval" in entry for entry in traces)
    assert any("generated query variants" in entry for entry in traces)
    assert any("selected 1 seed chunks" in entry for entry in traces)


def test_retrieve_generates_chunk_and_insight_variants_concurrently(monkeypatch):
    monkeypatch.setattr("rag.retrieval.settings.OPENROUTER_API_KEY", "test-key")

    chunk_started = threading.Event()
    insight_started = threading.Event()

    def fake_chunk_variants(query, trace_logger=None):
        chunk_started.set()
        assert insight_started.wait(0.5)
        return {"original": query}

    def fake_insight_variants(query, trace_logger=None):
        insight_started.set()
        assert chunk_started.wait(0.5)
        return {}

    class FakeDriver:
        def __enter__(self):
            return object()

        def __exit__(self, *args):
            return False

    class NullConnection:
        def __enter__(self):
            return object()

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("rag.retrieval.generate_query_variants", fake_chunk_variants)
    monkeypatch.setattr("rag.retrieval.generate_insight_query_variants", fake_insight_variants)
    monkeypatch.setattr("rag.retrieval.get_graph_driver", lambda: FakeDriver())
    monkeypatch.setattr("rag.retrieval.get_connection", lambda: NullConnection())
    monkeypatch.setattr("rag.retrieval.run_first_stage_retrieval", lambda **kwargs: [])
    monkeypatch.setattr("rag.retrieval.run_insight_first_stage_retrieval", lambda **kwargs: [])
    monkeypatch.setattr("rag.retrieval.rerank_candidates", lambda *args, **kwargs: [])
    monkeypatch.setattr("rag.retrieval.finalize_root_results", lambda *args, **kwargs: [])
    monkeypatch.setattr("rag.retrieval.finalize_insight_results", lambda *args, **kwargs: [])
    monkeypatch.setattr("rag.retrieval._expand_neighbor_contexts", lambda *args, **kwargs: None)

    response = retrieve(
        query="what changed?",
        source_ids=[],
        filters={},
        seed_count=1,
        result_count=1,
        rrf_k=60,
        entity_confidence_threshold=None,
        first_hop_similarity_threshold=None,
        second_hop_similarity_threshold=None,
        trace=False,
        trace_printer=None,
    )

    assert response == {"retrieval_results": [], "insights": []}


def test_trace_logger_emits_only_when_enabled():
    entries: list[str] = []
    logger = TraceLogger(enabled=True, printer=entries.append)
    logger.emit("hello")

    disabled_entries: list[str] = []
    disabled_logger = TraceLogger(enabled=False, printer=disabled_entries.append)
    disabled_logger.emit("hidden")

    assert entries == ["hello"]
    assert disabled_entries == []


def test_expand_seed_candidate_uses_per_seed_wall_clock_budget(monkeypatch):
    seed = RetrievalCandidate(
        chunk_id="seed-1",
        chunk="seed chunk",
        source_id="source-1",
        source_path="/tmp/source.md",
        source_metadata={},
        score=0.9,
    )

    class _Time:
        def __init__(self):
            self.values = iter([10.0, 10.0, 15.1])

        def monotonic(self):
            return next(self.values)

    monkeypatch.setattr("rag.retrieval.time", _Time())
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_MAX_GRAPH_EXPANSION_MS_PER_SEED", 4000)
    monkeypatch.setattr(
        "rag.retrieval._load_seed_entities", lambda driver, chunk_id, min_confidence=0.0: []
    )

    traces: list[str] = []
    result = expand_seed_candidate(
        seed,
        query="what happened",
        source_ids=[],
        filters={},
        entity_confidence_threshold=0.8,
        first_hop_similarity_threshold=0.5,
        second_hop_similarity_threshold=0.5,
        conn=object(),
        driver=object(),
        trace_logger=TraceLogger(enabled=True, printer=traces.append),
        budget={"llm_calls": 0},
    )

    assert result["chunk_id"] == "seed-1"
    assert not any("graph time budget exhausted before expanding seed" in entry for entry in traces)
    assert any("loaded 0 entities for seed seed-1" in entry for entry in traces)


def test_expand_seed_candidate_falls_back_to_same_source_neighbors(monkeypatch):
    seed = RetrievalCandidate(
        chunk_id="seed-1",
        chunk="seed chunk",
        source_id="source-1",
        source_path="/tmp/source.md",
        source_metadata={},
        score=0.9,
    )
    entity = EntityCandidate(entity_id="entity-1", name="agentic identity", entity_type="CONCEPT")
    fallback_chunk = RetrievalCandidate(
        chunk_id="neighbor-1",
        chunk="neighbor chunk",
        source_id="source-1",
        source_path="/tmp/source.md",
        source_metadata={},
        score=0.55,
    )

    monkeypatch.setattr("rag.retrieval.time.monotonic", lambda: 10.0)
    monkeypatch.setattr(
        "rag.retrieval._load_seed_entities",
        lambda driver, chunk_id, min_confidence=0.0: [entity],
    )
    monkeypatch.setattr("rag.retrieval._select_entity_names", lambda *args, **kwargs: ["agentic identity"])
    monkeypatch.setattr("rag.retrieval._generate_entity_query", lambda *args, **kwargs: "agentic identity security")
    monkeypatch.setattr("rag.retrieval.get_embeddings", lambda texts: [[0.1] * 3 for _ in texts])
    monkeypatch.setattr(
        "rag.retrieval._load_chunk_ids_for_entity",
        lambda driver, entity_name, entity_type: ["seed-1"],
    )
    monkeypatch.setattr("rag.retrieval._fetch_chunk_candidates_by_ids", lambda *args, **kwargs: [seed])
    monkeypatch.setattr("rag.retrieval._load_entities_for_chunks", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        "rag.retrieval._fetch_same_source_neighbor_candidates",
        lambda *args, **kwargs: [fallback_chunk],
    )

    traces: list[str] = []
    result = expand_seed_candidate(
        seed,
        query="what happened",
        source_ids=[],
        filters={},
        entity_confidence_threshold=0.8,
        first_hop_similarity_threshold=0.5,
        second_hop_similarity_threshold=0.5,
        conn=object(),
        driver=object(),
        trace_logger=TraceLogger(enabled=True, printer=traces.append),
        budget={"llm_calls": 0, "query_started_at": 10.0},
    )

    assert result["related"][0]["chunks"][0]["chunk_id"] == "neighbor-1"
    assert any("falling back to same-source neighbors for entity agentic identity" in entry for entry in traces)


def test_expand_seed_candidate_generates_first_hop_queries_concurrently(monkeypatch):
    seed = RetrievalCandidate(
        chunk_id="seed-1",
        chunk="Seed chunk about insurance triage",
        source_id="source-1",
        source_path="/tmp/source.md",
        source_metadata={},
        score=0.9,
    )
    entities = [
        EntityCandidate(entity_id="e1", name="insurance", entity_type="INDUSTRY"),
        EntityCandidate(entity_id="e2", name="triage", entity_type="PROCESS"),
    ]
    first_started = threading.Event()
    second_started = threading.Event()

    def fake_generate(query, seed_arg, entity_name, *, entity_context=None):
        if entity_name == "insurance":
            first_started.set()
            assert second_started.wait(0.5)
        elif entity_name == "triage":
            second_started.set()
            assert first_started.wait(0.5)
        return f"{query} {entity_name}"

    monkeypatch.setattr(
        "rag.retrieval._load_seed_entities",
        lambda driver, chunk_id, min_confidence=0.0: entities,
    )
    monkeypatch.setattr("rag.retrieval._select_entity_names", lambda *args, **kwargs: ["insurance", "triage"])
    monkeypatch.setattr("rag.retrieval._generate_entity_query", fake_generate)
    monkeypatch.setattr("rag.retrieval.get_embeddings", lambda texts: [[0.1] * 3 for _ in texts])
    monkeypatch.setattr("rag.retrieval._load_chunk_ids_for_entity", lambda *args, **kwargs: [])
    monkeypatch.setattr("rag.retrieval._fetch_chunk_candidates_by_ids", lambda *args, **kwargs: [])
    monkeypatch.setattr("rag.retrieval._fetch_same_source_neighbor_candidates", lambda *args, **kwargs: [])
    monkeypatch.setattr("rag.retrieval._load_entities_for_chunks", lambda *args, **kwargs: {})

    result = expand_seed_candidate(
        seed,
        "insurance triage",
        source_ids=[],
        filters={},
        entity_confidence_threshold=0.5,
        first_hop_similarity_threshold=0.5,
        second_hop_similarity_threshold=0.5,
        conn=object(),
        driver=object(),
        trace_logger=None,
        budget={"llm_calls": 0, "query_started_at": 10.0},
    )

    assert [related["entity"] for related in result["related"]] == ["insurance", "triage"]


def _selection_seed() -> RetrievalCandidate:
    return RetrievalCandidate(
        chunk_id="seed-1",
        chunk="seed chunk about insurance triage",
        source_id="source-1",
        source_path="/tmp/source.md",
        source_metadata={},
        score=0.9,
    )


def _entities(*names: str) -> list[EntityCandidate]:
    return [EntityCandidate(entity_id=f"id-{i}", name=name, entity_type="CONCEPT") for i, name in enumerate(names)]


def _jev_answers(probabilities: dict[str, float]) -> dict:
    return {key: {"type": "noul", "noul": value} for key, value in probabilities.items()}


def test_entity_selection_llm_backend_still_calls_chat_json(monkeypatch):
    from rag.retrieval import _select_entity_names

    monkeypatch.setattr("rag.retrieval.settings.ENTITY_SELECTION_BACKEND", "llm")
    calls = []

    def fake_chat(model, prompt, **kwargs):
        calls.append(prompt)
        return {"selected_entities": ["claims", "triage"]}

    def no_jev(*args, **kwargs):
        raise AssertionError("llm backend must not call Jev")

    monkeypatch.setattr("rag.retrieval._chat_json", fake_chat)
    monkeypatch.setattr("rag.retrieval.jev.system_one", no_jev)

    names = _select_entity_names("q", _selection_seed(), _entities("claims", "triage", "other"))

    assert names == ["claims", "triage"]
    assert len(calls) == 1


def test_entity_selection_llm_backend_falls_back_to_top_n_on_error(monkeypatch):
    from rag.retrieval import _select_entity_names

    monkeypatch.setattr("rag.retrieval.settings.ENTITY_SELECTION_BACKEND", "llm")
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_ENTITY_SELECTION_COUNT", 2)

    def failing_chat(*args, **kwargs):
        raise RuntimeError("openrouter down")

    monkeypatch.setattr("rag.retrieval._chat_json", failing_chat)

    assert _select_entity_names("q", _selection_seed(), _entities("a", "b", "c")) == ["a", "b"]


def test_entity_selection_off_backend_is_deterministic_without_network(monkeypatch):
    from rag.retrieval import _select_entity_names

    monkeypatch.setattr("rag.retrieval.settings.ENTITY_SELECTION_BACKEND", "off")
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_ENTITY_SELECTION_COUNT", 2)

    def unexpected(*args, **kwargs):
        raise AssertionError("off backend must not touch the network")

    monkeypatch.setattr("rag.retrieval._chat_json", unexpected)
    monkeypatch.setattr("rag.retrieval.jev.system_one", unexpected)

    assert _select_entity_names("q", _selection_seed(), _entities("a", "b", "c")) == ["a", "b"]


def test_entity_selection_jev_one_call_per_seed_with_one_noul_per_entity(monkeypatch):
    from rag.retrieval import _select_entity_names

    monkeypatch.setattr("rag.retrieval.settings.ENTITY_SELECTION_BACKEND", "jev")
    monkeypatch.setattr("rag.retrieval.settings.ENTITY_SELECTION_JEV_THRESHOLD", 0.5)
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_ENTITY_SELECTION_COUNT", 5)
    calls = []

    def fake_system_one(state, questions, **kwargs):
        calls.append((state, questions))
        return _jev_answers({"e0": 0.2, "e1": 0.9, "e2": 0.5, "e3": 0.7})

    def unexpected_chat(*args, **kwargs):
        raise AssertionError("jev backend must not call the graph LLM")

    monkeypatch.setattr("rag.retrieval.jev.system_one", fake_system_one)
    monkeypatch.setattr("rag.retrieval._chat_json", unexpected_chat)

    seed = _selection_seed()
    seed.chunk = "x" * 3000
    names = _select_entity_names("insurance triage", seed, _entities("a", "b", "c", "d"))

    assert len(calls) == 1
    state, questions = calls[0]
    assert state == {"query": "insurance triage", "passage": "x" * 1500}
    assert list(questions) == ["e0", "e1", "e2", "e3"]
    assert all(q["type"] == "noul" for q in questions.values())
    assert "'b'" in questions["e1"]["instructions"] and "CONCEPT" in questions["e1"]["instructions"]
    assert set(questions["e0"]["criteria"]) == {"true", "false"}
    # sorted by probability desc; 0.2 is under threshold; 0.5 meets it (>=).
    assert names == ["b", "d", "c"]


def test_entity_selection_jev_caps_at_selection_count(monkeypatch):
    from rag.retrieval import _select_entity_names

    monkeypatch.setattr("rag.retrieval.settings.ENTITY_SELECTION_BACKEND", "jev")
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_ENTITY_SELECTION_COUNT", 2)
    monkeypatch.setattr(
        "rag.retrieval.jev.system_one",
        lambda state, questions, **kw: _jev_answers({"e0": 0.6, "e1": 0.95, "e2": 0.8}),
    )

    assert _select_entity_names("q", _selection_seed(), _entities("a", "b", "c")) == ["b", "c"]


def test_entity_selection_jev_threshold_can_exclude_everything(monkeypatch):
    from rag.retrieval import _select_entity_names

    monkeypatch.setattr("rag.retrieval.settings.ENTITY_SELECTION_BACKEND", "jev")
    monkeypatch.setattr("rag.retrieval.settings.ENTITY_SELECTION_JEV_THRESHOLD", 0.9)
    monkeypatch.setattr(
        "rag.retrieval.jev.system_one",
        lambda state, questions, **kw: _jev_answers({"e0": 0.6, "e1": 0.85}),
    )

    assert _select_entity_names("q", _selection_seed(), _entities("a", "b")) == []


def test_entity_selection_jev_handles_quotes_and_unicode_names(monkeypatch):
    from rag.retrieval import _select_entity_names

    monkeypatch.setattr("rag.retrieval.settings.ENTITY_SELECTION_BACKEND", "jev")
    seen = {}

    def fake_system_one(state, questions, **kwargs):
        seen.update(questions)
        return _jev_answers({"e0": 0.4, "e1": 0.9, "e2": 0.8})

    monkeypatch.setattr("rag.retrieval.jev.system_one", fake_system_one)
    tricky = ['O\'Reilly "Media"', "Zürich – 東京", "line\nbreak {braces}"]

    names = _select_entity_names("q", _selection_seed(), _entities(*tricky))

    assert names == ["Zürich – 東京", "line\nbreak {braces}"]
    assert set(seen) == {"e0", "e1", "e2"}  # keys never derived from the names
    assert "O'Reilly \"Media\"" in seen["e0"]["instructions"]


def test_entity_selection_jev_exception_falls_back_to_top_n(monkeypatch, caplog):
    from rag.retrieval import _select_entity_names

    monkeypatch.setattr("rag.retrieval.settings.ENTITY_SELECTION_BACKEND", "jev")
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_ENTITY_SELECTION_COUNT", 2)

    def failing(*args, **kwargs):
        raise RuntimeError("jev down")

    monkeypatch.setattr("rag.retrieval.jev.system_one", failing)

    with caplog.at_level("WARNING", logger="rag.retrieval"):
        names = _select_entity_names("q", _selection_seed(), _entities("a", "b", "c"))

    assert names == ["a", "b"]
    assert any("Jev entity selection failed" in record.message for record in caplog.records)


def test_entity_selection_jev_missing_key_falls_back(monkeypatch):
    from rag.retrieval import _select_entity_names

    monkeypatch.setattr("rag.retrieval.settings.ENTITY_SELECTION_BACKEND", "jev")
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_ENTITY_SELECTION_COUNT", 1)
    monkeypatch.setattr("rag.jev.settings.OPENROUTER_API_KEY", "")

    assert _select_entity_names("q", _selection_seed(), _entities("a", "b")) == ["a"]


def test_entity_selection_jev_ignores_unanswered_entities(monkeypatch):
    from rag.retrieval import _select_entity_names

    monkeypatch.setattr("rag.retrieval.settings.ENTITY_SELECTION_BACKEND", "jev")
    monkeypatch.setattr(
        "rag.retrieval.jev.system_one",
        lambda state, questions, **kw: _jev_answers({"e1": 0.9}),
    )

    assert _select_entity_names("q", _selection_seed(), _entities("a", "b", "c")) == ["b"]


@pytest.mark.parametrize("backend", ["jev", "llm", "off"])
def test_entity_selection_no_entities_makes_no_call(monkeypatch, backend):
    from rag.retrieval import _select_entity_names

    monkeypatch.setattr("rag.retrieval.settings.ENTITY_SELECTION_BACKEND", backend)

    def unexpected(*args, **kwargs):
        raise AssertionError("no call expected without entities")

    monkeypatch.setattr("rag.retrieval.jev.system_one", unexpected)
    monkeypatch.setattr("rag.retrieval._chat_json", unexpected)

    assert _select_entity_names("q", _selection_seed(), []) == []


def test_entity_selection_jev_candidate_cap_bounds_payload(monkeypatch):
    from rag.retrieval import _JEV_MAX_ENTITY_CANDIDATES, _select_entity_names

    monkeypatch.setattr("rag.retrieval.settings.ENTITY_SELECTION_BACKEND", "jev")
    captured = {}

    def fake_system_one(state, questions, **kwargs):
        captured["keys"] = list(questions)
        return _jev_answers({key: 0.9 for key in questions})

    monkeypatch.setattr("rag.retrieval.jev.system_one", fake_system_one)
    entities = _entities(*[f"entity-{i}" for i in range(_JEV_MAX_ENTITY_CANDIDATES + 25)])

    names = _select_entity_names("q", _selection_seed(), entities)

    assert len(captured["keys"]) == _JEV_MAX_ENTITY_CANDIDATES == 60
    assert captured["keys"][-1] == "e59"
    assert names == ["entity-0", "entity-1", "entity-2", "entity-3", "entity-4"]


def test_entity_selection_jev_trace_includes_probabilities(monkeypatch):
    from rag.retrieval import _select_entity_names

    monkeypatch.setattr("rag.retrieval.settings.ENTITY_SELECTION_BACKEND", "jev")
    monkeypatch.setattr(
        "rag.retrieval.jev.system_one",
        lambda state, questions, **kw: _jev_answers({"e0": 0.91, "e1": 0.2}),
    )
    lines: list[str] = []

    _select_entity_names(
        "q", _selection_seed(), _entities("alpha", "beta"),
        trace_logger=TraceLogger(enabled=True, printer=lines.append),
    )

    assert len(lines) == 1
    assert '["alpha"]' in lines[0]
    assert '"alpha": 0.91' in lines[0]


def test_entity_selection_backend_setting_validation(monkeypatch):
    from pydantic import ValidationError
    from rag.config import Settings

    assert Settings(_env_file=None, ENTITY_SELECTION_BACKEND="jev").ENTITY_SELECTION_BACKEND == "jev"
    assert Settings(_env_file=None, ENTITY_SELECTION_BACKEND=" OFF ").ENTITY_SELECTION_BACKEND == "off"
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ENTITY_SELECTION_BACKEND="gpt")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ENTITY_SELECTION_JEV_THRESHOLD=1.5)


def test_generate_entity_query_uses_deterministic_default(monkeypatch):
    from rag.retrieval import _generate_entity_query

    seed = RetrievalCandidate(
        chunk_id="seed-1",
        chunk="seed chunk",
        source_id="source-1",
        source_path="/tmp/source.md",
        source_metadata={},
        score=0.9,
    )
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_USE_LLM_ENTITY_QUERIES", False)

    def unexpected_chat(*args, **kwargs):
        raise AssertionError("entity query generation should not call the LLM by default")

    monkeypatch.setattr("rag.retrieval._chat_json", unexpected_chat)

    assert _generate_entity_query("insurance triage", seed, "claims") == "insurance triage claims"


def test_second_hop_selection_uses_deterministic_default(monkeypatch):
    from rag.retrieval import _select_second_hop_entities_from_chunks

    seed = RetrievalCandidate(
        chunk_id="seed-1",
        chunk="seed chunk",
        source_id="source-1",
        source_path="/tmp/source.md",
        source_metadata={},
        score=0.9,
    )
    first_hop = RetrievalCandidate(
        chunk_id="chunk-1",
        chunk="first hop chunk",
        source_id="source-1",
        source_path="/tmp/source.md",
        source_metadata={},
        score=0.8,
    )
    candidate = EntityCandidate(entity_id="e2", name="claims", entity_type="PROCESS")
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_USE_LLM_SECOND_HOP_SELECTION", False)

    def unexpected_chat(*args, **kwargs):
        raise AssertionError("second-hop selection should not call the LLM by default")

    monkeypatch.setattr("rag.retrieval._chat_json", unexpected_chat)

    selected = _select_second_hop_entities_from_chunks(
        "insurance triage",
        seed,
        "insurance",
        {"chunk-1": {"chunk": first_hop, "entities": [candidate]}},
        trace_logger=None,
    )

    assert selected == [(first_hop, candidate)]


def test_load_seed_entities_uses_mentions_only():
    class FakeSession:
        def __init__(self):
            self.query = None

        def run(self, query, **kwargs):
            self.query = query
            return []

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class FakeDriver:
        def __init__(self):
            self.session_obj = FakeSession()

        def session(self):
            return self.session_obj

    driver = FakeDriver()
    _load_seed_entities(driver, "chunk-1")

    assert "MENTIONS" in driver.session_obj.query
    assert "MENTIONED_IN" not in driver.session_obj.query


class _RecordingDriver:
    """Memgraph driver double that records every query + params."""

    def __init__(self, rows=()):
        self.calls: list[tuple[str, dict]] = []
        self._rows = list(rows)

    def session(self):
        driver = self

        class _Session:
            def run(self, query, **params):
                driver.calls.append((query, params))
                return list(driver._rows)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        return _Session()


def test_load_seed_entities_filters_mentions_on_confidence():
    driver = _RecordingDriver(
        rows=[{"entity_id": "e1", "name": "Acme", "entity_type": "ORGANIZATION"}]
    )

    entities = _load_seed_entities(driver, "chunk-1", min_confidence=0.33)

    query, params = driver.calls[0]
    assert "-[r:MENTIONS]->" in query
    assert "coalesce(r.confidence, 1.0) >= $min_confidence" in query
    assert params["min_confidence"] == 0.33
    assert params["chunk_id"] == "chunk-1"
    assert [e.name for e in entities] == ["Acme"]


def test_load_entities_for_chunks_filters_mentions_on_confidence():
    from rag.retrieval import _load_entities_for_chunks

    driver = _RecordingDriver(
        rows=[
            {"chunk_id": "c1", "entity_id": "e1", "name": "Acme", "entity_type": "ORGANIZATION"},
            {"chunk_id": "c1", "entity_id": "e1", "name": "Acme", "entity_type": "ORGANIZATION"},
        ]
    )

    result = _load_entities_for_chunks(driver, ["c1"], min_confidence=0.5)

    query, params = driver.calls[0]
    assert "-[r:MENTIONS]->" in query
    assert "coalesce(r.confidence, 1.0) >= $min_confidence" in query
    assert params["min_confidence"] == 0.5
    assert params["chunk_ids"] == ["c1"]
    assert [e.name for e in result["c1"]] == ["Acme"]


def test_entity_loaders_default_keeps_every_mention():
    """Default min_confidence 0.0 keeps all edges (including unaudited 1.0 and
    property-less ones via coalesce), i.e. behaviour is unchanged until the
    entity audit writes salience."""
    from rag.retrieval import _load_entities_for_chunks

    seed_driver = _RecordingDriver()
    _load_seed_entities(seed_driver, "chunk-1")
    assert seed_driver.calls[0][1]["min_confidence"] == 0.0

    chunk_driver = _RecordingDriver()
    _load_entities_for_chunks(chunk_driver, ["c1"])
    assert chunk_driver.calls[0][1]["min_confidence"] == 0.0


def test_retrieval_params_keep_explicit_zero_threshold(monkeypatch):
    from rag.retrieval import _resolved_params

    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_ENTITY_CONFIDENCE_THRESHOLD", 0.75)
    common = dict(
        seed_count=None,
        result_count=None,
        rrf_k=None,
        first_hop_similarity_threshold=None,
        second_hop_similarity_threshold=None,
    )
    assert _resolved_params(entity_confidence_threshold=0.0, **common).entity_confidence_threshold == 0.0
    assert _resolved_params(entity_confidence_threshold=None, **common).entity_confidence_threshold == 0.75
    assert _resolved_params(entity_confidence_threshold=0.4, **common).entity_confidence_threshold == 0.4


def test_load_chunk_ids_for_entity_matches_name_and_type_via_mentions():
    class FakeSession:
        def __init__(self):
            self.query = None

        def run(self, query, **kwargs):
            self.query = query
            self.kwargs = kwargs
            return []

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class FakeDriver:
        def __init__(self):
            self.session_obj = FakeSession()

        def session(self):
            return self.session_obj

    driver = FakeDriver()
    _load_chunk_ids_for_entity(driver, "Acme", "ORGANIZATION")

    assert "MENTIONS" in driver.session_obj.query
    assert "MENTIONED_IN" not in driver.session_obj.query
    assert "canonical_name" in driver.session_obj.query
    assert "entity_type" in driver.session_obj.query
    assert driver.session_obj.kwargs["entity_name"] == "Acme"
    assert driver.session_obj.kwargs["entity_type"] == "ORGANIZATION"


def test_fetch_chunk_candidates_by_ids_uses_provided_vector_without_reembedding(monkeypatch):
    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = []
    called = False

    def _unexpected(_texts):
        nonlocal called
        called = True
        raise AssertionError("get_embeddings should not be called when vector is provided")

    monkeypatch.setattr("rag.retrieval.get_embeddings", _unexpected)

    from rag.retrieval import _fetch_chunk_candidates_by_ids

    _fetch_chunk_candidates_by_ids(
        conn,
        ["00000000-0000-0000-0000-000000000001"],
        "policy query",
        source_ids=[],
        filters={},
        limit=5,
        vector=[0.1, 0.2, 0.3],
    )

    assert called is False


def test_fetch_same_source_neighbor_candidates_uses_provided_vector_without_reembedding(monkeypatch):
    conn = MagicMock()
    conn.execute.side_effect = [
        MagicMock(fetchone=MagicMock(return_value=("source-1", 5))),
        MagicMock(fetchall=MagicMock(return_value=[])),
    ]
    called = False

    def _unexpected(_texts):
        nonlocal called
        called = True
        raise AssertionError("get_embeddings should not be called when vector is provided")

    monkeypatch.setattr("rag.retrieval.get_embeddings", _unexpected)

    from rag.retrieval import _fetch_same_source_neighbor_candidates

    seed = RetrievalCandidate(
        chunk_id="00000000-0000-0000-0000-000000000010",
        chunk="seed",
        source_id="source-1",
        source_path="/tmp/source.md",
        source_metadata={},
        score=0.9,
    )

    _fetch_same_source_neighbor_candidates(
        conn,
        seed,
        "policy query",
        source_ids=[],
        filters={},
        limit=5,
        vector=[0.1, 0.2, 0.3],
    )

    assert called is False


def test_dense_retrieve_uses_binary_prefilter_before_full_vector_rerank(monkeypatch):
    from rag.retrieval import dense_retrieve

    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = []
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_DENSE_PREFETCH_COUNT", 1000)

    dense_retrieve(
        conn,
        "insurance triage",
        source_ids=[],
        filters={},
        top_n=20,
        vector=[0.1, 0.2, 0.3],
    )

    sql = conn.execute.call_args.args[0]
    params = conn.execute.call_args.args[1]
    assert "dense_prefilter AS MATERIALIZED" in sql
    assert "binary_quantize(c.embedding)::bit(4096)" in sql
    assert "binary_quantize(%s::vector)::bit(4096)" in sql
    assert "ORDER BY c.embedding <=> %s::vector" in sql
    assert params == ("[0.1,0.2,0.3]", 1000, "[0.1,0.2,0.3]", "[0.1,0.2,0.3]", 20)


def test_insight_dense_retrieve_uses_binary_prefilter_before_full_vector_rerank(monkeypatch):
    from rag.retrieval import insight_dense_retrieve

    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = []
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_DENSE_PREFETCH_COUNT", 1000)

    insight_dense_retrieve(conn, [0.1, 0.2, 0.3], top_n=20)

    sql = conn.execute.call_args.args[0]
    params = conn.execute.call_args.args[1]
    assert "dense_prefilter AS MATERIALIZED" in sql
    assert "binary_quantize(i.embedding)::bit(4096)" in sql
    assert "binary_quantize(%s::vector)::bit(4096)" in sql
    assert "ORDER BY i.embedding <=> %s::vector" in sql
    assert params == ("[0.1,0.2,0.3]", 1000, "[0.1,0.2,0.3]", "[0.1,0.2,0.3]", 20)


def test_dense_retrieve_sets_hnsw_ef_search_to_prefetch_count_when_prefiltering(monkeypatch):
    from rag.retrieval import dense_retrieve

    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = []
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_DENSE_PREFETCH_COUNT", 1000)

    dense_retrieve(
        conn,
        "insurance triage",
        source_ids=[],
        filters={},
        top_n=20,
        vector=[0.1, 0.2, 0.3],
    )

    calls = [call.args[0] for call in conn.execute.call_args_list]
    assert any("SET hnsw.ef_search = 1000" in sql for sql in calls)
    # SET must run before the prefilter query, not after.
    set_index = next(i for i, sql in enumerate(calls) if "SET hnsw.ef_search" in sql)
    query_index = next(i for i, sql in enumerate(calls) if "dense_prefilter" in sql)
    assert set_index < query_index


def test_insight_dense_retrieve_sets_hnsw_ef_search_to_prefetch_count_when_prefiltering(monkeypatch):
    from rag.retrieval import insight_dense_retrieve

    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = []
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_DENSE_PREFETCH_COUNT", 1000)

    insight_dense_retrieve(conn, [0.1, 0.2, 0.3], top_n=20)

    calls = [call.args[0] for call in conn.execute.call_args_list]
    assert any("SET hnsw.ef_search = 1000" in sql for sql in calls)
    set_index = next(i for i, sql in enumerate(calls) if "SET hnsw.ef_search" in sql)
    query_index = next(i for i, sql in enumerate(calls) if "dense_prefilter" in sql)
    assert set_index < query_index


def test_dense_retrieve_does_not_set_hnsw_ef_search_when_not_prefiltering(monkeypatch):
    from rag.retrieval import dense_retrieve

    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = []
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_DENSE_PREFETCH_COUNT", 10)

    dense_retrieve(
        conn,
        "insurance triage",
        source_ids=[],
        filters={},
        top_n=20,
        vector=[0.1, 0.2, 0.3],
    )

    calls = [call.args[0] for call in conn.execute.call_args_list]
    assert not any("hnsw.ef_search" in sql for sql in calls)


def test_insight_dense_retrieve_does_not_set_hnsw_ef_search_when_not_prefiltering(monkeypatch):
    from rag.retrieval import insight_dense_retrieve

    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = []
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_DENSE_PREFETCH_COUNT", 10)

    insight_dense_retrieve(conn, [0.1, 0.2, 0.3], top_n=20)

    calls = [call.args[0] for call in conn.execute.call_args_list]
    assert not any("hnsw.ef_search" in sql for sql in calls)


def test_expand_seed_candidate_uses_chunk_mediated_second_hop(monkeypatch):
    seed = RetrievalCandidate(
        chunk_id="seed-1",
        chunk="seed chunk",
        source_id="source-1",
        source_path="/tmp/source.md",
        source_metadata={},
        score=0.9,
    )
    entity1 = EntityCandidate(entity_id="entity-1", name="identity", entity_type="CONCEPT")
    entity2 = EntityCandidate(entity_id="entity-2", name="policy", entity_type="POLICY")
    first_hop_chunk = RetrievalCandidate(
        chunk_id="chunk-2",
        chunk="identity policy chunk",
        source_id="source-2",
        source_path="/tmp/source-2.md",
        source_metadata={},
        score=0.81,
    )
    second_hop_chunk = RetrievalCandidate(
        chunk_id="chunk-3",
        chunk="policy implementation chunk",
        source_id="source-3",
        source_path="/tmp/source-3.md",
        source_metadata={},
        score=0.77,
    )

    second_hop_queries = []

    monkeypatch.setattr("rag.retrieval.time.monotonic", lambda: 10.0)
    loader_thresholds: list[tuple[str, float]] = []

    def _fake_seed_loader(driver, chunk_id, min_confidence=0.0):
        loader_thresholds.append(("seed", min_confidence))
        return [entity1]

    monkeypatch.setattr("rag.retrieval._load_seed_entities", _fake_seed_loader)
    monkeypatch.setattr("rag.retrieval._select_entity_names", lambda *args, **kwargs: ["identity"])
    monkeypatch.setattr(
        "rag.retrieval._generate_entity_query",
        lambda query, seed, entity_name, **kwargs: (
            second_hop_queries.append((entity_name, kwargs)) or f"query for {entity_name}"
        ),
    )
    monkeypatch.setattr("rag.retrieval.get_embeddings", lambda texts: [[0.1] * 3 for _ in texts])
    monkeypatch.setattr(
        "rag.retrieval._load_chunk_ids_for_entity",
        lambda driver, entity_name, entity_type: ["chunk-2"] if entity_name == "identity" else ["chunk-3"],
    )
    monkeypatch.setattr(
        "rag.retrieval._fetch_chunk_candidates_by_ids",
        lambda conn, chunk_ids, query_text, **kwargs: (
            [first_hop_chunk] if chunk_ids == ["chunk-2"] else [second_hop_chunk]
        ),
    )
    def _fake_chunk_loader(driver, chunk_ids, min_confidence=0.0):
        loader_thresholds.append(("second_hop", min_confidence))
        return {"chunk-2": [entity1, entity2]}

    monkeypatch.setattr("rag.retrieval._load_entities_for_chunks", _fake_chunk_loader)
    monkeypatch.setattr(
        "rag.retrieval._select_second_hop_entities_from_chunks",
        lambda query, seed, entity_name, chunk_entity_map, trace_logger=None: [(first_hop_chunk, entity2)],
    )

    result = expand_seed_candidate(
        seed,
        query="what happened",
        source_ids=[],
        filters={},
        entity_confidence_threshold=0.8,
        first_hop_similarity_threshold=0.5,
        second_hop_similarity_threshold=0.5,
        conn=object(),
        driver=object(),
        budget={"llm_calls": 0, "query_started_at": 10.0},
    )

    assert result["related"][0]["second_level_related"][0]["entity"] == "policy"
    assert result["related"][0]["second_level_related"][0]["chunks"][0]["chunk_id"] == "chunk-3"
    assert second_hop_queries[1][0] == "policy"
    assert second_hop_queries[1][1]["entity_context"]["entity1"] == "identity"
    assert second_hop_queries[1][1]["entity_context"]["entity2"] == "policy"
    # The expansion threshold reaches both MENTIONS loaders (seed + second-hop path).
    assert ("seed", 0.8) in loader_thresholds
    assert ("second_hop", 0.8) in loader_thresholds


def test_expand_neighbor_contexts_expands_roots_and_related_chunks(monkeypatch):
    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = [
        ("root", "root-prev", "source-1", 0, "root previous"),
        ("root", "root", "source-1", 1, "root current"),
        ("root", "root-next", "source-1", 2, "root next"),
        ("related", "related", "source-1", 3, "related current"),
        ("related", "related-next", "source-1", 4, "related next"),
        ("second", "second-prev", "source-2", 8, "second previous"),
        ("second", "second", "source-2", 9, "second current"),
    ]
    counts = {
        "root current": 50,
        "root current\n\nroot next": 120,
        "root previous\n\nroot current\n\nroot next": 220,
        "related current": 50,
        "related current\n\nrelated next": 210,
        "second current": 50,
        "second previous\n\nsecond current": 210,
    }
    monkeypatch.setattr("rag.retrieval._token_count", lambda text: counts[text])
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_EXPANSION_MIN_TOKENS", 200)
    results = [
        {
            "chunk_id": "root",
            "chunk": "root current",
            "score": 0.9,
            "related": [
                {
                    "entity": "entity-1",
                    "chunks": [
                        {"chunk_id": "related", "chunk": "related current", "score": 0.6},
                    ],
                    "second_level_related": [
                        {
                            "entity": "entity-2",
                            "relationship": {"label": "X", "metadata": {}},
                            "chunks": [
                                {"chunk_id": "second", "chunk": "second current", "score": 0.5},
                            ],
                        }
                    ],
                }
            ],
        }
    ]

    _expand_neighbor_contexts(conn, results)

    assert results[0]["chunk"] == "root previous\n\nroot current\n\nroot next"
    assert results[0]["related"][0]["chunks"][0]["chunk"] == "related current\n\nrelated next"
    assert results[0]["related"][0]["second_level_related"][0]["chunks"][0]["chunk"] == (
        "second previous\n\nsecond current"
    )


def test_expand_neighbor_contexts_dedupes_chunk_lookups():
    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = [
        ("root", "root", "source-1", 1, "root current"),
    ]
    results = [
        {
            "chunk_id": "root",
            "chunk": "root current",
            "score": 0.9,
            "related": [
                {
                    "entity": "entity-1",
                    "chunks": [
                        {"chunk_id": "root", "chunk": "root current", "score": 0.6},
                    ],
                    "second_level_related": [],
                }
            ],
        }
    ]

    _expand_neighbor_contexts(conn, results)

    conn.execute.assert_called_once()


def test_expand_chunk_texts_prefers_forward_then_backfills_until_min_tokens(monkeypatch):
    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = [
        ("root", "root", "source-1", 5, "root"),
        ("root", "forward-1", "source-1", 6, "forward one"),
        ("root", "forward-2", "source-1", 7, "forward two"),
        ("root", "back-1", "source-1", 4, "back one"),
    ]
    counts = {
        "root": 50,
        "root\n\nforward one": 120,
        "root\n\nforward one\n\nforward two": 170,
        "back one\n\nroot\n\nforward one\n\nforward two": 230,
    }
    monkeypatch.setattr("rag.retrieval._token_count", lambda text: counts[text])
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_EXPANSION_MIN_TOKENS", 200)
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_EXPANSION_MAX_TOKENS", 600)

    expanded = _expand_chunk_texts(conn, ["root"])

    assert expanded["root"] == "back one\n\nroot\n\nforward one\n\nforward two"


def test_expand_chunk_texts_stops_when_max_tokens_would_be_exceeded(monkeypatch):
    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = [
        ("root", "root", "source-1", 5, "root"),
        ("root", "forward-1", "source-1", 6, "forward one"),
        ("root", "forward-2", "source-1", 7, "forward two"),
        ("root", "back-1", "source-1", 4, "back one"),
    ]
    counts = {
        "root": 50,
        "root\n\nforward one": 120,
        "root\n\nforward one\n\nforward two": 170,
        "back one\n\nroot\n\nforward one\n\nforward two": 230,
    }
    monkeypatch.setattr("rag.retrieval._token_count", lambda text: counts[text])
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_EXPANSION_MIN_TOKENS", 200)
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_EXPANSION_MAX_TOKENS", 180)

    expanded = _expand_chunk_texts(conn, ["root"])

    assert expanded["root"] == "root\n\nforward one\n\nforward two"


def test_apply_expanded_chunk_text_updates_nested_results():
    expanded = {
        "root": "expanded root",
        "related": "expanded related",
        "second": "expanded second",
    }
    results = [
        {
            "chunk_id": "root",
            "chunk": "root current",
            "score": 0.9,
            "related": [
                {
                    "entity": "entity-1",
                    "chunks": [
                        {"chunk_id": "related", "chunk": "related current", "score": 0.6},
                    ],
                    "second_level_related": [
                        {
                            "entity": "entity-2",
                            "relationship": {"label": "X", "metadata": {}},
                            "chunks": [
                                {"chunk_id": "second", "chunk": "second current", "score": 0.5},
                            ],
                        }
                    ],
                }
            ],
        }
    ]

    _apply_expanded_chunk_text(results, expanded)

    assert results[0]["chunk"] == "expanded root"
    assert results[0]["related"][0]["chunks"][0]["chunk"] == "expanded related"
    assert results[0]["related"][0]["second_level_related"][0]["chunks"][0]["chunk"] == "expanded second"


def test_chat_json_opencode_calls_opencode_endpoint(monkeypatch):
    import httpx

    monkeypatch.setattr("rag.retrieval.settings.OPENCODE_API_KEY", "test-key")
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["session"] = request.headers.get("x-opencode-session")
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"foo":"bar"}'}}]})

    monkeypatch.setattr(
        "rag.opencode._new_client",
        lambda timeout: httpx.Client(transport=httpx.MockTransport(handler), timeout=timeout),
    )

    from rag.retrieval import _chat_json_opencode
    result = _chat_json_opencode("deepseek-v4-flash", "hello")

    assert result == {"foo": "bar"}
    assert seen["url"] == "https://opencode.ai/zen/go/v1/chat/completions"
    assert seen["session"]


def test_generate_query_variants_uses_opencode(monkeypatch):
    monkeypatch.setattr("rag.retrieval.settings.OPENCODE_API_KEY", "test-key")
    monkeypatch.setattr("rag.retrieval.settings.MODEL_RETRIEVAL_QUERY_VARIANTS", "deepseek-v4-flash")

    def fake_opencode(model, prompt, timeout=90, **kwargs):
        return {"original": "what changed", "hyde": "answer", "expanded": "alt"}
    monkeypatch.setattr("rag.retrieval._chat_json_opencode", fake_opencode)

    from rag.retrieval import generate_query_variants
    result = generate_query_variants("what changed in the policy?")

    assert result["original"] == "what changed in the policy?"
    assert result["hyde"] == "answer"


def test_query_variant_callers_pass_default_model_and_reasoning_none(monkeypatch):
    monkeypatch.setattr("rag.retrieval.settings.OPENCODE_API_KEY", "test-key")
    monkeypatch.delenv("MODEL_RETRIEVAL_QUERY_VARIANTS", raising=False)
    from rag.config import Settings
    defaults = Settings(_env_file=None)
    monkeypatch.setattr(
        "rag.retrieval.settings.MODEL_RETRIEVAL_QUERY_VARIANTS", defaults.MODEL_RETRIEVAL_QUERY_VARIANTS
    )
    monkeypatch.setattr(
        "rag.retrieval.settings.RETRIEVAL_QUERY_VARIANTS_REASONING_EFFORT",
        defaults.RETRIEVAL_QUERY_VARIANTS_REASONING_EFFORT,
    )
    calls = []

    def fake_opencode(model, prompt, **kwargs):
        calls.append((model, kwargs))
        return {"query": "q", "hyde": "h"}
    monkeypatch.setattr("rag.retrieval._chat_json_opencode", fake_opencode)

    from rag.retrieval import (
        _generate_insight_sub_query,
        generate_insight_query_variants,
        generate_query_variants,
    )
    generate_query_variants("what changed?")
    generate_insight_query_variants("what changed?")
    _generate_insight_sub_query("what changed?", "an insight")

    assert len(calls) == 3
    for model, kwargs in calls:
        assert model == "deepseek-v4.1-flash"
        assert kwargs["reasoning_effort"] == "none"


def test_generate_insight_query_variants_returns_clean_dict(monkeypatch):
    monkeypatch.setattr("rag.retrieval.settings.OPENCODE_API_KEY", "test-key")
    def fake_opencode(model, prompt, timeout=90, **kwargs):
        return {
            "original": "what changed",
            "hyde": "A policy amendment occurred",
            "expanded": "policy modification amendment change",
        }
    monkeypatch.setattr("rag.retrieval._chat_json_opencode", fake_opencode)

    from rag.retrieval import generate_insight_query_variants
    result = generate_insight_query_variants("what changed in the policy?")

    assert result["original"] == "what changed in the policy?"
    assert result["hyde"] == "A policy amendment occurred"
    assert result["expanded"] == "policy modification amendment change"
    assert "decomposed" not in result


def test_run_insight_first_stage_retrieval_fuses_per_variant_results(monkeypatch):
    from rag.retrieval import InsightSearchResult

    def fake_insight_search(query_text, *, vector, limit, min_score, conn, source_ids=None, filters=None):
        if "policy" in query_text:
            return [InsightSearchResult(score=0.9, insight="policy changed", insight_id="i1", topics=[], sources=[])]
        return [InsightSearchResult(score=0.8, insight="roadmap shift", insight_id="i2", topics=[], sources=[])]

    monkeypatch.setattr("rag.retrieval.insight_hybrid_search", fake_insight_search)
    monkeypatch.setattr("rag.retrieval.get_embeddings", lambda texts: [[0.1]*4096]*len(texts))
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_RRF_K", 60)
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_FUSED_CANDIDATE_COUNT", 20)

    from rag.retrieval import run_insight_first_stage_retrieval
    variants = {"original": "policy change", "expanded": "roadmap shift"}
    results = run_insight_first_stage_retrieval(
        conn=object(), query="policy change", variants=variants,
        source_ids=[], filters={}, rrf_k=60, trace_logger=None,
    )

    assert len(results) >= 1
    assert all(r.score > 0 for r in results)


def test_run_first_stage_retrieval_gates_expanded(monkeypatch):
    from rag.retrieval import run_first_stage_retrieval

    calls: list[tuple[str, str]] = []

    def fake_dense(conn, query_text, *, source_ids, filters, top_n, vector=None):
        calls.append(("dense", query_text))
        return [
            RetrievalCandidate(
                chunk_id=f"dense-{len(calls)}",
                chunk=query_text,
                source_id="s1",
                source_path="/tmp/source.md",
                source_metadata={},
                score=0.9,
            )
        ]

    def fake_sparse(conn, query_text, *, source_ids, filters, top_n):
        calls.append(("sparse", query_text))
        return [
            RetrievalCandidate(
                chunk_id=f"sparse-{len(calls)}",
                chunk=query_text,
                source_id="s1",
                source_path="/tmp/source.md",
                source_metadata={},
                score=0.8,
            )
        ]

    class NullConnection:
        def __enter__(self):
            return object()

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("rag.retrieval.get_connection", lambda: NullConnection())
    monkeypatch.setattr("rag.retrieval.get_embeddings", lambda texts: [[0.1] * 3 for _ in texts])
    monkeypatch.setattr("rag.retrieval.dense_retrieve", fake_dense)
    monkeypatch.setattr("rag.retrieval.sparse_retrieve", fake_sparse)

    variants = {
        "original": "How to optimize broker submissions with agents",
        "expanded": "insurance broker agent submission workflow optimization",
        "hyde": "Broker submissions can be optimized with agentic triage.",
        "decomposed": ["broker submission intake", "agent workflow bottlenecks"],
    }

    run_first_stage_retrieval(
        query="How to optimize broker submissions with agents",
        variants=variants,
        source_ids=[],
        filters={},
        rrf_k=60,
    )

    queried_texts = [query_text for _, query_text in calls]
    assert "insurance broker agent submission workflow optimization" not in queried_texts
    assert "How to optimize broker submissions with agents" in queried_texts
    assert "Broker submissions can be optimized with agentic triage." in queried_texts
    assert "broker submission intake" in queried_texts


def test_run_first_stage_retrieval_includes_expanded_for_short_query(monkeypatch):
    from rag.retrieval import run_first_stage_retrieval

    calls: list[str] = []

    def fake_dense(conn, query_text, *, source_ids, filters, top_n, vector=None):
        calls.append(query_text)
        return []

    def fake_sparse(conn, query_text, *, source_ids, filters, top_n):
        calls.append(query_text)
        return []

    class NullConnection:
        def __enter__(self):
            return object()

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("rag.retrieval.get_connection", lambda: NullConnection())
    monkeypatch.setattr("rag.retrieval.get_embeddings", lambda texts: [[0.1] * 3 for _ in texts])
    monkeypatch.setattr("rag.retrieval.dense_retrieve", fake_dense)
    monkeypatch.setattr("rag.retrieval.sparse_retrieve", fake_sparse)

    run_first_stage_retrieval(
        query="insurance triage",
        variants={
            "original": "insurance triage",
            "expanded": "insurance claim intake triage prioritization",
        },
        source_ids=[],
        filters={},
        rrf_k=60,
    )

    assert "insurance claim intake triage prioritization" in calls


def test_run_insight_first_stage_retrieval_gates_expanded(monkeypatch):
    from rag.retrieval import InsightSearchResult, run_insight_first_stage_retrieval

    calls: list[str] = []

    def fake_insight_search(query_text, *, vector, limit, min_score, conn, source_ids=None, filters=None):
        calls.append(query_text)
        return [InsightSearchResult(score=0.9, insight=query_text, insight_id=f"i{len(calls)}", topics=[], sources=[])]

    monkeypatch.setattr("rag.retrieval.get_embeddings", lambda texts: [[0.1] * 3 for _ in texts])
    monkeypatch.setattr("rag.retrieval.insight_hybrid_search", fake_insight_search)

    run_insight_first_stage_retrieval(
        conn=object(),
        query="Biggest challenges in manufacturing right now",
        variants={
            "original": "Biggest challenges in manufacturing right now",
            "expanded": "manufacturing supply chain labor automation challenges 2024",
            "hyde": "Manufacturers face labor, cost, and supply chain pressure.",
        },
        source_ids=[],
        filters={},
        rrf_k=60,
    )

    assert "manufacturing supply chain labor automation challenges 2024" not in calls
    assert "Biggest challenges in manufacturing right now" in calls
    assert "Manufacturers face labor, cost, and supply chain pressure." in calls


def test_run_insight_first_stage_retrieval_searches_variants_concurrently(monkeypatch):
    from rag.retrieval import InsightSearchResult, run_insight_first_stage_retrieval

    original_started = threading.Event()
    hyde_started = threading.Event()

    def fake_insight_search(query_text, *, vector, limit, min_score, conn, source_ids=None, filters=None):
        if query_text == "insurance triage":
            original_started.set()
            assert hyde_started.wait(0.5)
            insight_id = "i1"
        else:
            hyde_started.set()
            assert original_started.wait(0.5)
            insight_id = "i2"
        return [InsightSearchResult(score=0.9, insight=query_text, insight_id=insight_id, topics=[], sources=[])]

    monkeypatch.setattr("rag.retrieval.get_embeddings", lambda texts: [[0.1] * 3 for _ in texts])
    monkeypatch.setattr("rag.retrieval.insight_hybrid_search", fake_insight_search)

    results = run_insight_first_stage_retrieval(
        conn=object(),
        query="insurance triage",
        variants={
            "original": "insurance triage",
            "hyde": "Insurance teams triage submissions by urgency and risk.",
        },
        source_ids=[],
        filters={},
        rrf_k=60,
    )

    assert {result.insight_id for result in results} == {"i1", "i2"}


class FakeInsightSession:
    def __init__(self):
        self.query = None
    def run(self, query, **kwargs):
        self.query = query
        self.kwargs = kwargs
        return iter([{"insight_id": "i2", "content": "related insight", "similarity": 0.92}])
    def __enter__(self): return self
    def __exit__(self, *a): return False

class FakeInsightDriver:
    def __init__(self):
        self.session_obj = FakeInsightSession()
    def session(self): return self.session_obj

def test_load_related_insights_uses_related_to():
    driver = FakeInsightDriver()
    from rag.retrieval import _load_related_insights
    related = _load_related_insights(driver, "i1")
    assert len(related) == 1
    assert related[0]["insight_id"] == "i2"
    assert "RELATED_TO" in driver.session_obj.query
    assert driver.session_obj.kwargs["insight_id"] == "i1"


def test_generate_insight_sub_query_returns_query(monkeypatch):
    monkeypatch.setattr("rag.retrieval.settings.OPENCODE_API_KEY", "test-key")
    def fake_opencode(model, prompt, timeout=90, **kwargs):
        return {"query": "find similar strategic shifts"}
    monkeypatch.setattr("rag.retrieval._chat_json_opencode", fake_opencode)
    monkeypatch.setattr("rag.retrieval.settings.MODEL_RETRIEVAL_QUERY_VARIANTS", "deepseek-v4-flash")

    from rag.retrieval import _generate_insight_sub_query
    result = _generate_insight_sub_query("what changed?", "The roadmap shifted focus from growth to efficiency")
    assert result == "find similar strategic shifts"


def test_expand_seed_insight_returns_related_and_second_hop(monkeypatch):
    from rag.retrieval import InsightSearchResult

    monkeypatch.setattr("rag.retrieval.settings.OPENCODE_API_KEY", "test-key")
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_RRF_K", 60)
    monkeypatch.setattr("rag.retrieval.settings.MODEL_RETRIEVAL_QUERY_VARIANTS", "deepseek-v4-flash")

    def fake_related(driver, insight_id, top_k=10):
        return [{"insight_id": "i2", "content": "related insight", "similarity": 0.92}]

    def fake_sub_query(original_query, insight, trace_logger=None):
        return "find similar strategic shifts"

    def fake_insight_search(query_text, *, vector, limit, min_score, conn, source_ids=None, filters=None):
        return [InsightSearchResult(
            score=0.85, insight="found insight", insight_id="i3",
            topics=["strategy"], sources=[]
        )]

    def fake_sources_and_topics(conn, insight_ids):
        return {}

    monkeypatch.setattr("rag.retrieval._load_related_insights", fake_related)
    monkeypatch.setattr("rag.retrieval._generate_insight_sub_query", fake_sub_query)
    monkeypatch.setattr("rag.retrieval.insight_hybrid_search", fake_insight_search)
    monkeypatch.setattr("rag.retrieval._fetch_insight_sources_and_topics", fake_sources_and_topics)
    monkeypatch.setattr("rag.retrieval.get_embeddings", lambda texts: [[0.1]*4096]*len(texts))

    from rag.retrieval import expand_seed_insight
    seed = InsightSearchResult(score=0.95, insight="seed insight", insight_id="i1", topics=[], sources=[])
    result = expand_seed_insight(seed, "what changed?", conn=object(), driver=object(), trace_logger=None)

    assert result["insight_id"] == "i1"
    assert result["sources"] == []
    assert len(result["related"]) == 2
    assert result["related"][0]["type"] == "first_hop"
    assert result["related"][0]["insights"][0]["insight_id"] == "i2"
    assert result["related"][0]["insights"][0]["sources"] == []
    assert result["related"][1]["type"] == "second_hop"
    assert result["related"][1]["sub_query"] == "find similar strategic shifts"
    assert result["related"][1]["insights"][0]["insight_id"] == "i3"
    assert "topics" not in result


def test_expand_seed_insight_batches_second_hop_embeddings(monkeypatch):
    from rag.retrieval import InsightSearchResult, expand_seed_insight

    related = [
        {"insight_id": "i2", "content": "first related", "similarity": 0.92},
        {"insight_id": "i3", "content": "second related", "similarity": 0.91},
    ]
    embedding_calls: list[list[str]] = []

    monkeypatch.setattr("rag.retrieval._load_related_insights", lambda *args, **kwargs: related)
    monkeypatch.setattr("rag.retrieval._fetch_insight_sources_and_topics", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        "rag.retrieval._generate_insight_sub_query",
        lambda original_query, insight, trace_logger=None: f"subquery for {insight}",
    )
    monkeypatch.setattr(
        "rag.retrieval.get_embeddings",
        lambda texts: embedding_calls.append(list(texts)) or [[0.1] * 3 for _ in texts],
    )
    monkeypatch.setattr("rag.retrieval.insight_hybrid_search", lambda *args, **kwargs: [])

    seed = InsightSearchResult(score=0.95, insight="seed insight", insight_id="i1", topics=[], sources=[])
    result = expand_seed_insight(seed, "what changed?", conn=object(), driver=object(), trace_logger=None)

    assert embedding_calls == [["subquery for first related", "subquery for second related"]]
    assert result["related"][0]["type"] == "first_hop"


def test_finalize_insight_results_sorts_by_score_and_slices(monkeypatch):
    expanded = [
        {"insight_id": "i1", "insight": "s1", "score": 0.9, "sources": [], "related": []},
        {"insight_id": "i2", "insight": "r1", "score": 0.85, "sources": [], "related": []},
        {"insight_id": "i3", "insight": "r2", "score": 0.7, "sources": [], "related": []},
    ]
    monkeypatch.setattr("rag.retrieval.rerank_candidates", lambda query, candidates, top_n, trace_logger=None: candidates)

    from rag.retrieval import finalize_insight_results
    results = finalize_insight_results("what changed?", expanded, result_count=2, trace_logger=None)

    assert len(results) == 2
    assert results[0]["insight_id"] == "i1"
    assert results[1]["insight_id"] == "i2"


def test_retrieve_returns_insights_alongside_chunks(monkeypatch):
    from rag.retrieval import InsightSearchResult, RetrievalCandidate

    monkeypatch.setattr("rag.retrieval.settings.OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("rag.retrieval.settings.OPENCODE_API_KEY", "test-key")
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_RRF_K", 60)
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_SEED_COUNT", 2)
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_RESULT_COUNT", 3)
    monkeypatch.setattr("rag.retrieval.settings.MODEL_RETRIEVAL_QUERY_VARIANTS", "deepseek-v4-flash")

    variants = {"original": "what changed", "hyde": "hypothetical"}
    monkeypatch.setattr("rag.retrieval.generate_query_variants", lambda q, **kw: variants)
    monkeypatch.setattr("rag.retrieval.generate_insight_query_variants", lambda q, **kw: variants)

    chunk = RetrievalCandidate("c1", "chunk text", "s1", "/p", {}, 0.9)
    insight = InsightSearchResult(0.88, "insight text", "i1", ["strategy"], [])
    monkeypatch.setattr("rag.retrieval.run_first_stage_retrieval", lambda **kw: [chunk])
    monkeypatch.setattr("rag.retrieval.run_insight_first_stage_retrieval", lambda **kw: [insight])
    monkeypatch.setattr("rag.retrieval.rerank_candidates", lambda q, c, **kw: c[:kw["top_n"]])
    monkeypatch.setattr("rag.retrieval.expand_seed_candidate", lambda *a, **kw: {
        "root": chunk, "related": [], "final_score": 0.9, "chunk_id": "c1", "chunk": "c",
        "source_id": "s1", "source_path": "/p", "source_metadata": {},
    })
    monkeypatch.setattr("rag.retrieval.expand_seed_insight", lambda *a, **kw: {
        "insight_id": "i1", "insight": "insight text", "score": 0.88, "sources": [], "related": [],
    })
    monkeypatch.setattr("rag.retrieval.finalize_root_results", lambda *a, **kw: [{
        "chunk_id": "c1", "chunk": "c", "score": 0.9, "source_id": "s1",
        "source_path": "/p", "source_metadata": {}, "related": [],
    }])
    monkeypatch.setattr("rag.retrieval.finalize_insight_results", lambda *a, **kw: [{
        "insight_id": "i1", "insight": "insight text", "score": 0.88, "sources": [], "related": [],
    }])
    monkeypatch.setattr("rag.retrieval.get_connection", lambda: NullConnection())
    monkeypatch.setattr("rag.retrieval._expand_neighbor_contexts", lambda conn, results: None)

    response = retrieve(
        query="what changed?", source_ids=[], filters={}, seed_count=2, result_count=3,
        rrf_k=60, entity_confidence_threshold=None, first_hop_similarity_threshold=None,
        second_hop_similarity_threshold=None, trace=False, trace_printer=None,
    )

    assert "retrieval_results" in response
    assert "insights" in response
    assert len(response["insights"]) > 0
    assert response["insights"][0]["insight_id"] == "i1"


def test_retrieve_seed_count_caps_insight_seed_expansion(monkeypatch):
    from rag.retrieval import InsightSearchResult

    monkeypatch.setattr("rag.retrieval.settings.OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("rag.retrieval.settings.OPENCODE_API_KEY", "test-key")
    monkeypatch.setattr("rag.retrieval.settings.RETRIEVAL_INSIGHT_SEED_COUNT", 5)
    monkeypatch.setattr("rag.retrieval.generate_query_variants", lambda q, **kw: {"original": q})
    monkeypatch.setattr("rag.retrieval.generate_insight_query_variants", lambda q, **kw: {"original": q})
    monkeypatch.setattr("rag.retrieval.run_first_stage_retrieval", lambda **kw: [])

    insights = [
        InsightSearchResult(0.9, "first insight", "i1", [], []),
        InsightSearchResult(0.8, "second insight", "i2", [], []),
    ]
    monkeypatch.setattr("rag.retrieval.run_insight_first_stage_retrieval", lambda **kw: insights)
    monkeypatch.setattr("rag.retrieval.rerank_candidates", lambda q, c, **kw: c[:kw["top_n"]])
    monkeypatch.setattr("rag.retrieval.get_connection", lambda: NullConnection())
    monkeypatch.setattr("rag.retrieval._expand_neighbor_contexts", lambda *a, **kw: None)

    expanded_ids: list[str] = []

    def fake_expand(seed, *args, **kwargs):
        expanded_ids.append(seed.insight_id)
        return {"insight_id": seed.insight_id, "insight": seed.insight, "score": seed.score, "sources": [], "related": []}

    monkeypatch.setattr("rag.retrieval.expand_seed_insight", fake_expand)
    monkeypatch.setattr("rag.retrieval.finalize_insight_results", lambda q, results, result_count, trace_logger=None: results)

    response = retrieve(
        query="insurance triage",
        source_ids=[],
        filters={},
        seed_count=1,
        result_count=1,
        rrf_k=60,
        entity_confidence_threshold=None,
        first_hop_similarity_threshold=None,
        second_hop_similarity_threshold=None,
        trace=False,
        trace_printer=None,
    )

    assert expanded_ids == ["i1"]
    assert [item["insight_id"] for item in response["insights"]] == ["i1"]

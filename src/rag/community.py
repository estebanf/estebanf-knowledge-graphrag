from __future__ import annotations

import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Optional

import igraph
import leidenalg
import requests

from rag import prompts
from rag.config import settings
from rag.db import get_connection, set_hnsw_ef_search
from rag.graph_db import get_graph_driver
from rag.retrieval import _expand_chunk_texts, _vector_literal, hybrid_search, resolve_retrieval_scope


@dataclass
class EntityNode:
    entity_id: str
    canonical_name: str
    entity_type: str
    source_ids: set[str] = field(default_factory=set)
    chunk_ids: set[str] = field(default_factory=set)


@dataclass
class ChunkResult:
    chunk_id: str
    source_id: str
    source_name: str
    entity_overlap_count: int
    score: float
    content: str


@dataclass
class ContributingSource:
    source_id: str
    source_name: str


@dataclass
class Community:
    community_id: str
    is_cross_source: bool
    entity_count: int
    entities: list[dict]
    contributing_sources: list[ContributingSource]
    chunks: list[ChunkResult]
    summary: str = ""


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0
    return dot / (mag_a * mag_b)


def _resolve_scope(
    scope_mode: str,
    source_ids: list[str],
    criteria: list[str],
    filters: dict[str, str],
    search_options: dict,
    retrieve_options: dict,
) -> tuple[list[str], list[dict]]:
    if scope_mode == "ids":
        resolved, excluded = _validate_scope_ids(source_ids)
        return resolved, excluded

    if scope_mode == "search":
        limit = search_options.get("limit", 10)
        min_score = search_options.get("min_score", 0.0)
        seen: set[str] = set()
        for criterion in criteria:
            for r in hybrid_search(criterion, limit=limit, min_score=min_score, filters=filters).chunks:
                seen.add(r.source_id)
        return list(seen), []

    if scope_mode == "retrieve":
        seen: set[str] = set()
        ordered: list[str] = []
        for criterion in criteria:
            resolved = resolve_retrieval_scope(
                query=criterion,
                source_ids=[],
                filters=filters,
                seed_count=retrieve_options.get("seed_count"),
                result_count=retrieve_options.get("result_count"),
                rrf_k=retrieve_options.get("rrf_k"),
                entity_confidence_threshold=retrieve_options.get("entity_confidence_threshold"),
                first_hop_similarity_threshold=retrieve_options.get("first_hop_similarity_threshold"),
                second_hop_similarity_threshold=retrieve_options.get("second_hop_similarity_threshold"),
                trace=retrieve_options.get("trace", False),
                trace_printer=None,
            )
            for source_id in resolved:
                if source_id in seen:
                    continue
                seen.add(source_id)
                ordered.append(source_id)
        return ordered, []

    raise ValueError(f"Unknown scope_mode: {scope_mode!r}")


def _validate_scope_ids(source_ids: list[str]) -> tuple[list[str], list[dict]]:
    if not source_ids:
        return [], []
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, deleted_at IS NOT NULL AS is_deleted FROM sources WHERE id = ANY(%s)",
            (source_ids,),
        ).fetchall()
    found = {str(row[0]): bool(row[1]) for row in rows}
    resolved: list[str] = []
    excluded: list[dict] = []
    for sid in dict.fromkeys(source_ids):
        if sid not in found:
            excluded.append({"source_id": sid, "reason": "not_found"})
        elif found[sid]:
            excluded.append({"source_id": sid, "reason": "deleted"})
        else:
            resolved.append(sid)
    return resolved, excluded


def _load_graph_data(
    source_ids: list[str],
) -> tuple[dict[str, EntityNode], dict[str, str], list[str]]:
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT c.id, c.source_id
               FROM chunks c
               JOIN sources s ON s.id = c.source_id
               WHERE c.source_id = ANY(%s) AND c.deleted_at IS NULL AND s.deleted_at IS NULL""",
            (source_ids,),
        ).fetchall()
    chunk_to_source: dict[str, str] = {str(row[0]): str(row[1]) for row in rows}

    if not chunk_to_source:
        return {}, {}, list(source_ids)

    chunk_ids = list(chunk_to_source.keys())
    with get_graph_driver() as driver:
        with driver.session() as session:
            records = session.run(
                """
                UNWIND $chunk_ids AS cid
                MATCH (c:Chunk {chunk_id: cid})-[:MENTIONS]->(e:Entity)
                RETURN cid, e.entity_id AS entity_id,
                       e.canonical_name AS canonical_name,
                       e.entity_type AS entity_type
                """,
                chunk_ids=chunk_ids,
            ).data()

    entities: dict[str, EntityNode] = {}
    connected_sources: set[str] = set()

    for rec in records:
        eid = rec["entity_id"]
        cid = rec["cid"]
        sid = chunk_to_source.get(cid, "")
        if eid not in entities:
            entities[eid] = EntityNode(
                entity_id=eid,
                canonical_name=rec["canonical_name"],
                entity_type=rec["entity_type"],
            )
        entities[eid].chunk_ids.add(cid)
        entities[eid].source_ids.add(sid)
        connected_sources.add(sid)

    excluded = [sid for sid in source_ids if sid not in connected_sources]
    return entities, chunk_to_source, excluded


def _load_entity_embeddings(entity_ids: list[str]) -> dict[str, list[float]]:
    if not entity_ids:
        return {}
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, embedding FROM entities WHERE id = ANY(%s) AND embedding IS NOT NULL",
            (entity_ids,),
        ).fetchall()
    result: dict[str, list[float]] = {}
    for row in rows:
        emb = row[1]
        if emb is None:
            continue
        if isinstance(emb, str):
            emb = [float(x) for x in emb.strip("[]").split(",")]
        result[str(row[0])] = list(emb)
    return result


def _load_cross_source_semantic_edges(
    entities: dict[str, EntityNode],
    idx: dict[str, int],
    embeddings: dict[str, list[float]],
    semantic_threshold: float,
    top_k: int,
    max_queries: int,
) -> dict[tuple[int, int], float]:
    entity_ids = list(idx.keys())
    result: dict[tuple[int, int], float] = {}

    with get_connection() as conn:
        cache_rows = conn.execute(
            """SELECT entity_a, entity_b, similarity
               FROM entity_semantic_edges
               WHERE entity_a = ANY(%s) AND entity_b = ANY(%s)""",
            (entity_ids, entity_ids),
        ).fetchall()
    cached_pairs: set[tuple[str, str]] = set()
    for row in cache_rows:
        a, b = str(row[0]), str(row[1])
        if a not in idx or b not in idx:
            continue
        if entities[a].source_ids & entities[b].source_ids:
            continue
        key = (min(idx[a], idx[b]), max(idx[a], idx[b]))
        if key not in result:
            result[key] = float(row[2])
        cached_pairs.add((a, b))
        cached_pairs.add((b, a))

    candidates = [eid for eid in embeddings if eid in idx]
    if len(candidates) > max_queries:
        candidates.sort(key=lambda eid: len(entities[eid].chunk_ids), reverse=True)
        candidates = candidates[:max_queries]

    new_edges: list[tuple[str, str, float]] = []
    prefetch = settings.COMMUNITY_EDGE_CACHE_PREFETCH

    with get_connection() as conn:
        for a_id in candidates:
            has_cache = any((a_id, b_id) in cached_pairs for b_id in entity_ids)
            if has_cache and not any((a_id, eid) not in cached_pairs and eid != a_id for eid in entity_ids if eid in idx):
                continue

            vector_param = _vector_literal(embeddings[a_id])
            if prefetch > top_k:
                set_hnsw_ef_search(conn, prefetch)
                rows = conn.execute(
                    """
                    WITH prefilter AS MATERIALIZED (
                        SELECT id
                        FROM entities
                        WHERE id = ANY(%s)
                          AND id <> %s
                          AND embedding IS NOT NULL
                        ORDER BY binary_quantize(embedding)::bit(4096) <~> binary_quantize(%s::vector)::bit(4096)
                        LIMIT %s
                    )
                    SELECT p.id, (1 - (e.embedding <=> %s::vector)) AS sim
                    FROM prefilter p
                    JOIN entities e ON e.id = p.id
                    ORDER BY e.embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (entity_ids, a_id, vector_param, prefetch, vector_param, vector_param, top_k),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, 1 - (embedding <=> %s::vector) AS sim
                    FROM entities
                    WHERE id = ANY(%s)
                      AND id <> %s
                      AND embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (vector_param, entity_ids, a_id, vector_param, top_k),
                ).fetchall()

            for row in rows:
                b_id = str(row[0])
                sim = float(row[1])
                if sim < semantic_threshold:
                    continue
                if b_id not in idx:
                    continue
                if (a_id, b_id) in cached_pairs:
                    continue
                if entities[a_id].source_ids & entities[b_id].source_ids:
                    continue
                key = (min(idx[a_id], idx[b_id]), max(idx[a_id], idx[b_id]))
                if key not in result:
                    result[key] = sim * 0.5
                norm_a, norm_b = (a_id, b_id) if a_id < b_id else (b_id, a_id)
                new_edges.append((norm_a, norm_b, sim))

    if new_edges:
        with get_connection() as conn:
            for ea, eb, sim in new_edges:
                conn.execute(
                    """INSERT INTO entity_semantic_edges (entity_a, entity_b, similarity)
                       VALUES (%s, %s, %s)
                       ON CONFLICT DO NOTHING""",
                    (ea, eb, sim),
                )
            conn.commit()

    return result


def _virtual_resolve(
    entities: dict[str, EntityNode],
    threshold: float,
) -> tuple[dict[str, str], list[dict]]:
    if threshold <= 0:
        return {}, []

    entity_ids = list(entities.keys())
    if len(entity_ids) < 2:
        return {}, []

    embeddings = _load_entity_embeddings(entity_ids)
    if not embeddings:
        return {}, []

    entity_list = [eid for eid in entity_ids if eid in embeddings]
    idx = {eid: i for i, eid in enumerate(entity_list)}
    prefetch = settings.COMMUNITY_EDGE_CACHE_PREFETCH

    pairs: list[tuple[str, str, float]] = []
    with get_connection() as conn:
        for a_id in entity_list:
            vector_param = _vector_literal(embeddings[a_id])
            if prefetch > 0:
                set_hnsw_ef_search(conn, prefetch)
                rows = conn.execute(
                    """
                    WITH prefilter AS MATERIALIZED (
                        SELECT id
                        FROM entities
                        WHERE id = ANY(%s)
                          AND id <> %s
                          AND embedding IS NOT NULL
                        ORDER BY binary_quantize(embedding)::bit(4096) <~> binary_quantize(%s::vector)::bit(4096)
                        LIMIT %s
                    )
                    SELECT p.id, (1 - (e.embedding <=> %s::vector)) AS sim
                    FROM prefilter p
                    JOIN entities e ON e.id = p.id
                    ORDER BY e.embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (entity_ids, a_id, vector_param, prefetch, vector_param, vector_param, prefetch),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, 1 - (embedding <=> %s::vector) AS sim
                    FROM entities
                    WHERE id = ANY(%s)
                      AND id <> %s
                      AND embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (vector_param, entity_ids, a_id, vector_param, prefetch),
                ).fetchall()
            for row in rows:
                b_id = str(row[0])
                sim = float(row[1])
                if sim >= threshold and b_id in idx:
                    pairs.append((a_id, b_id, sim))

    if not pairs:
        return {}, []

    parent: dict[str, str] = {}
    def find(x):
        if x not in parent:
            parent[x] = x
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for a_id, b_id, _ in pairs:
        union(a_id, b_id)

    clusters: dict[str, set[str]] = defaultdict(set)
    for eid in entity_list:
        clusters[find(eid)].add(eid)

    merge_map: dict[str, str] = {}
    virtual_merges: list[dict] = []

    for cluster in clusters.values():
        if len(cluster) < 2:
            continue
        members = list(cluster)
        members.sort(key=lambda eid: (
            0 if embeddings.get(eid) is not None else 1,
            entities[eid].created_at if hasattr(entities[eid], 'created_at') else "",
        ))
        rep = members[0]
        for eid in members:
            if eid != rep:
                merge_map[eid] = rep
        virtual_merges.append({
            "representative_id": rep,
            "merged_ids": [eid for eid in members if eid != rep],
            "canonical_names": [entities[eid].canonical_name for eid in members],
        })

    return merge_map, virtual_merges


def _build_igraph(
    entities: dict[str, EntityNode],
    chunk_to_source: dict[str, str],
    semantic_threshold: float,
    source_cooc_weight: float,
    cross_source_top_k: int = 10,
    max_cross_source_queries: int = 5000,
) -> igraph.Graph:
    entity_ids = list(entities.keys())
    idx = {eid: i for i, eid in enumerate(entity_ids)}
    g = igraph.Graph(n=len(entity_ids), directed=False)
    g.vs["entity_id"] = entity_ids

    chunk_entities: dict[str, set[str]] = defaultdict(set)
    for eid, node in entities.items():
        for cid in node.chunk_ids:
            chunk_entities[cid].add(eid)

    entity_degree = {eid: len(node.chunk_ids) for eid, node in entities.items()}
    edge_weights: dict[tuple[int, int], float] = {}

    for cid, chunk_eid_set in chunk_entities.items():
        chunk_eid_list = list(chunk_eid_set)
        for i in range(len(chunk_eid_list)):
            for j in range(i + 1, len(chunk_eid_list)):
                a, b = chunk_eid_list[i], chunk_eid_list[j]
                da, db = entity_degree[a], entity_degree[b]
                if da == 0 or db == 0:
                    continue
                base = 1.0 / math.sqrt(da * db)
                cross = 0 if entities[a].source_ids & entities[b].source_ids else 1
                w = base * (1 + 0.5 * cross)
                key = (min(idx[a], idx[b]), max(idx[a], idx[b]))
                edge_weights[key] = edge_weights.get(key, 0.0) + w

    source_entities: dict[str, set[str]] = defaultdict(set)
    for eid, node in entities.items():
        for sid in node.source_ids:
            source_entities[sid].add(eid)

    # Weak fallback: connect entities that share a source but no chunk co-occurrence.
    # Only useful for small sources — large ones are already well-connected via chunks.
    for src_eids in source_entities.values():
        src_list = list(src_eids)
        if len(src_list) > 60:
            continue
        for i in range(len(src_list)):
            for j in range(i + 1, len(src_list)):
                a, b = src_list[i], src_list[j]
                key = (min(idx[a], idx[b]), max(idx[a], idx[b]))
                if key not in edge_weights:
                    edge_weights[key] = source_cooc_weight

    embeddings = _load_entity_embeddings(entity_ids)
    semantic_edges = _load_cross_source_semantic_edges(
        entities, idx, embeddings,
        semantic_threshold, cross_source_top_k, max_cross_source_queries,
    )
    for key, weight in semantic_edges.items():
        if key in edge_weights:
            continue
        edge_weights[key] = weight

    if edge_weights:
        edges = list(edge_weights.keys())
        g.add_edges(edges)
        g.es["weight"] = [edge_weights[e] for e in edges]

    return g


def _run_leiden(g: igraph.Graph, min_community_size: int, resolution: float = 1.0) -> list[list[str]]:
    if g.vcount() == 0:
        return []

    weights = "weight" if g.ecount() > 0 else None
    partition = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        weights=weights,
        resolution_parameter=resolution,
        seed=42,
    )

    return [
        [g.vs[i]["entity_id"] for i in membership]
        for membership in partition
        if len(membership) >= min_community_size
    ]


def _load_source_names(source_ids: list[str]) -> dict[str, str]:
    if not source_ids:
        return {}
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, name FROM sources WHERE id = ANY(%s)",
            (source_ids,),
        ).fetchall()
    return {str(row[0]): (row[1] or "") for row in rows}


def _score_and_select_chunks(
    community_entity_ids: list[str],
    entities: dict[str, EntityNode],
    chunk_to_source: dict[str, str],
    source_names: dict[str, str],
    cutoff: float,
    top_k: int,
) -> list[ChunkResult]:
    entity_count = len(community_entity_ids)
    if entity_count == 0:
        return []

    chunk_entity_hits: dict[str, set[str]] = defaultdict(set)
    for eid in community_entity_ids:
        if eid in entities:
            for cid in entities[eid].chunk_ids:
                chunk_entity_hits[cid].add(eid)

    chunk_ids_needed = list(chunk_entity_hits.keys())
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, content FROM chunks WHERE id = ANY(%s) AND deleted_at IS NULL",
            (chunk_ids_needed,),
        ).fetchall()
        chunk_content: dict[str, str] = {str(row[0]): row[1] for row in rows}

        scored: list[ChunkResult] = []
        for cid, hit_entities in chunk_entity_hits.items():
            overlap = len(hit_entities)
            score = (overlap ** 2) / entity_count
            if score < cutoff:
                continue
            sid = chunk_to_source.get(cid, "")
            scored.append(ChunkResult(
                chunk_id=cid,
                source_id=sid,
                source_name=source_names.get(sid, ""),
                entity_overlap_count=overlap,
                score=score,
                content=chunk_content.get(cid, ""),
            ))

        if scored:
            expanded_content = _expand_chunk_texts(conn, [chunk.chunk_id for chunk in scored])
            for chunk in scored:
                chunk.content = expanded_content.get(chunk.chunk_id, chunk.content)

    unique_sources = {c.source_id for c in scored}
    if len(unique_sources) <= 1:
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]

    by_source: dict[str, list[ChunkResult]] = defaultdict(list)
    for c in scored:
        by_source[c.source_id].append(c)
    for src_list in by_source.values():
        src_list.sort(key=lambda c: c.score, reverse=True)

    source_order = sorted(by_source.keys(), key=lambda s: by_source[s][0].score, reverse=True)
    pointers = {s: 0 for s in source_order}
    result: list[ChunkResult] = []
    while len(result) < top_k:
        added_any = False
        for sid in source_order:
            p = pointers[sid]
            if p < len(by_source[sid]):
                result.append(by_source[sid][p])
                pointers[sid] += 1
                added_any = True
                if len(result) >= top_k:
                    break
        if not added_any:
            break
    return result


def _summarize_community(community: Community, model: str) -> str:
    if not settings.OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY is required for summarization")

    chunk_texts = "\n\n---\n\n".join(
        f"[Source: {c.source_name}]\n{c.content}" for c in community.chunks
    )
    prompt = settings.COMMUNITY_SUMMARIZATION_PROMPT or prompts.COMMUNITY_SUMMARIZATION
    full_prompt = f"{prompt}\n\n<chunks>\n{chunk_texts}\n</chunks>"

    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {settings.OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
        json={"model": model, "messages": [{"role": "user", "content": full_prompt}]},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def detect_communities(
    *,
    scope_mode: str,
    source_ids: list[str],
    criteria: list[str],
    filters: dict[str, str],
    search_options: dict,
    retrieve_options: dict,
    semantic_threshold: Optional[float] = None,
    source_cooc_weight: Optional[float] = None,
    cutoff: Optional[float] = None,
    min_community_size: Optional[int] = None,
    top_k_chunks: Optional[int] = None,
    summarize_model: Optional[str] = None,
    cross_source_top_k: Optional[int] = None,
    max_cross_source_queries: Optional[int] = None,
    resolution: Optional[float] = None,
    virtual_merge_threshold: Optional[float] = None,
) -> dict:
    sem_threshold = semantic_threshold if semantic_threshold is not None else settings.COMMUNITY_SEMANTIC_THRESHOLD
    cooc_weight = source_cooc_weight if source_cooc_weight is not None else settings.COMMUNITY_SOURCE_COOC_WEIGHT
    _cutoff = cutoff if cutoff is not None else settings.COMMUNITY_CUTOFF
    min_size = min_community_size if min_community_size is not None else settings.COMMUNITY_MIN_COMMUNITY_SIZE
    top_k = top_k_chunks if top_k_chunks is not None else settings.COMMUNITY_TOP_K_CHUNKS
    _cross_top_k = cross_source_top_k if cross_source_top_k is not None else settings.COMMUNITY_CROSS_SOURCE_TOP_K
    _max_queries = max_cross_source_queries if max_cross_source_queries is not None else settings.COMMUNITY_MAX_CROSS_SOURCE_QUERIES
    _resolution = resolution if resolution is not None else settings.COMMUNITY_RESOLUTION
    _virt_threshold = virtual_merge_threshold if virtual_merge_threshold is not None else settings.COMMUNITY_VIRTUAL_MERGE_THRESHOLD

    resolved_ids, scope_excluded = _resolve_scope(scope_mode, source_ids, criteria, filters, search_options, retrieve_options)
    if not resolved_ids:
        raise ValueError("scope resolved to zero sources")
    entities, chunk_to_source, excluded_ids = _load_graph_data(resolved_ids)
    source_names = _load_source_names(resolved_ids)

    merge_map, virtual_merges = _virtual_resolve(entities, _virt_threshold)

    if merge_map:
        merged_entities: dict[str, EntityNode] = {}
        for eid, node in entities.items():
            rep = merge_map.get(eid, eid)
            if rep not in merged_entities:
                merged_entities[rep] = EntityNode(
                    entity_id=rep,
                    canonical_name=entities[rep].canonical_name,
                    entity_type=entities[rep].entity_type,
                )
            merged_entities[rep].chunk_ids.update(node.chunk_ids)
            merged_entities[rep].source_ids.update(node.source_ids)
        entities = merged_entities

    g = _build_igraph(entities, chunk_to_source, sem_threshold, cooc_weight, _cross_top_k, _max_queries)
    community_lists = _run_leiden(g, min_size, _resolution)

    communities: list[Community] = []
    for i, eid_list in enumerate(community_lists):
        all_sources: set[str] = set()
        for eid in eid_list:
            if eid in entities:
                all_sources.update(entities[eid].source_ids)

        chunks = _score_and_select_chunks(eid_list, entities, chunk_to_source, source_names, _cutoff, top_k)
        community = Community(
            community_id=str(i),
            is_cross_source=len(all_sources) > 1,
            entity_count=len(eid_list),
            entities=[
                {
                    "entity_id": entities[eid].entity_id,
                    "canonical_name": entities[eid].canonical_name,
                    "entity_type": entities[eid].entity_type,
                }
                for eid in eid_list if eid in entities
            ],
            contributing_sources=[
                ContributingSource(source_id=sid, source_name=source_names.get(sid, ""))
                for sid in sorted(all_sources)
            ],
            chunks=chunks,
        )
        communities.append(community)

    communities.sort(key=lambda c: (not c.is_cross_source, -c.entity_count))

    if summarize_model:
        max_workers = settings.COMMUNITY_SUMMARY_MAX_WORKERS
        if max_workers > 1 and len(communities) > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {
                    pool.submit(_summarize_community, c, summarize_model): c
                    for c in communities
                }
                for future in as_completed(futures):
                    community = futures[future]
                    try:
                        community.summary = future.result()
                    except Exception:
                        community.summary = ""
        else:
            for community in communities:
                try:
                    community.summary = _summarize_community(community, summarize_model)
                except Exception:
                    community.summary = ""

    return {
        "metadata": {
            "scope_mode": scope_mode,
            "source_count": len(resolved_ids),
            "sources_excluded": scope_excluded + [
                {"source_id": sid, "reason": "no entity connections"}
                for sid in excluded_ids
            ],
            "parameters": {
                "semantic_threshold": sem_threshold,
                "source_cooc_weight": cooc_weight,
                "cutoff": _cutoff,
                "min_community_size": min_size,
                "top_k_chunks": top_k,
                "cross_source_top_k": _cross_top_k,
                "max_cross_source_queries": _max_queries,
                "resolution": _resolution,
            },
            "virtual_merges": virtual_merges,
        },
        "communities": [
            {
                "community_id": c.community_id,
                "is_cross_source": c.is_cross_source,
                "entity_count": c.entity_count,
                "entities": c.entities,
                "contributing_sources": [
                    {"source_id": cs.source_id, "source_name": cs.source_name}
                    for cs in c.contributing_sources
                ],
                "chunks": [
                    {
                        "chunk_id": ch.chunk_id,
                        "source_id": ch.source_id,
                        "source_name": ch.source_name,
                        "entity_overlap_count": ch.entity_overlap_count,
                        "score": ch.score,
                        "content": ch.content,
                    }
                    for ch in c.chunks
                ],
                "summary": c.summary,
            }
            for c in communities
        ],
    }

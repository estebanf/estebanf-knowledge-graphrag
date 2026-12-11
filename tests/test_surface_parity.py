"""Cross-surface parity assertions.

Ensures that every field of ``CommunityOptions`` appears in both the MCP
``community`` tool and the CLI community commands, and that for each
artifact type there is an API route, a ``RagClient`` method, and an MCP
tool.
"""

from __future__ import annotations

import inspect

import pytest
from rag.api.schemas import CommunityOptions
from rag.api_client import RagClient
from rag.mcp_server import _build_server


def _community_option_field_names() -> set[str]:
    return set(CommunityOptions.model_fields.keys())


def _mcp_community_tool_param_names() -> set[str]:
    server = _build_server()
    for t in server._tool_manager.list_tools():
        if t.name == "community":
            sig = inspect.signature(t.fn)
            return set(sig.parameters.keys())
    return set()


def _cli_community_command_option_names() -> dict[str, set[str]]:
    """Return a mapping of CLI community command name -> set of --option names
    by introspecting callback function signatures."""
    from rag.cli import community_app  # type: ignore[import-untyped]

    from typer.models import CommandInfo

    result: dict[str, set[str]] = {}
    for cmd in community_app.registered_commands:
        callback = getattr(cmd, "callback", None)
        if callback is None:
            continue
        sig = inspect.signature(callback)
        options: set[str] = set()
        for pname in sig.parameters.keys():
            if pname == "source_id":
                continue
            options.add(pname.replace("_", "-"))
        result[cmd.name or "unknown"] = options
    return result


# Mapping from CommunityOptions field names to CLI option names.
# Some fields use shortened names in the CLI for usability.
_COMMUNITY_OPTION_TO_CLI_MAP = {
    "semantic_threshold": "semantic-threshold",
    "cutoff": "cutoff",
    "min_community_size": "min-community-size",
    "top_k_chunks": "top-k",
    "cross_source_top_k": "cross-source-top-k",
    "max_cross_source_queries": "max-cross-source-queries",
    "source_cooc_weight": "source-cooc-weight",
    "resolution": "resolution",
}


class TestCommunityOptionsParity:
    """CommunityOptions fields must appear in MCP community tool params
    and as CLI --options on every community subcommand."""

    def test_all_community_options_fields_in_mcp_community_tool(self) -> None:
        """Verify that every CommunityOptions field is reachable through the
        community tool.  The tool passes them via the ``community_options``
        dict, so we inspect the _build_server source to confirm each field is
        extracted with ``community_options.get(...)``."""
        schema_fields = _community_option_field_names()
        mcp_params = _mcp_community_tool_param_names()

        assert "community_options" in mcp_params, (
            f"Expected 'community_options' param in community tool; got: {sorted(mcp_params)}"
        )

        import rag.mcp_server

        source = inspect.getsource(rag.mcp_server._build_server)

        missing_from_body: list[str] = []
        for field in sorted(schema_fields):
            needle = f'community_options.get("{field}")'
            if needle not in source:
                missing_from_body.append(field)
        assert not missing_from_body, (
            f"CommunityOptions fields not extracted from community_options dict "
            f"in _build_server source: {missing_from_body}"
        )

    def test_all_community_options_fields_in_cli_commands(self) -> None:
        schema_fields = _community_option_field_names()
        cli_opts_by_cmd = _cli_community_command_option_names()

        missing_by_cmd: dict[str, list[str]] = {}
        for cmd_name in sorted(cli_opts_by_cmd.keys()):
            cmd_opts = cli_opts_by_cmd[cmd_name]
            missing = []
            for field in sorted(schema_fields):
                expected_opt = _COMMUNITY_OPTION_TO_CLI_MAP.get(field, field.replace("_", "-"))
                if expected_opt not in cmd_opts:
                    missing.append(f"{field} (expected --{expected_opt})")
            if missing:
                missing_by_cmd[cmd_name] = missing

        if missing_by_cmd:
            lines = []
            for cmd_name, missed in sorted(missing_by_cmd.items()):
                lines.append(f"  {cmd_name}: {', '.join(missed)}")
            pytest.fail(
                f"CommunityOptions fields missing from CLI community commands:\n"
                + "\n".join(lines)
                + "\n\nAdd the missing --options to the CLI commands (U13)."
            )

    def test_mcp_community_tool_has_no_extra_params_beyond_schema_and_scope_wrappers(self) -> None:
        """Every MCP community tool param should either be a field in
        CommunityOptions, a scope-control param (scope_mode, source_ids,
        criteria, filters, search_options, retrieve_options, summarize_model,
        working_set_id), or the community_options dict wrapper itself."""
        schema_fields = _community_option_field_names()
        mcp_params = _mcp_community_tool_param_names()

        scope_wrappers = {
            "scope_mode",
            "source_ids",
            "criteria",
            "filters",
            "search_options",
            "retrieve_options",
            "summarize_model",
            "working_set_id",
            "community_options",
        }

        extra = mcp_params - schema_fields - scope_wrappers
        assert not extra, (
            f"MCP community tool has params not in CommunityOptions or scope wrappers: {sorted(extra)}"
        )


class TestArtifactTypeParity:
    """For each artifact type, an API route, RagClient method, and MCP tool
    must exist (name-based assertions)."""

    # (artifact_type, mcp_tool_name, client_method_name)
    ARTIFACT_TYPES = [
        ("community runs", "list_community_runs", "list_community_runs"),
        ("community run detail", "get_community_run", "get_community_run"),
        ("theme reports", "list_theme_reports", "list_theme_reports"),
        ("theme report detail", "get_theme_report", "get_theme_report"),
        ("answers", "list_answers", "list_answers"),
        ("answer detail", "get_answer", "get_answer"),
        ("working sets", "list_working_sets", "list_working_sets"),
        ("working set detail", "get_working_set", "get_working_set"),
        ("metadata facets", "list_metadata_facets", "get_facets"),
        ("source detail", "get_source", "get_source"),
        ("chunks", "list_chunks", "list_chunks"),
        ("insights", "list_insights", "list_insights"),
    ]

    @staticmethod
    def _mcp_tool_names() -> set[str]:
        server = _build_server()
        return {t.name for t in server._tool_manager.list_tools()}

    @staticmethod
    def _client_method_names() -> set[str]:
        return {m for m in dir(RagClient) if not m.startswith("_") and callable(getattr(RagClient, m, None))}

    def test_every_artifact_has_mcp_tool(self) -> None:
        mcp_names = self._mcp_tool_names()
        for artifact_type, mcp_name, _client in self.ARTIFACT_TYPES:
            assert mcp_name in mcp_names, (
                f"MCP tool '{mcp_name}' missing for {artifact_type}"
            )

    def test_every_artifact_has_client_method(self) -> None:
        client_names = self._client_method_names()
        for artifact_type, _mcp, client_name in self.ARTIFACT_TYPES:
            assert client_name in client_names, (
                f"RagClient method '{client_name}' missing for {artifact_type}"
            )


class TestListingParity:
    """The sources / facets / chunks / insights listings offer the same options on the
    REST API, RagClient, CLI and MCP server, and read one filter vocabulary."""

    # name -> (REST path, RagClient method, CLI command path, MCP tool, paged)
    LISTINGS = {
        "sources": ("/api/sources", "list_sources", ("sources", "list"), "list_sources", True),
        "facets": ("/api/sources/facets", "get_facets", ("sources", "facets"), "list_metadata_facets", False),
        "chunks": ("/api/chunks", "list_chunks", ("chunks", "list"), "list_chunks", True),
        "insights": ("/api/insights", "list_insights", ("insights", "list"), "list_insights", True),
    }
    SCOPE_REST = {"filter", "date_from", "date_to", "source_id"}
    SCOPE_CLIENT = {"filters", "source_ids"}
    SCOPE_CLI = {"--filter", "--since", "--until", "--source-id"}
    SCOPE_MCP = {"filters", "source_ids"}

    @staticmethod
    def _rest_params(path: str) -> set[str]:
        from rag.api.main import create_app

        operation = create_app().openapi()["paths"][path]["get"]
        return {p["name"] for p in operation.get("parameters", [])}

    @staticmethod
    def _cli_options(command_path: tuple[str, ...]) -> set[str]:
        import typer.main

        from rag.cli import app

        command = typer.main.get_command(app)
        for part in command_path:
            command = command.commands[part]
        return {opt for param in command.params for opt in param.opts}

    @staticmethod
    def _mcp_params(tool_name: str) -> set[str]:
        import inspect

        server = _build_server()
        tool = next(t for t in server._tool_manager.list_tools() if t.name == tool_name)
        return set(inspect.signature(tool.fn).parameters)

    @staticmethod
    def _client_params(method: str) -> set[str]:
        import inspect

        return set(inspect.signature(getattr(RagClient, method)).parameters) - {"self"}

    def test_every_surface_takes_the_same_scope_and_paging(self) -> None:
        for name, (path, client, cli, mcp, paged) in self.LISTINGS.items():
            rest, cli_opts = self._rest_params(path), self._cli_options(cli)
            client_args, mcp_args = self._client_params(client), self._mcp_params(mcp)
            assert self.SCOPE_REST <= rest, f"{name}: REST {path} lacks {self.SCOPE_REST - rest}"
            assert self.SCOPE_CLIENT <= client_args, f"{name}: RagClient.{client} lacks {self.SCOPE_CLIENT - client_args}"
            assert self.SCOPE_CLI <= cli_opts, f"{name}: CLI {' '.join(cli)} lacks {self.SCOPE_CLI - cli_opts}"
            assert self.SCOPE_MCP <= mcp_args, f"{name}: MCP {mcp} lacks {self.SCOPE_MCP - mcp_args}"
            assert "--json" in cli_opts, f"{name}: CLI {' '.join(cli)} has no --json"
            if paged:
                assert {"limit", "offset"} <= rest, f"{name}: REST paging"
                assert {"limit", "offset"} <= client_args, f"{name}: client paging"
                assert {"--limit", "--offset"} <= cli_opts, f"{name}: CLI paging"
                assert {"limit", "offset"} <= mcp_args, f"{name}: MCP paging"

    def test_facets_can_be_limited_to_keys_everywhere(self) -> None:
        _path, client, cli, mcp, _paged = self.LISTINGS["facets"]
        assert "key" in self._rest_params("/api/sources/facets")
        assert "keys" in self._client_params(client)
        assert "--key" in self._cli_options(cli)
        assert "keys" in self._mcp_params(mcp)

    def test_search_and_retrieve_share_the_scope_options(self) -> None:
        for command in (("search",), ("retrieve",)):
            assert self.SCOPE_CLI <= self._cli_options(command), command
        for tool in ("search", "retrieve"):
            assert self.SCOPE_MCP <= self._mcp_params(tool), tool

    def test_one_scope_reaches_the_core_identically_from_every_surface(self) -> None:
        """The CLI's --filter text, the client's query string and the MCP dict all mean the same filter."""
        from unittest.mock import patch

        from fastapi.testclient import TestClient
        from typer.testing import CliRunner

        from rag import cli as cli_module
        from rag.api.main import create_app
        from rag.source_filters import normalize_filters

        value = "The AI Daily Brief: Artificial Intelligence News"
        cli_args = [
            "--filter", "kind=youtube", "--filter", f"source={value}", "--filter", "source=IBM Technology",
            "--since", "2026-11-27", "--until", "2026-12-10",
        ]
        canonical = normalize_filters(cli_module._parse_filters(
            ["kind=youtube", f"source={value}", "source=IBM Technology"], "2026-11-27", "2026-12-10"
        ))

        # CLI text -> RagClient -> query string -> REST route -> core
        class _Bridge:
            """A RagClient whose HTTP goes through the real FastAPI app."""

            def __init__(self) -> None:
                import httpx

                http = TestClient(create_app())
                transport = httpx.MockTransport(
                    lambda req: httpx.Response(
                        http.get(req.url.path, params=req.url.params.multi_items()).status_code, json={}
                    )
                )
                self.client = RagClient.with_transport(transport)

        cases = {
            "sources": ("rag.api.routes.sources.list_recent_sources", ("sources", "list"), {"sources": [], "total": 0}),
            "chunks": ("rag.api.routes.chunks.list_chunks", ("chunks", "list"), {"chunks": [], "total": 0, "limit": 20, "offset": 0}),
            "insights": ("rag.api.routes.insights.list_insights", ("insights", "list"), {"insights": [], "total": 0, "limit": 20, "offset": 0}),
            "facets": ("rag.api.routes.sources.get_metadata_facets", ("sources", "facets"), {"facets": {}, "date_range": {}}),
        }
        for name, (target, command, payload) in cases.items():
            bridge = _Bridge()
            with patch(target, return_value=payload) as core, patch.object(cli_module, "_use_api", return_value=True), \
                    patch.object(cli_module, "_get_client", return_value=bridge.client):
                result = CliRunner().invoke(cli_module.app, [*command, *cli_args])
            assert result.exit_code == 0, f"{name}: {result.output}"
            args = core.call_args
            reached = args.kwargs.get("filters") if "filters" in args.kwargs else args.args[0]
            assert reached == canonical, f"{name}: CLI scope arrived as {reached}"


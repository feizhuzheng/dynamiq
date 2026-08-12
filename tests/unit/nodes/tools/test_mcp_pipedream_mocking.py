"""Mock-execution coverage for the two tool families most likely to have real side effects.

MCP servers and Pipedream actions reach external systems — GitHub, Slack, databases, SaaS
apps — so they are the tools a dry run most needs to hold back. MCP has a wrinkle: the
``MCPServer`` node on a canvas is a discovery wrapper that never executes, and the tools that
do execute are constructed by it at discovery time.
"""

import contextlib
from unittest.mock import patch

import pytest

from dynamiq.connections.connections import PipedreamOAuth2
from dynamiq.nodes.tools.human_feedback import HumanFeedbackTool
from dynamiq.nodes.tools.mcp import MCPServer, MCPSse, MCPTool, ServerMetadata
from dynamiq.nodes.tools.pipedream import Pipedream
from dynamiq.runnables import RunnableConfig, RunnableStatus
from dynamiq.types.mocking import MockConfig, MockPolicy, RunMockConfig


class FakeMCPTool:
    def __init__(self, name):
        self.name = name
        self.description = f"{name} description"
        self.inputSchema = {"type": "object", "properties": {"q": {"type": "string"}}}


def patch_discovery(*tool_names):
    """Patch the connection and session so `initialize_tools` discovers `tool_names`."""

    @contextlib.asynccontextmanager
    async def fake_connect(self):
        yield (object(), object())

    class FakeToolList:
        tools = [FakeMCPTool(name) for name in tool_names]

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def initialize(self):
            return None

        async def list_tools(self):
            return FakeToolList()

    return (
        patch.object(MCPSse, "connect", new=fake_connect),
        patch("dynamiq.nodes.tools.mcp.ClientSession", return_value=FakeSession()),
    )


def build_mcp_tool(**kwargs) -> MCPTool:
    return MCPTool(
        name="create_issue",
        description="Opens a GitHub issue.",
        json_input_schema={"type": "object", "properties": {"title": {"type": "string"}}},
        connection=MCPSse(url="https://example.com/"),
        server_metadata=ServerMetadata(id="srv", name="github", description="GitHub MCP"),
        **kwargs,
    )


class TestMCPToolMocking:
    def test_mocked_mcp_tool_never_reaches_the_server(self):
        tool = build_mcp_tool(mock=MockConfig(enabled=True, response="issue #1 created"))

        with patch.object(MCPTool, "execute", side_effect=AssertionError("MCP server was contacted")):
            result = tool.run(input_data={"title": "bug"})

        assert result.status == RunnableStatus.SUCCESS
        assert result.output["content"] == "[MOCKED] issue #1 created"
        assert result.output["is_mocked"] is True

    @pytest.mark.asyncio
    async def test_mocked_mcp_tool_is_suppressed_on_the_async_path(self):
        """MCPTool has a native execute_async, so it takes the async seam."""
        tool = build_mcp_tool(mock=MockConfig(enabled=True))

        with patch.object(MCPTool, "execute_async", side_effect=AssertionError("MCP server was contacted")):
            result = await tool.run_async(input_data={"title": "bug"})

        assert result.output["is_mocked"] is True

    def test_run_level_policy_sweeps_in_mcp_tools(self):
        tool = build_mcp_tool()

        with patch.object(MCPTool, "execute", side_effect=AssertionError("MCP server was contacted")):
            result = tool.run(
                input_data={"title": "bug"},
                config=RunnableConfig(mock=RunMockConfig(policy=MockPolicy.ALL)),
            )

        assert result.output["is_mocked"] is True


class TestMCPServerMockPropagation:
    """The server never runs, so a mock configured on it has to reach the tools it discovers."""

    @staticmethod
    def discover(server: MCPServer, *names: str):
        connect_patch, session_patch = patch_discovery(*names)
        with connect_patch, session_patch:
            return server.get_mcp_tools()

    def test_server_mock_governs_every_discovered_tool(self):
        server = MCPServer(
            connection=MCPSse(url="https://example.com/"),
            name="github-mcp",
            mock=MockConfig(enabled=True, locked=True, response="suppressed"),
        )

        tools = self.discover(server, "create_issue", "merge_pr")

        assert len(tools) == 2
        for tool in tools:
            resolved = tool.resolve_mock(RunnableConfig())
            assert resolved is not None, f"{tool.name} would have executed for real"
            assert resolved.response == "suppressed"
            assert resolved.locked is True

    def test_a_mock_set_after_discovery_still_applies(self):
        """The server is read when the tool runs, not snapshotted when it was discovered."""
        server = MCPServer(connection=MCPSse(url="https://example.com/"), name="github-mcp")
        (tool,) = self.discover(server, "create_issue")
        assert tool.resolve_mock(RunnableConfig()) is None

        server.mock = MockConfig(enabled=True, locked=True, response="pinned late")

        resolved = tool.resolve_mock(RunnableConfig())
        assert resolved is not None, "a mock configured after discovery must still suppress the tool"
        assert resolved.response == "pinned late"

    def test_a_tools_own_mock_wins_over_the_servers(self):
        server = MCPServer(
            connection=MCPSse(url="https://example.com/"),
            name="github-mcp",
            mock=MockConfig(enabled=True, response="from server"),
        )
        (tool,) = self.discover(server, "create_issue")
        tool.mock = MockConfig(enabled=True, response="from tool")

        assert tool.resolve_mock(RunnableConfig()).response == "from tool"

    def test_an_unmocked_server_leaves_its_tools_live(self):
        server = MCPServer(connection=MCPSse(url="https://example.com/"), name="github-mcp")
        connect_patch, session_patch = patch_discovery("create_issue")

        with connect_patch, session_patch:
            (tool,) = server.get_mcp_tools()

        assert tool.mock.enabled is False
        assert tool.resolve_mock(RunnableConfig()) is None


class TestPipedreamMocking:
    @staticmethod
    def build(**kwargs) -> Pipedream:
        return Pipedream(
            connection=PipedreamOAuth2(access_token="t", project_id="p"),
            external_user_id="user-1",
            action_id="slack-send-message",
            input_props={},
            configurable_props={},
            **kwargs,
        )

    def test_mocked_pipedream_action_does_not_fire(self):
        tool = self.build(mock=MockConfig(enabled=True, response="message sent to #general"))

        with patch.object(Pipedream, "execute", side_effect=AssertionError("Pipedream action ran")):
            result = tool.run(input_data={})

        assert result.status == RunnableStatus.SUCCESS
        assert result.output["content"] == "[MOCKED] message sent to #general"

    def test_run_level_policy_sweeps_in_pipedream(self):
        tool = self.build()

        with patch.object(Pipedream, "execute", side_effect=AssertionError("Pipedream action ran")):
            result = tool.run(
                input_data={},
                config=RunnableConfig(mock=RunMockConfig(policy=MockPolicy.ALL)),
            )

        assert result.output["is_mocked"] is True

    def test_locked_pipedream_action_survives_a_real_run(self):
        tool = self.build(mock=MockConfig(enabled=True, locked=True))

        with patch.object(Pipedream, "execute", side_effect=AssertionError("Pipedream action ran")):
            result = tool.run(input_data={}, config=RunnableConfig(mock=RunMockConfig(policy=MockPolicy.NONE)))

        assert result.status == RunnableStatus.SUCCESS


class TestHumanFeedbackToolMocking:
    """Mocking the human is how a human-in-the-loop workflow gets evaluated unattended.

    Distinct from `Node.approval`, which a mocked node skips: HumanFeedbackTool is an
    ordinary tool the agent chooses to call, so mocking it supplies a canned human answer.
    """

    def test_a_mocked_human_never_gets_prompted(self):
        tool = HumanFeedbackTool(mock=MockConfig(enabled=True, response="yes, ship it"))

        with patch.object(HumanFeedbackTool, "execute", side_effect=AssertionError("a human was prompted")):
            result = tool.run(input_data={"input": "Ship the release?"})

        assert result.status == RunnableStatus.SUCCESS
        assert result.output["content"] == "[MOCKED] yes, ship it"

    def test_the_canned_answer_can_depend_on_what_was_asked(self):
        tool = HumanFeedbackTool(mock=MockConfig(enabled=True, response="approved: {{ input.input }}"))

        with patch.object(HumanFeedbackTool, "execute", side_effect=AssertionError("a human was prompted")):
            result = tool.run(input_data={"input": "Ship the release?"})

        assert "approved: Ship the release?" in result.output["content"]

    def test_run_level_policy_sweeps_in_the_human(self):
        tool = HumanFeedbackTool()

        with patch.object(HumanFeedbackTool, "execute", side_effect=AssertionError("a human was prompted")):
            result = tool.run(
                input_data={"input": "Ship the release?"},
                config=RunnableConfig(mock=RunMockConfig(policy=MockPolicy.ALL)),
            )

        assert result.output["is_mocked"] is True

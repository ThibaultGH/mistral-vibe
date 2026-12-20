from __future__ import annotations

from pathlib import Path

import pytest

from tests.conftest import ConfigBuilder, OrchestratorLoader
from vibe.core.agents.manager import AgentManager
from vibe.core.agents.models import (
    BUILTIN_AGENTS,
    TEACH,
    AgentSafety,
    AgentType,
    BuiltinAgentName,
)
from vibe.core.config import VibeConfigSchema
from vibe.core.config._defaults import SHELL_TOOLS
from vibe.core.prompts import SystemPrompt, load_system_prompt
from vibe.core.tools.utils import resolve_path_permission
from vibe.core.workspace import Workspace

READ_ONLY_TOOLS = {"ask_user_question", "grep", "read_file", "web_fetch", "web_search"}

DELEGATING_OR_CHANGING_TOOLS = {"task", "todo", "skill"} | set(SHELL_TOOLS)


def _notes_patterns() -> list[str]:
    return TEACH.overrides["tools"]["write_file"]["allowlist"]


class TestTeachRegistration:
    def test_teach_is_a_builtin_primary_agent(self) -> None:
        assert BUILTIN_AGENTS[BuiltinAgentName.TEACH] is TEACH
        assert TEACH.agent_type is AgentType.AGENT
        assert TEACH.safety is AgentSafety.SAFE

    def test_teach_has_a_pedagogical_read_only_description(self) -> None:
        description = TEACH.description.lower()

        assert "pedagogical" in description
        assert "read-only" in description

    def test_teach_is_available_and_in_the_picker_cycle(
        self,
        build_config: ConfigBuilder,
        load_orchestrator: OrchestratorLoader[VibeConfigSchema],
    ) -> None:
        manager = AgentManager(load_orchestrator(build_config()))

        assert "teach" in manager.available_agents
        assert "teach" in manager.get_agent_order()

    def test_teach_can_be_selected_at_startup(
        self,
        build_config: ConfigBuilder,
        load_orchestrator: OrchestratorLoader[VibeConfigSchema],
    ) -> None:
        manager = AgentManager(load_orchestrator(build_config()), initial_agent="teach")

        assert manager.active_profile is TEACH

    def test_teach_is_hidden_when_disabled(
        self,
        build_config: ConfigBuilder,
        load_orchestrator: OrchestratorLoader[VibeConfigSchema],
    ) -> None:
        config = build_config(disabled_agents=["teach"])
        manager = AgentManager(load_orchestrator(config))

        assert "teach" not in manager.available_agents
        assert "teach" not in manager.get_agent_order()

    def test_selecting_a_disabled_teach_agent_names_the_setting(
        self,
        build_config: ConfigBuilder,
        load_orchestrator: OrchestratorLoader[VibeConfigSchema],
    ) -> None:
        config = build_config(disabled_agents=["teach"])

        with pytest.raises(ValueError, match="disabled_agents") as exc_info:
            AgentManager(load_orchestrator(config), initial_agent="teach")

        assert str(exc_info.value).startswith("Agent 'teach'")


class TestTeachToolRestrictions:
    def test_only_read_and_question_tools_are_enabled(self) -> None:
        enabled = set(TEACH.overrides["enabled_tools"])

        assert enabled == READ_ONLY_TOOLS | {"edit", "write_file"}

    def test_no_shell_subagent_or_planning_tools_are_enabled(self) -> None:
        enabled = set(TEACH.overrides["enabled_tools"])

        assert enabled & DELEGATING_OR_CHANGING_TOOLS == set()

    def test_editing_tools_are_denied_outside_the_notes_directories(self) -> None:
        for tool in ("edit", "write_file"):
            assert TEACH.overrides["tools"][tool]["permission"] == "never"
            assert TEACH.overrides["tools"][tool]["allowlist"] == _notes_patterns()

    def test_read_tools_are_auto_approved(self) -> None:
        assert TEACH.overrides["tools"]["web_fetch"]["permission"] == "always"
        assert TEACH.overrides["tools"]["web_search"]["permission"] == "always"

    def test_the_notes_directories_are_granted(
        self, tmp_working_directory: Path
    ) -> None:
        workspace = Workspace.for_session(tmp_working_directory)
        home_notes = Path(_notes_patterns()[0].removesuffix("*"))
        home_lesson = home_notes / "lesson.md"
        project_lesson = tmp_working_directory / ".vibe" / "teach" / "lesson.md"

        for lesson in (home_lesson, project_lesson):
            assert (
                resolve_path_permission(
                    str(lesson),
                    workspace=workspace,
                    allowlist=_notes_patterns(),
                    denylist=[],
                ).permission
                == "always"
            )

    def test_user_files_stay_outside_the_grants(
        self, tmp_working_directory: Path
    ) -> None:
        workspace = Workspace.for_session(tmp_working_directory)

        for target in (
            tmp_working_directory / "src" / "main.py",
            tmp_working_directory / "README.md",
        ):
            assert (
                resolve_path_permission(
                    str(target),
                    workspace=workspace,
                    allowlist=_notes_patterns(),
                    denylist=[],
                )
                is None
            )


class TestTeachProfileApplication:
    def test_switching_to_teach_applies_its_overrides(
        self,
        build_config: ConfigBuilder,
        load_orchestrator: OrchestratorLoader[VibeConfigSchema],
    ) -> None:
        manager = AgentManager(load_orchestrator(build_config()))

        manager.switch_profile("teach")

        assert manager.active_profile is TEACH
        assert manager.config.system_prompt_id == "teach"
        assert set(manager.config.enabled_tools) == READ_ONLY_TOOLS | {
            "edit",
            "write_file",
        }


class TestTeachPrompt:
    def test_teach_prompt_file_exists(self) -> None:
        assert SystemPrompt.TEACH.path.is_file()

    def test_teach_prompt_loads(self) -> None:
        prompt = load_system_prompt("teach")

        assert prompt
        assert prompt == SystemPrompt.TEACH.read()

    def test_teach_prompt_teaches_rather_than_solves(self) -> None:
        prompt = load_system_prompt("teach").lower()

        assert "do not provide a complete" in prompt
        assert "attempt" in prompt
        assert "socratic" in prompt
        assert "one step at a time" in prompt
        assert "check" in prompt

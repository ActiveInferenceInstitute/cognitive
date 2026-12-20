"""Knowledge node creation preserves node identity and rejects invalid output."""

from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner
from cognitive.utils.create_node import NodeCreator, main


def _config(tmp_path: Path) -> Path:
    config = tmp_path / "config.yaml"
    config.write_text("paths: {templates: templates, knowledge_base: kb}\n")
    templates = tmp_path / "templates"
    templates.mkdir()
    (templates / "idea_template.md").write_text(
        '---\nid: "{{idea_id}}"\nname: "{{idea_name}}"\nalias: "{{alias}}"\n---\n'
        "# {{node_name}} ({{node_id}})\n"
    )
    return config


def test_generated_identity_is_consistent_between_header_and_body(tmp_path: Path) -> None:
    creator = NodeCreator(_config(tmp_path))
    node = creator.create_node("idea", "One", {"idea_name": "Two", "idea_id": "old"})
    _, front, body = node.read_text().split("---")
    attrs = yaml.safe_load(front)
    assert attrs["name"] == node.stem == "One"
    assert attrs["id"].startswith("idea_")
    assert body.strip() == f"# One ({attrs['id']})"


def test_linked_node_directory_cannot_redirect_output(tmp_path: Path) -> None:
    creator = NodeCreator(_config(tmp_path))
    (tmp_path / "kb").mkdir()
    (tmp_path / "kb/ideas").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="symlink"):
        creator.create_node("idea", "One")
    assert not (tmp_path / "One.md").exists()


@pytest.mark.parametrize(
    ("template", "error"),
    [
        ("---\nid: 1\n", "Unclosed frontmatter"),
        ("---\nid: 1\n---more", "Unclosed frontmatter"),
        ("---\n- item\n---", "must be a YAML mapping"),
        ('---\nalias: "{{alias}}"\n---', "Invalid YAML frontmatter"),
        ("{{ missing_end", "expected"),
    ],
)
def test_cli_rejects_invalid_rendering_before_writing(
    tmp_path: Path, template: str, error: str
) -> None:
    config = _config(tmp_path)
    (tmp_path / "templates/idea_template.md").write_text(template)
    result = CliRunner().invoke(
        main,
        ["--config", str(config), "--type", "idea", "--name", "One", "--var", 'alias=broken"'],
    )
    assert result.exit_code == 1
    assert result.output.startswith("Error: ") and error in result.output
    assert not (tmp_path / "kb").exists()


def test_cli_reports_unparseable_yaml(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("paths: [")
    result = CliRunner().invoke(main, ["--config", str(config), "--type", "idea", "--name", "One"])
    assert result.exit_code == 1
    assert result.output.startswith("Error: Unable to read configuration")

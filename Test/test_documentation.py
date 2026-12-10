"""Check local guide links and script inventories without third-party packages."""

from pathlib import Path
import re
import unittest


PROJECT_DIR: Path = Path(__file__).resolve().parents[1]


class DocumentationTests(unittest.TestCase):
    """Keep the documentation entry point and script paths valid."""

    def test_overview_links_component_interfaces(self) -> None:
        """Keep links to the six component interfaces in the README introduction."""

        intro: str = (PROJECT_DIR / "README.md").read_text(encoding="utf-8").split("## Start here", 1)[0]
        components: dict[str, str] = {
            "EncoderDecoder": "EncoderDecoder/EncoderDecoder.py",
            "LatentDynamics": "LatentDynamics/LatentDynamics.py",
            "Physics": "Physics/Physics.py",
            "ParameterSpace": "ParameterSpace/ParameterSpace.py",
            "Trainer": "Trainer/Trainer.py",
            "Sampler": "Sample/Sampler.py",
        }
        for component, source_path in components.items():
            with self.subTest(component=component):
                self.assertIn(f"[`{component}`](src/HLaSDI/{source_path})", intro)

    def test_local_links_exist(self) -> None:
        """Require each local Markdown link to point to an existing path."""

        documents: list[Path] = [PROJECT_DIR / "README.md"]
        documents.extend(sorted((PROJECT_DIR / "documentation").rglob("*.md")))
        for document in documents:
            body: str = document.read_text(encoding="utf-8")
            # Links in fenced examples are not navigation links.
            body = re.sub(r"```.*?```", "", body, flags=re.DOTALL)
            for target in re.findall(r"\[[^\]]+\]\(([^\s)]+)\)", body):
                if target.startswith(("https://", "http://", "mailto:", "#")):
                    continue
                path: Path = document.parent / target.split("#", 1)[0]
                with self.subTest(document=document.name, target=target):
                    self.assertTrue(path.exists(), f"Missing link target: {path}")

    def test_documented_script_paths_exist(self) -> None:
        """Require every explicit script path in a user guide to exist."""

        for document in (PROJECT_DIR / "documentation").glob("*.md"):
            body: str = document.read_text(encoding="utf-8")
            paths: list[str] = re.findall(
                r"\bscripts/[A-Za-z0-9_/.-]+\.(?:py|sh|slurm|flux)\b", body,
            )
            for path in paths:
                with self.subTest(document=document.name, path=path):
                    self.assertTrue((PROJECT_DIR / path).is_file())

    def test_documented_configuration_paths_exist(self) -> None:
        """Require YAML paths in prose and code blocks to point to existing files."""

        documents: list[Path] = [PROJECT_DIR / "README.md"]
        documents.extend(sorted((PROJECT_DIR / "documentation").rglob("*.md")))
        for document in documents:
            body: str = document.read_text(encoding="utf-8")
            paths: list[str] = re.findall(
                r"(?<![\w/])(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.yml\b", body,
            )
            for path in paths:
                with self.subTest(document=document.name, path=path):
                    self.assertTrue((PROJECT_DIR / path).is_file())

    def test_each_script_group_has_a_guide(self) -> None:
        """List each executable script in the guide for its group."""

        guides: dict[str, str] = {
            "training": "training.md", "evaluation": "evaluation.md",
            "launch": "launch.md", "utilities": "utilities.md",
        }
        for group, guide in guides.items():
            body: str = (PROJECT_DIR / "documentation" / guide).read_text(encoding="utf-8")
            for script in (PROJECT_DIR / "scripts" / group).iterdir():
                if script.suffix not in {".py", ".sh", ".slurm", ".flux"}:
                    continue
                path: str = script.relative_to(PROJECT_DIR).as_posix()
                with self.subTest(script=path):
                    self.assertIn(path, body)


if __name__ == "__main__":
    unittest.main()

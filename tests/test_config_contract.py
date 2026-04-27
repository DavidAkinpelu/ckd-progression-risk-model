"""Contract tests covering pyproject scripts, compose service commands,
and runtime env-var coverage in .env.example.

These guard against silent drift between deploy config and source: a renamed
CLI, a forgotten env var, or a compose command that no longer resolves.
"""
import ast
import re
import tomllib
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
PYPROJECT = REPO_ROOT / "pyproject.toml"
COMPOSE_BASE = REPO_ROOT / "docker-compose.yml"
COMPOSE_TRAEFIK = REPO_ROOT / "docker-compose.traefik.yml"
ENV_EXAMPLE = REPO_ROOT / ".env.example"


def _pyproject() -> dict:
    return tomllib.loads(PYPROJECT.read_text())


def _scripts() -> dict[str, str]:
    return _pyproject()["project"]["scripts"]


def _module_to_path(dotted: str) -> Path:
    return SRC_DIR.joinpath(*dotted.split(".")).with_suffix(".py")


def _top_level_callables(module_path: Path) -> set[str]:
    tree = ast.parse(module_path.read_text())
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


@pytest.mark.parametrize("script_name,target", sorted(_scripts().items()))
def test_pyproject_script_targets_resolve(script_name: str, target: str) -> None:
    module, _, attr = target.partition(":")
    assert module and attr, f"malformed script entry {script_name}={target!r}"

    module_path = _module_to_path(module)
    assert module_path.exists(), f"{script_name}: module file {module_path} missing"

    callables = _top_level_callables(module_path)
    assert attr in callables, (
        f"{script_name}: {module}:{attr} not defined as a top-level function"
    )


def _compose_commands(compose_path: Path) -> list[tuple[str, list[str]]]:
    if not compose_path.exists():
        return []
    data = yaml.safe_load(compose_path.read_text()) or {}
    services = data.get("services", {}) or {}
    out = []
    for name, spec in services.items():
        cmd = (spec or {}).get("command")
        if cmd is None:
            continue
        if isinstance(cmd, str):
            cmd = cmd.split()
        out.append((name, list(cmd)))
    return out


def test_compose_commands_match_pyproject_scripts() -> None:
    scripts = _scripts()
    commands = _compose_commands(COMPOSE_BASE)
    assert commands, "expected at least one service with a `command:` in docker-compose.yml"
    for service, cmd in commands:
        assert cmd, f"service {service} has empty command"
        head = cmd[0]
        assert head in scripts, (
            f"service {service} runs {head!r}, which is not declared in [project.scripts]"
        )


ENV_PATTERN = re.compile(r"""os\.environ\.get\(\s*["'](CKD_[A-Z0-9_]+)["']""")


def _runtime_env_keys() -> set[str]:
    keys: set[str] = set()
    for py in SRC_DIR.rglob("*.py"):
        keys.update(ENV_PATTERN.findall(py.read_text()))
    return keys


def _documented_env_keys() -> set[str]:
    keys: set[str] = set()
    for raw in ENV_EXAMPLE.read_text().splitlines():
        line = raw.strip().lstrip("#").strip()
        if "=" not in line:
            continue
        key = line.split("=", 1)[0].strip()
        if key.startswith("CKD_"):
            keys.add(key)
    return keys


def test_env_example_covers_runtime_env_keys() -> None:
    runtime = _runtime_env_keys()
    documented = _documented_env_keys()
    missing = sorted(runtime - documented)
    assert not missing, (
        f"env vars read by the runtime but not documented in .env.example: {missing}"
    )


def test_traefik_overlay_targets_serve_port() -> None:
    data = yaml.safe_load(COMPOSE_TRAEFIK.read_text()) or {}
    labels = ((data.get("services") or {}).get("ckd-service") or {}).get("labels") or []
    label_map = {}
    for entry in labels:
        if "=" in entry:
            key, value = entry.split("=", 1)
            label_map[key.strip()] = value.strip()
    assert label_map.get("traefik.enable") == "true"
    assert (
        label_map.get("traefik.http.services.ckd-api.loadbalancer.server.port") == "8000"
    ), "Traefik should route to the port the Dockerfile exposes (8000)"


def test_dockerfile_exposes_documented_port() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text()
    assert "EXPOSE 8000" in dockerfile
    env_lines = dict(
        line.split("=", 1)
        for line in ENV_EXAMPLE.read_text().splitlines()
        if line and not line.startswith("#") and "=" in line
    )
    assert env_lines.get("PORT", "").strip() == "8000"

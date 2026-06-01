"""
Writes compiled mcfunctions to the datapack's data/ directory.

Path mapping
------------
namespace="raycast", func_path="step"
  root file     → data/raycast/function/step.mcfunction
  helper "0"    → data/zzzmcflow/function/raycast/step/0.mcfunction
  helper "1"    → data/zzzmcflow/function/raycast/step/1.mcfunction

Features
--------
- Flat helper function writing
- Automatic stale helper cleanup
- Tag collection + JSON tag generation
- UTF-8 safe writing
- Compatible with CompiledModule output from the compiler
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Set

from .compiler import CompiledModule, CompiledFunction


class Writer:
    def __init__(self, datapack_root: Path) -> None:
        self.data_dir = datapack_root / "data"

        # (namespace, tag_name) -> set(function ids)
        self.tag_registry: Dict[tuple[str, str], Set[str]] = {}

    # ──────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────

    def write(
        self,
        module: CompiledModule,
        namespace: str,
        func_path: str,
    ) -> None:
        """Write a compiled module to disk.

        Args:
            module:      Output of Compiler.compile().
            namespace:   e.g. "raycast"
            func_path:   Slash-separated path without extension,
                         e.g. "step" or "subfolder/step".
        """

        # ── Root function ────────────────────────────────────────────────

        function_dir = self.data_dir / namespace / "function"

        root_file = function_dir / f"{func_path}.mcfunction"

        root_file.parent.mkdir(parents=True, exist_ok=True)

        self._write_file(root_file, module.root.lines)

        self._collect_tags(module.root)

        # ── Helper functions ─────────────────────────────────────────────

        if module.helpers:
            helper_dir = (
                self.data_dir
                / "zzzmcflow"
                / "function"
                / namespace
                / func_path
            )

            self._clean_mcfunction_files(helper_dir)

            helper_dir.mkdir(parents=True, exist_ok=True)

            for helper in module.helpers:
                helper_file = helper_dir / f"{helper.name}.mcfunction"

                self._write_file(helper_file, helper.lines)

                self._collect_tags(helper)

    def write_tags(self) -> None:
        """Write all collected function tags to disk."""

        for (namespace, tag_name), functions in self.tag_registry.items():

            tag_file = (
                self.data_dir
                / namespace
                / "tags"
                / "function"
                / f"{tag_name}.json"
            )

            tag_file.parent.mkdir(parents=True, exist_ok=True)

            tag_data = {
                "values": sorted(functions)
            }

            tag_file.write_text(
                json.dumps(tag_data, indent=2),
                encoding="utf-8",
            )

    # ──────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────

    def _collect_tags(self, func: CompiledFunction) -> None:
        """Collect tags from a compiled function into the registry."""

        if not hasattr(func, "tags"):
            return

        for tag in func.tags:
            key = (tag.namespace, tag.name)

            if key not in self.tag_registry:
                self.tag_registry[key] = set()

            self.tag_registry[key].update(tag.functions)

    @staticmethod
    def _write_file(path: Path, lines: list[str]) -> None:
        """Write a .mcfunction file."""

        path.write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _clean_mcfunction_files(directory: Path) -> None:
        """Remove stale *.mcfunction files before rewriting."""

        if directory.exists():
            for stale in directory.glob("*.mcfunction"):
                stale.unlink()
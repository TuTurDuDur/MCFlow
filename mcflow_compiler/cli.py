"""
Entry point for the mcflow compiler.

Discovers all .mcflow files under <datapack_root>/mcflow/, maps each to its
corresponding namespace + function path, then runs the full pipeline:

    parse_source → Compiler.compile → Writer.write

Usage
-----
    python build.py          # from the datapack root
    python build.py --root /path/to/datapack
    python build.py --dry-run          # parse + compile, skip writing
    python build.py --verbose

Path convention
---------------
    mcflow/raycast/function/step.mcflow
        namespace  = "raycast"
        func_path  = "step"
        ns_id      = "raycast:step"

    mcflow/raycast/function/sub/step.mcflow
        namespace  = "raycast"
        func_path  = "sub/step"
        ns_id      = "raycast:sub/step"

The folder between the namespace and the function path must be "function"
(matching the standard data pack layout).  Files outside a "function"
subdirectory are skipped with a warning.
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import Iterator, Tuple

from .parser import parse_source
from .compiler import Compiler
from .writer import Writer


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def _discover(
    datapack_root: Path,
) -> Iterator[Tuple[Path, str, str, str]]:
    """Yield (mcflow_path, namespace, func_path, namespaced_id) for every .mcflow file."""
    mcflow_root = datapack_root / "mcflow"
    if not mcflow_root.exists():
        return

    for path in sorted(mcflow_root.rglob("*.mcflow")):
        rel = path.relative_to(mcflow_root)
        parts = rel.parts  # e.g. ("raycast", "function", "step.mcflow")

        if len(parts) < 3:
            print(f"  [skip] {rel} — expected <namespace>/function/<path>", file=sys.stderr)
            continue

        namespace = parts[0]

        if parts[1] != "function":
            print(f"  [skip] {rel} — second segment must be 'function'", file=sys.stderr)
            continue

        # Remaining parts form the function path; strip the .mcflow extension from the last
        func_parts = list(parts[2:])
        func_parts[-1] = func_parts[-1][: -len(".mcflow")]
        func_path = "/".join(func_parts)

        namespaced_id = f"{namespace}:{func_path}"
        yield path, namespace, func_path, namespaced_id


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main(datapack_root: Path | None = None) -> None:
    args = _parse_args()
    root = datapack_root or Path(args.root).resolve()

    compiler = Compiler()
    writer = Writer(root) if not args.dry_run else None

    ok = error = 0

    # --- 1. Generate and write the system setup module ---
    try:
        system_compiled = compiler.generate_system_module()
        if writer:
            # We hardcode the namespace to 'zzzmcflow' and path to 'setup'
            writer.write(system_compiled, "zzzmcflow", "setup")
            print("  ✓  zzzmcflow:setup (System)")
    except Exception as exc:
        print(f"  ✗  Failed to generate system module: {exc}", file=sys.stderr)
        sys.exit(1)

    # --- 2. Process user mcflow files ---
    for mcflow_path, namespace, func_path, ns_id in _discover(root):
        prefix = f"  {'(dry) ' if args.dry_run else ''}{ns_id}"
        try:
            source = mcflow_path.read_text(encoding="utf-8")
            nodes = parse_source(source)
            compiled = compiler.compile(nodes, ns_id)

            if writer:
                writer.write(compiled, namespace, func_path)
                # Note: write_tags is called here, ensure it handles appending 
                # to existing tags rather than overwriting them.

            if args.verbose:
                _print_tree(compiled, prefix="    ")
            else:
                print(f"  ✓  {ns_id}")
            ok += 1

        except Exception as exc:
            print(f"  ✗  {ns_id}  —  {exc}", file=sys.stderr)
            error += 1

    # Finalize tags at the end of the run
    if writer:
        writer.write_tags()

    print(f"\n{ok} compiled, {error} failed.")
    if error:
        sys.exit(1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_tree(func, prefix: str, depth: int = 0) -> None:
    indent = "  " * depth
    print(f"{prefix}{indent}{func.name}.mcfunction  ({len(func.lines)} lines)")
    for child in func.children:
        _print_tree(child, prefix=prefix, depth=depth + 1)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compile .mcflow files to .mcfunction")
    p.add_argument("--root", default=".", help="Path to the datapack root (default: cwd)")
    p.add_argument("--dry-run", action="store_true", help="Parse and compile without writing files")
    p.add_argument("--verbose", action="store_true", help="Print compiled file trees")
    return p.parse_args()

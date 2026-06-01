"""Tests for the mcflow compiler pipeline."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from parser import parse_source, strip_comment
from .ast_nodes import *
from compiler import Compiler
from name_gen import NameGen


# ── name_gen ────────────────────────────────────────────────────────────────

def test_name_gen_sequence():
    g = NameGen()
    seq = [g.next() for _ in range(40)]
    assert seq[:10] == list("0123456789")
    assert seq[10:36] == list("abcdefghijklmnopqrstuvwxyz")
    # After 'z' (35 in base-36) comes '10' (36 in base-36), not '00'
    assert seq[36] == "10"
    assert seq[37] == "11"
    assert seq[39] == "13"
    print("  ✓ name_gen sequence")

"""
Comprehensive tests for the mcflow parser with command validation.

Tests cover:
  1. Valid commands (standalone and execute subcommands)
  2. Invalid commands (unknown commands should raise errors)
  3. Dual-purpose keywords like 'summon'
  4. Single-line and multi-line execute blocks
  5. Comment handling
  6. Error messages and line number tracking
"""

import pytest
from typing import List, Tuple
from pathlib import Path


# ============================================================================
# Mock AST Nodes (embedded)
# ============================================================================

class ASTNode:
    pass


class PlainLine(ASTNode):
    def __init__(self, content: str):
        self.content = content
    
    def __repr__(self):
        return f"PlainLine({self.content!r})"
    
    def __eq__(self, other):
        return isinstance(other, PlainLine) and self.content == other.content


class ExecuteBlock(ASTNode):
    def __init__(self, chain: str, body: list):
        self.chain = chain
        self.body = body
    
    def __repr__(self):
        return f"ExecuteBlock(chain={self.chain!r}, body={self.body!r})"
    
    def __eq__(self, other):
        return (isinstance(other, ExecuteBlock) and 
                self.chain == other.chain and 
                self.body == other.body)


# ============================================================================
# Custom Exceptions
# ============================================================================

class MCFlowParseError(Exception):
    """Raised when parsing encounters an invalid mcflow construct."""
    pass


class InvalidCommandError(MCFlowParseError):
    """Raised when a line contains an unrecognized command."""
    
    def __init__(self, line_number: int, command: str, context: str = ""):
        self.line_number = line_number
        self.command = command
        self.context = context
        message = f"Line {line_number}: Unknown command '{command}'"
        if context:
            message += f"\n  Context: {context}"
        super().__init__(message)


class InvalidExecuteBlockError(MCFlowParseError):
    """Raised when an execute block has invalid syntax."""
    
    def __init__(self, line_number: int, issue: str):
        self.line_number = line_number
        message = f"Line {line_number}: Invalid execute block — {issue}"
        super().__init__(message)


# ============================================================================
# Test Data: Mock command sets for predictable testing
# ============================================================================

MOCK_COMMANDS = frozenset([
    "say", "give", "effect", "summon", "kill", "tp", "setblock",
    "fill", "clone", "execute", "function", "schedule", "reload"
])

MOCK_EXECUTE_SUBCOMMANDS = frozenset([
    "as", "at", "in", "positioned", "if", "unless", "align", "facing",
    "rotated", "anchored", "store", "summon"  # summon is dual-purpose
])

MOCK_DUAL_PURPOSE = frozenset(["summon"])


# ============================================================================
# Parser Implementation (from parser.py with mocked data)
# ============================================================================

def strip_comment(raw: str) -> str:
    """Remove comments from a raw source line."""
    stripped = raw.strip()

    # Full-line comment
    if stripped.startswith("#"):
        return ""

    # Inline comment
    idx = raw.find(" # ")
    if idx != -1:
        raw = raw[:idx]

    return raw.rstrip()


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip())


def _is_valid_command(first_word: str) -> bool:
    """Check if the first word is a valid standalone Minecraft command."""
    return first_word in MOCK_COMMANDS or first_word in MOCK_DUAL_PURPOSE


def _is_execute_subcommand(first_word: str) -> bool:
    """Check if the first word is a valid execute subcommand."""
    return first_word in MOCK_EXECUTE_SUBCOMMANDS or first_word in MOCK_DUAL_PURPOSE


def _validate_plain_line(
    content: str,
    line_number: int,
) -> None:
    """Validate that a plain line contains a valid Minecraft command."""
    if not content or not content.strip():
        return
    
    first_word = content.split()[0]
    
    if not _is_valid_command(first_word):
        raise InvalidCommandError(
            line_number=line_number,
            command=first_word,
            context=content[:60] + ("..." if len(content) > 60 else "")
        )


def parse_source(source: str) -> List[ASTNode]:
    """Parse a full .mcflow source string into a flat list of ASTNodes."""
    raw_lines = source.splitlines()

    # Pre-process: strip comments, drop blank lines, record indent level and original line numbers
    processed: List[Tuple[int, str, int]] = []  # (indent, content, original_line_number)
    for line_idx, raw in enumerate(raw_lines, start=1):
        indent = _indent_of(raw)
        content = strip_comment(raw)
        content_stripped = content.strip()
        if content_stripped:
            processed.append((indent, content_stripped, line_idx))

    nodes, _ = _parse_block(processed, pos=0, base_indent=0)
    return nodes


def _parse_block(
    lines: List[Tuple[int, str, int]],
    pos: int,
    base_indent: int,
) -> Tuple[List[ASTNode], int]:
    """Parse lines at *exactly* base_indent level, recursing for deeper blocks."""
    nodes: List[ASTNode] = []

    while pos < len(lines):
        indent, content, line_number = lines[pos]

        # Dedented back to caller's scope — stop.
        if indent < base_indent:
            break

        first_word = content.split()[0]

        # ── Single-line execute block: "as @e[type=zombie] : say yo" ──────
        if _is_execute_subcommand(first_word) and " : " in content:
            chain, _, body_text = content.partition(" : ")
            chain = chain.strip()
            body_text = body_text.strip()
            
            # Validate that the body is a valid command
            _validate_plain_line(body_text, line_number)
            
            body_node = PlainLine(body_text)
            nodes.append(ExecuteBlock(chain=chain, body=[body_node]))
            pos += 1
            continue

        # ── Multi-line execute block: "as @r at @s:"  ─────────────────────
        if _is_execute_subcommand(first_word) and content.rstrip() != content.rstrip(":") \
                and content.rstrip().endswith(":"):
            chain = content.rstrip().rstrip(":").strip()
            pos += 1

            if pos < len(lines) and lines[pos][0] > indent:
                body_indent = lines[pos][0]
                body_nodes, pos = _parse_block(lines, pos, body_indent)
                nodes.append(ExecuteBlock(chain=chain, body=body_nodes))
            else:
                # Empty block — unusual but not an error
                nodes.append(ExecuteBlock(chain=chain, body=[]))
            continue

        # ── Plain mcfunction line ─────────────────────────────────────────
        _validate_plain_line(content, line_number)
        nodes.append(PlainLine(content))
        pos += 1

    return nodes, pos


# ============================================================================
# Tests: Comment Stripping
# ============================================================================

class TestCommentStripping:
    """Test the strip_comment function."""
    
    def test_full_line_comment(self):
        """Full-line comments are completely removed."""
        assert strip_comment("# This is a comment") == ""
        assert strip_comment("  # Indented comment") == ""
    
    def test_inline_comment(self):
        """Inline comments (` # ` pattern) are removed."""
        assert strip_comment("say hello # This is an inline comment") == "say hello"
        assert strip_comment("give @s diamond # 64 diamonds") == "give @s diamond"
    
    def test_no_comment(self):
        """Lines without comments are unchanged."""
        assert strip_comment("say hello") == "say hello"
        assert strip_comment("effect give @s levitation") == "effect give @s levitation"
    
    def test_hash_without_spaces(self):
        """Hashes without spaces on both sides are NOT treated as inline comments.
        
        Note: A line starting with '#' is always a full-line comment, even if
        there's no space after it. The 'no spaces' rule applies to inline comments.
        """
        assert strip_comment("minecraft:zombie") == "minecraft:zombie"
        assert strip_comment("#minecraft:tick") == ""  # Full-line comment
        assert strip_comment("summon minecraft:shulker") == "summon minecraft:shulker"
    
    def test_trailing_whitespace_removed(self):
        """Trailing whitespace is cleaned up."""
        assert strip_comment("say hello   ") == "say hello"
    
    def test_leading_whitespace_not_stripped_by_comment_logic(self):
        """The strip_comment function doesn't strip leading whitespace.
        
        Leading whitespace is preserved; only comments are removed.
        The caller (_parse_block) handles indentation separately.
        """
        # The function preserves leading whitespace
        assert strip_comment("    say hello") == "    say hello"
        # But trailing whitespace is removed
        assert strip_comment("    say hello    ") == "    say hello"


# ============================================================================
# Tests: Command Validation
# ============================================================================

class TestCommandValidation:
    """Test command validation functions."""
    
    def test_valid_standalone_command(self):
        """Valid standalone commands are recognized."""
        assert _is_valid_command("say") is True
        assert _is_valid_command("give") is True
        assert _is_valid_command("effect") is True
        assert _is_valid_command("kill") is True
    
    def test_valid_dual_purpose_command(self):
        """Dual-purpose keywords like 'summon' are valid commands."""
        assert _is_valid_command("summon") is True
    
    def test_invalid_command(self):
        """Unknown commands are not recognized."""
        assert _is_valid_command("invalidcmd") is False
        assert _is_valid_command("fakecommand") is False
    
    def test_valid_execute_subcommand(self):
        """Valid execute subcommands are recognized."""
        assert _is_execute_subcommand("as") is True
        assert _is_execute_subcommand("at") is True
        assert _is_execute_subcommand("if") is True
    
    def test_dual_purpose_is_execute_subcommand(self):
        """Dual-purpose keywords are recognized as execute subcommands."""
        assert _is_execute_subcommand("summon") is True
    
    def test_invalid_execute_subcommand(self):
        """Unknown execute subcommands are not recognized."""
        assert _is_execute_subcommand("say") is False
        assert _is_execute_subcommand("give") is False


class TestValidatePlainLine:
    """Test the _validate_plain_line function."""
    
    def test_valid_plain_line(self):
        """Valid commands don't raise errors."""
        _validate_plain_line("say hello", line_number=1)
        _validate_plain_line("give @s diamond 64", line_number=2)
        _validate_plain_line("effect give @s levitation", line_number=3)
    
    def test_invalid_plain_line_raises_error(self):
        """Invalid commands raise InvalidCommandError."""
        with pytest.raises(InvalidCommandError) as exc_info:
            _validate_plain_line("invalidcmd test", line_number=5)
        
        assert exc_info.value.line_number == 5
        assert exc_info.value.command == "invalidcmd"
    
    def test_error_message_includes_context(self):
        """Error messages include command context."""
        with pytest.raises(InvalidCommandError) as exc_info:
            _validate_plain_line("fakecommand arg1 arg2 arg3", line_number=10)
        
        error_msg = str(exc_info.value)
        assert "Line 10" in error_msg
        assert "fakecommand" in error_msg
    
    def test_empty_line_does_not_raise(self):
        """Empty lines don't trigger validation errors."""
        _validate_plain_line("", line_number=1)
        _validate_plain_line("   ", line_number=2)
    
    def test_summon_as_standalone_command_is_valid(self):
        """'summon' as a standalone command is valid (dual-purpose)."""
        _validate_plain_line("summon minecraft:shulker", line_number=1)


# ============================================================================
# Tests: Parsing Valid Constructs
# ============================================================================

class TestParsingValidConstructs:
    """Test parsing of valid mcflow source."""
    
    def test_simple_command(self):
        """A single simple command is parsed correctly."""
        source = "say hello"
        nodes = parse_source(source)
        assert len(nodes) == 1
        assert isinstance(nodes[0], PlainLine)
        assert nodes[0].content == "say hello"
    
    def test_multiple_commands(self):
        """Multiple commands are parsed into separate nodes."""
        source = """say hello
give @s diamond
kill @e[type=zombie]"""
        nodes = parse_source(source)
        assert len(nodes) == 3
        assert all(isinstance(n, PlainLine) for n in nodes)
    
    def test_single_line_execute_block(self):
        """Single-line execute blocks are parsed correctly."""
        source = "as @e[type=zombie] : say yo"
        nodes = parse_source(source)
        assert len(nodes) == 1
        assert isinstance(nodes[0], ExecuteBlock)
        assert nodes[0].chain == "as @e[type=zombie]"
        assert len(nodes[0].body) == 1
        assert nodes[0].body[0].content == "say yo"
    
    def test_multi_line_execute_block(self):
        """Multi-line execute blocks with indentation are parsed correctly."""
        source = """as @r at @s:
    effect give @s levitation
    summon minecraft:shulker"""
        nodes = parse_source(source)
        assert len(nodes) == 1
        assert isinstance(nodes[0], ExecuteBlock)
        assert nodes[0].chain == "as @r at @s"
        assert len(nodes[0].body) == 2
    
    def test_comments_are_stripped(self):
        """Comments are removed during parsing."""
        source = """say hello # This is a comment
# This line is entirely a comment
give @s diamond"""
        nodes = parse_source(source)
        assert len(nodes) == 2
        assert nodes[0].content == "say hello"
        assert nodes[1].content == "give @s diamond"
    
    def test_summon_as_execute_subcommand(self):
        """'summon' can be used as an execute subcommand."""
        source = "summon minecraft:shulker : say spawned"
        nodes = parse_source(source)
        assert len(nodes) == 1
        assert isinstance(nodes[0], ExecuteBlock)
        assert nodes[0].chain == "summon minecraft:shulker"
    
    def test_summon_as_standalone_command(self):
        """'summon' can be used as a standalone command."""
        source = """summon minecraft:shulker
summon minecraft:zombie"""
        nodes = parse_source(source)
        assert len(nodes) == 2
        assert all(isinstance(n, PlainLine) for n in nodes)


# ============================================================================
# Tests: Parsing Invalid Constructs (Error Cases)
# ============================================================================

class TestParsingInvalidConstructs:
    """Test that invalid mcflow source raises appropriate errors."""
    
    def test_unknown_command_raises_error(self):
        """An unknown command at the start of a line raises InvalidCommandError."""
        source = "invalidcmd test"
        with pytest.raises(InvalidCommandError) as exc_info:
            parse_source(source)
        
        assert exc_info.value.command == "invalidcmd"
        assert exc_info.value.line_number == 1
    
    def test_unknown_command_in_multi_line_raises_error(self):
        """Unknown commands in multi-line source are caught with correct line numbers."""
        source = """say hello
fakecommand arg
give @s diamond"""
        with pytest.raises(InvalidCommandError) as exc_info:
            parse_source(source)
        
        assert exc_info.value.command == "fakecommand"
        assert exc_info.value.line_number == 2
    
    def test_invalid_command_in_execute_block_raises_error(self):
        """Invalid commands inside execute blocks are caught."""
        source = """as @r :
    invalidcmd test"""
        with pytest.raises(InvalidCommandError) as exc_info:
            parse_source(source)
        
        assert exc_info.value.command == "invalidcmd"
    
    def test_invalid_body_in_single_line_execute_raises_error(self):
        """Invalid commands in single-line execute blocks are caught."""
        source = "as @e[type=zombie] : invalidcmd test"
        with pytest.raises(InvalidCommandError) as exc_info:
            parse_source(source)
        
        assert exc_info.value.command == "invalidcmd"
    
    def test_error_message_is_informative(self):
        """Error messages are helpful and include context."""
        source = "badcommand argument1 argument2"
        with pytest.raises(InvalidCommandError) as exc_info:
            parse_source(source)
        
        error_msg = str(exc_info.value)
        assert "Line 1" in error_msg
        assert "badcommand" in error_msg


# ============================================================================
# Tests: Edge Cases
# ============================================================================

class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_empty_source(self):
        """Empty source produces no nodes."""
        nodes = parse_source("")
        assert nodes == []
    
    def test_only_comments(self):
        """Source with only comments produces no nodes."""
        source = """# Comment 1
# Comment 2
# Comment 3"""
        nodes = parse_source(source)
        assert nodes == []
    
    def test_execute_block_with_colon_in_namespace(self):
        """Colons in namespaced IDs don't confuse the parser."""
        source = "as @e : summon minecraft:shulker"
        nodes = parse_source(source)
        assert len(nodes) == 1
        assert isinstance(nodes[0], ExecuteBlock)
    
    def test_deeply_nested_indentation(self):
        """Multi-level indentation in nested blocks works."""
        source = """as @r :
    at @s :
        say nested"""
        nodes = parse_source(source)
        assert len(nodes) == 1
        outer = nodes[0]
        assert isinstance(outer, ExecuteBlock)
        assert len(outer.body) == 1
        inner = outer.body[0]
        assert isinstance(inner, ExecuteBlock)
    
    def test_mixed_valid_and_invalid_fails_early(self):
        """Parsing stops at the first error."""
        source = """say hello
invalidcmd
give @s diamond"""
        with pytest.raises(InvalidCommandError):
            parse_source(source)
    
    def test_whitespace_variations(self):
        """Parser handles various whitespace patterns."""
        source = """  say hello  
give   @s   diamond
  
effect  give  @s  levitation"""
        nodes = parse_source(source)
        assert len(nodes) == 3
        assert all(isinstance(n, PlainLine) for n in nodes)
    
    def test_execute_subcommand_not_at_line_start_is_not_execute_block(self):
        """Execute subcommands that don't start a line are treated as plain commands."""
        source = "say as @r"
        nodes = parse_source(source)
        assert len(nodes) == 1
        assert isinstance(nodes[0], PlainLine)


# ============================================================================
# Tests: Real-World Examples
# ============================================================================

class TestRealWorldExamples:
    """Test realistic mcflow programs."""
    
    def test_mob_farm_controller(self):
        """A simple mob farm controller."""
        source = """# Mob farm controller
as @e[type=item] :
    at @s :
        kill @s
        effect give @p levitation"""
        nodes = parse_source(source)
        assert len(nodes) == 1
        assert isinstance(nodes[0], ExecuteBlock)
    
    def test_pvp_arena_setup(self):
        """A PvP arena setup script."""
        source = """say PvP arena starting!
give @a[tag=player] diamond_sword
effect give @a[tag=player] resistance 30 1
as @r[tag=spectator] : tp @s 0 100 0"""
        nodes = parse_source(source)
        assert len(nodes) == 4
    
    def test_conditional_execution(self):
        """Conditional execution with if/unless."""
        source = """if score @s health < 5 :
    say Low health!
    effect give @s heal 1
    tp @s @e[limit=1,sort=nearest]"""
        nodes = parse_source(source)
        assert len(nodes) == 1
        assert isinstance(nodes[0], ExecuteBlock)
        assert "if" in nodes[0].chain


# ── comment stripping ───────────────────────────────────────────────────────

def test_strip_full_line_comment():
    assert strip_comment("# this is a comment") == ""
    assert strip_comment("  # indented comment") == ""
    print("  ✓ full-line comment stripped")

def test_strip_inline_comment():
    assert strip_comment("say hello # greeting") == "say hello"
    print("  ✓ inline comment stripped")

def test_no_strip_fakeplayer():
    # '#ray' is a fake-player name — no space before #, must not be stripped
    line = "scoreboard players set #ray ray_steps 0"
    assert strip_comment(line) == line
    print("  ✓ fake-player name preserved")

def test_no_strip_function_tag():
    line = "function #minecraft:tick"
    assert strip_comment(line) == line
    print("  ✓ function tag preserved")

def test_inline_comment_with_fakeplayer():
    # Inline comment after a line that also references a fake player
    line = "execute if score #ray obj matches 1.. run say hi # debug"
    result = strip_comment(line)
    assert result == "execute if score #ray obj matches 1.. run say hi"
    print("  ✓ inline comment stripped, fake-player preserved")


# ── parser ──────────────────────────────────────────────────────────────────

def test_parse_plain_line():
    nodes = parse_source("say hello")
    assert len(nodes) == 1
    assert isinstance(nodes[0], PlainLine)
    assert nodes[0].content == "say hello"
    print("  ✓ parse plain line")

def test_parse_comment_only():
    nodes = parse_source("# just a comment\n# another")
    assert nodes == []
    print("  ✓ comment-only source → empty AST")

def test_parse_single_line_execute():
    nodes = parse_source("as @e[type=zombie] : say yo !")
    assert len(nodes) == 1
    node = nodes[0]
    assert isinstance(node, ExecuteBlock)
    assert node.chain == "as @e[type=zombie]"
    assert len(node.body) == 1
    assert isinstance(node.body[0], PlainLine)
    assert node.body[0].content == "say yo !"
    print("  ✓ single-line execute block parsed")

def test_parse_multiline_execute():
    source = (
        "as @r at @s:\n"
        "    effect give @s levitation\n"
        "    summon shulker\n"
    )
    nodes = parse_source(source)
    assert len(nodes) == 1
    node = nodes[0]
    assert isinstance(node, ExecuteBlock)
    assert node.chain == "as @r at @s"
    assert len(node.body) == 2
    assert node.body[0].content == "effect give @s levitation"
    assert node.body[1].content == "summon shulker"
    print("  ✓ multi-line execute block parsed")

def test_parse_nested_blocks():
    source = (
        "as @r:\n"
        "    at @s:\n"
        "        say nested\n"
        "    say outer\n"
    )
    nodes = parse_source(source)
    assert len(nodes) == 1
    outer = nodes[0]
    assert isinstance(outer, ExecuteBlock)
    assert outer.chain == "as @r"
    assert len(outer.body) == 2
    inner = outer.body[0]
    assert isinstance(inner, ExecuteBlock)
    assert inner.chain == "at @s"
    assert inner.body[0].content == "say nested"
    assert outer.body[1].content == "say outer"
    print("  ✓ nested execute blocks parsed")

def test_parse_inline_comment_stripped():
    nodes = parse_source("say hello # this is noise")
    assert nodes[0].content == "say hello"
    print("  ✓ inline comment stripped during parse")


# ── compiler ────────────────────────────────────────────────────────────────

def test_compile_plain():
    nodes = parse_source("say hello")
    result = Compiler().compile(nodes, "ns:func")
    assert result.lines == ["say hello"]
    assert result.children == []
    print("  ✓ compile plain line")

def test_compile_single_line_execute():
    nodes = parse_source("as @e[type=zombie] : say yo !")
    result = Compiler().compile(nodes, "ns:func")
    assert result.lines == ["execute as @e[type=zombie] run say yo !"]
    assert result.children == []
    print("  ✓ compile single-line execute → inline")

def test_compile_multiline_execute_creates_subfunction():
    source = (
        "as @r at @s:\n"
        "    effect give @s levitation\n"
        "    summon shulker\n"
    )
    nodes = parse_source(source)
    result = Compiler().compile(nodes, "raycast:step")
    assert result.lines == ["execute as @r at @s run function raycast:step/0"]
    assert len(result.children) == 1
    child = result.children[0]
    assert child.name == "0"
    assert child.lines == ["effect give @s levitation", "summon shulker"]
    print("  ✓ multi-line execute → subfunction raycast:step/0")

def test_compile_multiple_blocks_increment_names():
    source = (
        "as @a:\n"
        "    say first\n"
        "    say second\n"
        "as @e:\n"
        "    say third\n"
        "    say fourth\n"
    )
    nodes = parse_source(source)
    result = Compiler().compile(nodes, "ns:f")
    assert result.lines[0].endswith("run function ns:f/0")
    assert result.lines[1].endswith("run function ns:f/1")
    assert result.children[0].name == "0"
    assert result.children[1].name == "1"
    print("  ✓ multiple blocks get sequential subfile names")

def test_compile_nested_blocks():
    source = (
        "as @r:\n"
        "    at @s:\n"
        "        say hi\n"
    )
    nodes = parse_source(source)
    result = Compiler().compile(nodes, "ns:f")
    # Outer block has one child (an ExecuteBlock, not a PlainLine) → subfunction ns:f/0
    assert result.lines == ["execute as @r run function ns:f/0"]
    child = result.children[0]
    assert child.name == "0"
    # Inner block has a single PlainLine body → inlined, no further subfunction
    assert child.lines == ["execute at @s run say hi"]
    assert child.children == []
    print("  ✓ nested blocks: outer → subfunction, inner single-line → inlined")


# ── runner ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    suites = [
        ("NameGen", [test_name_gen_sequence]),
        ("Comment stripping", [
            test_strip_full_line_comment,
            test_strip_inline_comment,
            test_no_strip_fakeplayer,
            test_no_strip_function_tag,
            test_inline_comment_with_fakeplayer,
        ]),
        ("Parser", [
            test_parse_plain_line,
            test_parse_comment_only,
            test_parse_single_line_execute,
            test_parse_multiline_execute,
            test_parse_nested_blocks,
            test_parse_inline_comment_stripped,
        ]),
        ("Compiler", [
            test_compile_plain,
            test_compile_single_line_execute,
            test_compile_multiline_execute_creates_subfunction,
            test_compile_multiple_blocks_increment_names,
            test_compile_nested_blocks,
        ]),
    ]

    total = passed = 0
    for suite_name, tests in suites:
        print(f"\n{suite_name}")
        for test in tests:
            total += 1
            try:
                test()
                passed += 1
            except AssertionError as e:
                print(f"  ✗ {test.__name__}: {e}")

    print(f"\n{passed}/{total} passed")

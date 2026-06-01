from __future__ import annotations
import re
from typing import List, Set, Tuple, Union, Optional
from pathlib import Path

from .ast_nodes import (
    ASTNode,
    ExecuteBlock,
    PlainLine,
    FunctionTag,
    TaggedFunction,
    IfBlock,
    BoolCondition,
    BoolOperation,
    SequenceBlock,
    CallParent,
    ExprBinOp,
    ExprVar,
    VarDecl,
    VarAssign,
    VarSwap,
)
from .expr_parser import parse_expr

BASE_DIR = Path(__file__).resolve().parent

CONDITION_SUBCOMMANDS = frozenset(
    line.strip()
    for line in (BASE_DIR / "data" / "condition_subcommands.txt").read_text().splitlines()
    if line.strip()
)

EXECUTE_SUBCOMMANDS = frozenset(
    line.strip()
    for line in (BASE_DIR / "data" / "execute_subcommands.txt").read_text().splitlines()
    if line.strip()
)

COMMANDS = frozenset(
    line.strip()
    for line in (BASE_DIR / "data" / "commands.txt").read_text().splitlines()
    if line.strip()
)

DUAL_PURPOSE_KEYWORDS = EXECUTE_SUBCOMMANDS & COMMANDS

# MCFlow language keywords that can never be variable names
_MCFLOW_KEYWORDS = frozenset({
    "IF", "ELIF", "ELSE", "SEQUENCE", "CALLSELF", "CALLPARENT", "TAGS", "int",
})


# ─────────────────────────────────────────────────────────────
# Exceptions
# ─────────────────────────────────────────────────────────────

class MCFlowParseError(Exception):
    pass


class InvalidCommandError(MCFlowParseError):
    def __init__(self, line_number: int, command: str, context: str = ""):
        message = f"Line {line_number}: Unknown command '{command}'"
        if context:
            message += f"\n  Context: {context}"
        super().__init__(message)


# ─────────────────────────────────────────────────────────────
# Boolean Parsing Logic
# ─────────────────────────────────────────────────────────────

def _tokenize_bool_expr(expr: str) -> List[str]:
    """Splits expression into logic keywords, parens, and condition fragments."""
    pattern = r'\(|\)|AND|OR|XOR|NOT|[^\s()]+(?:\s+[^\s()]+)*'
    tokens = re.findall(pattern, expr)
    return [t.strip() for t in tokens if t.strip()]


def _parse_bool_expression(tokens: List[str], line_number: int) -> Union[BoolOperation, BoolCondition]:
    """Recursive descent parser for boolean logic following operator precedence."""

    def parse_primary(t_list: List[str]):
        if not t_list:
            raise MCFlowParseError(f"Line {line_number}: Unexpected end of boolean expression")

        token = t_list.pop(0)

        if token == '(':
            node = parse_or(t_list)
            if not t_list or t_list.pop(0) != ')':
                raise MCFlowParseError(f"Line {line_number}: Mismatched parenthesis in IF condition")
            return node

        if token == 'NOT':
            return BoolOperation('NOT', [parse_primary(t_list)])

        base_subcommand = token.split()[0]
        if base_subcommand not in CONDITION_SUBCOMMANDS:
            raise MCFlowParseError(f"Line {line_number}: '{base_subcommand}' is not a valid execute if/unless subcommand")

        return BoolCondition(token)

    def parse_and_xor(t_list: List[str]):
        left = parse_primary(t_list)
        while t_list and t_list[0] in ('AND', 'XOR'):
            op = t_list.pop(0)
            right = parse_primary(t_list)
            left = BoolOperation(op, [left, right])
        return left

    def parse_or(t_list: List[str]):
        left = parse_and_xor(t_list)
        while t_list and t_list[0] == 'OR':
            op = t_list.pop(0)
            right = parse_and_xor(t_list)
            left = BoolOperation(op, [left, right])
        return left

    result = parse_or(tokens)
    if tokens:
        raise MCFlowParseError(f"Line {line_number}: Trailing characters in boolean expression")
    return result


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def strip_comment(raw: str) -> str:
    stripped = raw.strip()
    if stripped.startswith("TAGS:") or stripped.startswith("TAGS :"):
        return raw.rstrip().replace(r"\#", "#")
    if stripped.startswith("#"):
        return ""
    idx = raw.find(" # ")
    if idx != -1:
        raw = raw[:idx]
    return raw.rstrip().replace(r"\#", "#")


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip())


def _is_valid_command(first_word: str) -> bool:
    INTERNAL_KEYWORDS = {"SEQUENCE", "CALLSELF", "CALLPARENT", "IF", "ELIF", "ELSE"}
    return first_word in COMMANDS or first_word in DUAL_PURPOSE_KEYWORDS or first_word in INTERNAL_KEYWORDS


def _is_execute_subcommand(first_word: str) -> bool:
    return first_word in EXECUTE_SUBCOMMANDS or first_word in DUAL_PURPOSE_KEYWORDS


def _validate_plain_line(content: str, line_number: int) -> None:
    if not content or not content.strip():
        return
    first_word = content.split()[0]
    if not _is_valid_command(first_word):
        raise InvalidCommandError(line_number=line_number, command=first_word, context=content[:60])


def _find_block_separator(text: str) -> int:
    """Finds the colon separator while ignoring colons inside [] or {}."""
    match = re.search(r":(?![^\[]*\])(?![^{]*})", text)
    return match.start() if match else -1


# ─────────────────────────────────────────────────────────────
# Variable parsing helpers
# ─────────────────────────────────────────────────────────────

# int myvar = <expr>
_DECL_RE = re.compile(
    r"^int\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$",
    re.IGNORECASE,
)

# name <op>= expr  OR  name = expr  (single variable on LHS)
_ASSIGN_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*)\s*([+\-*/%]?=)\s*(.+)$",
)

# a , b , ... = c , d , ...  (multi-LHS, all identifiers)
_SWAP_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)+)"
    r"\s*=\s*"
    r"([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*)$",
)


def _validate_var_name(name: str, line_number: int) -> None:
    """Raise MCFlowParseError if *name* clashes with any reserved word."""
    upper = name.upper()
    if (
        name in _MCFLOW_KEYWORDS
        or upper in _MCFLOW_KEYWORDS
        or name in COMMANDS
        or upper in COMMANDS
        or name in EXECUTE_SUBCOMMANDS
        or upper in EXECUTE_SUBCOMMANDS
        or name in CONDITION_SUBCOMMANDS
        or upper in CONDITION_SUBCOMMANDS
    ):
        raise MCFlowParseError(
            f"Line {line_number}: '{name}' is a reserved keyword or Minecraft "
            f"command and cannot be used as a variable name."
        )


def _check_expr_vars(expr, declared_vars: Set[str], line_number: int) -> None:
    """Walk an Expr tree and verify every ExprVar has been declared."""
    from .ast_nodes import ExprConstant, ExprVar, ExprBinOp
    if isinstance(expr, ExprConstant):
        return
    if isinstance(expr, ExprVar):
        if expr.name not in declared_vars:
            raise MCFlowParseError(
                f"Line {line_number}: Variable '{expr.name}' has not been declared."
            )
    if isinstance(expr, ExprBinOp):
        _check_expr_vars(expr.left, declared_vars, line_number)
        _check_expr_vars(expr.right, declared_vars, line_number)


def _try_parse_var_decl(
    content: str,
    line_number: int,
    declared_vars: Set[str],
) -> Optional[VarDecl]:
    """
    Match  int <name> = <expr>.
    Returns a VarDecl and mutates declared_vars, or returns None.
    """
    m = _DECL_RE.match(content)
    if not m:
        return None

    name, expr_str = m.group(1), m.group(2)
    _validate_var_name(name, line_number)

    if name in declared_vars:
        raise MCFlowParseError(
            f"Line {line_number}: Variable '{name}' is already declared in this scope."
        )

    expr = parse_expr(expr_str, line_number)
    _check_expr_vars(expr, declared_vars, line_number)

    declared_vars.add(name)
    return VarDecl(var_name=name, init=expr)


def _try_parse_var_assign(
    content: str,
    line_number: int,
    declared_vars: Set[str],
) -> Optional[Union[VarAssign, VarSwap]]:
    """
    Match variable assignments and swaps.
    Returns VarAssign | VarSwap or None (caller falls through to plain-line handling).
    """
    # ── Multi-LHS swap: a, b = c, d ─────────────────────────
    m_swap = _SWAP_RE.match(content)
    if m_swap:
        lhs_raw, rhs_raw = m_swap.group(1), m_swap.group(2)
        lhs = [t.strip() for t in lhs_raw.split(",")]
        rhs = [t.strip() for t in rhs_raw.split(",")]

        if len(lhs) != len(rhs):
            raise MCFlowParseError(
                f"Line {line_number}: Multi-assignment requires the same number of "
                f"variables on each side (got {len(lhs)} vs {len(rhs)})."
            )

        for name in lhs + rhs:
            if name not in declared_vars:
                raise MCFlowParseError(
                    f"Line {line_number}: Variable '{name}' has not been declared."
                )

        return VarSwap(pairs=list(zip(lhs, rhs)))

    # ── Simple / compound assignment: name <op>= expr ────────
    m_assign = _ASSIGN_RE.match(content)
    if not m_assign:
        return None

    name, op, expr_str = m_assign.group(1), m_assign.group(2), m_assign.group(3)

    # Only handle as a variable assignment if the name was already declared;
    # otherwise fall through so the line can be treated as a plain command.
    if name not in declared_vars:
        return None

    if op not in ("=", "+=", "-=", "*=", "/=", "%="):
        raise MCFlowParseError(
            f"Line {line_number}: Unknown assignment operator '{op}'."
        )

    expr = parse_expr(expr_str, line_number)
    _check_expr_vars(expr, declared_vars, line_number)

    # Expand compound operators: x += e  →  VarAssign(x, BinOp(+, Var(x), e))
    if op != "=":
        sc_op = op[0]
        expr = ExprBinOp(operator=sc_op, left=ExprVar(name), right=expr)

    return VarAssign(var_name=name, expr=expr)


# ─────────────────────────────────────────────────────────────
# Inline body parser
# ─────────────────────────────────────────────────────────────

def _parse_inline_body(
    content: str,
    line_number: int,
    declared_vars: Set[str],
) -> List[ASTNode]:
    """Recursively parses an inline string into AST nodes."""
    content = content.strip()
    if not content:
        return []

    # Handle keywords that don't use colons first
    words = content.split()
    if words[0] == "CALLSELF":
        return [CallParent(depth=0)]
    if words[0] == "CALLPARENT":
        depth = 1
        if len(words) > 1:
            try:
                depth = int(words[1])
            except ValueError:
                raise MCFlowParseError(f"Line {line_number}: CALLPARENT requires an integer argument")
        return [CallParent(depth=depth)]

    # Variable declarations and assignments are valid inline too
    decl = _try_parse_var_decl(content, line_number, declared_vars)
    if decl:
        return [decl]

    assign = _try_parse_var_assign(content, line_number, declared_vars)
    if assign:
        return [assign]

    sep_idx = _find_block_separator(content)

    if sep_idx != -1:
        header = content[:sep_idx].strip()
        body_str = content[sep_idx + 1:].strip()

        words = header.split()
        if not words:
            return _parse_inline_body(body_str, line_number, declared_vars)

        first_word = words[0]

        if first_word == "IF":
            cond_str = header[2:].strip()
            condition = _parse_bool_expression(_tokenize_bool_expr(cond_str), line_number)
            return [IfBlock(
                condition=condition,
                body=_parse_inline_body(body_str, line_number, declared_vars),
                elif_blocks=[],
            )]

        if first_word == "SEQUENCE":
            return [SequenceBlock(body=_parse_inline_body(body_str, line_number, declared_vars))]

        if _is_execute_subcommand(first_word):
            return [ExecuteBlock(chain=header, body=_parse_inline_body(body_str, line_number, declared_vars))]

    # Default case: plain Minecraft command
    _validate_plain_line(content, line_number)
    return [PlainLine(content)]


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def parse_source(source: str) -> List[ASTNode]:
    raw_lines = source.splitlines()
    processed: List[Tuple[int, str, int]] = []

    for i, raw in enumerate(raw_lines, start=1):
        indent = _indent_of(raw)
        content = strip_comment(raw).strip()
        if content:
            processed.append((indent, content, i))

    declared_vars: Set[str] = set()
    nodes, _ = _parse_block(processed, 0, 0, declared_vars)

    tags: List[FunctionTag] = []
    idx = 0
    while idx < len(nodes) and isinstance(nodes[idx], FunctionTag):
        tags.append(nodes[idx])
        idx += 1

    body = nodes[idx:]
    if any(isinstance(n, FunctionTag) for n in body):
        raise MCFlowParseError("Tags must appear only at start of function")

    if tags:
        return [TaggedFunction(tags=tags, body=body)]
    return nodes


def _parse_block(
    lines: List[Tuple[int, str, int]],
    pos: int,
    base_indent: int,
    declared_vars: Set[str],
) -> Tuple[List[ASTNode], int]:

    nodes: List[ASTNode] = []
    encountered_non_tag = False

    while pos < len(lines):
        indent, content, line_number = lines[pos]
        if indent < base_indent:
            break

        sep_idx = _find_block_separator(content)
        header_text = content[:sep_idx] if sep_idx != -1 else content
        header_words = header_text.split()
        first_word = header_words[0] if header_words else ""

        # ── TAGS ────────────────────────────────────────────
        if content.startswith("TAGS:") or content.startswith("TAGS :"):
            if base_indent != 0:
                raise MCFlowParseError(f"Line {line_number}: TAGS only allowed at root")
            if encountered_non_tag:
                raise MCFlowParseError(f"Line {line_number}: TAGS must appear first")

            colon_pos = content.find(":")
            raw = content[colon_pos + 1:].strip()
            parts = [p.strip() for p in raw.split(",") if p.strip()]
            nodes.extend([FunctionTag.parse(p) for p in parts])
            pos += 1
            continue

        encountered_non_tag = True

        # ── VARIABLE DECLARATION ─────────────────────────────
        decl = _try_parse_var_decl(content, line_number, declared_vars)
        if decl:
            nodes.append(decl)
            pos += 1
            continue

        # ── VARIABLE ASSIGNMENT / SWAP ───────────────────────
        assign = _try_parse_var_assign(content, line_number, declared_vars)
        if assign:
            nodes.append(assign)
            pos += 1
            continue

        # ── IF / ELIF / ELSE ────────────────────────────────
        if first_word in ("IF", "ELIF", "ELSE"):
            if first_word in ("ELIF", "ELSE"):
                if not nodes or not isinstance(nodes[-1], IfBlock):
                    raise MCFlowParseError(f"Line {line_number}: {first_word} must follow an IF or ELIF block")
                if first_word == "ELSE" and nodes[-1].else_body is not None:
                    raise MCFlowParseError(f"Line {line_number}: IF block already has an ELSE")

            if sep_idx == -1:
                raise MCFlowParseError(f"Line {line_number}: {first_word} statement missing separator ':'")

            header = content[:sep_idx].strip()
            body_str = content[sep_idx + 1:].strip()
            is_inline = len(body_str) > 0

            if first_word == "ELSE":
                condition_node = None
            else:
                cond_str = header[len(first_word):].strip()
                condition_node = _parse_bool_expression(_tokenize_bool_expr(cond_str), line_number)

            if is_inline:
                inner_body = _parse_inline_body(body_str, line_number, declared_vars)
                new_pos = pos + 1
            else:
                new_pos = pos + 1
                if new_pos < len(lines) and lines[new_pos][0] > indent:
                    inner_body, new_pos = _parse_block(lines, new_pos, lines[new_pos][0], declared_vars)
                else:
                    inner_body = []

            if first_word == "IF":
                nodes.append(IfBlock(condition=condition_node, body=inner_body, elif_blocks=[]))
            elif first_word == "ELIF":
                nodes[-1].elif_blocks.append((condition_node, inner_body))
            elif first_word == "ELSE":
                nodes[-1].else_body = inner_body

            pos = new_pos
            continue

        # ── SEQUENCE ────────────────────────────────────────
        if first_word == "SEQUENCE":
            if sep_idx == -1:
                raise MCFlowParseError(f"Line {line_number}: SEQUENCE missing separator ':'")

            body_str = content[sep_idx + 1:].strip()
            is_inline = len(body_str) > 0

            if is_inline:
                nodes.append(SequenceBlock(body=_parse_inline_body(body_str, line_number, declared_vars)))
                pos += 1
            else:
                pos += 1
                if pos < len(lines) and lines[pos][0] > indent:
                    inner_body, pos = _parse_block(lines, pos, lines[pos][0], declared_vars)
                    nodes.append(SequenceBlock(body=inner_body))
                else:
                    nodes.append(SequenceBlock(body=[]))
            continue

        # ── CALLSELF / CALLPARENT ───────────────────────────
        if first_word in ("CALLSELF", "CALLPARENT"):
            depth = 0
            if first_word == "CALLPARENT":
                depth = 1
                parts = content.split()
                if len(parts) > 1:
                    try:
                        depth = int(parts[1])
                    except ValueError:
                        raise MCFlowParseError(f"Line {line_number}: CALLPARENT requires an integer argument")

            nodes.append(CallParent(depth=depth))
            pos += 1
            continue

        # ── EXECUTE ─────────────────────────────────────────
        if _is_execute_subcommand(first_word):
            if sep_idx != -1:
                header = content[:sep_idx].strip()
                body_str = content[sep_idx + 1:].strip()
                is_inline = len(body_str) > 0

                if is_inline:
                    nodes.append(ExecuteBlock(chain=header, body=_parse_inline_body(body_str, line_number, declared_vars)))
                    pos += 1
                else:
                    pos += 1
                    if pos < len(lines) and lines[pos][0] > indent:
                        inner_body, pos = _parse_block(lines, pos, lines[pos][0], declared_vars)
                        nodes.append(ExecuteBlock(chain=header, body=inner_body))
                    else:
                        nodes.append(ExecuteBlock(chain=header, body=[]))
                continue

        # ── PLAIN LINE ──────────────────────────────────────
        _validate_plain_line(content, line_number)
        nodes.append(PlainLine(content))
        pos += 1

    return nodes, pos
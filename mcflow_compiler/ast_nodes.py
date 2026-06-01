from __future__ import annotations
from dataclasses import dataclass
from typing import Union, List, Optional


# ─────────────────────────────────────────────────────────────
# Core AST nodes
# ─────────────────────────────────────────────────────────────

@dataclass
class PlainLine:
    """A single verbatim mcfunction line (comments already stripped)."""
    content: str


@dataclass
class ExecuteBlock:
    """An implicit execute chain with a body of one or more nodes."""
    chain: str
    body: List[ASTNode]


@dataclass
class FunctionTag:
    """A Minecraft function tag applied to the current function."""
    namespace: str
    name: str

    @staticmethod
    def parse(tag_str: str) -> FunctionTag:
        if not tag_str.startswith('#'):
            raise ValueError(f"FunctionTag must start with '#', got: {tag_str}")

        tag_content = tag_str[1:]

        if ':' in tag_content:
            namespace, name = tag_content.split(':', 1)
            if not namespace or not name:
                raise ValueError(f"Invalid tag format: {tag_str}")
            return FunctionTag(namespace=namespace, name=name)

        if not tag_content:
            raise ValueError(f"Invalid tag format: {tag_str}")

        return FunctionTag(namespace="minecraft", name=tag_content)

    def __str__(self) -> str:
        return f"#{self.namespace}:{self.name}"


@dataclass
class TaggedFunction:
    """Function body with leading tags."""
    tags: List[FunctionTag]
    body: List[ASTNode]


@dataclass
class BoolCondition:
    """A raw Minecraft execute if/unless subcommand (e.g., 'entity @s')."""
    subcommand: str


@dataclass
class BoolOperation:
    """Represents AND, OR, XOR, NOT."""
    operator: str
    values: List[Union[BoolOperation, BoolCondition]]


@dataclass
class IfBlock:
    """Handles IF/ELIF/ELSE structures."""
    condition: Union[BoolOperation, BoolCondition]
    body: List[ASTNode]
    elif_blocks: List[tuple[Union[BoolOperation, BoolCondition], List[ASTNode]]]
    else_body: Optional[List[ASTNode]] = None


@dataclass
class SequenceBlock:
    """A recursive sequence definition."""
    body: List[ASTNode]


@dataclass
class CallParent:
    """Represents CALLSELF (depth 0) or CALLPARENT (depth >= 1)."""
    depth: int


# ─────────────────────────────────────────────────────────────
# Variable expression tree nodes
# ─────────────────────────────────────────────────────────────

@dataclass
class ExprConstant:
    """An integer literal, e.g. 42."""
    value: int


@dataclass
class ExprVar:
    """A reference to a declared variable, e.g. 'myint'."""
    name: str


@dataclass
class ExprBinOp:
    """
    A binary arithmetic operation.
    operator is one of: '+', '-', '*', '/', '%'
    """
    operator: str
    left: Expr
    right: Expr


Expr = Union[ExprConstant, ExprVar, ExprBinOp]


# ─────────────────────────────────────────────────────────────
# Variable statement nodes
# ─────────────────────────────────────────────────────────────

@dataclass
class VarDecl:
    """
    int <name> = <expr>
    Declares a new integer variable and sets its initial value.
    """
    var_name: str
    init: Expr


@dataclass
class VarAssign:
    """
    <name> = <expr>  or compound  <name> += <expr>  etc.
    The parser always expands compound operators into a full Expr tree
    before constructing this node, so the compiler only ever sees a plain
    assignment.
    """
    var_name: str
    expr: Expr


@dataclass
class VarSwap:
    """
    a, b = c, d
    Parallel assignment using the scoreboard >< operator.
    pairs is a list of (target_name, source_name).
    """
    pairs: List[tuple[str, str]]


ASTNode = Union[
    PlainLine,
    ExecuteBlock,
    FunctionTag,
    TaggedFunction,
    IfBlock,
    SequenceBlock,
    CallParent,
    VarDecl,
    VarAssign,
    VarSwap,
]
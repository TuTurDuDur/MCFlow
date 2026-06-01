"""
expr_parser.py  –  Arithmetic expression parser for MCFlow variables.

Parses strings like:
    (a % b) + (c / d)
    myint + 1
    -3 * (x + y)

Returns an Expr tree (ExprConstant | ExprVar | ExprBinOp).
"""
from __future__ import annotations

import re
from typing import List, Tuple

from .ast_nodes import Expr, ExprConstant, ExprVar, ExprBinOp


# ─────────────────────────────────────────────────────────────
# Tokeniser
# ─────────────────────────────────────────────────────────────

_TOKEN_RE = re.compile(
    r"""
      (?P<num>  -?\d+     )   # integer literal (may be negative)
    | (?P<id>   [A-Za-z_][A-Za-z0-9_]* )   # identifier
    | (?P<op>   [+\-*/%]  )   # arithmetic operator
    | (?P<lp>   \(        )   # left  paren
    | (?P<rp>   \)        )   # right paren
    | (?P<ws>   \s+       )   # whitespace (skipped)
    """,
    re.VERBOSE,
)


def _tokenize(text: str, line_number: int) -> List[Tuple[str, str]]:
    """Return list of (kind, value) pairs, whitespace excluded."""
    tokens: List[Tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise SyntaxError(
                f"Line {line_number}: Unexpected character '{text[pos]}' "
                f"in expression: {text!r}"
            )
        pos = m.end()
        kind = m.lastgroup
        if kind == "ws":
            continue
        tokens.append((kind, m.group()))
    return tokens


# ─────────────────────────────────────────────────────────────
# Recursive-descent parser
#
# Grammar (standard precedence, left-associative):
#   expr   → term   { ('+' | '-') term   }
#   term   → factor { ('*' | '/' | '%') factor }
#   factor → '(' expr ')' | NUM | ID | '-' factor
# ─────────────────────────────────────────────────────────────

class _ExprParser:
    def __init__(self, tokens: List[Tuple[str, str]], line_number: int):
        self._toks = tokens
        self._pos  = 0
        self._ln   = line_number

    # ── helpers ──────────────────────────────────────────────

    def _peek(self) -> Tuple[str, str] | None:
        if self._pos < len(self._toks):
            return self._toks[self._pos]
        return None

    def _consume(self) -> Tuple[str, str]:
        tok = self._toks[self._pos]
        self._pos += 1
        return tok

    def _expect(self, kind: str, value: str | None = None) -> Tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise SyntaxError(
                f"Line {self._ln}: Unexpected end of expression, "
                f"expected {'any ' + kind if value is None else repr(value)}"
            )
        if tok[0] != kind or (value is not None and tok[1] != value):
            expected = repr(value) if value else kind
            raise SyntaxError(
                f"Line {self._ln}: Expected {expected} but got {tok[1]!r}"
            )
        return self._consume()

    def _at_end(self) -> bool:
        return self._pos >= len(self._toks)

    # ── grammar rules ─────────────────────────────────────────

    def parse(self) -> Expr:
        node = self._expr()
        if not self._at_end():
            extra = self._toks[self._pos][1]
            raise SyntaxError(
                f"Line {self._ln}: Unexpected token {extra!r} in expression"
            )
        return node

    def _expr(self) -> Expr:
        left = self._term()
        while (tok := self._peek()) and tok[0] == "op" and tok[1] in ("+", "-"):
            op = self._consume()[1]
            right = self._term()
            left = ExprBinOp(operator=op, left=left, right=right)
        return left

    def _term(self) -> Expr:
        left = self._factor()
        while (tok := self._peek()) and tok[0] == "op" and tok[1] in ("*", "/", "%"):
            op = self._consume()[1]
            right = self._factor()
            left = ExprBinOp(operator=op, left=left, right=right)
        return left

    def _factor(self) -> Expr:
        tok = self._peek()
        if tok is None:
            raise SyntaxError(f"Line {self._ln}: Unexpected end of expression")

        # Parenthesised sub-expression
        if tok[0] == "lp":
            self._consume()
            node = self._expr()
            self._expect("rp", ")")
            return node

        # Unary minus on a factor
        if tok[0] == "op" and tok[1] == "-":
            self._consume()
            inner = self._factor()
            # Fold into a constant if possible
            if isinstance(inner, ExprConstant):
                return ExprConstant(-inner.value)
            return ExprBinOp(operator="-", left=ExprConstant(0), right=inner)

        # Integer literal
        if tok[0] == "num":
            self._consume()
            return ExprConstant(int(tok[1]))

        # Identifier (variable reference)
        if tok[0] == "id":
            self._consume()
            return ExprVar(tok[1])

        raise SyntaxError(
            f"Line {self._ln}: Unexpected token {tok[1]!r} in expression"
        )


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def parse_expr(text: str, line_number: int) -> Expr:
    """Parse an arithmetic expression string into an Expr tree."""
    tokens = _tokenize(text.strip(), line_number)
    if not tokens:
        raise SyntaxError(f"Line {line_number}: Empty expression")
    return _ExprParser(tokens, line_number).parse()

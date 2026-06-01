from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Set, Tuple

from .ast_nodes import (
    ASTNode,
    ExecuteBlock,
    PlainLine,
    TaggedFunction,
    FunctionTag,
    IfBlock,
    BoolCondition,
    BoolOperation,
    SequenceBlock,
    CallParent,
    ExprConstant,
    ExprVar,
    ExprBinOp,
    Expr,
    VarDecl,
    VarAssign,
    VarSwap,
)
from .name_gen import NameGen


# ─────────────────────────────────────────────────────────────
# Scoreboard objective constants
# ─────────────────────────────────────────────────────────────

_VAR_OBJ = "mcflow.localvariables"
_SYS_OBJ = "mcflow.system"

# Arithmetic operator → scoreboard player operation token
_ARITH_OP_MAP = {
    "+": "+=",
    "-": "-=",
    "*": "*=",
    "/": "/=",
    "%": "%=",
}


# ─────────────────────────────────────────────────────────────
# Output data structures
# ─────────────────────────────────────────────────────────────

@dataclass
class CompiledTag:
    namespace: str
    name: str
    functions: Set[str]


@dataclass
class CompiledFunction:
    name: str
    lines: List[str] = field(default_factory=list)
    tags: List[CompiledTag] = field(default_factory=list)


@dataclass
class CompiledModule:
    root: CompiledFunction
    helpers: List[CompiledFunction] = field(default_factory=list)


# ─────────────────────────────────────────────────────────────
# Expression compiler (inline – no separate module needed)
# ─────────────────────────────────────────────────────────────

def _var_player(root_id: str, var_name: str) -> str:
    """
    Return the fake-player name for a declared variable.
    'mynamespace:path/to/func'  →  'mynamespace.path.to.func.<var_name>'
    """
    if ":" in root_id:
        ns, path = root_id.split(":", 1)
    else:
        ns, path = "minecraft", root_id
    return f"{ns}.{path.replace('/', '.')}.{var_name}"


class _ExprCompiler:
    """
    Compiles an Expr tree into a flat list of scoreboard commands.

    Variables live in mcflow.localvariables.
    Intermediate values live in mcflow.system under fake-player names
    temp0, temp1, … (reset per expression).

    Returns (lines, result_player, result_objective).
    After executing *lines* the integer result is at result_player / result_objective.
    """

    def __init__(self, root_id: str):
        self._root_id = root_id
        self._ctr = 0

    def compile(self, expr: Expr) -> Tuple[List[str], str, str]:
        self._ctr = 0
        lines: List[str] = []
        player, obj = self._node(expr, lines)
        return lines, player, obj

    def _new_temp(self) -> str:
        name = f"temp{self._ctr}"
        self._ctr += 1
        return name

    def _node(self, expr: Expr, lines: List[str]) -> Tuple[str, str]:
        if isinstance(expr, ExprConstant):
            tmp = self._new_temp()
            lines.append(f"scoreboard players set {tmp} {_SYS_OBJ} {expr.value}")
            return tmp, _SYS_OBJ

        if isinstance(expr, ExprVar):
            return _var_player(self._root_id, expr.name), _VAR_OBJ

        if isinstance(expr, ExprBinOp):
            return self._binop(expr, lines)

        raise NotImplementedError(type(expr).__name__)

    def _binop(self, expr: ExprBinOp, lines: List[str]) -> Tuple[str, str]:
        op = _ARITH_OP_MAP[expr.operator]

        lp, lo = self._node(expr.left,  lines)
        rp, ro = self._node(expr.right, lines)

        # The left operand must be mutable (in mcflow.system).
        # If it's currently a variable (mcflow.localvariables), copy it to a temp first.
        if lo == _VAR_OBJ:
            tmp = self._new_temp()
            lines.append(f"scoreboard players operation {tmp} {_SYS_OBJ} = {lp} {_VAR_OBJ}")
            lp, lo = tmp, _SYS_OBJ

        lines.append(f"scoreboard players operation {lp} {_SYS_OBJ} {op} {rp} {ro}")
        return lp, _SYS_OBJ


def _emit_expr_to_var(
    expr: Expr,
    dest_var: str,
    root_id: str,
    target: CompiledFunction,
) -> None:
    """Compile *expr* and store the result into *dest_var* in mcflow.localvariables."""
    ec = _ExprCompiler(root_id)
    lines, rp, ro = ec.compile(expr)
    target.lines.extend(lines)
    dest_player = _var_player(root_id, dest_var)
    target.lines.append(
        f"scoreboard players operation {dest_player} {_VAR_OBJ} = {rp} {ro}"
    )


# ─────────────────────────────────────────────────────────────
# Compiler
# ─────────────────────────────────────────────────────────────

class Compiler:

    def compile(
        self,
        nodes: List[ASTNode],
        namespaced_id: str,
    ) -> CompiledModule:
        func_name = namespaced_id.split(":")[-1].split("/")[-1]
        root = CompiledFunction(name=func_name)
        module = CompiledModule(root=root)

        if len(nodes) == 1 and isinstance(nodes[0], TaggedFunction):
            tagged_node = nodes[0]
            for tag in tagged_node.tags:
                root.tags.append(self._tag_to_compiled(tag, namespaced_id))
            nodes_to_compile = tagged_node.body
        else:
            nodes_to_compile = nodes

        self._compile_nodes(
            nodes=nodes_to_compile,
            target=root,
            module=module,
            current_id=namespaced_id,
            root_id=namespaced_id,
            name_gen=NameGen(),
            sequence_stack=[namespaced_id],
        )

        return module

    # ------------------------------------------------------------------

    def _compile_nodes(
        self,
        nodes: List[ASTNode],
        target: CompiledFunction,
        module: CompiledModule,
        current_id: str,
        root_id: str,
        name_gen: NameGen,
        sequence_stack: List[str],
    ) -> None:
        for node in nodes:
            self._compile_node(node, target, module, current_id, root_id, name_gen, sequence_stack)

    def _compile_node(
        self,
        node: ASTNode,
        target: CompiledFunction,
        module: CompiledModule,
        current_id: str,
        root_id: str,
        name_gen: NameGen,
        sequence_stack: List[str],
    ) -> None:

        if isinstance(node, PlainLine):
            target.lines.append(node.content)

        elif isinstance(node, ExecuteBlock):
            self._compile_execute_block(node, target, module, current_id, root_id, name_gen, sequence_stack)

        elif isinstance(node, IfBlock):
            self._compile_if_block(node, target, module, current_id, root_id, name_gen, sequence_stack)

        elif isinstance(node, TaggedFunction):
            self._compile_tagged_function(node, target, module, current_id, root_id, name_gen, sequence_stack)

        elif isinstance(node, SequenceBlock):
            self._compile_sequence_block(node, target, module, current_id, root_id, name_gen, sequence_stack)

        elif isinstance(node, CallParent):
            self._compile_call_parent(node, target, module, current_id, root_id, name_gen, sequence_stack)

        # ── Variable nodes ───────────────────────────────────

        elif isinstance(node, VarDecl):
            _emit_expr_to_var(node.init, node.var_name, root_id, target)

        elif isinstance(node, VarAssign):
            _emit_expr_to_var(node.expr, node.var_name, root_id, target)

        elif isinstance(node, VarSwap):
            self._compile_var_swap(node, target, root_id)

        else:
            raise NotImplementedError(type(node).__name__)

    # ------------------------------------------------------------------

    def _compile_var_swap(
        self,
        node: VarSwap,
        target: CompiledFunction,
        root_id: str,
    ) -> None:
        seen: set[frozenset] = set()
        for lhs_name, rhs_name in node.pairs:
            if lhs_name == rhs_name:
                continue
            key = frozenset((lhs_name, rhs_name))
            if key in seen:
                continue
            seen.add(key)
            lhs_player = _var_player(root_id, lhs_name)
            rhs_player = _var_player(root_id, rhs_name)
            target.lines.append(
                f"scoreboard players operation {lhs_player} {_VAR_OBJ} "
                f">< {rhs_player} {_VAR_OBJ}"
            )
    # ------------------------------------------------------------------

    def _compile_sequence_block(
        self,
        block: SequenceBlock,
        target: CompiledFunction,
        module: CompiledModule,
        current_id: str,
        root_id: str,
        name_gen: NameGen,
        sequence_stack: List[str],
    ) -> None:
        namespace, root_path = self._get_ids(root_id)
        seq_name = name_gen.next()
        seq_id = f"zzzmcflow:{namespace}/{root_path}/{seq_name}"

        child = CompiledFunction(name=seq_name)
        module.helpers.append(child)

        target.lines.append(f"function {seq_id}")

        self._compile_nodes(
            nodes=block.body,
            target=child,
            module=module,
            current_id=seq_id,
            root_id=root_id,
            name_gen=name_gen,
            sequence_stack=sequence_stack + [seq_id],
        )

    def _compile_call_parent(
        self,
        node: CallParent,
        target: CompiledFunction,
        module: CompiledModule,
        current_id: str,
        root_id: str,
        name_gen: NameGen,
        sequence_stack: List[str],
    ) -> None:
        if node.depth < 0 or node.depth >= len(sequence_stack):
            raise ValueError(
                f"CALLPARENT/CALLSELF depth {node.depth} is out of bounds. "
                f"Current sequence depth is {len(sequence_stack) - 1}."
            )
        target_id = sequence_stack[-(node.depth + 1)]
        target.lines.append(f"function {target_id}")

    # ------------------------------------------------------------------

    def _compile_if_block(
        self,
        block: IfBlock,
        target: CompiledFunction,
        module: CompiledModule,
        current_id: str,
        root_id: str,
        name_gen: NameGen,
        sequence_stack: List[str],
    ) -> None:
        # OPTIMIZATION: Single IF block with no ELIF or ELSE
        if not block.elif_blocks and block.else_body is None:
            cond_str = self._get_condition_string(block.condition, module, root_id, name_gen)

            if len(block.body) == 1:
                if isinstance(block.body[0], PlainLine):
                    target.lines.append(f"execute {cond_str} run {block.body[0].content}")
                    return
                elif isinstance(block.body[0], CallParent):
                    node = block.body[0]
                    if node.depth < 0 or node.depth >= len(sequence_stack):
                        raise ValueError(f"CALLPARENT depth {node.depth} out of bounds.")
                    target_id = sequence_stack[-(node.depth + 1)]
                    target.lines.append(f"execute {cond_str} run function {target_id}")
                    return

            namespace, root_path = self._get_ids(root_id)
            sub_name = name_gen.next()
            sub_id = f"zzzmcflow:{namespace}/{root_path}/{sub_name}"
            child = CompiledFunction(name=sub_name)
            module.helpers.append(child)

            target.lines.append(f"execute {cond_str} run function {sub_id}")
            self._compile_nodes(block.body, child, module, sub_id, root_id, name_gen, sequence_stack)
            return

        # --- Fork Management (Full Logic) ---
        target.lines.append("scoreboard players set forknumber mcflow.system -1")

        if_cond = self._get_condition_string(block.condition, module, root_id, name_gen)
        target.lines.append(f"execute {if_cond} run scoreboard players set forknumber mcflow.system 0")

        for i, (elif_cond, _) in enumerate(block.elif_blocks, start=1):
            cond_str = self._get_condition_string(elif_cond, module, root_id, name_gen)
            target.lines.append(
                f"execute if score forknumber mcflow.system matches -1 {cond_str} "
                f"run scoreboard players set forknumber mcflow.system {i}"
            )

        target.lines.append(
            "execute store result storage mcflow:system forkmanagement.forknumber int 1 "
            "run scoreboard players get forknumber mcflow.system"
        )

        namespace, root_path = self._get_ids(root_id)

        bodies = [(0, block.body)] + [(i, b) for i, (_, b) in enumerate(block.elif_blocks, 1)]
        if block.else_body is not None:
            bodies.append((-1, block.else_body))

        dispatcher_name = name_gen.next()
        dispatcher_id = f"zzzmcflow:{namespace}/{root_path}/{dispatcher_name}"
        dispatcher_func = CompiledFunction(name=dispatcher_name)
        module.helpers.append(dispatcher_func)

        for fork_idx, nodes in bodies:
            if not nodes:
                continue

            body_name = name_gen.next()
            body_id = f"zzzmcflow:{namespace}/{root_path}/{body_name}"
            body_func = CompiledFunction(name=body_name)
            module.helpers.append(body_func)

            self._compile_nodes(nodes, body_func, module, body_id, root_id, name_gen, sequence_stack)

            dispatcher_func.lines.append(
                f'$execute if predicate {{condition:"minecraft:value_check",value:$(forknumber),range:{fork_idx}}} '
                f'run function {body_id}'
            )

        if block.else_body is None:
            target.lines.append(
                f"execute if score forknumber mcflow.system matches 0.. "
                f"run function {dispatcher_id} with storage mcflow:system forkmanagement"
            )
        else:
            target.lines.append(f"function {dispatcher_id} with storage mcflow:system forkmanagement")

    # ------------------------------------------------------------------

    def _get_condition_string(self, node, module, root_id, name_gen) -> str:
        if isinstance(node, BoolCondition):
            return f"if {node.subcommand}"

        if isinstance(node, BoolOperation):
            if node.operator == "AND":
                parts = [self._get_condition_string(v, module, root_id, name_gen) for v in node.values]
                return " ".join(parts)

            if node.operator == "NOT":
                child_str = self._get_condition_string(node.values[0], module, root_id, name_gen)
                if " " not in child_str.strip() or child_str.startswith("if function"):
                    return self._invert_prefix(child_str)
                helper_id = self._create_bool_helper(node.values[0], module, root_id, name_gen)
                return f"unless function {helper_id}"

            helper_id = self._create_bool_helper(node, module, root_id, name_gen)
            return f"if function {helper_id}"

        return ""

    def _create_bool_helper(self, node, module: CompiledModule, root_id: str, name_gen: NameGen) -> str:
        namespace, root_path = self._get_ids(root_id)
        sub_name = name_gen.next()
        sub_id = f"zzzmcflow:{namespace}/{root_path}/{sub_name}"
        helper = CompiledFunction(name=sub_name)
        module.helpers.append(helper)

        if isinstance(node, BoolCondition):
            cond = self._get_condition_string(node, module, root_id, name_gen)
            helper.lines.append(f"execute {cond} run return 1")
            helper.lines.append("return 0")
            return sub_id

        if node.operator == "OR":
            for val in node.values:
                cond = self._get_condition_string(val, module, root_id, name_gen)
                helper.lines.append(f"execute {cond} run return 1")
            helper.lines.append("return 0")

        elif node.operator == "XOR":
            cond_a = self._get_condition_string(node.values[0], module, root_id, name_gen)
            cond_b = self._get_condition_string(node.values[1], module, root_id, name_gen)
            inv_a  = self._invert_logic(node.values[0], module, root_id, name_gen)
            inv_b  = self._invert_logic(node.values[1], module, root_id, name_gen)
            helper.lines.append(f"execute {cond_a} {inv_b} run return 1")
            helper.lines.append(f"execute {cond_b} {inv_a} run return 1")
            helper.lines.append("return 0")

        elif node.operator == "AND":
            cond = " ".join(self._get_condition_string(v, module, root_id, name_gen) for v in node.values)
            helper.lines.append(f"execute {cond} run return 1")
            helper.lines.append("return 0")

        return sub_id

    def _invert_prefix(self, condition: str) -> str:
        if condition.startswith("if "):
            return "unless " + condition[3:]
        if condition.startswith("unless "):
            return "if " + condition[7:]
        return condition

    def _invert_logic(self, node, module, root_id, name_gen) -> str:
        s = self._get_condition_string(node, module, root_id, name_gen)
        if " " not in s.strip() or s.startswith("if function") or s.startswith("unless function"):
            return self._invert_prefix(s)
        hid = self._create_bool_helper(node, module, root_id, name_gen)
        return f"unless function {hid}"

    # ------------------------------------------------------------------

    def _get_ids(self, root_id: str) -> Tuple[str, str]:
        if ":" in root_id:
            namespace, root_path = root_id.split(":", 1)
        else:
            namespace, root_path = "minecraft", root_id
        return namespace, root_path

    def _compile_execute_block(self, block, target, module, current_id, root_id, name_gen, sequence_stack) -> None:
        if len(block.body) == 1:
            if isinstance(block.body[0], PlainLine):
                target.lines.append(f"execute {block.chain} run {block.body[0].content}")
                return
            elif isinstance(block.body[0], CallParent):
                node = block.body[0]
                if node.depth < 0 or node.depth >= len(sequence_stack):
                    raise ValueError(f"CALLPARENT depth {node.depth} out of bounds.")
                target_id = sequence_stack[-(node.depth + 1)]
                target.lines.append(f"execute {block.chain} run function {target_id}")
                return

        namespace, root_path = self._get_ids(root_id)
        sub_name = name_gen.next()
        sub_id = f"zzzmcflow:{namespace}/{root_path}/{sub_name}"

        target.lines.append(f"execute {block.chain} run function {sub_id}")

        child = CompiledFunction(name=sub_name)
        module.helpers.append(child)
        self._compile_nodes(block.body, child, module, sub_id, root_id, name_gen, sequence_stack)

    def _compile_tagged_function(self, tagged_func, target, module, current_id, root_id, name_gen, sequence_stack) -> None:
        for tag in tagged_func.tags:
            target.tags.append(self._tag_to_compiled(tag, current_id))
        self._compile_nodes(tagged_func.body, target, module, current_id, root_id, name_gen, sequence_stack)

    def _tag_to_compiled(self, tag: FunctionTag, current_id: str) -> CompiledTag:
        return CompiledTag(namespace=tag.namespace, name=tag.name, functions={current_id})

    def generate_system_module(self) -> CompiledModule:
        """Generates the core mcflow system functions and tags."""
        setup_func = CompiledFunction(
            name="setup",
            lines=[
                "scoreboard objectives add mcflow.system dummy",
                "scoreboard objectives add mcflow.localvariables dummy",
            ],
            tags=[
                CompiledTag(
                    namespace="minecraft",
                    name="load",
                    functions={"zzzmcflow:setup"},
                )
            ],
        )
        return CompiledModule(root=setup_func)
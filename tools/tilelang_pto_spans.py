"""Recover statement locations by lowering a marked copy of the final device TIR."""
import ast
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory


DSL_MARK = re.compile(r'^(\s*)pto\.mem_bar\("(viewer_(?:before|after)_\d+)"\)$')
IR_MARK = re.compile(r'^\s*pto\.mem_bar "VST_VST" \{viewer\.span = "(viewer_(before|after)_(\d+))"\}$')
# A uniquely attributed, result-less operation survives tracing without changing SSA numbers.
# Only the second, compile-to-text invocation receives this helper.
MARK_HELPER = '''from ptoas.mlir import ir
from ptoas.mlir.dialects import pto as _viewer_pto
from ptodsl._ops_common import _membar_attr
def _viewer_mark(label):
    op = _viewer_pto.MemBarOp(kind=_membar_attr("VST_VST"))
    op.operation.attributes["viewer.span"] = ir.StringAttr.get(label)
'''


def source_position(stmt):
    import tvm

    # tirx wheels do not all expose Stmt.span in Python.
    tree = json.loads(tvm.ir.save_json(stmt))
    nodes = tree["nodes"]
    index = nodes[tree["root_index"]]["data"].get("span")
    if index:
        span = nodes[index]["data"]
        return nodes[span["source_name"]]["data"], span["line"]


def mark_device_statements(mod, sources):
    import tvm
    from tvm import tirx as tir

    copy = tvm.ir.load_json(tvm.ir.save_json(mod))
    positions = []
    by_file = {}

    def mark(stmt):
        if not isinstance(stmt, (tir.Bind, tir.Evaluate, tir.BufferStore)):
            return
        pos = source_position(stmt)
        if not pos:
            return
        path, number = pos
        if path not in by_file:
            lines = sources.get(path)
            if lines is None and Path(path).suffix == ".py" and Path(path).is_file():
                lines = Path(path).read_text(encoding="utf-8").splitlines()
            leaves = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Return)
            by_file[path] = {node.lineno for node in ast.walk(ast.parse("\n".join(lines or [])))
                             if isinstance(node, leaves)}
            if by_file[path]:
                sources[path] = lines
        # Some unrolled and cloned statements inherit only a loop or with-block span.
        if number not in by_file[path]:
            return
        ident = len(positions)
        positions.append(pos)

        def boundary(side):
            kind = tir.StringImm(f"viewer_{side}_{ident}")
            return tir.Evaluate(tir.call_intrin("handle", tvm.ir.Op.get("tl.simd.mem_bar"), kind))

        return tir.SeqStmt([boundary("before"), stmt, boundary("after")])

    for key, func in list(copy.functions.items()):
        copy.update_func(key, func.with_body(tir.stmt_functor.ir_transform(func.body, None, mark)))
    generate = tvm.get_global_func("target.build.tilelang_pto_without_compile")
    target = next(iter(copy.functions.values())).attrs["target"]
    return str(generate(copy, target).inspect_source()), positions


def prepare_marked_dsl(marked, original):
    clean, rewritten, labels = [], [], []
    for line in marked.splitlines(keepends=True):
        match = DSL_MARK.fullmatch(line.rstrip("\r\n"))
        if match:
            labels.append(match[2])
            rewritten.append(f'{match[1]}_viewer_mark("{match[2]}")\n')
        else:
            clean.append(line)
            rewritten.append(line)
    if "".join(clean) != original:
        raise ValueError("Source markers changed the original PTODSL")
    return MARK_HELPER + "".join(rewritten), labels


def map_marked_mlir(marked, original, labels, positions):
    clean, seen, mapping = [], [], {}
    active = None
    for line in marked.splitlines(keepends=True):
        match = IR_MARK.fullmatch(line.rstrip("\r\n"))
        if match:
            label, side, ident = match[1], match[2], int(match[3])
            if not 0 <= ident < len(positions):
                raise ValueError("Unknown TIR source marker")
            if side == "before" and active is None:
                active = ident
            elif side == "after" and active == ident:
                active = None
            else:
                raise ValueError("Unpaired TIR source markers")
            seen.append(label)
        else:
            clean.append(line)
            if active is not None and line.strip() and not line.lstrip().startswith(("}", "//")):
                mapping[len(clean)] = positions[active]
    if active is not None or seen != labels:
        raise ValueError("PTODSL and MLIR source markers differ")
    if "".join(clean) != original:
        raise ValueError("Source markers changed the original MLIR")
    return mapping


def lower_statement_map(marked, original, names, mlir, lower):
    marked_dsl, positions = marked
    source, labels = prepare_marked_dsl(marked_dsl, original)
    if not labels:
        return {}
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "marked.mlir"
        lower(source, names, Path(tmp) / "marked.py", out)
        return map_marked_mlir(out.read_text(encoding="utf-8"), mlir, labels, positions)

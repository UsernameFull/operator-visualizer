"""Capture the PTO compiler input, TIR source spans and allocation evidence in one build."""
import hashlib
import importlib
import itertools
import json
import warnings
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from tilelang_pto_spans import lower_statement_map, mark_device_statements, source_position
from tilelang_vector_memory import vector_regions


TIR_OPS = {
    "tl.ascend_copy_gm_to_cbuf": "mte_gm_l1_frac",
    "tl.ascend_load_cbuf_to_ca": "mte_l1_l0a",
    "tl.ascend_load_cbuf_to_cb": "mte_l1_l0b",
    "tl.ascend_mad": "mad",
    "tl.ascend_copy_matrix_cc_to_ub": "mte_l0c_ub",
    "tl.ascend_nd2nz_post_copy": "mte_ub_l1",
    "tl.ascend_copy_ubuf_to_gm": "mte_ub_gm",
}


def collect_sites(func, sources):
    import tvm
    from tvm import tirx as tir

    visit = tir.stmt_functor.post_order_visit
    bounds = {}
    sites = []
    def index_loop(node):
        if isinstance(node, tir.For) and isinstance(node.min, tir.IntImm) and isinstance(node.extent, tir.IntImm):
            start, count = int(node.min), int(node.extent)
            bounds[node.loop_var] = range(start, start + count)
    visit(func.body, index_loop)
    analyzer = tvm.arith.Analyzer()
    def byte_offsets(expr, width):
        variables = []
        visit(expr, lambda n: variables.append(n) if isinstance(n, tir.Var) else None)
        count = 1
        for var in variables:
            if var not in bounds:
                return []
            count *= len(bounds[var])
        if count > 4096:
            return []
        values = set()
        for point in itertools.product(*(bounds[v] for v in variables)):
            subs = {v: tir.IntImm(v.dtype, x) for v, x in zip(variables, point)}
            val = analyzer.simplify(tir.stmt_functor.substitute(expr, subs))
            if not isinstance(val, tir.IntImm):
                return []
            values.add(int(val) * width)
        return sorted(values)

    def collect(stmt):
        vf = isinstance(stmt, tir.SBlock) and stmt.name_hint == "SIMD_VF"
        if vf:
            kind = "vecscope"
        elif isinstance(stmt, tir.Evaluate) and isinstance(stmt.value, tir.Call):
            kind = TIR_OPS.get(getattr(stmt.value.op, "name", ""))
        else:
            return
        if not kind:
            return
        row = dict(kind=kind, operands=[])
        pos = source_position(stmt)
        if pos:
            path = Path(pos[0])
            if path.is_file():
                sources.setdefault(str(path), path.read_text(encoding="utf-8").splitlines())
                row["source"] = pos
        def operand(call):
            if not isinstance(call, tir.Call) or getattr(call.op, "name", "").split(".")[-1] != "tvm_access_ptr":
                return
            dtype, buf, offset, extent, mask = call.args
            if not isinstance(buf, tir.Var):
                return
            width = tvm.DataType(dtype.dtype).bits // 8
            item = dict(name=buf.name, mode=int(mask), expression=str(offset), elementBytes=width)
            if not vf and width and isinstance(extent, tir.IntImm):
                item.update(offsets=byte_offsets(offset, width), extent=int(extent) * width)
            if item not in row["operands"]:
                row["operands"].append(item)
        visit(stmt.body if vf else stmt.value, operand)
        if vf:
            row["vectorRegions"] = vector_regions(stmt, bounds)
        sites.append(row)
    visit(func.body, collect)
    return sites


def compile_capture(program, out, config):
    import tilelang
    import tvm
    from tilelang.contrib import pto_toolchain as pto
    from tilelang.jit import kernel as jit

    sources, sites = {}, []
    @tvm.ir.instrument.pass_instrument
    class AllocationInput:
        def run_before_pass(self, mod, info):
            if info.name == "tl.MergeUBAllocations":
                for func in mod.functions.values():
                    sites.extend(collect_sites(func, sources))

    lower, extract, instruments = pto.compile_ptodsl_to_pto, pto.extract_aicore_binary, jit.create_pass_instruments
    engine = importlib.import_module("tilelang.engine.lower")
    prepare = getattr(engine, "_prepare_device_codegen_mod", None)
    marked = None
    statement_sources = {}
    def capture_device(mod):
        nonlocal marked
        device = prepare(mod)
        try:
            marked = mark_device_statements(device, sources)
        except Exception as error:
            marked = None
            warnings.warn(f"Statement mapping unavailable in this TileLang build: {error}")
        return device

    def save_mlir(source, names, src_path, out_path, *args, **kwargs):
        lower(source, names, src_path, out_path, *args, **kwargs)
        mlir = Path(out_path).read_bytes()
        (out / "kernel.mlir").write_bytes(mlir)
        if marked is not None:
            try:
                statement_sources.update(lower_statement_map(marked, source, names, mlir.decode("utf-8"), lower))
            except Exception as error:
                warnings.warn(f"Could not verify supplemental statement locations: {error}")

    def save_elf(*args, **kwargs):
        data = extract(*args, **kwargs)
        (out / "kernel.aibin").write_bytes(data)
        return data
    hook = patch.object(engine, "_prepare_device_codegen_mod", capture_device) if prepare else nullcontext()
    with hook, patch.object(pto, "compile_ptodsl_to_pto", save_mlir), patch.object(pto, "extract_aicore_binary", save_elf), \
         patch.object(jit, "create_pass_instruments", lambda **kw: [*instruments(**kw), AllocationInput()]):
        kernel = tilelang.compile(program, target="pto", out_idx=-1,
                                  pass_configs={**config, "tl.debug_merge_shared_memory_allocations": True})
    if not sites or not all((out / n).is_file() for n in ("kernel.mlir", "kernel.aibin")):
        raise ValueError("Missing compiler input or TIR sites. Capture in a fresh TileLang cache.")
    digest = lambda name: hashlib.sha256((out / name).read_bytes()).hexdigest()
    metadata = dict(sites=sites, sources=sources, mlirSha256=digest("kernel.mlir"), binarySha256=digest("kernel.aibin"))
    if statement_sources:
        metadata["statementSources"] = statement_sources
    (out / "tir-sites.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    return kernel

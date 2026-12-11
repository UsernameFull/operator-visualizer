"""Static byte coverage within an unconditional VF, grouped by enclosing loop iteration."""
import itertools
import math
import operator


def vector_regions(block, bounds):
    from tvm import DataType, tirx as tir

    visit = tir.stmt_functor.post_order_visit
    inner, masks, accesses, unknown = set(), {}, {}, set()
    pointer_stores = {}
    cursor_updates = {}
    conditional = False

    def inspect(node):
        nonlocal conditional
        if isinstance(node, tir.IfThenElse):
            conditional = True
        elif isinstance(node, tir.For):
            inner.add(node.loop_var)
            # Record only unconditional stores directly in this loop.
            body = node.body.seq if isinstance(node.body, tir.SeqStmt) else [node.body]
            for stmt in body:
                if isinstance(stmt, tir.BufferStore):
                    cursor_updates[stmt] = node
        elif isinstance(node, tir.BufferStore):
            pointer_stores.setdefault(node.buffer.data, []).append(node)
        elif isinstance(node, tir.Bind) and isinstance(node.value, tir.Call):
            if getattr(node.value.op, "name", "") == "tl.simd.pset":
                masks[node.var] = getattr(node.value.args[-1], "value", None)
        elif isinstance(node, tir.Call):
            op = getattr(node.op, "name", "")
            for ptr in node.args:
                if not isinstance(ptr, tir.Call) or getattr(ptr.op, "name", "").split(".")[-1] != "tvm_access_ptr":
                    continue
                dtype, buf, offset, extent, mode = ptr.args
                if not isinstance(buf, tir.Var):
                    continue
                key = buf.name, int(mode)
                layout = getattr(node.args[-1], "value", None)
                load = (op, layout) in {("tl.simd.vld", "NORM"), ("tl.simd.vld", "BRC_B32"),
                                        ("tl.simd.vld2", "DINTLV_B32")}
                store = (op == "tl.simd.vsts" and len(node.args) == 4 and
                         (layout, masks.get(node.args[2])) in {("NORM_B32", "PAT_ALL"), ("ONEPT_B32", "PAT_VL1")})
                if (not load and not store) or not isinstance(extent, tir.IntImm):
                    unknown.add(key)
                    continue
                width = DataType(dtype.dtype).bits // 8
                accesses.setdefault(key, []).append((offset, width, int(extent) * width))

    visit(block.body, inspect)
    if conditional:
        return []
    operations = {tir.Add: operator.add, tir.Sub: operator.sub, tir.Mul: operator.mul,
                  tir.FloorDiv: operator.floordiv, tir.FloorMod: operator.mod}

    def evaluator(expr, variables):
        if isinstance(expr, tir.IntImm):
            val = int(expr)
            return lambda point: val
        if isinstance(expr, tir.Var) and expr in bounds:
            if expr not in variables:
                variables.append(expr)
            index = variables.index(expr)
            return lambda point: point[index]
        op = operations.get(type(expr))
        if op:
            a, b = evaluator(expr.a, variables), evaluator(expr.b, variables)
            return lambda point: op(a(point), b(point))
        raise ValueError("Unbounded vector pointer")

    result = []
    # VSSTB writes 32-byte blocks at block_stride and advances the cursor in
    # 32-byte units. Recognize a single bounded loop updating its own local pointer.
    for writes in pointer_stores.values():
        first, *updates = writes
        ptr = first.value
        if (not updates or not isinstance(ptr, tir.Call) or
                getattr(ptr.op, "name", "").split(".")[-1] != "tvm_access_ptr" or
                len(first.indices) != 1 or not isinstance(first.indices[0], tir.IntImm) or int(first.indices[0]) != 0):
            continue
        dtype, buf, offset, extent, mode = ptr.args
        if not isinstance(buf, tir.Var) or not isinstance(extent, tir.IntImm) or int(mode) != 2:
            continue
        loop = cursor_updates.get(updates[0])
        if loop is None or loop.loop_var not in bounds or any(s not in cursor_updates or
                not cursor_updates[s].same_as(loop) for s in updates):
            continue
        nested = []
        visit(block.body, lambda n: visit(n.body, lambda child: nested.append(True) if child.same_as(loop) else None)
              if isinstance(n, tir.For) and not n.same_as(loop) else None)
        if nested:
            continue
        configs = set()
        for stmt in updates:
            call = stmt.value
            if not isinstance(call, tir.Call) or getattr(call.op, "name", "") != "tl.simd.vsstb" or len(call.args) != 5:
                break
            vec, cursor, config, mask, update = call.args
            if (not isinstance(cursor, tir.BufferLoad) or not cursor.buffer.data.same_as(first.buffer.data)
                    or len(cursor.indices) != 1 or len(stmt.indices) != 1
                    or any(not isinstance(i, tir.IntImm) or int(i) != 0 for i in (stmt.indices[0], cursor.indices[0]))
                    or not isinstance(config, tir.IntImm) or int(config) & 0xffff != 1
                    or getattr(update, "value", None) != "POST_UPDATE"):
                break
            dt = DataType(vec.dtype)
            if dt.bits != 16 or dt.lanes != 128 or masks.get(mask) != "PAT_VL128":
                break
            configs.add(int(config) >> 16)
        else:
            if len(configs) != 1:
                continue
            block_count, stride = 8, configs.pop() * 32
            length = len(bounds[loop.loop_var]) * len(updates) * 32
            width = DataType(dtype.dtype).bits // 8
            if not length or stride < length or (block_count - 1) * stride + length > int(extent) * width:
                continue
            variables = []
            try:
                evaluate = evaluator(offset, variables)
            except ValueError:
                continue
            if any(v in inner for v in variables) or math.prod(len(bounds[v]) for v in variables) > 4096:
                continue
            starts = {evaluate(p) * width for p in itertools.product(*(bounds[v] for v in variables))}
            result.append(dict(name=buf.name, mode=2, offsets=sorted(starts), bytes=length,
                               burstCount=block_count, strideBytes=stride))
    for (name, mode), refs in accesses.items():
        if (name, mode) in unknown:
            continue
        terms = []
        outer_vars = []
        try:
            for expr, width, size in refs:
                variables = []
                evaluate = evaluator(expr, variables)
                for var in variables:
                    if var not in inner and var not in outer_vars:
                        outer_vars.append(var)
                terms.append((variables, evaluate, width, size))
        except ValueError:
            continue
        # Inner loops on different statements run independently. Taking their Cartesian
        # product can turn two 32-row scans of the same tile into 1024 permutations.
        outer_count = math.prod(len(bounds[v]) for v in outer_vars)
        work = sum(math.prod(len(bounds[v]) for v in vs if v in inner) for vs, *_ in terms)
        if outer_count * work > 200000:
            continue
        alternatives = set()
        for coordinates in itertools.product(*(bounds[v] for v in outer_vars)):
            outer = dict(zip(outer_vars, coordinates))
            spans = set()
            for variables, evaluate, width, size in terms:
                ranges = [bounds[v] if v in inner else [outer[v]] for v in variables]
                for point in itertools.product(*ranges):
                    begin = evaluate(point) * width
                    spans.add((begin, begin + size))
            merged = []
            for begin, end in sorted(spans):
                if merged and begin <= merged[-1][1]:
                    merged[-1][1] = max(end, merged[-1][1])
                else:
                    merged.append([begin, end])
            if len(merged) == 1:
                alternatives.add(tuple(merged[0]))
            else:
                break
        else:
            sizes = {end - begin for begin, end in alternatives}
            if len(sizes) == 1 and min(sizes) > 0:
                result.append(dict(name=name, mode=mode, offsets=sorted(b for b, _ in alternatives),
                                   bytes=sizes.pop()))
    return result

#!/usr/bin/env python3
"""Load or generate a build-matched Triton PC -> MLIR -> Python source map."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath


LANES = {"cubecore0": "AIC-0", "veccore0": "AIV-0", "veccore1": "AIV-1"}
ELF_NAME = "aicore_binary.o"
BASE_NAME = "pc_start_addr.txt"


def _read(path):
    return path.read_text(encoding="utf-8-sig")


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _json(path):
    return json.loads(_read(path), object_pairs_hook=_unique_object)


def _object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object for {label}")
    return value


def _lines(value, label):
    if not isinstance(value, list) or not all(isinstance(line, str) for line in value):
        raise ValueError(f"Expected a list of strings for {label}")
    return value


def _number(value, label):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"0[xX][0-9a-fA-F]+|[0-9]+", value):
        return int(value, 16 if value.lower().startswith("0x") else 10)
    raise ValueError(f"Invalid {label}: {value!r}")


def _line(value, lines, label):
    if type(value) is not int or not 1 <= value <= len(lines):
        raise ValueError(f"{label} line out of range: {value!r} (1–{len(lines)})")
    return value


def _digest(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError(f"{label} requires a full SHA-256")
    return value.lower()


def _capture_pair(directory):
    """Resolve only within the chosen invocation, never by matching the map's SHA."""
    if not directory.is_dir():
        raise ValueError(f"Not a trace directory: {directory}")
    root = directory
    if re.fullmatch(r"core\d+\.(cubecore0|veccore[01])", root.name):
        root = root.parent
    trace_root = root
    if root.name in ("simulator", "dump"):
        root = root.parent
    dirs = list(dict.fromkeys((trace_root, root, root / "dump")))
    if not root.name.startswith("OPPROF_"):
        # Flat demo exports and a stage/sim directory containing one invocation.
        invocations = sorted({p for p in (*root.glob("OPPROF_*"), *root.glob("sim/OPPROF_*"))
                              if p.is_dir()})
        if len(invocations) > 1:
            raise ValueError(f"Ambiguous profiled invocations under {root}: {invocations}")
        dirs.extend(p / "dump" for p in invocations)
    candidates = [p for p in dirs if (p / ELF_NAME).exists() or (p / BASE_NAME).exists()]
    if len(candidates) != 1:
        raise ValueError(f"Expected one profiled ELF/PC base pair near {directory}; found {candidates}")
    elf, base = (candidates[0] / name for name in (ELF_NAME, BASE_NAME))
    if not elf.is_file() or not base.is_file():
        raise ValueError(f"Missing profiled ELF or PC base in {candidates[0]}")
    return elf, base


def load_source_map(map_path, trace_directory, records, kernel):
    """Return a compilerDump for a selected trace, or raise ValueError on mismatch.

    ``records`` are import_capture simulator records (coreId, pc, pipe, mnemonic).
    The selected trace must retain a colocated profiled ELF and PC base artifact.
    Unobserved map PCs and observed PCs without a mapping produce no bindings.
    """
    table = _object(_json(Path(map_path)), "source map")
    if not kernel or table.get("kernel") != kernel:
        raise ValueError(f"Source map kernel mismatch: {table.get('kernel')!r} != {kernel!r}")
    source = _object(table.get("source"), "source")
    elf, base_file = _capture_pair(Path(trace_directory).resolve())
    if _digest(source.get("profiledBinarySha256"), "profiledBinarySha256") != _sha(elf):
        raise ValueError(f"Profiled ELF SHA-256 mismatch: {elf}")
    base = _number(_read(base_file).strip(), "captured PC base")
    if _number(source.get("loadAddress"), "map PC base") != base:
        raise ValueError(f"PC base mismatch: {base_file}")
    text_size = (_number(source["profiledTextSize"], ".text size")
                 if "profiledTextSize" in source else None)
    if text_size == 0:
        raise ValueError("Empty profiled .text")

    ir_name = table.get("irFileName")
    if not isinstance(ir_name, str) or not ir_name.strip():
        raise ValueError("Missing irFileName")
    ir = _lines(table.get("irTextLines"), "irTextLines")
    locations = {}
    for core, entries in _object(table.get("locations"), "locations").items():
        if core not in LANES.values():
            raise ValueError(f"Unknown source map core: {core!r}")
        for pc, line in _object(entries, f"locations[{core}]").items():
            address = _number(pc, "map PC")
            key = core, address
            if address < base or (text_size is not None and address >= base + text_size):
                raise ValueError(f"PC outside profiled address range: {core} {pc}")
            if key in locations:
                raise ValueError(f"Ambiguous PC spelling: {core} {pc}")
            locations[key] = _line(line, ir, f"IR at {core} {pc}")

    source_key = "kernelSource" if "kernelSource" in table else "tritonSource"
    triton = _object(table.get(source_key, {}), source_key).copy()
    if source_key == "kernelSource" and triton.get("frontend") != "TileLang":
        raise ValueError("Invalid kernelSource.frontend")
    helpers = triton.get("relatedFiles", [])
    if not isinstance(helpers, list):
        raise ValueError("Expected relatedFiles array")
    seen_lines = set()
    for source_file in [triton, *helpers]:
        _object(source_file, "Python source")
        py = _lines(source_file.get("lines", []), "tritonSource.lines")
        name = source_file.get("fileName", "")
        if not isinstance(name, str) or (py and not name):
            raise ValueError("Missing or invalid tritonSource.fileName")
        ir_to_py = {}
        for key, value in _object(source_file.get("irToSource", {}), "irToSource").items():
            index = _line(_number(key, "IR line"), ir, "IR")
            if index in seen_lines:
                raise ValueError(f"Ambiguous IR line spelling or file: {key}")
            seen_lines.add(index)
            ir_to_py[str(index)] = _line(value, py, triton.get("frontend", "Triton") + " source")
        source_file.update(fileName=name, lines=py, irToSource=ir_to_py)
        for key, stack in _object(source_file.get("irToCallsite", {}), "irToCallsite").items():
            if key not in ir_to_py or not isinstance(stack, list) or not stack or any(
                not isinstance(site, dict) or not isinstance(site.get("file"), str) or not site["file"]
                or type(site.get("line")) is not int or site["line"] < 1
                or type(site.get("column")) is not int or site["column"] < 0 for site in stack
            ):
                raise ValueError(f"Invalid Python callsite for IR {key}")

    bindings = {}
    for rec in records:
        core, pc = rec["coreId"], _number(rec["pc"], "trace PC")
        key = core, pc
        line = locations.get(key)
        if line is None:
            continue
        binding = dict(coreId=core, pc=hex(pc), irLine=line, pipe=rec["pipe"],
                       opSymbol=rec["mnemonic"], opText=ir[line - 1].strip())
        if bindings.setdefault(key, binding) != binding:
            raise ValueError(f"Ambiguous instruction at {core} {hex(pc)}")
    dump = dict(irFileName=ir_name, irTextLines=ir, pcToIrMap=list(bindings.values()),
                lineTableSource=source, memoryPlan=[])
    dump[source_key] = triton
    if table.get("codeKind") in ("assembly", "mlir"):
        dump["codeKind"] = table["codeKind"]
    return dump


def _tool(*command):
    try:
        result = subprocess.run(command, capture_output=True, check=True,
                                encoding="utf-8", env={**os.environ, "LC_ALL": "C"})
    except FileNotFoundError as exc:
        raise ValueError(f"Required tool not on PATH: {command[0]}") from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"{command[0]} failed ({exc.returncode}): {exc.stderr.strip()}") from exc
    return result.stdout


def _elf(path, kernel, work):
    sections = _tool("readelf", "-SW", str(path))
    text = re.findall(r"\[\s*(\d+)\]\s+\.text\s+PROGBITS\s+([\da-fA-F]+)\s+\S+\s+([\da-fA-F]+)", sections)
    if len(text) != 1:
        raise ValueError(f"Expected one .text section in {path}")
    index, addr, size = text[0]
    addr, size = int(addr, 16), int(size, 16)
    payload = work / "text"
    payload.unlink(missing_ok=True)
    # An explicit output object prevents llvm-objcopy from rewriting the input.
    _tool("llvm-objcopy", "--dump-section", f".text={payload}", str(path), str(work / "copy.o"))
    if not size or payload.stat().st_size != size:
        raise ValueError(f"Invalid .text extent in {path}")
    symbols = set()
    for value, length, bind, section, name in re.findall(
        r"^\s*\d+:\s+([\da-fA-F]+)\s+(\d+)\s+FUNC\s+(\S+)\s+\S+\s+(\S+)\s+(\S+)",
        _tool("readelf", "-Ws", str(path)), re.M,
    ):
        if section == index:
            symbols.add((name, int(value, 16), int(length), bind))
    entries = sorted((name, start, length) for name, start, length, bind in symbols
                     if bind in ("GLOBAL", "WEAK") and name in (kernel, kernel + "_mix_aic", kernel + "_mix_aiv"))
    if {name for name, _, _ in entries} not in ({kernel}, {kernel + "_mix_aic", kernel + "_mix_aiv"}) or (
        len(entries) != len({name for name, _, _ in entries}) or
        any(length <= 0 or start < addr or start + length > addr + size for _, start, length in entries)
    ):
        raise ValueError(f"Missing or ambiguous kernel entry symbols for {kernel} in {path}")
    header = _tool("readelf", "-h", str(path))
    abi = tuple(re.findall(r"^\s*(?:Class|Data|Type|Machine|Flags):\s*(.*)$", header, re.M))
    debug = all(re.search(rf"\]\s+{re.escape(section)}\s", sections)
                for section in (".debug_info", ".debug_line"))
    return (addr, size, _sha(payload), symbols, abi), entries, debug


def _select_debug(cache, kernel, profiled, work):
    candidates = sorted(cache.rglob(f"{kernel}.npubin")) if cache.is_dir() else [cache]
    matches, rejected = [], []
    for candidate in candidates:
        try:
            if candidate.name != f"{kernel}.npubin":
                raise ValueError("unexpected cache filename")
            info, entries, debug = _elf(candidate, kernel, work)
            if info != profiled or not debug:
                raise ValueError(".text, ELF ABI or function symbols differ, or DWARF is absent")
            matches.append((candidate, entries))
        except (ValueError, OSError) as exc:
            rejected.append(f"{candidate}: {exc}")
    if len(matches) != 1:
        raise ValueError(f"Expected one matching DWARF cache candidate, found {len(matches)}: "
                         + "; ".join(str(p) for p, _ in matches) + "; ".join(rejected))
    return matches[0]


# Based on the batch export_stage_ir.py MLIR location handling. Require positional
# equivalence of both printer outputs instead of scanning ahead for a similar op.
_ALIAS = re.compile(r"\s*(#loc\d*)\s*=\s*loc\((.*)\)\s*")
_LOC = re.compile(r' loc\(')
_LOC_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|[()]')
_FILE_LOC = re.compile(r'"([^"\\]+)":(\d+):(\d+)')
_REF = re.compile(r"#loc\d*\b")


def _split_locs(line):
    parts, locations, end = [], [], 0
    for match in _LOC.finditer(line):
        if match.start() < end:
            continue
        depth = 1
        for token in _LOC_TOKEN.finditer(line, match.end()):
            depth += (token[0] == "(") - (token[0] == ")")
            if depth == 0:
                parts.append(line[end:match.start()])
                locations.append((line[match.end():token.start()], token.end()))
                end = token.end()
                break
        else:
            raise ValueError("Unbalanced MLIR loc expression")
    return "".join(parts) + line[end:], locations


def _frames(expr, aliases, seen=frozenset()):
    # Consume quoted tokens before refs so a filename containing '#loc' is not a ref.
    frames = []
    for item in re.finditer(r'"(?:[^"\\]|\\.)*"(?::\d+:\d+)?|#loc\d*\b', expr):
        token = item[0]
        match = _FILE_LOC.fullmatch(token)
        if match:
            frames.append((match[1], int(match[2]), int(match[3])))
        elif _REF.fullmatch(token):
            if token in seen or token not in aliases or len(seen) >= 50:
                raise ValueError(f"Invalid MLIR location reference: {token}")
            frames.extend(_frames(aliases[token], aliases, seen | {token}))
    return frames


def _source_chain(expr, aliases, seen=frozenset()):
    """Resolve only unambiguous file/name/callsite locations, leaf first."""
    if _REF.fullmatch(expr):
        if expr in seen or expr not in aliases or len(seen) >= 50:
            raise ValueError(f"Invalid MLIR location reference: {expr}")
        return _source_chain(aliases[expr], aliases, seen | {expr})
    match = _FILE_LOC.fullmatch(expr)
    if match:
        return [(match[1], int(match[2]), int(match[3]))]
    named = re.fullmatch(r'"(?:[^"\\]|\\.)*"\((.*)\)', expr)
    if named:
        return _source_chain(named[1], aliases, seen)
    if expr.startswith('callsite(') and expr.endswith(')'):
        body, depth = expr[9:-1], 0
        for token in re.finditer(r'"(?:[^"\\]|\\.)*"|[()]| at ', body):
            if depth == 0 and token[0] == ' at ':
                leaf = _source_chain(body[:token.start()], aliases, seen)
                caller = _source_chain(body[token.end():], aliases, seen)
                return leaf + caller if leaf and caller else []
            depth += (token[0] == '(') - (token[0] == ')')
    # Fused and unknown locations aren't caller stacks. Keep a fused location
    # only if all its emitting files/lines agree (columns need not agree).
    sites = _frames(expr, aliases)
    return sites[:1] if len({(file, line) for file, line, _ in sites}) == 1 else []


_REGION_HEAD = re.compile(r'(?:%[^=]+ = )?(scf\.(?:for|if)|linalg\.(?:generic|reduce))\b')


def _ir_locations(ir, debug, entry_line):
    aliases, body = {}, []
    for line in debug:
        match = _ALIAS.fullmatch(line)
        if match:
            if match[1] in aliases:
                raise ValueError(f"Duplicate MLIR alias: {match[1]}")
            aliases[match[1]] = match[2]
        else:
            body.append(line)

    def signature(line):
        return re.sub(r"\s+", " ", re.sub(r"%[\w.$-]+", "%", line)).strip()

    if len(body) != len(ir):
        raise ValueError("MLIR debug and plain printers have different line counts")
    frames, entry_sources, regions = {}, set(), {}
    for index, (plain, dbg) in enumerate(zip(ir, body), 1):
        stripped, locations = _split_locs(dbg)
        if signature(plain) != signature(stripped):
            raise ValueError(f"MLIR debug and plain printers disagree at line {index}")
        if index == entry_line:
            # The printer puts a function's own loc on the closing brace, but
            # its parameter locs on the declaration. Use those as file evidence,
            # not as an operation's Python location.
            entry_sources.update(file for expr, _ in locations for file, _, _ in _frames(expr, aliases))
        line = stripped.strip()
        indent = len(stripped) - len(stripped.lstrip())
        head = _REGION_HEAD.match(line)
        if head:
            # linalg.reduce's custom printer wraps the region arguments onto
            # the next line. The owner remains the operation declaration.
            if line.endswith('{'):
                regions[indent] = index
            elif (head[1] == 'linalg.reduce' and index < len(ir)
                  and re.fullmatch(r'\s*\(%[^\n]*\) \{\s*', ir[index])):
                arg_indent = len(ir[index]) - len(ir[index].lstrip())
                if arg_indent > indent:
                    regions[arg_indent] = index
        opener = None
        if line.startswith('}') and not line.endswith('{'):
            opener = regions.pop(indent, None)
        if locations and not dbg[locations[-1][1]:].strip():
            locations_at_op = _source_chain(locations[-1][0], aliases)
            if locations_at_op:
                frames[index] = locations_at_op
                if opener is not None:
                    frames.setdefault(opener, locations_at_op)
    return frames, entry_sources


def _trace_pcs(directory, group):
    files = {}
    for lane, core in LANES.items():
        stem = f"core{group}.{lane}"
        paths = [directory / stem / "trace.json", directory / f"{stem}.json"]
        found = [path for path in paths if path.is_file()]
        if not found:
            dump = directory / f"{stem}.instr_log.dump"
            found = [dump] if dump.is_file() else []
        if len(found) > 1:
            raise ValueError(f"Ambiguous trace files for {stem}: {found}")
        if found:
            files[core] = found[0]
    pcs = {}
    for core, path in files.items():
        if path.suffix == ".dump":
            with path.open(encoding="utf-8-sig") as stream:
                pcs[core] = {_number(pc, "trace PC") for line in stream
                             for pc in re.findall(r"\(PC:\s*(0[xX][0-9a-fA-F]+)\)", line)}
        else:
            trace = _json(path)
            events = trace if isinstance(trace, list) else trace["traceEvents"]
            pcs[core] = {_number(event["args"]["pc_addr"], "trace PC") for event in events
                         if event.get("ph") == "X" and event.get("args", {}).get("pc_addr") is not None}
    if not any(pcs.values()):
        raise ValueError(f"No instruction PCs for core group {group} under {directory}")
    return pcs


def _symbolize(binary, addresses):
    addresses = sorted(set(addresses))
    rows = {}
    for offset in range(0, len(addresses), 256):
        batch = addresses[offset:offset + 256]
        output = _tool("llvm-symbolizer", "--output-style=JSON", f"--obj={binary}",
                       *(hex(pc) for pc in batch))
        try:
            decoded = json.loads(output)
            results = decoded if isinstance(decoded, list) else [decoded]
        except json.JSONDecodeError:
            results = [json.loads(line) for line in output.splitlines() if line.strip()]
        for row in results:
            pc = _number(row.get("Address"), "symbolizer address")
            if pc in rows or pc not in batch or row.get("Error"):
                raise ValueError(f"Unexpected symbolizer result for {hex(pc)}")
            rows[pc] = row["Symbol"]
        if not all(pc in rows for pc in batch):
            raise ValueError("Missing symbolizer results")
    return rows


def _kernel_ir(binary, kernel, entries, addresses):
    folder = binary.parent
    irbc, printed = (folder / f"{kernel}.{suffix}" for suffix in ("mlirbc", "bcmlir"))
    group = _json(folder / f"__grp__{kernel}.json")["child_paths"]
    recorded = []
    for path in (binary, irbc, printed):
        member = Path(group.get(path.name, ""))
        if not path.is_file() or member.name != path.name:
            raise ValueError(f"Missing artifact in the selected Triton cache group: {path}")
        recorded.append(member.parent)
    if len(set(recorded)) != 1:
        raise ValueError("Triton cache metadata points to different artifact groups")
    ir = _tool("bishengir-opt", str(irbc)).lstrip("\ufeff").splitlines()
    if ir != _read(printed).splitlines():
        raise ValueError("Cached .bcmlir differs from plain .mlirbc output; cannot trust DWARF line numbers")
    declaration = re.compile(rf'^\s*func\.func\s+(?:public\s+)?@(?:"{re.escape(kernel)}"|{re.escape(kernel)})\s*\(')
    lines = [i for i, line in enumerate(ir, 1) if declaration.match(line)]
    if len(lines) != 1:
        raise ValueError(f"Expected one IR definition of {kernel}")
    entry_line = lines[0]
    rows = _symbolize(binary, set(addresses) | {start for _, start, _ in entries})
    owners = {}
    for name, start, _ in entries:
        frames = rows[start]
        site = frames[-1] if frames else {}
        filename = site.get("StartFileName")
        if (site.get("FunctionName") != name or site.get("StartLine") != entry_line
                or not filename or Path(filename).name != "kernel.mlir"):
            raise ValueError(f"DWARF declaration for {name} does not belong to cached kernel.mlir line {entry_line}")
        owners[name] = filename
    debug = _tool("bishengir-opt", str(irbc), "--mlir-print-debuginfo").lstrip("\ufeff").splitlines()
    frames, entry_sources = _ir_locations(ir, debug, entry_line)
    return irbc, ir, entry_line, rows, owners, frames, entry_sources


def _resolve_data_symbol(binary, offset, site, owner, filename, entry_line):
    """Corroborate a misleading ELF data marker with section-relative DWARF."""
    if (not re.fullmatch(r'\$d(?:\.\d+)?', site.get('FunctionName', ''))
            or not site.get('Line') or site.get('FileName') != filename
            or site.get('StartFileName') != filename or site.get('StartLine') != entry_line):
        return None
    try:
        stack = _tool('addr2line', '-j', '.text', '-a', '-f', '-i', '-e', str(binary), hex(offset)).splitlines()
    except ValueError:
        return None  # Optional corroboration; retain the conservative default.
    line = site['Line']
    if (len(stack) >= 3 and len(stack) % 2 == 1 and re.fullmatch(r'0x[\da-fA-F]+', stack[0])
            and int(stack[0], 16) == offset
            and stack[-2:] == [owner, f'{filename}:{line}']):
        return line
    return None


def _python_map(args, frames, entry_sources):
    if args.source is None:
        if args.source_sha256 or args.source_debug_path:
            raise ValueError("--source-sha256 and --source-debug-path require --source")
        return dict(fileName="", lines=[], irToSource={}), None
    if not args.source_sha256:
        raise ValueError("--source requires --source-sha256 from the build's trusted source snapshot")
    path = args.source.resolve()
    # Hash and decode the same bytes; do not substitute a file based on basename.
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != _digest(args.source_sha256, "--source-sha256"):
        raise ValueError(f"Triton source SHA-256 mismatch: {path}")
    source_path = args.source_debug_path or str(path)
    if source_path not in entry_sources:
        raise ValueError(f"Triton source path is not the kernel entry's MLIR location: {source_path}")
    lines = raw.decode("utf-8-sig").splitlines()
    mapping, callsites = {}, {}
    for ir_line, sites in frames.items():
        for index, (file, line, _) in enumerate(sites):
            if file == source_path:
                mapping[ir_line] = _line(line, lines, f"Triton source for IR {ir_line}")
                if index:
                    callsites[ir_line] = _callee_frames(sites[:index])
                break
    result = dict(fileName=path.name, sourcePath=source_path, lines=lines, irToSource=mapping)
    if callsites:
        result['irToCallsite'] = callsites
    return result, digest


def _callee_frames(sites):
    return [dict(file=file, line=line, column=column) for file, line, column in sites]


def add_helper_sources(primary, frames, repo, revision, debug_root):
    """Bind helper-only IR lines to immutable Python blobs from the recorded build commit."""
    if not revision or not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", revision):
        raise ValueError("Supply the full Git commit recorded for this build")
    root = PurePosixPath(debug_root or repo.resolve().as_posix())
    cache = {}

    def source_file(name):
        if name not in cache:
            path = PurePosixPath(name)
            if path.suffix != ".py" or ".." in path.parts or not path.is_relative_to(root):
                return None
            rel = path.relative_to(root).as_posix()
            obj = subprocess.run(["git", "-C", str(repo), "cat-file", "blob", f"{revision}:{rel}"],
                                 capture_output=True)
            cache[name] = None if obj.returncode else dict(fileName=rel, sourcePath=name,
                lines=obj.stdout.decode("utf-8-sig").splitlines(), irToSource={},
                sourceSha256=hashlib.sha256(obj.stdout).hexdigest())
        return cache.get(name)

    entry = source_file(primary["sourcePath"])
    if not entry or entry["lines"] != primary["lines"]:
        raise ValueError("Python entry snapshot differs from the recorded commit or debug root")
    for index, sites in frames.items():
        if index in primary["irToSource"]:
            continue
        for pos, (file, line, _) in enumerate(sites):
            helper = source_file(file)
            if helper is not None:
                helper["irToSource"][index] = _line(line, helper["lines"], file)
                if pos:
                    helper.setdefault('irToCallsite', {})[index] = _callee_frames(sites[:pos])
                break
    primary["relatedFiles"] = [file for file in cache.values() if file and file["irToSource"]]


def _generate(args):
    if not re.fullmatch(r"[A-Za-z_][\w.$-]*", args.kernel, re.ASCII):
        raise ValueError("Invalid kernel symbol name")
    if os.path.lexists(args.output):
        raise ValueError(f"Output already exists: {args.output}")
    elf, base_file = _capture_pair(args.trace_dir.resolve())
    if not elf.samefile(args.profiled_elf):
        raise ValueError(f"--profiled-elf is not the ELF associated with the selected trace: {elf}")
    base = _number(args.pc_base, "--pc-base")
    if base != _number(_read(base_file).strip(), "captured PC base"):
        raise ValueError(f"--pc-base does not match {base_file}")
    pcs = _trace_pcs(args.trace_dir.resolve(), args.core)
    elf_sha = _sha(elf)
    with tempfile.TemporaryDirectory(prefix="capture-source-") as tmp:
        profiled, _, _ = _elf(elf, args.kernel, Path(tmp))
        binary, entries = _select_debug(args.debug_cache.resolve(), args.kernel, profiled, Path(tmp))
    text_start, text_size, text_sha, _, _ = profiled
    by_core = {}
    for core, points in pcs.items():
        # Mixed AIC/AIV entries are different ranges in the same .text section.
        suffix = "_mix_aic" if core == "AIC-0" else "_mix_aiv"
        by_core[core] = {pc: (pc - base + text_start, name) for pc in points
                         for name, start, length in entries if name in (args.kernel, args.kernel + suffix)
                         and start <= pc - base + text_start < start + length}
    addresses = {addr for points in by_core.values() for addr, _ in points.values()}
    irbc, ir, entry_line, rows, owners, frames, entry_sources = _kernel_ir(binary, args.kernel, entries, addresses)
    triton, source_sha = _python_map(args, frames, entry_sources)
    if args.source_repo:
        if not source_sha:
            raise ValueError("--source-repo requires a verified --source")
        add_helper_sources(triton, frames, args.source_repo, args.source_revision, args.source_debug_root)
    elif args.source_revision or args.source_debug_root:
        raise ValueError("--source-revision and --source-debug-root require --source-repo")
    locations, corroborated = {}, {}
    for core, points in by_core.items():
        locations[core] = {}
        for pc, (address, owner) in sorted(points.items()):
            stack = rows[address]
            site = stack[-1] if stack else {}
            line = site.get("Line", 0)
            if (line and site.get("FileName") == owners[owner]
                    and site.get("StartFileName") == owners[owner]
                    and site.get("StartLine") == entry_line
                    and site.get("FunctionName") in (owner, "")):
                locations[core][hex(pc)] = _line(line, ir, f"DWARF at {core} {hex(pc)}")
            elif line:
                key = (address, owner)
                if key not in corroborated:
                    corroborated[key] = _resolve_data_symbol(binary, address - text_start,
                        site, owner, owners[owner], entry_line)
                if corroborated[key] is not None:
                    locations[core][hex(pc)] = _line(corroborated[key], ir, f"DWARF at {core} {hex(pc)}")
    mapped = sum(map(len, locations.values()))
    if not mapped:
        raise ValueError("No captured PCs could be mapped to the verified IR")
    source = dict(loadAddress=hex(base), profiledBinarySha256=elf_sha, binarySha256=elf_sha,
                  profiledTextSha256=text_sha, profiledTextSize=text_size, irSha256=_sha(irbc),
                  dbgBinarySha256=_sha(binary), debugCacheDir=str(binary.parent), simulatorCore=args.core)
    if source_sha:
        source["sourceSha256"] = source_sha
    if args.source_repo:
        source["sourceRevision"] = args.source_revision
    table = dict(kernel=args.kernel, irFileName="kernel.mlir", irTextLines=ir, locations=locations,
                 tritonSource=triton, source=source,
                 stats=dict(perCore={core: dict(uniquePcs=len(points), mapped=len(locations[core]))
                                     for core, points in pcs.items()}))
    # Publish only a complete JSON document, and never replace an existing path.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent,
                                     prefix=".source-map-", delete=False) as f:
        temporary = Path(f.name)
        try:
            json.dump(table, f, ensure_ascii=False, allow_nan=False)
            f.close()
            os.link(temporary, args.output)
        finally:
            f.close()
            temporary.unlink(missing_ok=True)
    print(f"{args.output}: {mapped}/{sum(map(len, pcs.values()))} core/PC pairs mapped to IR; "
          f"{len(triton['irToSource'])} IR lines mapped to Python")
    if not source_sha:
        print("No verified --source supplied; Python mapping is empty.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="PATH tools: readelf (GNU), llvm-objcopy, llvm-symbolizer, bishengir-opt. "
               "Optional GNU addr2line corroborates ELF data-marker cases. Unsupported or unlocated PCs remain unmapped.",
    )
    parser.add_argument("--kernel", required=True, help="Exact Triton kernel name")
    parser.add_argument("--trace-dir", required=True, type=Path,
                        help="Trace group directory (OPPROF_*/simulator, dump, or flat demo export)")
    parser.add_argument("--core", required=True, type=lambda x: _number(x, "core group"),
                        help="Simulator core group number N in coreN.veccore0, etc.")
    parser.add_argument("--profiled-elf", required=True, type=Path,
                        help="Original aicore_binary.o associated with --trace-dir")
    parser.add_argument("--pc-base", required=True,
                        help="Runtime .text base, decimal or 0x hex; must match pc_start_addr.txt")
    parser.add_argument("--debug-cache", required=True, type=Path,
                        help="Triton debug cache root/group directory or exact .npubin; requires the matching "
                             "group metadata, .mlirbc and .bcmlir")
    parser.add_argument("--source", type=Path,
                        help="Exact Python source snapshot; omit to generate IR-only mapping")
    parser.add_argument("--source-sha256", help="Trusted build-time SHA-256 of --source (required with --source)")
    parser.add_argument("--source-debug-path",
                        help="Exact original MLIR loc path for a relocated --source; defaults to its resolved path")
    parser.add_argument("--source-repo", type=Path, help="Upstream Git repository for helper-only Python locations")
    parser.add_argument("--source-revision", help="Full commit of that repository recorded when compiling")
    parser.add_argument("--source-debug-root", help="Original absolute repository root used by compiler locs")
    parser.add_argument("--output", required=True, type=Path,
                        help="New map JSON filename in an existing directory; never overwrites")
    try:
        _generate(parser.parse_args())
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"capture_source: {exc}\n")


if __name__ == "__main__":
    main()

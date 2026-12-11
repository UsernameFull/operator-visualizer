"""Decode block-scoped msprof op CSVs. Empty cells are missing counters."""
import csv
import math


TABLES = ("PipeUtilization.csv", "ResourceConflictRatio.csv", "Memory.csv", "L2Cache.csv")
TRACKS = {
    "cube0": [(0, "aic_scalar"), (1, "aic_mte2"), (2, "aic_mte1"), (3, "aic_cube"), (4, "aic_fixpipe")],
    "vector0": [(5, "aiv_scalar"), (6, "aiv_mte2"), (7, "aiv_vec"), (9, "aiv_mte3")],
    "vector1": [(10, "aiv_scalar"), (11, "aiv_mte2"), (12, "aiv_vec"), (14, "aiv_mte3")],
}


def rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value):
    if value is None or value.strip().upper() in {"", "NA", "N/A", "-"}:
        return None
    n = float(value)
    if not math.isfinite(n) or n < 0:
        raise ValueError(f"Invalid counter: {value}")
    return n


def ratio(row, key, invalid=None):
    n = number(row.get(key))
    if n is not None and n > 1:
        if invalid is not None:
            invalid[f"{row['block_id']}/{row['sub_block_id']}/{key}"] = n
            return None
        raise ValueError(f"Invalid fraction {key}={n}")
    return n


def indexed_rows(path):
    result = {}
    for row in rows(path):
        key = (int(row["block_id"]), row["sub_block_id"].strip())
        if key in result:
            raise ValueError(f"Duplicate block/subcore {key} in {path}; select one run")
        result[key] = row
    return result


def l2_hit_rate(cache_rows):
    hits = misses = 0
    for row in cache_rows:
        sub = row.get("sub_block_id", "").strip()
        prefix = "aic_" if sub.startswith("cube") else "aiv_" if sub.startswith("vector") else ""
        counters = {key.rsplit("_cache_", 1)[0] for key in row if key and key.startswith(prefix)
                    and key.endswith(("_cache_hit", "_cache_miss_allocate"))}
        if not counters:
            return None
        for counter in counters:
            hit = number(row.get(counter + "_cache_hit"))
            miss = number(row.get(counter + "_cache_miss_allocate"))
            if hit is None or miss is None:
                return None
            hits += hit
            misses += miss
    return 100 * hits / (hits + misses) if hits + misses else None


def read_pmu(directory, block, soc, freq, invalid=None):
    util, conflict, memory, cache = [indexed_rows(directory / table) for table in TABLES]
    keys = sorted(set(util) | set(conflict) | set(memory) | set(cache))
    if not keys:
        raise ValueError(f"No PMU rows in {directory}")
    if block is None:
        block = min(b for b, _ in keys)
    selected = [key for key in keys if key[0] == block]
    if not selected:
        raise ValueError(f"No PMU Block {block}; available: {sorted({b for b, _ in keys})}")
    metrics, conflicts = [], {}
    for (b, sub), row in conflict.items():
        values = {k: n for k in row if k and k.endswith("_ratio") and (n := ratio(row, k, invalid)) is not None}
        conflicts.setdefault(b, {})[sub] = values
    cycles = []
    for key in selected:
        _, sub = key
        for idx, prefix in TRACKS.get(sub, []):
            entry = {"trackIdx": idx}
            active = ratio(util.get(key, {}), prefix + "_ratio", invalid)
            if active is None:
                active = ratio(memory.get(key, {}), prefix + "_ratio", invalid)
            wait = ratio(conflict.get(key, {}), prefix + "_wait_ratio", invalid)
            if active is not None:
                entry["activePct"] = active * 100
            if wait is not None:
                entry["waitPct"] = wait * 100
            if len(entry) > 1:
                metrics.append(entry)
        for table in (util, memory, conflict, cache):
            row = table.get(key, {})
            for name in ("aic_total_cycles", "aiv_total_cycles"):
                value = number(row.get(name))
                if value is not None:
                    cycles.append(int(value))
    summary = dict(blockId=block, freqGHz=freq, socVersion=soc, pipeMetrics=metrics)
    if invalid:
        summary["outOfRangeRatios"] = invalid
    if conflicts:
        summary["resourceConflict"] = conflicts
    if cycles:
        summary["totalCycles"] = max(cycles)
    rate = l2_hit_rate(cache.get(key, {}) for key in selected)
    if rate is not None:
        summary["l2CacheHitRatePct"] = rate
    if cycles and max(cycles) > 0:
        for field, col in (("gmReadGBs", "read_main_memory_datas(KB)"), ("gmWriteGBs", "write_main_memory_datas(KB)")):
            amounts = [number(memory.get(key, {}).get(col)) for key in selected]
            if all(v is not None for v in amounts):
                summary[field] = sum(amounts) * 1024 * freq / max(cycles)
                summary["gmBandwidthSource"] = "derived_bytes_per_block_cycle"
    return summary

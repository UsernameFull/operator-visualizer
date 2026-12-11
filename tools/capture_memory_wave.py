"""Summarize Ascend 950 CAModel memory-port enable signals from a core VCD."""
from pathlib import Path


def read_memory_wave(path: Path, bin_cycles=256):
    signals = {
        ("l1", "read_en"): "L1 读", ("l1", "port0_wr_en"): "L1 写 P0",
        ("l1", "port1_wr_en"): "L1 写 P1",
        ("veccore0.ub", "read_en"): "UB0 读", ("veccore0.ub", "write_en"): "UB0 写",
        ("veccore1.ub", "read_en"): "UB1 读", ("veccore1.ub", "write_en"): "UB1 写",
    }
    ids, scope, starts, bins = {}, [], {}, {}
    tick = 0

    def close(signal, end):
        start = starts.pop(signal)
        values = bins[signal]
        while start < end:
            index = start // bin_cycles
            limit = min(end, (index + 1) * bin_cycles)
            values[index] = values.get(index, 0) + limit - start
            start = limit

    with path.open(encoding="ascii") as stream:
        for line in stream:
            words = line.split()
            if not words:
                continue
            if words[0] == "$scope":
                scope.append(words[2])
            elif words[0] == "$upscope":
                scope.pop()
            elif words[0] == "$var" and words[2] == "1":
                name = signals.get((scope[-1], words[4]))
                if name:
                    ids[words[3]] = name
                    bins[name] = {}
            elif words[0] == "$enddefinitions":
                break
        if not ids:
            raise ValueError("No supported memory-port signals in VCD")
        for line in stream:
            if line.startswith("#"):
                next_tick = int(line[1:])
                if next_tick < tick:
                    raise ValueError("VCD timestamps are out of order")
                tick = next_tick
            elif line[0] in "01xXzZ" and (signal := ids.get(line[1:].strip())):
                if line[0] not in "01":
                    raise ValueError(f"Unknown logic level for {signal} at {tick}")
                if line[0] == "1":
                    starts.setdefault(signal, tick)
                elif signal in starts:
                    close(signal, tick)
    if tick <= 0:
        raise ValueError("Empty VCD time range")
    for signal in list(starts):
        close(signal, tick)
    count = (tick + bin_cycles - 1) // bin_cycles
    return dict(binCycles=bin_cycles, endCycle=tick, file=path.name,
                ports=[dict(name=name, active=[bins[name].get(i, 0) for i in range(count)])
                       for name in signals.values() if name in bins])

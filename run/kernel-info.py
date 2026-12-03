"""Read NPUSim launch coordinates and optional instruction rows without modifying the DB."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

path = Path(sys.argv[1]).resolve()
digest = hashlib.sha256(path.read_bytes()).hexdigest()
if digest != sys.argv[2]:
    raise ValueError("NPUSim database SHA-256 mismatch")
with sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True) as database:
    rows = dict(database.execute("SELECT KernelInfoAttr, KernelInfoVal FROM KernelInfo"))
    evidence = {
        "kernel": rows["name"], "field": "KernelInfo.name", "databaseDigest": digest,
        "launchId": rows.get("launch_id"), "frequencyGHz": rows.get("frequency_ghz"),
        "database": path.name,
    }
    if "--instructions" in sys.argv[3:]:
        evidence["cores"] = [row[0] for row in database.execute(
            "SELECT DISTINCT ExecInstrCoreId FROM ExecutedInstructions ORDER BY ExecInstrCoreId"
        )]
        evidence["instructions"] = [
            {"core": core, "id": str(instr_id), "name": name,
             "pc": str(pc) if isinstance(pc, (int, str)) else None, "tick": start,
             "durationTicks": end - start}
            for core, instr_id, name, pc, start, end in database.execute(
                "SELECT ExecInstrCoreId, ExecInstrId, ExecInstrName, SourceInstrAddr, "
                "ExecInstrTickStart, ExecInstrTickEnd FROM ExecutedInstructions"
            )
        ]
print(json.dumps(evidence))


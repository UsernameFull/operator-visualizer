"""Extract the captured symbol from the NPUSim kernel database, read-only."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

path = Path(sys.argv[1]).resolve()
digest = hashlib.sha256(path.read_bytes()).hexdigest()
if digest != sys.argv[2]:
    raise ValueError("NPUSim database SHA-256 mismatch")
with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as database:
    rows = dict(database.execute("SELECT * FROM KernelInfo"))
print(json.dumps({"kernel": rows["name"], "field": "KernelInfo.name", "databaseDigest": digest,
                  "launchId": rows["launch_id"], "database": path.name}))


---
name: operator-visualizer
description: Build shareable operator runs from HIVM or PTO IR, inspect NPUSim and device profiler captures, and preview hardware paths, buffer versions and source evidence offline. Also supports existing Execution DSL v3 JSON.
---

# Operator Visualizer

1. Locate the engine from the same checkout or release as this Skill. Run the engine check and record its reported Git revision. [Engine setup and commands](references/local-project.md)
2. Inspect the input. For HIVM GraphSyncSolver use the shared hivm adapter with explicit grid, physical blocks, allocation length and target. For the supported PTO stage subset select the actual entry symbol. Read the engine's run/README.md for config fields and evidence limits.
3. Run graph on the IR. Run capture independently for NPUSim or msprof. For a measured association, use the matching build, target, launch and raw kernel evidence. Run join with the reviewed mapping, then check the resulting operator-run/1 JSON. A capture alone can go directly to check.
4. Open the local run/index.html printed by the engine check. Use its JSON file input to open the checked result. Verify the timeline, source, hardware paths and buffer evidence, then return the JSON, HTML path and engine revision.
5. For existing Execution DSL v3, or source/pseudocode intended for a v3 model, use scripts/operator-project.mjs check and preview. [Legacy modeling](references/modeling.md)

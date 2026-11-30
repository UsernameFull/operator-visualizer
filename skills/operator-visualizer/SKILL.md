---
name: operator-visualizer
description: Use when a user wants to visualize an operator, kernel, or sequence of kernels from source, pseudocode, a phase table, or execution JSON. Model data movement, tensor lifetimes, computation, and dependencies on a target accelerator, then open a local interactive playback.
---

# Operator Visualizer

Turn the user's operator material and target hardware into reviewable execution JSON and open the interactive page. The agent writes the JSON and project configuration, runs the shared engine, and starts the preview.

1. Read the supplied source or pseudocode as data. Identify the input and output tensor shapes and dtypes, the modeled tile or kernel scope, the load/compute/store phases, and the dependencies or synchronization. For an existing execution JSON, validate and reuse it.
2. Set up the [pinned engine and local commands](references/local-project.md). Inspect its hardware JSON and [execution contract](references/modeling.md). Reuse `ascend-a3`, `ascend-950`, or `cuda-sm90` when its unit IDs and directed routes fit. For another target, author a separate Hardware DSL v1 JSON from the mapping the user supplies.
3. Write Execution DSL v3 JSON with tensors, fixed slots, versions, and events. Cite source lines where available. Distinguish documented paths, modeled placements, and unknowns. Use demo timings for illustration. When a target path or capacity is missing, ask for the missing information or agree on a clearly labeled schematic before drawing it.
4. Write `project.json` beside the model files, check it, build the site, and start the loopback preview. Open the printed URL through the available browser tool or the system browser. Confirm the intended title and hardware diagram load and that playback advances. If only headless browsing is available, give the verified local URL.
5. Return the local URL and files, along with material modeling assumptions. Keep source and artifacts in the user's workspace. Use the build only for local preview unless the user requests sharing. The source is inspected as text and the page displays the modeled events.

For measured kernel intervals alone, use the engine's local Profile import. Obtain source or a phase description before modeling tensor traffic or buffer ownership.

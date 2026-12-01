---
name: operator-visualizer
description: Use when a user wants to visualize an operator, kernel, or sequence of kernels from source, pseudocode, a phase table, or execution JSON on Ascend A3, Ascend 950, NVIDIA H200 (SM90), NVIDIA B200 (SM100), or NVIDIA B300 (SM103). Model data movement, tensor lifetimes, computation, and dependencies, then open a local interactive playback.
---

# Operator Visualizer

Turn the user's operator material and choice of a built-in chip into reviewable Execution DSL v3 JSON. Run the shared engine and open the interactive preview.

1. Read the supplied source or pseudocode as data. Identify the input and output tensor shapes and dtypes, the modeled tile or kernel scope, the load/compute/store phases, and the dependencies or synchronization. For an existing execution JSON, validate and reuse it.
2. Set up the pinned engine. Use `ascend-a3`, `ascend-950`, `cuda-sm90`, `cuda-sm100-b200`, or `cuda-sm103-b300` as the execution's `hardware` ID. If the requested chip is unavailable, list the available chips and explain the gap before modeling. Inspect the selected hardware document for valid units and paths. [Engine setup and local commands](references/local-project.md)
3. Write the execution JSON with tensors, fixed slots, versions, and events. Reference only units and directed routes supported by the selected chip. If the desired route is missing, describe the gap and limit the model to supported phases. Cite source lines where available. Mark modeled placement and demo timing as assumptions. For multiple stages, write one execution JSON per stage with matching off-chip boundary ports. [Execution modeling](references/modeling.md)
4. Pass the execution JSON directly to the engine's `check` and `preview` commands. Pass multiple files in execution order. Open the loopback URL printed by `preview` and confirm the title, diagram, and playback. If only headless browsing is available, give the verified local URL.
5. Return the local URL, execution JSON file paths, and material modeling assumptions. Keep source and build artifacts in the user's workspace. Inspect the source as text and use the local preview to display the modeled events.

For measured kernel intervals alone, use the engine's local Profile import. Obtain source or a phase description before modeling tensor traffic or buffer ownership.

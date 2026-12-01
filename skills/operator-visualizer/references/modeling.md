# Model an operator

In the pinned engine checkout, read `docs/execution-model-contract.md` for the full schema and `hardware/<id>.json` for the unit IDs, directed links, capacities, and display geometry. The `examples/executions` directory has complete examples. `reduce-sum.json` demonstrates a byte-changing compute operation, and `vector-add-double.json` shows explicit packet offsets and fixed buffers.

## Execution DSL v3

- Declare `{version:3, kind:"execution", id, title, hardware, tensors, slots, versions, events}`. Declare numeric FP32 shapes and their bytes are inferred. Reserve non-overlapping slots per memory with `offsetBytes` and `bytes`. Slot addresses are logical unless supported by physical allocation evidence.
- Mark only inputs ready at time zero `initial:true`. Each downstream version needs complete writes before being read. A pure copy preserves the tensor ID across versions. Value or dtype changes normally produce a distinct tensor. Model real releases, dependencies, and aliasing where evidenced.
- Choose the actual `resource` ID, use `after` for cross-phase dependencies, and put reads and writes on version IDs. Resource use serializes automatically. For transfers, make each event conserve 1–1024 B, with explicit offsets and lengths for partial ranges. Compute can change byte counts. For example, an FP32-to-BF16 movement can be a compute event with `metadata.dataMovement:true` if the hardware has that documented route.
- Label sources with `evidence` entries. For a local file use `{kind:"source",label,path,line}` and record its raw file SHA-256 in `metadata.sourceSnapshots:[{path,sha256}]`. Paths are relative to the execution JSON's directory. When the original source is elsewhere, pass its directory with `--source-root` and use paths relative to that directory. Use forward slashes in evidence paths. Compute a lowercase digest with `Get-FileHash -Algorithm SHA256` on Windows, `shasum -a 256` on macOS, or `sha256sum` on Linux. For chat pseudocode give the relevant evidence in the event label or notes. Use `kind:"assumption"` for modeled choices and `kind:"official"` for sourced hardware facts.
- For each stage in a pipeline, give `metadata.stage` a distinct label or ID and `metadata.boundary:{inputs,outputs}` with `{key,version}` entries. Point each to an off-chip version. Match key, dtype, shape, and bytes across producer and consumer. Initial input ports are `initial:true`; output ports are fully committed at completion. Later stage constants supplied externally use `external:true`.

## Built-in hardware

Use the existing `hardware/<id>.json` as the source of unit IDs, capacities and directed routes. Available IDs are `ascend-a3`, `ascend-950`, `cuda-sm90` (H200), `cuda-sm100-b200` (B200), and `cuda-sm103-b300` (B300). Check the route in the selected view before assigning a transfer or compute resource. A missing route or chip limits the part of the operator that can be modeled.

Use explicit SIMD RF slots for a 950 VF with source-visible register operations. The existing aggregate UB/Vector routes cover plans written at UB granularity. On H200, B200, and B300, choose LSU for ordinary global loads and stores, and TMA for asynchronous bulk global/shared transfers. On B200 and B300, `tcgen05.mma` writes its accumulator to TMEM, and `tcgen05.ld` brings values into the thread RF for scalar arithmetic. State the MMA tile and the epilogue slice in the execution scope when they differ.

The B300 model covers one B300 GPU in a DGX B300, with a representative SM and CTA. Use `sm_103a` for the B300 MMA example and check each modeled instruction against its PTX target notes. The TMEM grid shows a 512-column (256 KiB) single-CTA allocation model supported by the CUTLASS SM103 1SM reference path. Physical TMEM capacity and multi-CTA quotas remain unverified. Read `docs/hardware-inventory.md` in the engine checkout for scope and sources. [PTX 9.3](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#tensorcore-5th-generation-instructions)

## Minimal example

For a loop that computes `y[i] = max(x[i], 0)` with 32 FP32 elements on Ascend A3, reserve distinct 128 B slots for `x` and `y` in both `gm` and `ub0`. Mark only the GM input version ready. Load with `aiv0-mte2` from GM to UB, compute with `aiv0` from the UB input to the UB output, and store with `aiv0-mte3` back to GM. Use demo durations such as 600, 800, and 600 ms and chain load → compute → store. The plain loop establishes ReLU semantics. The AIV mapping, allocation, and demo timing are explicit assumptions.

# Model an operator

In the pinned engine checkout, read `docs/execution-model-contract.md` for the full schema and `hardware/<id>.json` for the unit IDs, directed links, capacities, and display geometry. The `examples/executions` directory has complete examples. `reduce-sum.json` demonstrates a byte-changing compute operation, and `vector-add-double.json` shows explicit packet offsets and fixed buffers.

## Execution DSL v3

- Declare `{version:3, kind:"execution", id, title, hardware, tensors, slots, versions, events}`. Declare numeric FP32 shapes and their bytes are inferred. Reserve non-overlapping slots per memory with `offsetBytes` and `bytes`. Slot addresses are logical unless supported by physical allocation evidence.
- Mark only inputs ready at time zero `initial:true`. Each downstream version needs complete writes before being read. A pure copy preserves the tensor ID across versions. Value or dtype changes normally produce a distinct tensor. Model real releases, dependencies, and aliasing where evidenced.
- Choose the actual `resource` ID, use `after` for cross-phase dependencies, and put reads and writes on version IDs. Resource use serializes automatically. For transfers, make each event conserve 1–1024 B, with explicit offsets and lengths for partial ranges. Compute can change byte counts. For example, an FP32-to-BF16 movement can be a compute event with `metadata.dataMovement:true` if the hardware has that documented route.
- Label sources with `evidence` entries. For a local file use `{kind:"source",label,path,line}`, set project `sourceRoot`, and record its raw file SHA-256 in `metadata.sourceSnapshots:[{path,sha256}]`. Compute a digest with `Get-FileHash -Algorithm SHA256` on Windows, `shasum -a 256` on macOS, or `sha256sum` on Linux. Write its lowercase hex. For pseudocode provided in chat, preserve the relevant input as a local text file if line citations are useful. Use `kind:"assumption"` for modeled choices and `kind:"official"` for sourced hardware facts.
- For each stage in a pipeline, give `metadata.stage` a distinct label or ID and `metadata.boundary:{inputs,outputs}` with `{key,version}` entries. Point each to an off-chip version. Match key, dtype, shape, and bytes across producer and consumer. Initial input ports are `initial:true`; output ports are fully committed at completion. Later stage constants supplied externally use `external:true`.

## Hardware DSL v1

Use a separate document with `{version:1,kind:"hardware",id,label,units,views}`. Choose one complete named view. Place every memory and compute unit and register each used link by `{resource,from,to,kind}`. Transfers connect the memory endpoints. A compute read connects memory → compute and its write connects compute → memory. Links have orthogonal `points` starting and ending on card edges, with a label anchor `at` and `labelWidth`. Keep cards and paths clear of each other. Add bandwidth classes with `{bytesPerCycle,basis,source}` only where a documented rate or bounded assumption is useful. Unknown capacities can be omitted on ordinary memory cards. A capacity grid needs known `capacityBytes`, positive `cellBytes`, and suitable card geometry. Keep the view at or below 65,536 cells.

## Minimal example

For a loop that computes `y[i] = max(x[i], 0)` with 32 FP32 elements on Ascend A3, reserve distinct 128 B slots for `x` and `y` in both `gm` and `ub0`. Mark only the GM input version ready. Load with `aiv0-mte2` from GM to UB, compute with `aiv0` from the UB input to the UB output, and store with `aiv0-mte3` back to GM. Use demo durations such as 600, 800, and 600 ms and chain load → compute → store. The plain loop establishes ReLU semantics. The AIV mapping, allocation, and demo timing are explicit assumptions.

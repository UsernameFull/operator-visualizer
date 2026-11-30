# Execution DSL v3 contract

`observable/src/components/execution-model.js` is a pure JSON compiler and sampler. Hardware composition, capacities, data paths and layout live in a separate document consumed by `hardware-model.js`.

## API

```js
const hardware = compileHardware(hardwareJSON); // or ensureHardware(rawJSON)
const plan = compileExecution(spec, hardware);
const snapshot = sampleExecution(plan, milliseconds);
const metrics = executionMetrics(plan);
```

Compilation creates a deeply frozen private plan. Sampling does not mutate the plan or prior samples. Negative and oversized sample times clamp to the plan bounds; non-finite times fail. Errors carry `path`, `code`, and `errors: [{path,message,code}]` in addition to a readable message.

## Source data

The root is `{version:3, kind:"execution", id, title, hardware, tensors, slots, versions, events}`. `hardware` names a document in `hardware/`; the plan itself carries no memory lists, resource lists or layout. IDs must be unique within each array.

- Tensor: `{id,label?,dtype,shape,bytes?,color?}`. Numeric-array shapes infer exact bytes for known scalar dtypes; symbolic shapes require bytes. Scalars use `shape:[]`. Color is an identity token consumed by the renderer.
- Resource: the hardware document owns the unit list; `event.resource` names a unit whose kind is `transfer`, `compute` or `sync`. Each such unit is an exclusive serial lane. Omit an event's resource to make it depend only on its explicit dependencies and byte hazards. Only the units a plan uses appear in `plan.resources`, in hardware order.
- Memory: `{id,kind:"memory",label,capacityBytes?,cellBytes,offchip?}` in the hardware document. `capacityBytes` may be absent for GM of unknown total size. `offchip:true` identifies GM traffic. Only memories a slot names appear in `plan.memories`, in hardware order.
- Slot: `{id,label?,memory,offsetBytes,bytes,allocation?:"logical"|"physical"}`; `memory` must name a memory unit in the hardware document. Slots are fixed, non-overlapping reservations; both kinds count against known physical capacity. Allocation defaults to logical. A release never removes the reservation. Offset is a declared partition, not inferred placement.
- Version: `{id,tensor,tile?,shape?,bytes?,slot,offsetBytes?,initial?}`. Tile may be a string or nonnegative integer. The version is a logical value associated with a reserved slot. `initial:true` makes its entire range ready at time zero; otherwise explicit writes establish readiness by range. Offset is relative to the slot. Shape and bytes may describe a tile smaller than the tensor. Compiler versions inherit dtype, label and color from the tensor.
- Event: `{id,label?,kind,resource?,after?,reads?,writes?,releases?,durationMs?,timeBasis?,evidence?,route?,metadata?}`. Kinds are `transfer`, `compute`, `sync`, `release`. Read/write items are `{version,offsetBytes?,bytes?}`, where offsets are relative to that version and omitted bytes mean the remaining version range. Releases contain version IDs. Arrays default to empty, duration to zero, time basis to `demo`.
- Evidence: `{kind:"source"|"official"|"assumption"|"measured",label,path?,line?,url?}`. A route is `{from,to,label}`. Both are preserved; labels do not assert that demo timing is a measurement.

One transfer event is one explicit display packet, conserving 1–1024 bytes across reads and writes. A compute event has no equal-input/output-byte restriction: one-input Exp and a 4096-byte reduction producing a 4-byte scalar use the same model.

A byte-changing movement such as FIXPIPE FP32 L0C → BF16 GM/L1 uses a `compute` resource/event with `metadata:{dataMovement:true}`. Its reads reference the real FP32 source and its writes reference the real BF16 destination. It does not create a fictitious BF16 L0C cache or relax the transfer-packet conservation rule. `isDataMovement(event)` selects transfer events and exactly those compute events whose marker is `true`; other compute events remain arithmetic. Input and output display flows split independently into at most 1 KiB packets, while ownership still commits atomically at event completion.

## Hardware document

`hardware/ascend-<chip>.json` is the only source of units, capacities and layout. The document is `{version:1, kind:"hardware", id, label, units, views}`; the execution JSON references `id` and unit ids only.

- `units`: `[{id,kind:"memory"|"transfer"|"compute"|"sync",label,capacityBytes?,cellBytes?,offchip?,tone?}]`. Memory units carry capacity and cell size; `offchip:true` marks GM. Transfer, compute and sync units are the exclusive serial lanes events may name.
- `views`: `{<name>:{label,width,height,base?,groups?,memories?,resources?,links?}}` in a fixed diagram coordinate system (default 1600×900). A view may set `base` to inherit `groups`/`memories`/`resources` from another view and override only `links`, so chip variants share one geometry.
- `groups`: `[{id,label,x,y,w,h,color?,stroke?,memories?,resources?}]`; rectangles show core ownership and list their member unit ids.
- `memories` / `resources`: objects indexed by unit id, each `{x,y,w,h,label?}`; memories may set `display:"capacity-grid"` to show capacity cells instead of per-slot cards, and compute units may set `color` for their active fill.
- `links`: `[{resource,from,to,kind?,points,at,label?,labelWidth?,color?,bandwidth?}]`. `kind` defaults to `transfer`; compute accesses use `read` or `write`. `points` is a polyline, `at` places the label. `bandwidth` names a class in the top-level `bandwidths` table. Every registered path is drawn; unused ones stay dashed.
- `bandwidths`: `{<class>:{bytesPerCycle,basis:"official"|"assumption",source}}`. Official rows cite the pinned NPU2201 and NPU3510 architecture references. Other paths carry an assumption and its derivation. `linkSpeedMap()` normalises each route to the slowest one, so GM/L2 wires are 1× and on-chip wires are several times faster. The value drives display speed. [CANN references](references/README.md)

Every view is complete: the renderer draws every memory and compute card and every registered route the view places, whether or not the execution uses them. Unused cards are marked idle and unused routes stay as dashed, labelled wires. `compileHardware()` validates the document once and freezes it. `selectView(hardware, plan)` requires the view to place every memory and compute card the plan uses and to contain every topology link it derives, so no operator or stage name selects a layout. `viewForPlan()` adds the title `${hardware.label} · ${view.label}`. `ensureHardware()` accepts a raw attachment and compiles it once per object. A plan that names an unknown unit, or names a hardware document other than the one passed to `compileExecution`, fails with a located error.

`capacityGrid` and `mapSlotToGrid` in `execution-memory-grid.js` project fixed slot ranges onto the capacity cells. The layout selects power-of-two column counts to fit the available card area; binary capacities also have power-of-two row counts. The 192 KiB UB uses 16 columns and 12 rows in the current cards, with exactly 192 real cells and no padding capacity. Each mapping retains its slot-relative byte range and byte inset inside the global cell. Unaligned slots may share parts of a cell without overlap; a 4 B result in a 32 B reservation remains 4 B of valid fill. Allocation, version state, hover inspection and event dependencies keep the same model semantics.

`fitExecutionHardwareView(hardwareView, hardware)` in `execution-layout.js` returns a private display view that fits each capacity-grid memory frame to its contents. The original memory rectangle is an envelope: the helper first obtains the grid columns, rows and square-cell pitch from that envelope, then shrinks the frame around the actual grid and header. The frame retains its original top-left position and never exceeds the envelope. A minimum width of up to 200 diagram units leaves room for the heading and reservation description. Compute cards, core groups, capacities and the hardware document itself are unchanged. The rendered geometry depends only on hardware. Slot labels are accessible through grid tooltips and the slot inspector. Cells retain their original square size, and the A3 UB remains 16×12 rather than stretching its cells to fill the previous rectangle.

The fitted memory entry carries `gridLayout:{cols,pitch}`. The viewer passes the fixed layout to `capacityGrid({...geometry,layout})` so the same hardware produces the same frame and grid across executions. Configured route endpoints attach to the new memory edges on their original sides. Valid tangential coordinates stay in place; ports outside a shortened edge are mapped proportionally, and adjacent stubs or added elbows keep the route orthogonal. Path labels keep their configured positions. This fitting changes only display geometry, not slot ownership, byte accounting or event timing.

## Scheduling and ownership

The compiler makes a stable topological schedule in input order. Start time is the maximum of dependency completion and prior use of the same resource. Resource occupancy uses half-open intervals `[startMs,endMs)`. Zero-duration barriers and releases complete at their start time in dependency order.

Every read range must be ready at event start and remain protected while active. Concurrent overlapping read/write or write/write accesses fail even if they name different resources. One event may read an old value and replace its own range in place at completion. Later disjoint reads of the old version remain valid. A later read of an overwritten or released range fails compilation. Releases may name an already-overwritten version; they delete only remaining ranges of that version and never a newer alias.

Completion atomically commits writes and releases. Source data remains valid during a copy. Pending writes therefore do not count as valid bytes before arrival. Fixed reservation bytes and valid live bytes are distinct metrics. A release cannot race an active reader or writer of that version, and later writes cannot revive an explicitly released version; reserve reuse uses a distinct version ID.

## Compiled plan

The plan has `kind:"execution-plan"`, the normalized arrays, `durationMs`, `timeBasis` and frozen `metrics`. Events additionally have `index`, stable topological `order`, `startMs`, `endMs`, `dependencyReadyMs`, `resourceReadyMs`, and optional `resourcePredecessor`. Resolved read/write references add `slot`, `memory`, and `absoluteOffsetBytes` while retaining the version-relative `offsetBytes`.

## Independent stage workflows

`executionWorkflowManifest(stages)` in `execution-workflow-model.js` validates an ordered list of source specs without merging their schedules or allocations. Each stage supplies `metadata.stage` and `metadata.boundary:{inputs,outputs}`. A port is `{key,version,external?,slice?}` and must reference an offchip/GM version. The KDA stages use keys such as `h0c0.L`, `h0c0.W` and `h0c0.decay`.

Stage inputs must be `initial:true`; outputs must be produced by an event and cannot be initial. An input after the first stage must match an earlier output with the same key, dtype, shape and byte count, unless it explicitly sets `external:true` for a constant or initial state. A slice is `{axis,start,length}`: its shape/bytes must match that slice of the producer, and all slices for a key must cover the producer axis exactly once. Duplicate stage IDs/ports, missing producers and incompatible boundaries fail validation. The manifest compiles each stage and samples its end to reject partially written, released or overwritten output bytes.

The manifest returns `{stages,edges}` with explicit producer/consumer versions. `executionWorkflow` uses it for stage selection and playback from one stage to the next, and compares only compatible plans for the selected stage. In the complete KDA default workflow, Pre-Gram → Solve / WU → K2 each owns an independent memory plan and uses GM handoffs. A stage switch does not imply simultaneous kernel residency, continuous physical slot identity, a measured stream schedule or an aggregate on-chip reservation.

## Snapshot

- `events`: normalized events plus `state:"pending"|"active"|"complete"`, `progress`, and `waitReasons:[{kind:"dependency"|"resource",id,label,resource?}]`.
- `activeEvents`: active events of any kind; `transfers`: only active transfer events, with the same progress and route fields.
- `slots`: fixed slot descriptors plus `allocatedBytes`, `validBytes`, `segments`, `pending`, `reading`, `writing`, `reusable`, `state`, `protectedBy`, and `lockReasons`.
- `segments`: currently valid byte ownership `{start,end,version,tensor,tile,shape,dtype,label,color,versionOffsetBytes}`. Start/end are relative to the slot; shape is the version's logical shape, not a claim that every segment is a full tensor.
- `pending`: uncompleted write ranges `{start,end,version,tensor,tile,shape,dtype,event,state,progress,startMs,endMs}`. Several future versions may reuse the same range, ordered by event start time. A view should use the nearest relevant pending version rather than merge future aliases as extra allocation.
- `lockReasons`: active/future consumers of currently valid ranges, plus active pending writers. Entries identify `kind:"active-read"|"future-read"|"pending-write"`, event, version and slot-relative start/end. `protectedBy` is the unique list of protecting event IDs.
- `reusable`: current contents have no remaining readers or active writer. This may be true while valid bytes remain. It never means the reserved physical bytes disappeared.
- Slot state prioritizes `writing`, `reading`, then `reserved` for an empty range with a future writer. Other slots are `reusable`, `ready` (all bytes valid and protected), `partial`, or `reserved`. The independent `reusable` boolean can be true for an empty reservation whose first writer has not started.
- `memories`: descriptors plus current allocated/valid bytes and peak live/allocated bytes. `slotById` and `memoryById` provide ID lookups.

## Metrics and limits

Metrics include duration/time basis, GM read/write bytes, total movement source bytes, per-event contributions with evidence/route, per-memory peak live and fixed allocated bytes, memory read/write traffic, and resource busy times. `transferEvents` counts only equal-byte transfer packets; `dataMovementEvents` counts all events selected by `isDataMovement`. `transferContributions` (also exposed as `transfers`) includes both kinds and retains `readBytes` and `writeBytes` separately.

`gmReadBytes` sums actual offchip read references and `gmWriteBytes` sums actual offchip write references from those movement events. `transferBytes` and contribution `bytes` use source/read bytes, so a 2048 B FP32 → 1024 B BF16 FIXPIPE conversion contributes 2048 B of total movement and 1024 B of GM writes when its destination is GM. It is not forced to equal its input width. Per-memory read/write traffic includes all event accesses, including arithmetic compute. Repeated-movement analysis also uses source-version ranges and target memories; it does not infer numerical equality between versions or prove that a repeated movement is removable. The plan does not infer bandwidth, cycles, profiler timing or physical register allocation.

Limits reject more than 65,536 events or versions, 4,096 slots/resources/memories/tensors, or 262,144 total event references. Byte sizes and offset sums must be safe integers. Cycles, executable values, accessors and excessive JSON complexity fail before scheduling. Compilation scans the schedule once to validate ownership and peaks; it does not call sampling for every boundary.

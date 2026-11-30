# Local project setup

Use Git, Node.js 24 LTS, npm, and a browser. Get the pinned engine in a separate directory where the user permits local tooling. The following commands work from the parent of that directory. Reuse an existing engine checkout after verifying its commit and dependencies.

```sh
git init opv-engine
git -C opv-engine fetch --depth=1 https://github.com/UsernameFull/operator-visualizer.git 688e8a2ec03da711982bd1b521fd45464562fd9a
git -C opv-engine checkout --detach FETCH_HEAD
git -C opv-engine rev-parse HEAD
npm --prefix opv-engine/observable ci
```

The reported commit must be `688e8a2ec03da711982bd1b521fd45464562fd9a`. Observable Framework is locked to 1.13.4. Git and the dependency registries may be accessed during engine setup and build. The generated preview uses local assets. A device SDK and operator build are unnecessary.

## Project file

Save this versioned configuration in the user's project directory, with the generated DSL files. The examples below call that directory `operator-model`.

```json
{
  "version": 1,
  "title": "ReLU32 playback",
  "sourceRoot": ".",
  "plans": [
    {"id": "relu32-a3", "path": "relu32-a3.json", "label": "ReLU32", "scope": "One tile, 32 FP32 values, demo timing"}
  ]
}
```

- `plans[].id` matches the execution document ID. Use lowercase letters, digits, and hyphens for project IDs. `label` and `scope` are optional.
- `hardware` is optional. To use a custom chip, add `"hardware": [{"id": "lab-chip", "path": "lab-chip.json"}]` and use that ID in the execution document. The built-in IDs resolve directly from the engine.
- `workflows` is optional. A declaration such as `{"id": "pipeline", "label": "Two stages", "stages": ["first", "second"]}` orders registered plans on the same chip and puts their stage controls in one player. Give each plan an off-chip boundary as described in [Modeling](modeling.md).
- Paths in the configuration are project-relative with forward slashes. `sourceRoot` is optional and defaults to unavailable. Set it to `"."` or a project subdirectory when using file-backed evidence. Evidence paths are relative to that root.

## Validate, build, and open

From the parent of `opv-engine` and `operator-model`, run these commands. You can also pass quoted absolute paths from any working directory.

```sh
node opv-engine/scripts/operator-project.mjs check operator-model/project.json
node opv-engine/scripts/operator-project.mjs build operator-model/project.json
node opv-engine/scripts/operator-project.mjs preview operator-model/operator-view
```

Run the preview in a persistent terminal and open its printed `http://127.0.0.1:<port>/` URL. The default port is chosen automatically. To specify a port, add `--port 43125` to `preview`. This server binds to loopback. Windows PowerShell can open the URL with `Start-Process 'http://127.0.0.1:43125/'`. On macOS and desktop Linux, use the available browser tool or system URL opener. The loopback URL works while the preview process is running.

`build` writes `operator-view` under the directory containing the project JSON. For another build use `--out operator-view-2` to create a new directory and preserve the prior output. The static output contains the configured execution and hardware data, UI assets, and third-party notices. Source-file contents stay in the project. Labels, evidence paths, and model data are visible in the static output.

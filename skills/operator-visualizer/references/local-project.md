# Local project setup

Use Git, Node.js 24 LTS, npm, and a browser. Get the pinned engine in a separate directory where the user permits local tooling. The following commands work from the parent of that directory. Reuse an existing engine checkout after verifying its commit and dependencies.

```sh
git init opv-engine
git -C opv-engine fetch --depth=1 https://github.com/UsernameFull/operator-visualizer.git 3a24d568604e9c8e248a25c208fc87b8e62cce86
git -C opv-engine checkout --detach FETCH_HEAD
git -C opv-engine rev-parse HEAD
npm --prefix opv-engine/observable ci
```

The reported commit must be `3a24d568604e9c8e248a25c208fc87b8e62cce86`. Observable Framework is locked to 1.13.4. Git and the dependency registries may be accessed during engine setup and build. The generated preview uses local assets.

## Validate, build, and open

Save Execution DSL v3 files in the user's model directory. In this example, `operator-model/relu32-a3.json` contains `"hardware": "ascend-a3"`. The engine reads `hardware/ascend-a3.json` from its own checkout. Run these commands from the parent of both directories or use quoted absolute paths.

```sh
node opv-engine/scripts/operator-project.mjs check operator-model/relu32-a3.json
node opv-engine/scripts/operator-project.mjs preview operator-model/relu32-a3.json
```

Pass additional execution files in stage order to validate and preview one workflow. All stages use the same built-in chip and declare their off-chip boundaries in the execution JSON. [Modeling stage boundaries](modeling.md)

```sh
node opv-engine/scripts/operator-project.mjs preview operator-model/relu-stage.json operator-model/scale-stage.json
```

Run the preview in a persistent terminal. It validates, builds, and serves the result. Open its printed `http://127.0.0.1:<port>/` URL through the available browser tool or system URL opener. To specify a port, add `--port 43125`. Windows PowerShell can open that URL with `Start-Process 'http://127.0.0.1:43125/'`. The loopback URL works while the preview process is running.

Use `build` with the same execution file arguments for static output alone. Both commands default to `operator-view` beside the first execution JSON. For a new build or preview when the directory already exists, use `--out operator-view-2`. The static output includes the execution JSON, the selected built-in hardware document, UI assets, and third-party notices. It shows evidence labels and relative file references. Source-file contents stay in the user's workspace.

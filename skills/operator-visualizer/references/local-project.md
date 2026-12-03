# Engine and local commands

For a local candidate, clone the supplied bundle with git clone -b feat/run-visualizer PATH-TO-BUNDLE opv-engine. Use the Skill under that checkout, or install its skills/operator-visualizer directory into a separate skills root. A published installation must obtain the engine and Skill from the same published tag or commit of UsernameFull/operator-visualizer. This candidate is distributed locally. Public main currently supplies the legacy workflow.

From the engine root, use the runner in the active Skill directory. With a separate installation set OPV_ENGINE to the absolute engine checkout path. The runner checks its own committed contents and the installed Skill against that checkout, reports the effective Git revision, and supports Node 18+. Python 3 with sqlite3 is used for the optional NPUSim database evidence.

~~~powershell
$skill = "skills/operator-visualizer/engine.mjs"
node $skill version
node $skill graph --adapter pto-stage --in run/evidence/pto950/tadd.pto --config run/evidence/pto950/graph.json --out graph.json
node $skill capture --in run/evidence/pto950/trace_core0.json --config run/results/pto950-capture-config.json --out capture.json
node $skill join --base graph.json --in capture.json --map run/evidence/pto950/links.json --out result.json
node $skill check --in result.json
Start-Process (Resolve-Path run/index.html)
~~~

Open result.json in the viewer. The capture configuration above supplies binding evidence for 19 stage links across 257 raw records. To inspect the trace independently, run the same capture command with `--config run/evidence/pto950/capture.json` and open its output in the viewer. Joining that capture keeps all 257 records as a standalone timeline with zero stage links.

For another IR frontend or a CSV capture see run/README.md. For existing DSL v3 files install the Observable dependencies, then run the legacy commands from the engine root.

~~~sh
npm --prefix observable ci
node scripts/operator-project.mjs check path/to/execution.json
node scripts/operator-project.mjs preview path/to/execution.json
~~~

The legacy preview command prints its loopback URL. Multiple v3 inputs are accepted in stage order.

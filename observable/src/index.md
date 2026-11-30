---
title: 算子演示
layout: full
toc: false
---

```js
import {executionViewer} from "./components/execution-viewer.js";
import {executionWorkflow} from "./components/execution-workflow.js";
import {workspaceHeader} from "./components/workspace-header.js";
import {executionAttachments} from "./components/execution-attachments.js";
import {attachments, operatorGroups} from "./_generated/execution-catalog.js";
import {flashKdaLicense, project} from "./_generated/workspace-settings.js";
const sourceLicense = await flashKdaLicense?.();
display(workspaceHeader("operators", {sourceLicense, project}));
```

```js
const assets = executionAttachments(attachments);
const loadExecution = async (entry, signal) => {
  const [spec, hardware] = await Promise.all([assets.spec(entry, signal), assets.hardware(entry.hardware, signal)]);
  return {spec, hardware};
};
```

<section class="workspace-context">

```js
const operatorPicker = Inputs.select(operatorGroups, {
  label: "算子",
  value: operatorGroups[0],
  format: group => group.label
});
operatorPicker.classList.add("workspace-picker", "workspace-operator-picker");
const operatorGroup = view(operatorPicker);
```

```js
const variantPicker = Inputs.select(operatorGroup.variants, {
  label: "方案",
  value: operatorGroup.variants[0],
  format: spec => spec.label
});
variantPicker.classList.add("workspace-picker", "workspace-variant-picker");
const operator = view(variantPicker);
```

```js
const scope = document.createElement("span");
scope.className = "workspace-scope";
scope.textContent = project ? [operator.hardwareLabel, operator.scope].filter(Boolean).join(" · ")
  : operator.scope ?? (operator.id.startsWith("kda-cuda") ? "CUDA SM90 · CHUNK 16 × D 128 · FP32 初末态 · 一个 CTA · 演示时间" : operatorGroup.id === "kda"
  ? "完整流程 · M64 / D128 · 2 head 槽 × 2 chunk · 演示时间"
  : "A3 · 代表核组 1 AIC + 2 AIV · 仅 AIV 0 工作 · 演示时间");
display(scope);
```

</section>

```js
const viewerOptions = {invalidation, loadExecution, loadSource: project ? undefined : assets.source};
if (operator.stages) {
  display(executionWorkflow(operator, {
    ...viewerOptions,
    comparisonStages: operatorGroup.variants.filter(item => item.id !== operator.id).flatMap(item => item.stages)
  }));
} else {
  const root = document.createElement("section");
  const controller = new AbortController();
  invalidation.then(() => controller.abort());
  root.textContent = "正在加载方案…";
  display(root);
  try {
    const {spec, hardware} = await loadExecution(operator, controller.signal);
    if (!controller.signal.aborted) root.replaceChildren(executionViewer(spec, {
      ...viewerOptions,
      hardware,
      comparisons: operatorGroup.variants.filter(entry => entry.id !== operator.id && operator.comparisonGroup && entry.comparisonGroup === operator.comparisonGroup)
    }));
  } catch (error) {
    if (!controller.signal.aborted) {
      controller.abort();
      const message = document.createElement("pre");
      message.className = "ev-error";
      message.setAttribute("role", "alert");
      message.textContent = `${operator.id} · ${error.message}`;
      root.replaceChildren(message);
    }
  }
}
```

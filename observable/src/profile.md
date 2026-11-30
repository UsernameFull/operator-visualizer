---
title: Profile
layout: full
toc: false
---

```js
import {profilerViewer} from "./components/profiler-viewer.js";
import {workspaceHeader} from "./components/workspace-header.js";

display(workspaceHeader("profile"));
```

```js
const historicalProfile = FileAttachment("./_generated/profiles/kda-h96-20261016.json").json();
```

```js
display(profilerViewer(historicalProfile, {invalidation}));
```

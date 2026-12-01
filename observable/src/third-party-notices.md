---
title: 第三方许可
layout: full
toc: false
---

```js
import {workspaceHeader} from "./components/workspace-header.js";
import {flashKdaLicense, project} from "./_generated/workspace-settings.js";
const sourceLicense = await flashKdaLicense?.();
display(workspaceHeader("notices", {sourceLicense, project}));
if (sourceLicense) display("FlashKDA 固定源码快照的 MIT 全文可通过上方链接读取。");
```

以下为静态构建分发的浏览器组件及其完整版权、许可文本。

| 组件 | 静态文件 |
| --- | --- |
| Observable Framework 1.13.4 | `_observablehq/client.*.js`、`stdlib.*.js`、客户端包装模块与样式 |
| Observable Runtime 6.1.0、Observable Inspector 5.0.1 | 与 Framework 包装模块和 isoformat 合并到 `_observablehq/runtime.*.js` |
| Observable Inputs 0.12.0 | `_observablehq/stdlib/inputs.*.js`、`inputs.*.css`，JS 内含 isoformat |
| htl 1.0.0 | Inputs 导入 `_npm/htl@1.0.0/*.js` |
| isoformat 0.2.1 | Runtime 和 Inputs 的内联代码，以及 Framework 生成的 `_npm/isoformat@0.2.1/*.js` |

## NVIDIA CUTLASS 教程

B200 执行 JSON 参考固定提交中的 CuTe 教程 `02_mma_tma_sm100.cu`。该教程采用 BSD-3-Clause。执行 JSON 提供事件及逐步出处。[固定教程及文件内版权声明](https://github.com/NVIDIA/cutlass/blob/5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu#L1-L30) · [上游许可证全文](https://github.com/NVIDIA/cutlass/blob/5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee/LICENSE.txt)

B300 执行 JSON 引用同一教程的单 CTA 算法顺序，指令依据为 `sm_103a` 对应的 PTX 文档。CUTLASS v4.5.1 的 SM103 1SM 分配路径支持回放的单 CTA 512 列 TMEM 分配模型。 [PTX 9.3](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#tensorcore-5th-generation-instructions) · [CUTLASS v4.5.1 许可证](https://github.com/NVIDIA/cutlass/blob/2e602843e75100d0e03934efb386b3e1e35d7907/LICENSE.txt)

## @observablehq/framework 1.13.4

`package/LICENSE` 的 SHA-256 为 `33a25191a182e33b31d86ad87a1b338934cefd1268d783d95785b2190d4fce7f`。[npm 发行包](https://registry.npmjs.org/@observablehq/framework/-/framework-1.13.4.tgz) · [发行提交的许可](https://raw.githubusercontent.com/observablehq/framework/c1c2b2653a0287cbb2fcb4938ee1f74436465bc1/LICENSE)

```text
Copyright 2023-2024 Observable, Inc.

Permission to use, copy, modify, and/or distribute this software for any purpose
with or without fee is hereby granted, provided that the above copyright notice
and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH
REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT,
INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS
OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER
TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF
THIS SOFTWARE.
```

## @observablehq/runtime 6.1.0

`package/LICENSE` 的 SHA-256 为 `bf1f93ce78130e8d63ec6b4d3d1f2fc35a749ac46350013236e0e732f46453c5`。[npm 发行包](https://registry.npmjs.org/@observablehq/runtime/-/runtime-6.1.0.tgz) · [发行提交的许可](https://raw.githubusercontent.com/observablehq/runtime/d52584db5b76d7ab0fd5a47189dddb85893ec45f/LICENSE)

```text
Copyright 2018-2024 Observable, Inc.

Permission to use, copy, modify, and/or distribute this software for any purpose
with or without fee is hereby granted, provided that the above copyright notice
and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH
REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT,
INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS
OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER
TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF
THIS SOFTWARE.
```

## @observablehq/inspector 5.0.1

`package/LICENSE` 的 SHA-256 为 `bf1f93ce78130e8d63ec6b4d3d1f2fc35a749ac46350013236e0e732f46453c5`。[npm 发行包](https://registry.npmjs.org/@observablehq/inspector/-/inspector-5.0.1.tgz) · [发行提交的许可](https://raw.githubusercontent.com/observablehq/inspector/dba0354491fae7873d72f7cba485c356bac7c8fe/LICENSE)

```text
Copyright 2018-2024 Observable, Inc.

Permission to use, copy, modify, and/or distribute this software for any purpose
with or without fee is hereby granted, provided that the above copyright notice
and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH
REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT,
INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS
OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER
TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF
THIS SOFTWARE.
```

## @observablehq/inputs 0.12.0

`package/LICENSE` 的 SHA-256 为 `7f929e6c5e0d434041d8e7425c012a49e051f7b27583ee9a39f74e323d083ae2`。[npm 发行包](https://registry.npmjs.org/@observablehq/inputs/-/inputs-0.12.0.tgz) · [发行提交的许可](https://raw.githubusercontent.com/observablehq/inputs/7ae53c757080b99ca3b498653cf2bc49bf8125a1/LICENSE)

```text
Copyright 2021–2024 Observable, Inc.

Permission to use, copy, modify, and/or distribute this software for any purpose
with or without fee is hereby granted, provided that the above copyright notice
and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH
REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT,
INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS
OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER
TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF
THIS SOFTWARE.
```

## htl 1.0.0

`package/LICENSE` 的 SHA-256 为 `dfbe8087b4f047679121abcf24ae28c0a54283a30d0e1c73ecea8cf2b1938e43`。[npm 发行包](https://registry.npmjs.org/htl/-/htl-1.0.0.tgz) · [发行提交的许可](https://raw.githubusercontent.com/observablehq/htl/7633622032fbd4aa3cc740cb3ea6b6190f7cbbcd/LICENSE)

```text
Copyright 2019-2026 Observable, Inc.

Permission to use, copy, modify, and/or distribute this software for any purpose
with or without fee is hereby granted, provided that the above copyright notice
and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH
REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT,
INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS
OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER
TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF
THIS SOFTWARE.
```

## isoformat 0.2.1

`package/LICENSE` 的 SHA-256 为 `9ea8903938dab5f12c4572d60725069bec2d1b0dc3bcc210b09bae946a5ebb1f`。[npm 发行包](https://registry.npmjs.org/isoformat/-/isoformat-0.2.1.tgz) · [发行提交的许可](https://raw.githubusercontent.com/mbostock/isoformat/785ad91225ce3359c99f77d53bec728d0c7468c6/LICENSE)

```text
Copyright 2021 Mike Bostock

Permission to use, copy, modify, and/or distribute this software for any purpose
with or without fee is hereby granted, provided that the above copyright notice
and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH
REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT,
INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS
OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER
TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF
THIS SOFTWARE.
```

# R3 离线导入复验

父提交为 R2 的 0b65b50f80a665c8ce08777480cb16fd4597da3a。原始 QA 反例归档为 [bad-route.json](bad-route.json)，SHA-256 为 48069a137aa140bfb719923a994ba018e3d1efef4239f7c7fdf462e448ec8db7。

R2 对该文件打印 OK。新候选在 Skill、CLI 和离线页面中报告 `invalid route at n0.paths.AIV0[0]`。校验按硬件目录逐段匹配 from、to 和 resource，并检查路径连续性。无路径的程序节点以及无图纯采集可以独立查看。页面把数据校验、控件绑定和首次渲染放在独立的 DOM 子树中，随后一次替换当前视图。

断网 Edge 在 1440×840 和 375×840 分别从纯 950 采集、已关联的阶段和 HIVM 已就绪缓冲区导入原反例。去掉错误提示后，DOM、画布像素、样例、时间线、筛选和游标均与导入前一致。各次拒绝后原视图可以继续移动游标，后续合法文件导入成功。

~~~powershell
npm run run:build
node skills/operator-visualizer/engine.mjs check --in run/verification/bad-route.json
npm run run:test
node run/browser-test.mjs
node scripts/operator-project.mjs check examples/executions/vector-add-double.json
npm run check
npm test
npm run build
~~~

反例命令预期退出 1。浏览器脚本需要 Edge 和 Playwright Core，可通过 PLAYWRIGHT_CORE 指定模块位置。新模型测试 14/14，旧测试 144 项通过、1 项可选归档测试跳过。旧 Observable 构建使用本地依赖及此前 QA 的 Observable npm 缓存。新预览直接打开 [index.html](../index.html)。

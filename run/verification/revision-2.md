# 第二轮候选复验

父提交 1590164c608b8e5f424418634986f82f53fea50f。旧候选和原始采集保存在历史及原 bundle 中。本轮使用三份归档真实输入重新生成模型、导入实机 CSV 和仿真 trace。设备编译与采集日期见原始日志。

## 身份回归

旧版独立 identity-probe.py 输出 graph 0、join 0、check 0，32×32 入口错误获得 19 条关联。候选的 graph 接受该真实函数，关联 16×64 采集时 join 报 kernel mismatch。已有错误结果同样被 check 和离线页面拒绝。未建立关联时可以查看采集。正确样例有 19 条阶段关联、238 条未关联。

PTO 节点取入口选择后的源码行，并在校验时核对 func.func 所属符号。采集导入器用 Python 标准库 sqlite3 以只读模式读取指定 SHA-256 的原始库 KernelInfo.name，把来源字段、数据库和 trace 摘要记录在 JSON 中；实机按单条 CSV 原始 kernel_name 核对。DB/trace 配对来自归档采集目录和配置。导出的结果保留可追溯来源，不提供密码学签名。

## 回放与入口

TileLang 块 0 在 L19 发起 UB [0,1024) 写入 A，经 L25 的 wait 确认就绪。L26 发起同址 C 版本写入，L29 确认 C 就绪。程序步骤只推进所选逻辑块内的写入和同步；区间有部分重叠时保留未覆盖片段。Triton 同样使用这一回放逻辑。两个前端的事件携带从仓库硬件图解析的定向路径，950 向量加法包含寄存器读写。PTO 仅阶段关联、实机仅内核区间，均显示缺少缓冲区完成点证据。[原位替换截图](tilelang-ready.png)

在本地 bundle 检出根目录运行以下命令。第一条打印实际引擎 SHA 和预览位置。独立安装的 Skill 可将 OPV_ENGINE 指向该检出。完整的 graph、capture、join、check 命令见 [Skill 使用说明](../../skills/operator-visualizer/references/local-project.md)。公开安装将在发布后按同一已发布 Git 引用取 Skill 和引擎；本次验证使用本地候选。

~~~powershell
node skills/operator-visualizer/engine.mjs version
npm run run:build
npm run run:test
node scripts/check.mjs
node scripts/run-tests.mjs
node run/browser-test.mjs
~~~

浏览器命令需要已安装的 Edge 和 Playwright Core，可设置 PLAYWRIGHT_CORE 为模块路径。断网 file URL 实测桌面、窄屏、三个样例、纯采集导入、错误构建和错误入口拒绝、源码跳转、JSON 导出。旧测试 144 通过，1 项依赖可选归档的测试跳过。

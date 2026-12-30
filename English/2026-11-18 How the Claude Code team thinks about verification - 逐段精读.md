# Claude Code 团队如何思考验证
## How the Claude Code team thinks about verification
**形式：逐段中英对照翻译 + 好词好句 + 句型拆解 + 中英仿写**
> 本文根据用户提供的正文整理，保留原文顺序。核心观点是：验证不是发布前的附属动作，而是让智能体能够规模化并行工作的基础设施。
### 目录
- [开篇：验证循环为何让规模化委托成为可能](#sec-0)
- [值得投资的三类测试](#sec-1)
- [Claude Code 团队的验证流程](#sec-2)
- [从观察模式到可问责的质量门](#sec-3)
- [评估检查器，并把遗漏变成规则](#sec-4)
- [结语：把“完成”定义为证据](#sec-5)
- [术语速查](#terms)
- [重点句型](#patterns)

<a id="sec-0"></a>

## 开篇：验证循环为何让规模化委托成为可能

*Opening: why verification loops matter*

### 第 01 段

**英文原文**

> On the Claude Code team, the vast majority of our code (~90%) is written and reviewed by Claude. At this scale, how we equip our agents to verify their work with evidence becomes extremely important.

**中文翻译**

在 Claude Code 团队，大约 90% 的代码由 Claude 编写并审查。在这种规模下，如何让智能体用证据验证自己的工作，变得极其重要。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> On the Claude Code team, the vast majority of our code (~90%) is written and reviewed by Claude.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 02 段

**英文原文**

> Verification loops are the building block that lets you delegate more work to Claude. Without them, you can really only run one or two Claudes at a time, because you have to check everything yourself. With them, you can run dozens or hundreds in parallel.

**中文翻译**

验证循环是把更多工作委托给 Claude 的基础。没有验证循环，你只能同时运行一两个 Claude，因为所有结果都得自己检查；有了它们，就能并行运行几十甚至几百个。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> Verification loops are the building block that lets you delegate more work to Claude.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 03 段

**英文原文**

> That’s because giving agents a way to verify their output is an effective way to improve quality. In internal testing around structured file generation, having a separate grader check Claude’s work against a rubric improved task success by up to 10 points over a standard prompting loop, with the largest gains on the hardest problems.

**中文翻译**

这是因为给智能体提供验证输出的方法，能有效提升质量。在结构化文件生成的内部测试中，让独立评分器按评分标准检查 Claude 的工作，相比普通提示循环最多提升了 10 个百分点；困难任务的收益最大。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> That’s because giving agents a way to verify their output is an effective way to improve quality.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 04 段

**英文原文**

> What was once expensive to verify (tests, benchmarks, specs, real end-to-end runs) is now cheap to request from an agent. Like code, agents can quickly generate tests, benchmarks, and specs. And once generated, these tests and benchmarks run as software so they can be run frequently without using many additional tokens.

**中文翻译**

过去验证成本很高的东西——测试、基准、规格和真实端到端运行——如今可以低成本地要求智能体生成。智能体像写代码一样能快速生成这些材料；生成后，它们作为软件运行，可以频繁执行而无需消耗很多额外 token。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> What was once expensive to verify (tests, benchmarks, specs, real end-to-end runs) is now cheap to request from an agent.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 05 段

**英文原文**

> You can also close the verification loop by using the results to improve the agent’s performance on that task. For example, if an agent repeatedly fails a test that checks logs for user data, you can create a hook or a more explicit rule in your CLAUDE.md to avoid future issues. This (mostly) stops issues from happening again.

**中文翻译**

还可以用验证结果改进智能体在该任务上的表现，从而闭合循环。例如，若智能体反复没通过检查日志中用户数据的测试，就在 CLAUDE.md 中加入 hook 或更明确的规则，避免问题再次发生。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> You can also close the verification loop by using the results to improve the agent’s performance on that task.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
<a id="sec-1"></a>

## 值得投资的三类测试

*Three tests worth investing in*

### 第 06 段

**英文原文**

> If your tests are flaky you’ll train the agent to run them again rather than fixing the failing code. If your tests are slow, the agent will do fewer tests across batches which can make pinpointing issues difficult. Heavier tests are best deployed before you’ve committed the changes.

**中文翻译**

测试若不稳定，会训练智能体反复重跑，而不是修复失败代码；测试若很慢，批量任务中执行次数会减少，也更难定位问题。较重的测试最好在提交改动前运行。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> If your tests are flaky you’ll train the agent to run them again rather than fixing the failing code.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 07 段

**英文原文**

> If you have to focus on one test type, pick end-to-end. These tests describe real user flows like adding an item to a cart, checking out, and moving to a confirmation page.

**中文翻译**

如果只能专注一种测试，就选端到端测试。它描述真实用户流程，例如加入购物车、结账并进入确认页。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> If you have to focus on one test type, pick end-to-end.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 08 段

**英文原文**

> The reason E2E tests are so effective is that they are difficult to fool–either the whole feature works or it doesn't. They also have definitive done criteria and can concretely tell you what’s broken.

**中文翻译**

E2E 测试难以被糊弄：功能要么整体可用，要么不可用；它还有明确的完成标准，能具体指出哪里坏了。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> The reason E2E tests are so effective is that they are difficult to fool–either the whole feature works or it doesn't.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 09 段

**英文原文**

> A unit test may show “Error: Timeout after 30 seconds,” but an end-to-end test can show a screenshot with a description of what’s broken.

**中文翻译**

单元测试可能只显示‘30 秒后超时’，而端到端测试可以给出截图和对故障的描述。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> A unit test may show “Error: Timeout after 30 seconds,” but an end-to-end test can show a screenshot with a description of what’s broken..

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 10 段

**英文原文**

> While unit tests are faster and less flaky, it’s possible to pass them and still break the feature. This is because both the agent and the test don’t understand the full task.

**中文翻译**

单元测试更快、更稳定，但通过单元测试仍可能破坏功能，因为智能体和测试都未理解完整任务。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> While unit tests are faster and less flaky, it’s possible to pass them and still break the feature.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 11 段

**英文原文**

> With E2E tests, it is effective to give your agent hands and eyes on the real running system. You can use a skill to boot, drive, and inspect the app with tools like CDP, simulators, or API harnesses.

**中文翻译**

E2E 测试可以让智能体在真实运行的系统上拥有‘手和眼睛’：用 skill 启动、操作和检查应用，工具可以是 CDP、模拟器或 API harness。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> With E2E tests, it is effective to give your agent hands and eyes on the real running system.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 12 段

**英文原文**

> The feature map can serve as a guide and grading rubric for agents as they typically list features from the user’s point of view with descriptions of paths, keyboard shortcuts, selectors, and expected results.

**中文翻译**

功能地图可以作为智能体的指南和评分标准：它通常从用户视角列出功能、路径、快捷键、选择器和预期结果。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> The feature map can serve as a guide and grading rubric for agents as they typically list features from the user’s point of view with descriptions of paths, keyboard shortcuts, selectors, and expected results..

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 13 段

**英文原文**

> A lot of tests are based on what you thought might go wrong. Property tests look at the edge cases that people tend to miss, which is where agents often fail.

**中文翻译**

许多测试基于你认为可能出错的地方。属性测试则关注人们容易漏掉的边界情况，而这正是智能体经常失败的地方。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> A lot of tests are based on what you thought might go wrong.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 14 段

**英文原文**

> You start by writing a statement you think can’t fail and then use a test library (fast-check for JS/TS, Hypothesis for Python, proptest for Rust, etc.) to generate thousands of inputs that try to prove otherwise.

**中文翻译**

先写下一条你认为不可能失败的断言，再用测试库生成成千上万的输入，努力证明它其实会失败。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> You start by writing a statement you think can’t fail and then use a test library (fast-check for JS/TS, Hypothesis for Python, proptest for Rust, etc.) to generate thousands of inputs that try to prove otherwise..

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 15 段

**英文原文**

> Round-trip encoding: “if you encode X then decode it back, you get X.” Invariants: Things that must always be true. Idempotency: Doing an action twice has the same effect as doing it once. Equivalence: Optimized code produces the same result as naive but correct code.

**中文翻译**

常见属性包括：往返编码——编码 X 再解码应得到 X；不变量——始终为真的条件；幂等性——执行两次与执行一次效果相同；等价性——优化代码与朴素但正确的代码结果相同。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> Round-trip encoding: “if you encode X then decode it back, you get X.” Invariants: Things that must always be true.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 16 段

**英文原文**

> Property libraries are a great way to keep agents honest by using edge cases that aren’t created with the same bias as the agent that created the original code. They are also particularly helpful for rewrites when the spec has drifted from production behavior and is no longer a reliable source for verification.

**中文翻译**

属性测试库用不同于原作者的偏见生成边界情况，能让智能体保持诚实；当规格已偏离生产行为、不能可靠验证重写结果时，它尤其有用。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> Property libraries are a great way to keep agents honest by using edge cases that aren’t created with the same bias as the agent that created the original code.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 17 段

**英文原文**

> Differential tests are particularly effective for large-scale migration use cases where functionality is expected to remain the same. For these tests, you run both the old system and the new system with the same inputs and see if you get different results.

**中文翻译**

差分测试适合大规模迁移：对新旧系统输入相同数据并比较结果；出现差异就意味着缺陷或破坏性变化。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> Differential tests are particularly effective for large-scale migration use cases where functionality is expected to remain the same.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 18 段

**英文原文**

> The key for differential tests is to use randomly generated inputs or a sample of production traffic. You’ll also want to normalize irrelevant factors like whitespace and keep a list of approved changes for situations where the new environment should differ from the old.

**中文翻译**

差分测试的关键是使用随机输入或生产流量样本；还要归一化空白等无关因素，并维护一份允许新旧环境不同的变更清单。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> The key for differential tests is to use randomly generated inputs or a sample of production traffic.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
<a id="sec-2"></a>

## Claude Code 团队的验证流程

*How the Claude Code team verifies work*

### 第 19 段

**英文原文**

> Running the app end to end matters more than tests. You wouldn't ship an iOS change without trying it in a simulator, and the same goes for Claude.

**中文翻译**

端到端运行应用比单看测试更重要。不会在模拟器中试过就发布 iOS 改动，对 Claude 也应如此。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> Running the app end to end matters more than tests.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 20 段

**英文原文**

> Claude can test the whole app the way a human or QA engineer would. Ask it to use the Claude Chrome extension for web changes, an iOS or Android MCP for mobile, computer use for desktop, or to run the service locally for backend work.

**中文翻译**

Claude 可以像人或 QA 工程师一样测试整个应用：网页用 Chrome 扩展，移动端用 iOS/Android MCP，桌面端用 computer use，后端则在本地运行服务。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> Claude can test the whole app the way a human or QA engineer would.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 21 段

**英文原文**

> To codify how to start the simulator or run your app, create a skill called verify. Put it in a .claude/skills/ folder in your repo, as close to the relevant code as you can, and add as many as you need.

**中文翻译**

把启动模拟器或运行应用的方法固化成名为 verify 的 skill，放在仓库中尽量靠近相关代码的 .claude/skills/ 目录里，需要多少就创建多少。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> To codify how to start the simulator or run your app, create a skill called verify.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 22 段

**英文原文**

> Then invest in making your verify skill fast and reliable. Ask Claude to iterate on it and stress test it. It's your smoke test harness, so you want it rock solid.

**中文翻译**

接着投入精力让 verify skill 快速可靠，让 Claude 迭代并压力测试它。它就是你的冒烟测试 harness，必须足够稳固。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> Then invest in making your verify skill fast and reliable.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 23 段

**英文原文**

> Nobody can read every change, so we use failures as one way to decide what needs a person. Claude runs the checks and tries to fix anything that fails. If a check is still failing after three rounds, Claude stops and brings in a human.

**中文翻译**

没人能阅读每个改动，因此我们用失败来判断哪些需要人介入。Claude 运行检查并尝试修复；三轮后仍失败，就停止并请人处理。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> Nobody can read every change, so we use failures as one way to decide what needs a person.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 24 段

**英文原文**

> The people who own the code write the checks for it, and refine them until they flag what the owner would flag. When a check pulls in a reviewer, it should say why, so they don't have to work it out from the diff.

**中文翻译**

代码所有者为代码编写检查，并不断改进，直到检查能标出所有者会关注的问题。触发审查时，检查应说明原因，让审查者无需从 diff 猜测。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> The people who own the code write the checks for it, and refine them until they flag what the owner would flag.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 25 段

**英文原文**

> We maintain a reliability checklist with 39 items, each with a trigger that can be read from a diff, a check, and the incidents or PRs behind it.

**中文翻译**

我们维护一份包含 39 项的可靠性清单，每项都有能从 diff 识别的触发条件、检查方法，以及背后的事故或 PR。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> We maintain a reliability checklist with 39 items, each with a trigger that can be read from a diff, a check, and the incidents or PRs behind it..

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 26 段

**英文原文**

> Claude reads the diff and checks only the items whose trigger matches–usually 3 to 10–so nobody has to memorize past outages.

**中文翻译**

Claude 阅读 diff，只检查匹配触发条件的项目，通常是 3 到 10 项，因此没人需要记住过去的故障。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> Claude reads the diff and checks only the items whose trigger matches–usually 3 to 10–so nobody has to memorize past outages..

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 27 段

**英文原文**

> We don't try to improve reviews by stacking on more reviewers. Adding a second, more expensive, reviewer on top of the primary one is often a worse approach than tuning the primary.

**中文翻译**

我们不靠堆叠更多审查者提升审查质量。与其在主审查者之上再加一个昂贵的审查者，不如调优主审查者。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> We don't try to improve reviews by stacking on more reviewers.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 28 段

**英文原文**

> Review and verification rounds should build on each other. We point each pass at context from earlier rounds and past failures rather than re-checking everything from scratch.

**中文翻译**

审查和验证轮次应彼此累积。每一轮都利用早期轮次和过去失败的上下文，而不是从头重查一切。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> Review and verification rounds should build on each other.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 29 段

**英文原文**

> If a change can modify the check that judges it, the check is broken. Code Review reads REVIEW.md from the base branch, never from the pull request's changes.

**中文翻译**

如果改动能修改评判它的检查，检查就失效了。Code Review 从基准分支读取 REVIEW.md，绝不读取 PR 自己改过的版本。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> If a change can modify the check that judges it, the check is broken.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 30 段

**英文原文**

> The team also runs cheap checks first. Claude runs the tests, build, and linter before opening a pull request.

**中文翻译**

团队还先运行便宜的检查。Claude 在创建 PR 前运行测试、构建和 linter。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> The team also runs cheap checks first.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
<a id="sec-3"></a>

## 从观察模式到可问责的质量门

*From observe mode to accountable gates*

### 第 31 段

**英文原文**

> In our own repos, we stamp each commit with how it was verified. The stamp even includes "none" so we can query for commits that weren't verified.

**中文翻译**

在自己的仓库里，我们给每个提交盖上验证方式的印记，甚至记录‘none’，以便查询未验证的提交。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> In our own repos, we stamp each commit with how it was verified.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 32 段

**英文原文**

> We've also created a commit gate that can block a commit if the session did not contain /code-review or /verify. We've set it up with off, observe, and enforce modes.

**中文翻译**

我们还创建了提交门：如果会话没有 /code-review 或 /verify，就可以阻止提交；它有 off、observe、enforce 三种模式。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> We've also created a commit gate that can block a commit if the session did not contain /code-review or /verify.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 33 段

**英文原文**

> Observe mode will log what would have been blocked, so that we can review any false positives and ensure no one is impacted.

**中文翻译**

observe 模式只记录本来会被阻止的提交，以便检查误报，确保不影响团队。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> Observe mode will log what would have been blocked, so that we can review any false positives and ensure no one is impacted..

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 34 段

**英文原文**

> Enforce mode will block the commit. Any commit can carry an explanation in its message as to why it didn't get verified. If commits have been blocked twice in the session, the next one will be allowed through so Claude doesn't get stuck.

**中文翻译**

enforce 模式会阻止提交。提交消息可以解释为什么没有验证；若一个会话中已阻止两次，下一次放行，避免 Claude 卡死。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> Enforce mode will block the commit.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
<a id="sec-4"></a>

## 评估检查器，并把遗漏变成规则

*Evaluate checks and turn misses into rules*

### 第 35 段

**英文原文**

> The Claude Code team also regularly reviews the reviewers. We track how many merged changes were reverted, how many changes a maintainer rejected before merging, and a size-matched subset of changes that have stayed clean.

**中文翻译**

Claude Code 团队也定期审查审查者本身：跟踪合并后回滚的改动、维护者合并前拒绝的改动，以及规模匹配且一直干净的改动子集。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> The Claude Code team also regularly reviews the reviewers.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 36 段

**英文原文**

> They also evaluated the recall rate for raw findings, post-verification, and final review separately. This lets them see if the system is losing bugs it had already found.

**中文翻译**

他们分别评估原始发现、验证后和最终审查的召回率，从而看出系统是否丢掉了原本已经发现的 bug。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> They also evaluated the recall rate for raw findings, post-verification, and final review separately.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 37 段

**英文原文**

> A good reviewer will catch most things that are technically correct, but people care about whether a given bug is a must-fix, a should-fix, or a nit.

**中文翻译**

好的审查者会发现许多技术上正确但重要性不同的问题；人们还关心某个 bug 是必须修、应该修，还是小问题。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> A good reviewer will catch most things that are technically correct, but people care about whether a given bug is a must-fix, a should-fix, or a nit..

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 38 段

**英文原文**

> Code Review tags things as Important, Nit or Pre-existing. The pre-existing tag means the reviewer shouldn't hold the author responsible for a bug that was already there.

**中文翻译**

Code Review 将问题标记为 Important、Nit 或 Pre-existing；后者表示 bug 原本就存在，不应归责于作者。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> Code Review tags things as Important, Nit or Pre-existing.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 39 段

**英文原文**

> We have two methods of turning missed cases into rules. Patterns from human review comments and PR reverts must occur in at least two PRs and be identifiable from a diff; three agents try to disprove them before human approval.

**中文翻译**

把遗漏转成规则有两种方法。人工评论和 PR 回滚中的模式必须至少出现两次且能从 diff 识别；三名智能体先尝试证伪，再由人通过 PR 审批。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> We have two methods of turning missed cases into rules.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 40 段

**英文原文**

> Another method is replaying three bug finders against a PR linked to a known incident. If at least two find it, a miss on a small diff is a gap worth adding to REVIEW.md.

**中文翻译**

另一种方法是在与已知事故关联的 PR 上重放三个 bug 查找器。至少两个找到 bug 时，小 diff 上的遗漏就值得加入 REVIEW.md。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> Another method is replaying three bug finders against a PR linked to a known incident.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 41 段

**英文原文**

> Claude can't skip flaky tests, add sleeps or retry until they pass. If it can't find the root cause, it deletes the test and writes down why. Rules and verification files also need routine cleanup.

**中文翻译**

Claude 不能跳过不稳定测试、加 sleep 或一直重试到通过。找不到根因时，就删除测试并记录原因。规则、测试套件和验证文档也需要定期清理。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> Claude can't skip flaky tests, add sleeps or retry until they pass.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
<a id="sec-5"></a>

## 结语：把“完成”定义为证据

*Conclusion: define done with evidence*

### 第 42 段

**英文原文**

> Giving your agent a way to verify its work with a strong feedback loop makes all the difference. Keep the verification layer out of reach of the changes they judge, grade them against the bugs that mattered to you, write down lessons when they miss something, and prune those lessons so they stay worth running.

**中文翻译**

给智能体提供带强反馈循环的验证方式，会带来根本差异。让验证层不能被被审查的改动修改；用真正重要的 bug 评估它；遗漏时记录教训，并持续删减，确保这些教训值得运行。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> Giving your agent a way to verify its work with a strong feedback loop makes all the difference.

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
### 第 43 段

**英文原文**

> Do that and your job shifts from reading every diff to defining what “done” looks like and reviewing the evidence, which is what lets you run many Claudes at once.

**中文翻译**

这样一来，你的工作就从阅读每个 diff，转变为定义‘完成’的样子并审查证据；这正是同时运行许多 Claude 的前提。

**好词与搭配**

- **verify / verification**：验证；用可观察证据确认结果。
- **feedback loop**：反馈循环；把结果再用于改进下一轮。
- **evidence**：证据；比“看起来正确”更可审查。

**好句**

> Do that and your job shifts from reading every diff to defining what “done” looks like and reviewing the evidence, which is what lets you run many Claudes at once..

**句型拆解**：句子围绕“动作 + 条件/结果”组织；阅读时先找主干，再识别 because、if、when、rather than 等逻辑连接。

**仿写**：Before shipping a change, run it against evidence that reflects real user behavior.  
**仿写译文**：发布改动前，要用能反映真实用户行为的证据进行验证。
<a id="terms"></a>

## 术语速查

| 英文 | 本文译法 | 阅读提示 |
| --- | --- | --- |
| verification loop | 验证循环 | 运行检查、读取结果、修正问题并再次检查。 |
| E2E test | 端到端测试 | 从真实用户流程验证整条功能链。 |
| property test | 属性测试 | 用大量生成输入检验不可破坏的约束。 |
| differential test | 差分测试 | 用旧系统作为新系统的行为参照。 |
| rubric | 评分标准 | 明确什么算完成、什么算失败。 |
| smoke test harness | 冒烟测试 harness | 快速确认核心流程仍能运行的工具集。 |
| flaky test | 不稳定测试 | 同样输入下结果偶尔变化的测试。 |
| recall | 召回率 | 已存在问题中被检查器发现的比例。 |
| pre-existing | 原有问题 | 改动之前就已存在，不归责于本次作者。 |
| observe mode | 观察模式 | 记录会被拦截的情况，但暂不阻止。 |
| enforce mode | 强制模式 | 真正阻止未满足门槛的提交。 |

<a id="patterns"></a>

## 重点句型

- **Without ..., you can only ...; with ..., you can ...**：没有……只能……；有了……就能……
- **The reason ... is that ...**：……之所以……是因为……
- **If ..., ...**：如果……，就……；适合写验证规则。
- **rather than ...**：而不是……；用于比较两种处理方式。
- **What was once ... is now ...**：过去……如今……；适合描述工具能力变化。
- **The key for ... is to ...**：……的关键是……
- **If a check is still failing after ..., ...**：如果经过……后仍失败，就……
- **Keep ... out of reach of ...**：让……无法触及……

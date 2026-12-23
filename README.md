# Auto Delete Session (ADS) 2.1.8

[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/znq19/KiraAI_auto_delete_session_plugin)

> KiraAI 智能会话管理插件 — 自动检测上下文溢出，压缩旧对话、重开轻量会话，让你的 bot 长时间聊天也不"失忆"、不卡顿。

**一句话说明**：当你和 bot 聊得太多、上下文快撑爆时，ADS 会在后台帮你把早期聊天内容"压缩成笔记"写回会话开头，然后清掉冗长的原始记录。bot 继续聊时有"笔记"可看，但不用拖着一大坨旧消息——省 token，保速度，不断片。

---

## 兼容性

支持 KiraAI 2.33+ 与 3.0 全系列（含 v3.0.0-rc.1；特征识别，不绑版本号）。
v2.1.5：适配 3.0 rc.1 的会话接口全异步化与 SQLite 持久化——新增双世代会话层
（读 `get_session`/`flatten_content`，写 `update_session(sid, content=)` upsert，
写穿式重开照旧保留会话标题与能力设置；delete 路径已 await 化）。
测试桩同步双世代化：3.0 下用真 SQLite 会话库跑全套集成测试。

## 先跑起来

1. 把整个 `KiraAI_auto_delete_session_plugin-main` 文件夹放进 KiraAI 的 `data/plugins/` 目录。
2. 重启 KiraAI，进入 WebUI → 插件管理，确认 **Auto Delete Session** 已启用。
3. 默认配置就能用。打开「重开前自动摘要」区，把摘要模式设为 `sync`（同步生成）或 `async`（后台生成），然后正常聊天即可。

> 不想生成摘要？摘要模式选 `off`，插件只会在超限时清旧消息、保留最近 N 轮——轻量干净。

---

## 核心功能

### 自动检测，超了就"压缩重开"

两种检测维度，可组合使用：

| 模式 | 怎么判断 | 适合谁 |
|------|----------|--------|
| **Token 检测** | 估算当前会话 token 数，超过上限就触发 | 关心 API 费用、怕超模型上下文窗口 |
| **轮数检测** | 会话轮数达到框架窗口上限就触发 | 和框架原生窗口对齐，简单粗暴 |
| **任意触发** | token 或轮数任一先到 | 最保险的兜底方案 |

### 重开前自动摘要（三种模式）

被清理的旧聊天不会直接扔掉——可以先用 LLM 压缩成一段摘要，注入新会话。

| 模式 | 效果 | 延迟 |
|------|------|------|
| `off` | 不生成摘要，只清理 | 无 |
| `sync` | 重开前生成摘要并写入，第一轮就能看到 | 偶尔阻塞几秒 |
| `async` | 先重开，摘要后台生成后补写 | 第一轮看不到，第二轮起生效 |

### 累积摘要 — 越聊越持久

常规摘要每次都是"重新看一遍被删的消息→生成新摘要"。ADS 则：它会拿**上次的旧摘要** + **这次新增被删部分**，让 LLM 合并成一版更凝练的累积摘要。

- 历史信息层层叠加，不丢失
- 累计超长时自动再压缩（self-compress）
- 摘要固定在记忆头部，位置恒定，前缀缓存友好
- 摘要头若被框架原生窗口清理挤掉，会在请求中自动临时补回（不写记忆），下次重开随合并结果写回，累积链不断
- 必须指出：受限于独立的LLM当前能力，摘要的**细节磨损和失真**是必然存在的，甚至会有很多一眼错的内容。可尝试**自行修改各摘要提示词，包括写上部分或完整人设（但这样会增加token消耗）**

### 预热压缩 — 零阻塞体验

开了 sync 模式但嫌每次重开要等几秒？开启**预热**：在 token/轮数到达阈值 70%（可调）时，后台就开始偷偷压缩。等真正触发重开时，摘要已经准备好了——收割即用，几乎不阻塞。

### 写穿式覆写 — 保留会话元信息

传统做法：删掉旧会话 → 建新会话。问题是标题、描述这些元信息全丢了，切回聊天列表看到一堆"未命名"。

ADS v2.x 默认**写穿覆写**：直接 `write_memory` 覆盖会话记忆，标题、描述纹丝不动。

### 时间队尾化 — 修复前缀缓存

KiraAI 的 system prompt 里通常带时间戳，每分钟变一次，导致整个 system prompt 前缀缓存报废。

开启此功能后，时间信息被移到 user prompt 末尾（非持久化），system prompt 跨分钟保持稳定，前缀缓存完整命中。

### 手动命令 `/resum`

随时输入 `/resum`（可自定义），手动触发一次压缩重开。支持权限白名单、自定义成功/失败文案。

---

## 和 ContextCondensation（CCS）有什么不同？

这两个插件目标相似——都是帮 KiraAI 管理超长上下文——CCS的路是"以量换质"，ADS是"极限再说"。各有各的适用场景。

| 维度 | ADS（本插件） | CCS |
|------|--------------|-----|
| **思路** | 检测到超限 → 压缩被删部分为摘要 → 清空旧消息、保留最近 N 轮 | 持续分层压缩，摘要逐步替换原始轮次 |
| **信息保留** | 旧对话被清理，摘要 + 最近 N 轮原文保留 | 所有轮次逐渐被摘要替代，越老越浓缩 |
| **前缀缓存** | 摘要固定在头部 + 时间队尾化，命中率很高 | 摘要块位置固定，写入后周期内稳定 |
| **摘要策略** | 一次性压缩被删部分 + 累积合并（旧摘要 + 新增量） | 分层渐进：原始 → 分组摘要 → 合并摘要 → 最终摘要 |
| **后台压缩** | 预热模式：阈值 70% 时预生成，触发时收割即用 | 每有新轮次即启动后台管道，持续压缩 |
| **触发方式** | 模板式：token/轮数超阈值一次性触发，并可双重检测 | 注入式：每轮检测，达到窗口上限注入摘要 |
| **LLM 调用** | 较少。只在触发时调（预热可提前 + 累积复用可减） | 较多。每轮后台持续压缩，每层分组都需要调用 |
| **适合场景** | 日常聊天、长对话但不想折腾细节的用户 | 对上下文保真度要求极高、愿意用资源换质量的用户 |

**简单总结**：

- **想要省心？用 ADS。** 超了清掉，留份摘要，聊得轻快但可能细节失真。
- **想要极致保真？用 CCS。** 分层压缩保留更多细节，但可能通常会更多 LLM 调用。
- 而且，ADS通过让触发重开压缩时**合并摘要可后台生成，先用已生成的摘要直接拼接，等生成好了再替换回来**的方式，虽然降低一次回复质量和可能的命中缓存，但解决了CCS也可能存在的唯一一次回复堵塞。 

两者可以互相替代，但**不要同时启用**。ADS 默认会自动禁用 CCS（可在兼容设置里调整）。

> 关于 CCS 的完整设计思想，强烈推荐阅读 [DESIGN.md（CCS 设计文档）](https://github.com/OldTangyuan/KiraAI-ContextCondensation)——对分层压缩和 KV-cache 友好架构讲得非常透彻。

---

## 致谢

本插件的诞生离不开以下优秀项目和开发者：

### ContextCondensation（CCS）

特别感谢 **[ContextCondensation（CCS）](https://github.com/OldTangyuan/KiraAI-ContextCondensation)** 及其作者 **老汤圆（Old_tangyuan）**。

早期的ADS只是一个到了tokens阀值就暴力删除会话的简单插件，谈不上长期可持续的上下文管理。CCS 是 KiraAI 生态中第一个真正意义上解决"超长上下文管理"问题的插件。它提出的**分层压缩架构**、**指纹追踪机制**、**KV-cache 友好布局**、**preprocessor 管道**等一系列设计，为 KiraAI 的上下文管理打开了全新的可能性。本插件的很多思路——写穿式覆写、摘要预热、预处理管道、CSS 互斥机制——都直接受到 CCS 项目的启发和影响，并融合其中。

正是因为 CCS 证明了"KiraAI 可以永久维护同一个会话的上下文"这条路走得通，ADS 才得以站在巨人的肩膀上，提供另外一种轻量和带有原有检测新增tokens的特色去实现它。

感谢老汤圆的优秀代码和开放精神。respect

- **CCS 项目地址**：[https://github.com/OldTangyuan/KiraAI-ContextCondensation](https://github.com/OldTangyuan/KiraAI-ContextCondensation)
- **ADS 项目地址**：[https://github.com/znq19/KiraAI_auto_delete_session_plugin](https://github.com/znq19/KiraAI_auto_delete_session_plugin)

---

## 配置速览

WebUI 里的配置分成六个区，常见的改这几个就行：

| 你想做什么 | 改什么 |
|-----------|--------|
| 不要频繁重开 | 调高 `max_tokens` 或 `trigger_rounds` |
| 重开后上下文太短 | 调大 `keep_recent_turns` |
| 重开时想保留更多信息 | 摘要模式选 `sync`，摘要提示词输出上限写到 800-1000字并同步改大其他配置项 |
| 不想摘要生成时堵塞回复 | 开启 `preheat_summary`（预热），比例设 0.7 |
| 想手动控制何时重开 | 开启压缩重开命令 `/resum` |
| 想看到摘要到底写了什么 | 打开 `enable_summary_logging` |

其余高级选项保持默认即可，99% 的场景不用动。

---

## 常见问题

**Q: 和 CCS 一起开会怎样？**

A: 两个插件都会覆写会话记忆，同时开会互相覆盖、摘要乱套。ADS 默认检测到 CCS 时自动禁用它。如果非要用两个——不建议。

**Q: 摘要会不会胡说八道？**

A: 摘要是用 LLM 生成的，质量取决于你选的摘要模型。建议用快速便宜但又兼顾智力的模型做摘要，或者在 prompt 里强调"只提取事实，不要编造"（但并非总是有用，图一乐，也期待大火的研究）。

**Q: 压缩重开后命中缓存会清空吗？**

A: 重开本身会改写记忆前缀，所以首轮只能命中 system+tools 等固定前缀，历史部分无法命中（这是任何重开方案都避免不了的）；之后只要摘要头不再变化、新消息只追加在尾部，后续轮次就能命中大部分历史前缀（实测可到 90%+）。若阈值设得过低导致频繁重开、或每轮都改写摘要头（后台摘要补写/合并替换），缓存会被反复打断——此时应调高 max_tokens / 调小 keep。

**Q: 为什么 token 估算和实际有差距？**

A: ADS 按 `字符数 / chars_per_token` 估算，只统计会话记忆（不含 system prompt 与工具定义）。默认 2.0 表示约 2 字符/token；中文为主建议调低（1.2–1.5），英文/代码（含 reasoning）为主建议调高（2.5–3.5），不同模型分词器差异较大，请按实际 input_tokens 校准。

---

<details>
<summary><strong>更新日志 Changelog</strong></summary>

### 2.1.8

- **并发/竞态修复（2.1.7 之后审计发现）**：
  - **预热任务谱系校验**：`_continuous_compress_run` 记录 `_reset_gen`，重开/清空后旧任务的 LLM 结果直接丢弃，不再回写过期 `_preheat_pending`（修复「旧预热任务 → 后台合并 → 旧摘要覆盖新摘要」的谱系分叉）；
  - **收割超时不再摘除运行中任务**，`_continuous_compress_run` / `_schedule_async_summary` 的 finally 改为按身份清理（不再误删后继任务、不重复调度同一 sid 的预热 LLM）；
  - **async 摘要合并不再持有 per-sid 锁**：LLM 合并移出锁外，锁内只做读头校验 + 写回；并发重开/请求不再被 120s 合并超时阻塞；
  - **后台替换校验头部**：`_pending_replace` 记录替换前头部（旧 `final`），头部被 async 摘要/KSM/reboot 更新过则放弃替换，不再用旧 base 合并出的版本覆盖新摘要；
  - **3.0 读-改-写原子化**：`_apply_summary_safe` 在框架 `_write_lock` 内完成「读→头部校验→写」（框架内部接口可用时），消除 `update_memory` 追加回合落在读/写之间被旧快照覆盖的丢轮窗口；不可用时回退原路径；
  - **摘要未变化不写盘**、**无 dropped 轮次跳过空转重开**（避免每轮无意义改写记忆破坏前缀缓存，调用方标记 still_over 驱动 keep 降级）；
  - **write_through=False 自删除事件**按删除前记忆指纹识别并忽略，不再把本次重开刚写的累计摘要/后台任务清掉；
  - **清空/删除会话**时同步清理 `_dynamic_keep_turns` / `_token_still_over` / `_last_reset_time` / `last_check`（防旧降级状态污染同一 sid 的新会话）。
- **配置/文档**：`chars_per_token` 下限 1 → 0.5（中文 0.9 字符/token 场景可配）；`summarize_mode` 提示词与 2.1.x 实际行为（append 策略未就绪先带旧摘要重开、后台补写）对齐；`rounds`/`either` 模式下 keep 同时钳制到 `rounds_limit - 1`（修复 rounds 触发时 keep 覆盖全部轮次导致空转）。
- **自查补充修复（2.1.8 复审）**：`tokens` 模式 `rounds==1` 时不再每个检查间隔空转打日志（`still_over` 正确置位，两三轮内收敛到 keep=1 并停）；空转判定前移到取消后台任务/递增谱系之前（不再让在飞摘要任务被无谓作废）；`/resum` 遇到「摘要头 + ≤keep 轮」返回「没有可压缩的历史」而不是「失败：内部错误」；手动 `/resum` 不再套 rounds 触发上限（尊重 `keep_recent_turns`）；`_forget_session` 一并清理 `_own_deletes`。
- **健壮性收尾**：显式 null 的布尔配置项回落默认（不再静默关掉 cumulative/preprocess/preheat/replace）；`_own_deletes` 校验时间戳类型；摘要 store 同秒更新刷新插入顺序；`_own_deletes` 改为 per-sid 列表（保留 60s 内多次自删指纹，连续极速重开不误吞）；摘要 store 超 500 条按更新时间裁剪；`_preheat_pending` 超 256 条清理无在飞任务的旧条目；section 显式 `null` 回退默认/旧值不崩。
- **旧配置一次性迁移**：`initialize()` 若发现 1.x 顶层扁平键，会迁入 section 并回写配置文件（旧键移除），且只覆盖仍为框架默认值的 section 字段——用户已在 section 自定义的非默认值优先保留；`_pick` 遇旧键为 null 回落 section；后台合并/自压缩任务结束按身份摘除、谱系清理只保留仍活跃任务/pending 条目。
- **市场兼容与健壮性（2.1.8 二轮）**：`handle_ccs_conflict` 补充扫描 `plugins` 目录 `manifest.json`——3.x 按目录顺序逐个加载，若 CCS 排在本插件之后，`has_plugin` 为 False 会漏判互斥；现在任意加载顺序都会提前 `set_plugin_enabled(False)`（实测 ADS→CCS / CCS→ADS 均只剩一个生效）。`_forget_session` 谱系改为递增（防止清空时在飞旧任务 gen=0 又匹配上重置后的 0），并清理空闲 per-sid 锁与过期 `_own_deletes` 记录。
- **兼容性收尾（三轮）**：1.x 旧扁平配置（顶层 `max_tokens` 等）在框架预填 section 默认值后仍优先采用旧值（`_pick` 跨版本取值）；`_host_window()` 对 3.5.x property 抛错做兜底；`_forget_session` 谱系字典超过 1024 条时清理无在飞任务/未持锁的旧条目。
- **测试**：集成测试 67 → 101 checks（新增 S21–S38 覆盖竞态/阻塞/自删/空转/rounds 钳制/收敛/命令文案/旧配置迁移/容量裁剪/同秒排序场景）；测试桩兼容 KiraAI 3.5.x（`SessionManager` 移除 `initialize()`）与 2.34.8。另通过三插件联合 E2E 与插件市场兼容测试（CCS/history/ADS 互斥、KSM/sustained-chat 重放、alife_memory_z/worldbook/payload-defense/midflight/kiraos/output_word_replacer 共存回合）。

### 2.1.7

- **token 计数补齐（口径不变：仍只数会话记忆，不含 system / 工具定义）**：补上 assistant 的 `tool_calls.function.arguments`、`reasoning_content`，list content 只取 `text` 部分（不再 `str(list)`），每条消息 +4 消息框架开销。实测：一条 4126 字符的 `write_file` 旧算法报 523，新算法 ≥2000；纯中文按默认 2.0 字符/token 仍会低估，中文为主建议 1.2–1.5。
- **框架原生窗口裁剪不再无声丢失**：订阅 `session_memory_updated`，把 `discarded_memory` 只**缓冲**（不调 LLM、不写记忆、不改触发）；重开时并入摘要输入。ADS 的融合布局把摘要和最旧一轮放在同一 chunk，缓冲时会剥掉摘要消息、保留整轮。
- **预热整合**：预热把缓冲一起压缩（`buf_count` 记录覆盖位置），重开收割时只补预热带走之后的新增部分；`buf_count == len(buf)` 时收割为零同步/零异步调用。重开后 `buf_count` 归零，新的裁剪不会被跳过。
- **rounds / keep 钳制修正**：`trigger_rounds > 框架窗口` 按窗口钳制（不再永不触发）；`_clamped_keep` 改用真实窗口（不再用 `trigger_rounds`），避免重开后头部摘要被下一次 append 截掉。
- **3.0 写回竞态修复**：后台摘要写回前等框架 `_write_lock` 释放 + 头部摘要校验 + 重开谱系 `gen` 校验；实测"重开 + 立即 append"3/3 丢轮的场景现在 3 chunks 完整保留。
- **多步回合去重**：`post_reply_continuous_compress` 按 `event_id` 每回合只做一次 DB 读取 + 汇总。
- **诊断提示**：框架已裁旧轮次但 token 未到阈值时，每会话提示一次（调低 `max_tokens` / 调大 `max_memory_length` / 改用 `either`）。
- 集成测试 54 → **67 checks**（双世代 3.5.2 / 2.34.8 全通过）。

### 2.1.6

- 兼容 KiraAI 3.0 GA 弃用面：`ctx.message_processor.send_message_chain` → `ctx.send_message_chain`（两代等价）。测试桩补 ctx 级发送委托；2.x/3.0 GA 54 检查通过。

### 2.1.5

- **适配 3.0 rc.1 会话接口全异步化 + SQLite 持久化**：rc.1 移除 `fetch_memory`/`read_memory`/`write_memory`/`get_session_info`/`get_memory_count`，`delete_session` 等转异步——旧链路会让 `initialize()` 的必需方法检查判缺 ⇒ **插件自我禁用（优雅但功能全失）**。现新增双世代会话层（`_sm_read_flat`/`_sm_read_chunks`/`_sm_write_chunks`/`_sm_count`，`hasattr` + `isawaitable` 探测）；`initialize` 的必需方法检查改为**世代形态识别**（两代特征集满足其一即加载），不再因缺旧名自残
- **3.0 写回语义精确对齐**：走 `update_session(sid, content=...)`（upsert；**整体替换 content，标题/描述/能力设置全部保留**）——与「写穿式重开」语义一一对应；delete+重建路径同样双世代（3.0 删除后 `update_session` upsert 自建）
- 覆盖 11 处调用点：连续压缩、手动重开、异步摘要补写、后台合并写回、轮数/字数双触发
- 版本 2.1.4 → 2.1.5

### 2.1.4

- **修复「预热→收割」时序敏感失配**：旧实现要求预压缩缓存与重开状态**完全一致**才肯收割；只要预压缩读取的是回写前的旧状态（回合尾部存在其它异步处理、多步回合、任务交错等常见时序），比对即失败——预热成果被丢弃、重开回退到现场全量补写。现改为**内容锚点对齐**：覆盖谱系一致即可直接收割已就绪摘要（重开零同步 LLM 调用），锚点之后的新增部分才交给后台补写（实测 25 回合流水线：旧版 4 次重开全部回退、每次全量重算 ≈2.3k 字符；新版 4 次全部收割、每次仅补 ≈1k 字符）
- **修复「窗口滑动时增量退化为全量」**：框架原生窗口满载后，每次追加都会从头丢弃旧轮次，旧的“按长度判断增量”失效——每轮全量重压缩整段历史。现按锚点定位真正的新增消息再生成 delta（滑窗场景实测：单轮输入 2666 字符 → 812+285 字符）
- **累计摘要保活**：记忆头部摘要被框架原生截断后，不再丢弃累计存储；并在请求中临时补回摘要头（**不写记忆**），下次重开随合并结果写回——长期累积链不再断裂
- **keep 钳制无条件生效**：`tokens` 触发模式下同样保证「保留轮数 < 框架窗口」，避免重开后第一次追加就把融合头部摘要截掉
- **空会话 `/resum`**：无可压缩历史时给出明确提示（新增文案项 `reset_empty_message`），不再误报成功
- **清空 / 删除会话的精确清理**：监听框架 `session_memory_written` / `session_deleted` 事件，会话被清空或删除时同步丢弃累计摘要与暂存，防止旧摘要污染新会话
- **稳健性**：不再吞掉 `CancelledError`；重开时取消旧后台合并任务；后台合并结果仅在谱系一致时排队替换记忆；命令反馈的保留轮数与实际一致
- **规范对齐**：manifest 增加 `core_version`（`>=2.33`）/ `tags` / `locales`；schema 两处已废弃的 `enum` 改为 `string` + `options`；默认提示词与成功文案和配置默认值统一
- 仓库新增 `tests/` 集成测试（真实框架加载 + 场景回归，详见 tests/README.md）
- **摘要预处理并发化（可选优化）**：超长工具结果/图片描述从串行改为有界并发（同进程全局上限 3），预热与 async 补写的摘要就绪更快；单项失败仍回落原文、调用次数与费用不变

### 2.1.3

- **插件图标**：新增 `icon.png`（256×256），并在 `manifest.icon` 里登记，插件列表里不再是默认占位图
- README 补齐 2.1.2 的更新日志

### 2.1.2

- **适配 KiraAI v2.34.2**：框架移除了 `SessionManager.max_memory_length` 实例属性（改为按 `memory_overflow_discard_count` 成批丢弃）。本插件 `_rounds_limit()` 原先读该属性，属性消失后会**静默回落到硬编码 10** —— `rounds` / `either` 模式下若把轮数填 `0`（对齐框架窗口），触发轮数会从真实窗口（例如 50）变成 10，压缩重开会明显提前。现在新增 `_host_window()`：**老属性 → `kira_config` 配置 → 框架取值方法**，逐级兜底，新旧框架都对
- 顺带确认：`fetch_memory` / `write_memory` / `delete_session` / `get_session_info` 等接口在 v2.34.2 均未变动，写穿式覆写路径不受新截断逻辑影响

### 2.1.1

- **兼容框架动态提示词重定位**：适配 KiraAI 新版 `dynamic_prompt_position` 机制（框架默认自行把 sessions/chat_env/time 挪到当前 user 消息并外包 `<system_reminder>`）。新框架默认配置下 ADS 自动让位；旧框架或该开关关闭时，ADS 复刻框架同款方式兑底挪动 time（原对象 + `persist=False` + reminder 包裹）
- **修复时间格式化 bug**：原先挪动 time 时新建 Prompt 丢失 kwargs，模型实际看到的是字面量 `{time_str}`；现在移动原 Prompt 对象，时间正常格式化
- `move_time_to_tail` 语义升级为「保证 time 以框架同款方式离开 system prompt」，默认开启不变；与 KSM 同装时幂等（先跑者生效）

### 2.1.0

- **写穿式覆写**：默认 `write_through=true`，直接覆写会话记忆保留标题/描述元信息，告别"未命名会话"
- **累积摘要系统**：旧摘要 + 新增量合并，非层层有损叠加；超长自动 self-compress 兜底
- **预热压缩**：阈值 70% 时后台预生成摘要，触发时收割即用，sync 模式下几乎零阻塞
- **时间队尾化**：将 time 段移到 user prompt 队尾，system+记忆前缀跨分钟稳定，前缀缓存完整命中
- **持续后台合并**：三种策略（`append_then_merge` / `immediate` / `append_only`），并发可控
- **CCS 互斥机制**：`disable_ccs` / `disable_self` / `ignore` 三种冲突策略，默认自动禁用 CCS
- **摘要预处理**：JSON 感知压缩过长 tool 结果 + 图片描述预处理
- **轮数检测模式**：新增 `trigger_mode=rounds` / `either`，对接框架 `max_memory_length` 窗口
- **动态降级增强**：连续超限时 `keep_turns` 自动减半，rounds 模式下钳制为 `rounds_limit - 1`

### 2.0.0

- 重构核心架构：写穿式重开、累积摘要存储、后台压缩管道
- 新增 `preprocessor.py` 摘要预处理模块
- 新增 `compat.py` CCS 互斥处理模块
- 从 KSM 拆分独立摘要模块 `summarizer.py`

### 1.3.2

- **重开前自动摘要**：sync 阻塞生成 + async 后台补写两种模式，用 LLM 压缩被删历史后注入新会话首条记忆（`[前情摘要|系统注入]`），重开后 bot 仍能衔接上文  
- **连续降级摘要复用**：窗口内连续超限时读取上次已写入的摘要复用，避免重复调 LLM  
- **摘要详细日志**：`enable_summary_logging` 开关，输出触发条件、复用判断、完整摘要文本等调试信息  
- **连续超限动态降级**：短时间（检查间隔的一半内）连续超限时保留轮数自动减半（最少 1 轮），防止频繁超限后对话截得过碎  
- **压缩重开命令 `/resum`**：整句匹配、权限控制 + 白名单、自定义占位文案（`{keep}` `{summary}` `{error}`）；命令不进入 LLM 上下文  
- **配置分组**：新增「重开前自动摘要」和「压缩重开命令」两个配置区（摘要模式、模型、超时、输入/输出上限、提示词、详细日志开关、命令关键词、权限、自定义文案）  
- 重构 hard reset 核心逻辑，统一 `_do_reset_with_summary()` 入口，供自动检测和手动命令共同调用  
- 新增 `summarizer.py` 模块，与 KSM 插件的摘要模块保持同构（独立副本）

### 1.2.0

- 基础自动删除 / 重开功能稳定化  
- token 估算与阈值检测、保留轮数配置  
- 连续超限降级逻辑

### 1.0.0

- 首次发布：监控会话新增 token 超限后自动删除会话、保留最近 N 轮消息

</details>

---

## 许可

AGPL v3.0 — 与 KiraAI 和 CCS 保持一致的许可证，致敬开源精神。

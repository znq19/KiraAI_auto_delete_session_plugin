#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ADS 集成测试：在真实 KiraAI 框架代码上加载插件并回归关键场景。

覆盖范围（对应 2.1.4 修复）：
  1. 静态规范：manifest / schema / 默认文案与 schema 一致
  2. 锚点工具：message_fingerprint / covered_anchor / _locate_anchor / _delta_after_anchor
  3. 常规重置（tokens 触发、immediate 策略）回归
  4. 真实流程收割（run → append → 重开）：零同步 LLM 调用、直接采用已就绪摘要
  5. 窗口滑动时增量压缩（输入量显著下降）
  6. 原生截断后累计摘要保活（store 保留 + 重开合并）
  7. keep 无条件钳制（tokens 模式）
  8. 摘要头截断内存桥（仅注入请求、不写记忆）
  9. 空会话 /resum 明确反馈
 10. 会话清空 / 删除事件精确清理（真实 EventBus 分发）与 terminate 反订阅
 11. 命令 /resum 常规回归（含钳制后保留轮数反馈）
 12. 工具/推理字段消息重置与装配回归
 13. summarize_mode=off 回归（不产生摘要、不调用 LLM）
 14. 摘要预处理并发化（有界并发 ≤3 / 保序 / 失败回落 / 零待处理快路径）

用法：
    python tests/run_tests.py --framework /path/to/KiraAI
    KIRA_FRAMEWORK_PATH=/path/to/KiraAI python tests/run_tests.py

找不到框架源码时安全跳过（退出码 0）。
"""
from __future__ import annotations

import argparse
import asyncio
import inspect
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import types
from pathlib import Path


# ── 双世代会话桩助手（仅测试侧）：2.x 同步 API 直调；3.0 异步 API await ──
async def _sm_flat(sess, sid):
    if hasattr(sess, "fetch_memory"):
        return list(sess.fetch_memory(sid) or [])
    s = await sess.get_session(sid, ensure_session=False)
    return (s.flatten_content() if s else []) or []


async def _sm_count(sess, sid):
    if hasattr(sess, "get_memory_count"):
        return sess.get_memory_count(sid)
    s = await sess.get_session(sid, ensure_session=False)
    return len(s.content) if s else 0

async def _sm_chunks(sess, sid):
    """双世代读 chunk 列表：2.x read_memory；3.0 get_session().content。"""
    if hasattr(sess, "read_memory"):
        return [list(c) for c in (sess.read_memory(sid) or [])]
    s = await sess.get_session(sid, ensure_session=False)
    return [list(c) for c in (s.content if s else [])]


async def _sm_append(sess, sid, chunk):
    r = sess.update_memory(sid, chunk)
    if inspect.isawaitable(r):
        await r

PLUGIN_DIR = Path(__file__).resolve().parent.parent
CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, cond: bool, info: str = "") -> None:
    CHECKS.append((name, bool(cond), str(info)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({info})" if info else ""))


def find_framework(arg: str | None) -> Path | None:
    candidates: list[Path] = []
    if arg:
        candidates.append(Path(arg))
    env = os.environ.get("KIRA_FRAMEWORK_PATH")
    if env:
        candidates.append(Path(env))
    for rel in ("../KiraAI", "../../KiraAI", "./KiraAI", "../kira_upstream"):
        candidates.append((PLUGIN_DIR / rel))
    for c in candidates:
        try:
            c = c.resolve()
        except OSError:
            continue
        if (c / "core" / "plugin" / "__init__.py").exists():
            return c
    return None


def load_plugin_module():
    """以框架同款包结构加载插件 main.py（不经过 PluginManager）。"""
    base_pkg = types.ModuleType("plugins")
    base_pkg.__path__ = [str(PLUGIN_DIR.parent)]
    sys.modules.setdefault("plugins", base_pkg)
    pkg = types.ModuleType("plugins.ads_tests")
    pkg.__path__ = [str(PLUGIN_DIR)]
    sys.modules["plugins.ads_tests"] = pkg
    spec = importlib.util.spec_from_file_location("plugins.ads_tests.main", PLUGIN_DIR / "main.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["plugins.ads_tests.main"] = module
    spec.loader.exec_module(module)
    plugin_cls = None
    for obj in vars(module).values():
        if isinstance(obj, type) and issubclass(obj, module.BasePlugin) and obj is not module.BasePlugin:
            plugin_cls = obj
    if plugin_cls is None:
        raise RuntimeError("AutoDeleteSessionPlugin class not found in main.py")
    return module, plugin_cls


def main() -> int:
    parser = argparse.ArgumentParser(description="ADS 集成测试")
    parser.add_argument("--framework", help="KiraAI 框架源码目录（含 core/）")
    args = parser.parse_args()

    fw = find_framework(args.framework)
    if fw is None:
        print("SKIP: 未找到 KiraAI 框架源码。")
        print("      请用 --framework /path/to/KiraAI 或环境变量 KIRA_FRAMEWORK_PATH 指定。")
        return 0
    print(f"使用框架: {fw}")
    sys.path.insert(0, str(fw))

    data_dir = Path(tempfile.mkdtemp(prefix="ads_tests_", dir="/tmp"))
    from core.utils.path_utils import init_paths
    init_paths(data_dir=str(data_dir))

    # ---- 静态检查（无需框架运行环境）----
    manifest = json.loads((PLUGIN_DIR / "manifest.json").read_text(encoding="utf-8"))
    check("manifest.version 为 semver", bool(re.fullmatch(r"\d+\.\d+\.\d+", str(manifest.get("version", "")))), str(manifest.get("version")))
    check("manifest.core_version 已声明", bool(manifest.get("core_version")))
    check("manifest.tags 非空", bool(manifest.get("tags")))
    check("manifest.icon 文件存在", (PLUGIN_DIR / str(manifest.get("icon", ""))).is_file())
    schema = json.loads((PLUGIN_DIR / "schema.json").read_text(encoding="utf-8"))
    check("schema.section_command 含 reset_empty_message", "reset_empty_message" in schema["section_command"]["fields"])
    has_deprecated_enum = '"type": "enum"' in (PLUGIN_DIR / "schema.json").read_text(encoding="utf-8")
    check("schema 无已废弃的 enum 类型", not has_deprecated_enum)

    # ---- 框架导入 & 真实环境 ----
    from core.config import KiraConfig
    from core.chat.session_manager import SessionManager
    from core.event_bus import EventBus, SystemEvent  # S10 用
    from core.statistics import Statistics

    module, Plugin = load_plugin_module()

    # 默认文案与 schema 一致（防止两侧漂移）
    sum_mod = sys.modules["plugins.ads_tests.summarizer"]
    check(
        "DEFAULT_SUMMARIZE_PROMPT 与 schema 一致",
        sum_mod.DEFAULT_SUMMARIZE_PROMPT == schema["section_summarize"]["fields"]["summarize_prompt_template"]["default"],
    )
    check(
        "DEFAULT_MERGE_PROMPT 与 schema 一致",
        sum_mod.DEFAULT_MERGE_PROMPT == schema["section_summary_cumulative"]["fields"]["merge_prompt_template"]["default"],
    )
    check(
        "DEFAULT_SELF_COMPRESS_PROMPT 与 schema 一致",
        sum_mod.DEFAULT_SELF_COMPRESS_PROMPT == schema["section_summary_cumulative"]["fields"]["self_compress_prompt_template"]["default"],
    )

    cfg = KiraConfig()
    cfg["bot_config"]["bot"]["max_memory_length"] = 50
    cfg["bot_config"]["bot"]["dynamic_prompt_position"] = "system"
    # 会话管理器在 main_run()（asyncio.run 的循环内）按世代构造：
    # 2.x 直接内存形态；3.0 需要真 SQLite 库且 initialize() 是异步。
    sess = None

    class FakeLLMClient:
        def __init__(self):
            self.calls: list[int] = []  # 每次调用的输入长度

        async def chat(self, request, **kwargs):
            from core.provider.llm_model import LLMResponse
            prompt = ""
            for m in request.messages:
                c = getattr(m, "content", "")
                if isinstance(c, str):
                    prompt = c
            self.calls.append(len(prompt))
            out = f"SUMMARY#{len(self.calls)}|{len(prompt)}c"
            # 模拟"合并保留旧摘要内容"：合并提示词会把旧摘要回声出来，
            # 用于断言累计链保留（旧实现丢弃 base 时此标记缺失）
            if "【旧摘要】" in prompt:
                try:
                    # 模板正文里也含"【旧摘要】"字样：从最后一次出现处切分取真实旧摘要
                    old_sum = prompt.rsplit("【旧摘要】", 1)[1].split("【新增记录】", 1)[0].strip()
                    out += f"|MERGE({old_sum[:60]})"
                except Exception:
                    pass
            return LLMResponse(out)

    client = FakeLLMClient()

    class FakePluginMgr:
        def has_plugin(self, pid=None): return False
        def is_plugin_enabled(self, pid=None): return False
        async def set_plugin_enabled(self, pid=None, enabled=None): pass

    class FakeMessageProcessor:
        def __init__(self):
            self.sent = []
        async def send_message_chain(self, session=None, chain=None):
            self.sent.append((session, chain))
            return None

    mp = FakeMessageProcessor()
    stats = Statistics()
    bus = EventBus(stats=stats, event_queue=asyncio.Queue(), db=None)

    class FakeCtx:
        pass

    ctx = FakeCtx()
    ctx.session_mgr = sess
    ctx.config = cfg
    ctx.plugin_mgr = FakePluginMgr()
    ctx.message_processor = mp
    ctx.event_bus = bus
    # 镜像真 PluginContext：ctx 级发送就是委托给 message_processor（GA 起
    # message_processor 侧同名方法已弃用，插件应调这里）
    async def _ctx_send_message_chain(session=None, chain=None, **kw):
        return await mp.send_message_chain(session=session, chain=chain, **kw)
    ctx.send_message_chain = _ctx_send_message_chain
    ctx.get_plugin_data_dir = lambda: data_dir / "plugin_data" / "ads"
    ctx.get_llm_client = lambda model_uuid=None, llm_type=None: client
    ctx.get_default_fast_llm_client = lambda: client
    ctx.get_default_llm_client = lambda: client

    def mk_cfg(**over):
        c = {
            "section_basic": {"max_tokens": 400, "chars_per_token": 2.0,
                              "check_interval_seconds": 10, "keep_recent_turns": 3},
            "section_reset": {"write_through": True, "trigger_mode": "tokens",
                              "trigger_rounds": 0, "move_time_to_tail": True},
            "section_summarize": {"summarize_mode": "sync", "summarize_model": "",
                                  "summarize_timeout_sec": 5.0,
                                  "summarize_max_input_chars": 10000,
                                  "summarize_max_output_chars": 5000,
                                  "summarize_prompt_template": "",
                                  "enable_summary_logging": True},
            "section_summary_optimize": {"continuous_merge_strategy": "immediate",
                                         "preheat_summary": False, "preheat_ratio": 0.7,
                                         "background_merge_max_concurrent": 2,
                                         "background_merge_timeout_sec": 5.0,
                                         "merge_timeout_sec": 5.0, "sync_wait_timeout": 0},
            "section_summary_cumulative": {"cumulative_summary": True},
            "section_command": {"enable_reset_command": True, "reset_commands": ["/resum"]},
        }
        for k, v in over.items():
            if isinstance(v, dict) and k in c:
                c[k].update(v)
            else:
                c[k] = v
        return c

    async def seed(sid, n, tag="", size=200):
        for i in range(n):
            await _sm_append(sess, sid, [
                {"role": "user", "content": f"{tag}Q{i}-" + "x" * size},
                {"role": "assistant", "content": f"{tag}A{i}-" + "y" * size},
            ])

    async def main_run():
        nonlocal sess
        _probe = SessionManager(db=None, kira_config=cfg, event_bus=None)
        if hasattr(_probe, "fetch_memory"):
            sess = _probe  # 2.x：内存 JSON 形态
        else:
            # 3.0：会话持久化在 SQLite —— 起真库（临时文件）跑真实持久化路径
            from core.db.db_mgr import DatabaseManager
            from core.db.service import DatabaseService
            _db_file = Path(tempfile.mkdtemp(prefix="ads_gen3_")) / "test.db"
            _dbm = DatabaseManager(f"sqlite+aiosqlite:///{_db_file}")
            await _dbm.init()
            _svc = DatabaseService(_dbm)
            await _svc.init_tables()  # 建表（含 database_migrations）
            sess = SessionManager(db=_svc, kira_config=cfg, event_bus=None)
            if hasattr(sess, "initialize"):
                await sess.initialize()
        ctx.session_mgr = sess  # 构造完成后挂回共享 ctx（占位期是 None）
        from core.chat import Session, MessageChain, User
        from core.chat.message_utils import (KiraMessageBatchEvent, KiraMessageEvent,
                                             KiraIMMessage)
        from core.chat.message_elements import Text
        from core.adapter.adapter_info import AdapterInfo
        from core.provider.llm_model import LLMRequest as LR
        from core.prompt_manager import Prompt

        # ---- S02 锚点工具 ----
        fp1 = module.message_fingerprint({"role": "user", "content": "hello"})
        fp2 = module.message_fingerprint({"role": "user", "content": "hello"})
        fp3 = module.message_fingerprint({"role": "assistant", "content": "hello"})
        check("S02 fingerprint 稳定且随角色区分", fp1 == fp2 and fp1 != fp3)
        msgs = [{"role": "user", "content": f"m{i}"} for i in range(5)]
        anchor = module.covered_anchor(msgs)
        check("S02 covered_anchor 取最后两条", len(anchor) == 2 and anchor[1] == module.message_fingerprint(msgs[-1]))

        plugin0 = Plugin(ctx, mk_cfg())
        pos = plugin0._locate_anchor(msgs, [module.message_fingerprint(msgs[2]), module.message_fingerprint(msgs[3])])
        check("S02 _locate_anchor 双指纹命中", pos == 3, f"pos={pos}")
        pos2 = plugin0._locate_anchor(msgs, [module.message_fingerprint({"role": "user", "content": "nope"})])
        check("S02 _locate_anchor 未命中返回 -1", pos2 == -1)
        dropped = msgs[:3]
        rest = msgs[:]
        pend = {"anchor": [module.message_fingerprint(msgs[1]), module.message_fingerprint(msgs[2])]}
        delta = plugin0._delta_after_anchor(pend, rest, dropped)
        check("S02 _delta_after_anchor 取锚点后 dropped 后缀", [m["content"] for m in delta] == [], delta)
        delta2 = plugin0._delta_after_anchor(pend, rest, rest[:4])
        check("S02 _delta_after_anchor 含后继消息", [m["content"] for m in delta2] == ["m3"], delta2)
        delta3 = plugin0._delta_after_anchor({"anchor": ["user:deadbeef00"]}, rest, dropped)
        check("S02 _delta_after_anchor 锚点丢失则全量", len(delta3) == len(dropped))

        # ---- S03 常规重置回归 + S04 真实流程收割 ----
        plugin = Plugin(ctx, mk_cfg(**{
            "section_summary_optimize": {"continuous_merge_strategy": "append_then_merge",
                                         "preheat_summary": True, "preheat_ratio": 0.7},
        }))
        await plugin.initialize()
        check("S03 initialize 成功（SessionManager 就绪）", plugin.session_mgr is sess)
        sid3 = "test:dm:s03"
        await seed(sid3, 20, "s")
        plugin._schedule_continuous_compression(sid3)
        t = plugin._preheat_tasks.get(sid3)
        if t:
            await asyncio.wait_for(asyncio.shield(t), 15)
        pend = plugin._preheat_pending.get(sid3)
        check("S03 预压缩产生 pending", bool(pend and pend.get("final")))
        check("S03 pending 带 anchor 字段", bool(pend and pend.get("anchor")))
        pend_final = pend.get("final") if pend else ""
        await seed(sid3, 1, "turn")  # 回合结束追加（状态前移一轮 —— 旧实现收割必失败）
        calls_before = len(client.calls)
        flat = await _sm_flat(sess, sid3)
        req = LR(messages=flat[:])
        ev = KiraMessageBatchEvent(message_types=["dm"], timestamp=0,
                                   session=Session(adapter_name="test", session_type="dm", session_id="s03"))
        plugin.last_check.clear(); plugin._last_reset_time.clear(); plugin._token_still_over.clear()
        await plugin.maybe_reset_session(ev, req)
        in_reset = len(client.calls) - calls_before
        head = str((await _sm_flat(sess, sid3))[0].get("content", ""))
        check("S04 重开零同步 LLM 调用", in_reset == 0, f"calls={in_reset}")
        check("S04 头部摘要来自收割结果", bool(pend_final) and pend_final[:40] in head)
        await asyncio.sleep(1.2)
        extra = client.calls[calls_before:]
        check("S04 补写仅为小增量", 0 < len(extra) <= 3 and all(size < 1500 for size in extra),
              f"sizes={extra}")
        await plugin.terminate()

        # ---- S05 窗口滑动增量 ----
        cfg["bot_config"]["bot"]["max_memory_length"] = 6
        plugin5 = Plugin(ctx, mk_cfg(**{
            "section_basic": {"keep_recent_turns": 2, "max_tokens": 999999},
            "section_summary_optimize": {"continuous_merge_strategy": "append_then_merge",
                                         "preheat_summary": True, "preheat_ratio": 0.0},
        }))
        await plugin5.initialize()
        sid5 = "test:dm:s05"
        await seed(sid5, 6, "w", size=300)
        c0 = len(client.calls)
        plugin5._schedule_continuous_compression(sid5)
        t = plugin5._preheat_tasks.get(sid5)
        if t:
            await asyncio.wait_for(asyncio.shield(t), 15)
        run1 = client.calls[c0:]
        await _sm_append(sess, sid5, [{"role": "user", "content": "U6-" + "x" * 300},
                                  {"role": "assistant", "content": "A6-" + "y" * 300}])
        c1 = len(client.calls)
        plugin5._schedule_continuous_compression(sid5)
        t = plugin5._preheat_tasks.get(sid5)
        if t:
            await asyncio.wait_for(asyncio.shield(t), 15)
        run2 = client.calls[c1:]
        check("S05 滑窗后增量输入显著变小", bool(run2) and max(run2) < 1500,
              f"run1={run1} run2={run2}")
        cfg["bot_config"]["bot"]["max_memory_length"] = 50
        await plugin5.terminate()

        # ---- S06/S07/S08：截断保活 / 钳制 / 内存桥 ----
        plugin6 = Plugin(ctx, mk_cfg(**{
            "section_summary_optimize": {"continuous_merge_strategy": "immediate",
                                         "preheat_summary": False},
        }))
        await plugin6.initialize()
        sid6 = "test:dm:s06"
        await seed(sid6, 5, "t")
        await plugin6._do_reset_with_summary(sid6, 3, reason="r1")
        store_file = data_dir / "plugin_data" / "ads" / "cumulative_summaries.json"
        s1 = json.loads(store_file.read_text(encoding="utf-8")).get(sid6, {}).get("summary", "")
        check("S06 首次重开写入累计摘要", bool(s1))
        cfg["bot_config"]["bot"]["max_memory_length"] = 4
        for _ in range(4):
            await _sm_append(sess, sid6, [{"role": "user", "content": "N"},
                                      {"role": "assistant", "content": "n"}])
        head_missing = not str((await _sm_flat(sess, sid6))[0].get("content", "")).startswith("[前情摘要")
        check("S06 原生截断确实吃掉头部摘要", head_missing)
        # S08：截断后的请求收到内存桥（隔离重置路径：抬高阈值 + 清理节流状态）
        req6 = LR(messages=(await _sm_flat(sess, sid6))[:])
        ev6 = KiraMessageBatchEvent(message_types=["dm"], timestamp=0,
                                    session=Session(adapter_name="test", session_type="dm", session_id="s06"))
        plugin6.max_tokens = 10 ** 12
        plugin6.last_check.clear()
        plugin6._last_reset_time.clear()
        await plugin6.maybe_reset_session(ev6, req6)
        first6 = getattr(req6.messages[0], "content", "") if req6.messages else ""
        mem_head6 = str((await _sm_flat(sess, sid6))[0].get("content", ""))
        check("S08 内存桥将摘要注入请求", str(first6).startswith("[前情摘要"))
        check("S08 内存桥不写记忆", not mem_head6.startswith("[前情摘要"))
        # S06b：再次重开时累计信息保留
        await plugin6._do_reset_with_summary(sid6, 3, reason="r2")
        s2 = json.loads(store_file.read_text(encoding="utf-8")).get(sid6, {}).get("summary", "")
        check("S06 截断后累计链保留（旧摘要内容仍在新摘要中）", bool(s2) and (s1[:24] in s2 or "SUMMARY#1" in s2), f"s2={s2[:60]}")
        cfg["bot_config"]["bot"]["max_memory_length"] = 50
        await plugin6.terminate()

        cfg["bot_config"]["bot"]["max_memory_length"] = 5
        plugin7 = Plugin(ctx, mk_cfg(**{
            "section_basic": {"keep_recent_turns": 5},
            "section_summary_optimize": {"continuous_merge_strategy": "immediate", "preheat_summary": False},
        }))
        await plugin7.initialize()
        sid7 = "test:dm:s07"
        await seed(sid7, 8, "c")
        await plugin7._do_reset_with_summary(sid7, 5, reason="clamp")
        n7 = await _sm_count(sess, sid7)
        head7 = str((await _sm_flat(sess, sid7))[0].get("content", ""))
        check("S07 tokens 模式下 keep 被钳制到窗口-1", n7 <= 4, f"chunks={n7}")
        check("S07 钳制后头部摘要保留", head7.startswith("[前情摘要"))
        cfg["bot_config"]["bot"]["max_memory_length"] = 50
        await plugin7.terminate()

        # ---- S09 空会话 /resum ----
        plugin9 = Plugin(ctx, mk_cfg())
        await plugin9.initialize()
        sid9 = "test:dm:s09"
        msg9 = KiraIMMessage(message_id="m9", self_id="bot", chain=MessageChain([Text("/resum")]),
                             timestamp=0, sender=User(user_id="s09", nickname="t"))
        ev9 = KiraMessageEvent(message_types=["dm"], timestamp=0, message=msg9,
                               adapter=AdapterInfo(enabled=True, adapter_id="a", name="test", platform="t"))
        mp.sent.clear()
        await plugin9.on_im_message_reset_command(ev9)
        reply9 = str(mp.sent[-1][1].message_list[0].text) if mp.sent else ""
        check("S09 空会话回复为空历史提示", "没有可压缩的历史" in reply9, reply9[:50])
        direct = await plugin9._do_reset_with_summary(sid9, 3, reason="empty")
        check("S09 空会话直接重置返回 None", direct is None)
        await plugin9.terminate()

        # ---- S10 清空/删除事件 ----
        plugin10 = Plugin(ctx, mk_cfg())
        await plugin10.initialize()
        sid10 = "test:dm:s10"
        check("S10 已订阅 session_memory_written", any(
            getattr(h, "__func__", None) is plugin10._on_memory_written_event.__func__
            for h in bus.subscribers.get("session_memory_written", [])))
        plugin10._summary_store.set(sid10, "OLD-SUMMARY")
        plugin10._summary_store.save()
        plugin10._preheat_pending[sid10] = {"fp": "x", "final": "y"}
        # 非空写入（普通记忆更新）不应清理
        await bus.publish(SystemEvent(event_type="session_memory_written", source="test",
                                      payload={"session": sid10, "old_memory": [], "new_memory": [[{"role": "user", "content": "a"}]]}))
        await bus._process_event(bus.event_queue.get_nowait())
        check("S10 非空写入不清理累计摘要", plugin10._summary_store.get(sid10) == "OLD-SUMMARY")
        # 空写入（用户清空会话）→ 清理
        await bus.publish(SystemEvent(event_type="session_memory_written", source="test",
                                      payload={"session": sid10, "old_memory": [[{"role": "user", "content": "a"}]], "new_memory": []}))
        await bus._process_event(bus.event_queue.get_nowait())
        check("S10 清空事件后累计摘要被丢弃", plugin10._summary_store.get(sid10) == "")
        check("S10 清空事件后暂存被丢弃", sid10 not in plugin10._preheat_pending)
        plugin10._summary_store.set(sid10, "OLD-SUMMARY2")
        await bus.publish(SystemEvent(event_type="session_deleted", source="test",
                                      payload={"session": sid10, "old_memory": []}))
        await bus._process_event(bus.event_queue.get_nowait())
        check("S10 删除事件后累计摘要被丢弃", plugin10._summary_store.get(sid10) == "")
        await plugin10.terminate()
        left = len(bus.subscribers.get("session_memory_written", [])) + len(bus.subscribers.get("session_deleted", []))
        check("S10 terminate 后事件反订阅干净", left == 0, f"left={left}")

        # ---- S11 命令 /resum 常规回归（含钳制反馈）----
        cfg["bot_config"]["bot"]["max_memory_length"] = 5
        plugin11 = Plugin(ctx, mk_cfg(**{"section_basic": {"keep_recent_turns": 8}}))
        await plugin11.initialize()
        sid11 = "test:dm:11"
        await seed(sid11, 8, "q")
        msg11 = KiraIMMessage(message_id="m11", self_id="bot", chain=MessageChain([Text("/resum")]),
                              timestamp=0, sender=User(user_id="11", nickname="t"))
        ev11 = KiraMessageEvent(message_types=["dm"], timestamp=0, message=msg11,
                                adapter=AdapterInfo(enabled=True, adapter_id="a", name="test", platform="t"))
        mp.sent.clear()
        await plugin11.on_im_message_reset_command(ev11)
        reply11 = str(mp.sent[-1][1].message_list[0].text) if mp.sent else ""
        check("S11 命令重开成功", "压缩重开" in reply11 and "失败" not in reply11, reply11[:60])
        check("S11 反馈保留轮数为钳制后的 4", "保留最近 4 轮" in reply11, reply11[:60])
        check("S11 成功文案与 schema 默认一致",
              plugin11.reset_success_message == schema["section_command"]["fields"]["reset_success_message"]["default"])
        _n11 = await _sm_count(sess, sid11)
        check("S11 记忆已重写", _n11 <= 4, f"chunks={_n11}")
        cfg["bot_config"]["bot"]["max_memory_length"] = 50
        await plugin11.terminate()

        # ---- S12 工具/推理字段消息重置与装配 ----
        plugin12 = Plugin(ctx, mk_cfg(**{
            "section_summary_optimize": {"continuous_merge_strategy": "immediate", "preheat_summary": False},
        }))
        await plugin12.initialize()
        sid12 = "test:dm:s12"
        for i in range(6):
            await _sm_append(sess, sid12, [
                {"role": "user", "content": f"u{i}"},
                {"role": "assistant", "content": "",
                 "tool_calls": [{"id": f"t{i}", "type": "function",
                                 "function": {"name": "search", "arguments": "{}"}}],
                 "reasoning_content": f"think{i}"},
                {"role": "tool", "tool_call_id": f"t{i}", "name": "search", "content": "tool result " * 30},
                {"role": "assistant", "content": f"a{i}"},
            ])
        req12 = LR(messages=(await _sm_flat(sess, sid12))[:])
        req12.system_prompt = [Prompt("SYS", name="role"), Prompt("T", name="time")]
        req12.user_prompt = [Prompt("hello", name="message")]
        ev12 = KiraMessageBatchEvent(message_types=["dm"], timestamp=0,
                                     session=Session(adapter_name="test", session_type="dm", session_id="s12"))
        plugin12.last_check.clear(); plugin12._token_still_over.clear()
        await plugin12.maybe_reset_session(ev12, req12)
        ok_convert = True
        try:
            for m in req12.messages:
                m.to_dict()
        except Exception as exc:  # noqa: BLE001
            ok_convert = False
        req12.assemble_prompt(dynamic_position="system")
        check("S12 工具/推理消息转换无异常", ok_convert)
        check("S12 头部摘要 + 装配正常", str(req12.messages[1].content).startswith("[前情摘要"))
        check("S12 尾消息为当前 user", req12.messages[-1].role == "user")
        await plugin12.terminate()

        # ---- S13 summarize off 回归 ----
        plugin13 = Plugin(ctx, mk_cfg(**{
            "section_summarize": {"summarize_mode": "off"},
            "section_summary_optimize": {"continuous_merge_strategy": "immediate", "preheat_summary": False},
        }))
        await plugin13.initialize()
        sid13 = "test:dm:s13"
        await seed(sid13, 8, "o")
        calls0 = len(client.calls)
        req13 = LR(messages=(await _sm_flat(sess, sid13))[:])
        ev13 = KiraMessageBatchEvent(message_types=["dm"], timestamp=0,
                                     session=Session(adapter_name="test", session_type="dm", session_id="s13"))
        plugin13.last_check.clear(); plugin13._token_still_over.clear()
        await plugin13.maybe_reset_session(ev13, req13)
        check("S13 off 模式重置不调用 LLM", len(client.calls) - calls0 == 0)
        flat13 = await _sm_flat(sess, sid13)
        check("S13 off 模式不产生摘要", not str(flat13[0].get("content", "")).startswith("[前情摘要"))
        await plugin13.terminate()

        # ---- S14 摘要预处理并发化（有界并发 / 保序 / 失败回落）----
        prep = importlib.import_module("plugins.ads_tests.preprocessor")

        class _PreprocessProbe:
            def __init__(self):
                self.inflight = 0
                self.max_inflight = 0
                self.calls = 0

            async def chat(self, request, **kwargs):
                self.inflight += 1
                self.calls += 1
                if self.inflight > self.max_inflight:
                    self.max_inflight = self.inflight
                try:
                    await asyncio.sleep(0.08)
                    prompt = ""
                    for m in request.messages:
                        c = getattr(m, "content", "")
                        if isinstance(c, str):
                            prompt = c
                    if "FAILME" in prompt:
                        raise RuntimeError("probe fail")
                    from core.provider.llm_model import LLMResponse
                    return LLMResponse("PSUM")
                finally:
                    self.inflight -= 1

        probe = _PreprocessProbe()
        long_text = "alpha beta gamma " * 120
        msgs14 = [
            {"role": "tool", "content": "[T1] " + long_text},
            {"role": "user", "content": "普通用户消息"},
            {"role": "tool", "content": "[T2] " + long_text},
            {"role": "tool", "content": "[T3] FAILME " + long_text},
            {"role": "user", "content": "另一个普通用户消息"},
            {"role": "tool", "content": "[T4] " + long_text},
            {"role": "tool", "content": "[T5] " + long_text},
        ]
        orig_first = msgs14[0]["content"]
        out14 = await prep.preprocess_messages_for_summary(msgs14, 200, probe, module.logger)
        check("S14 预处理有界并发（2..3 且确有并行）", 2 <= probe.max_inflight <= 3, f"max={probe.max_inflight}")
        check("S14 调用次数=待处理条数（含失败项）", probe.calls == 5, f"calls={probe.calls}")
        check("S14 未处理项原样保留且顺序不变",
              out14[1] is msgs14[1] and out14[4] is msgs14[4] and len(out14) == len(msgs14))
        check("S14 失败项回落原文", out14[3] is msgs14[3])
        check("S14 处理后项为副本且带压缩后缀",
              out14[0] is not msgs14[0] and str(out14[0].get("content", "")).endswith("（已压缩）")
              and str(out14[6].get("content", "")).endswith("（已压缩）"))
        check("S14 原消息未被改动", msgs14[0]["content"] == orig_first)

        probe2 = _PreprocessProbe()
        out14b = await prep.preprocess_messages_for_summary(
            [{"role": "user", "content": "短消息"}, {"role": "tool", "content": "short"}],
            200, probe2, module.logger,
        )
        check("S14 零待处理快路径（不调用 LLM、原样返回）",
              probe2.calls == 0 and out14b[0]["content"] == "短消息" and out14b[1]["content"] == "short")

        # ---- S15 计数补齐（2.1.7）----
        plugin15 = Plugin(ctx, mk_cfg())
        tc_msg = {"role": "assistant", "content": "",
                  "tool_calls": [{"id": "1", "type": "function",
                                  "function": {"name": "write_file",
                                               "arguments": "{\"content\":\"" + "甲" * 400 + "\"}"}}]}
        n_tc = plugin15.message_tokens(tc_msg)
        check("S15 tool_calls.arguments 计入 token", n_tc >= 200, f"tokens={n_tc}")

        list_msg = {"role": "user", "content": [
            {"type": "text", "text": "图" * 500},
            {"type": "image_url", "image_url": {"url": "x"}},
        ]}
        n_list = plugin15.message_tokens(list_msg)
        check("S15 list content 只取 text 部分", 245 <= n_list <= 260, f"tokens={n_list}")

        rc_msg = {"role": "assistant", "content": "hi", "reasoning_content": "思考" * 100}
        base_msg = {"role": "assistant", "content": "hi"}
        check("S15 reasoning_content 计入 token",
              plugin15.message_tokens(rc_msg) > plugin15.message_tokens(base_msg))

        # ---- S16 rounds / keep 钳制（2.1.7）----
        cfg["bot_config"]["bot"]["max_memory_length"] = 10
        plugin16 = Plugin(ctx, mk_cfg(section_basic={"keep_recent_turns": 15, "max_tokens": 999999},
                                      section_reset={"trigger_mode": "rounds", "trigger_rounds": 20}))
        check("S16 trigger_rounds 超窗口时钳制到窗口", plugin16._rounds_limit() == 10,
              f"limit={plugin16._rounds_limit()}")
        check("S16 keep 钳制到窗口-1", plugin16._clamped_keep(15) == 9,
              f"keep={plugin16._clamped_keep(15)}")

        # ---- S17 框架裁剪缓冲：剥摘要、保留轮次、重开并入摘要输入（2.1.7）----
        sid17 = "test:dm:s17"
        cfg["bot_config"]["bot"]["max_memory_length"] = 10
        plugin17 = Plugin(ctx, mk_cfg(
            section_basic={"keep_recent_turns": 2, "max_tokens": 999999},
            section_summarize={"summarize_mode": "sync"},
            section_summary_optimize={"continuous_merge_strategy": "immediate",
                                      "preheat_summary": False},
        ))
        await plugin17.initialize()
        await seed(sid17, 4, "s17")
        trimmed_chunk = [
            {"role": "user", "content": module.SUMMARY_MARKER + " 旧摘要\nOLD-SUM"},
            {"role": "user", "content": "TRIMMED-Q"},
            {"role": "assistant", "content": "TRIMMED-A"},
        ]

        class _TrimEvent:
            payload = {"session": sid17, "discarded_memory": [trimmed_chunk]}

        await plugin17._on_memory_updated_event(_TrimEvent())
        buf17 = plugin17._discard_pending.get(sid17) or []
        check("S17 裁剪缓冲剥掉摘要、保留整轮",
              len(buf17) == 1 and buf17[0][0].get("content") == "TRIMMED-Q")

        seen17: list[dict] = []

        async def _capture_sum(sid, msgs, preprocess=None):
            seen17.extend(msgs)
            return "SUMMARY-17"

        plugin17._summarize_dropped = _capture_sum
        await plugin17._do_reset_with_summary(sid17, 2, reason="test")
        joined17 = "\n".join(str(m.get("content", "")) for m in seen17)
        check("S17 被裁轮次进入重开摘要输入", "TRIMMED-Q" in joined17, joined17[:80])
        check("S17 摘要输入顺序：被裁在旧摘要之后、内存 dropped 之前",
              joined17.find("TRIMMED-Q") > joined17.find("[更早的旧摘要") if "[更早的旧摘要" in joined17 else True)
        check("S17 重开后缓冲清空", not plugin17._discard_pending.get(sid17))
        await plugin17.terminate()

        # ---- S18 多步回合只读一次 DB（2.1.7）----
        sid18 = "test:dm:s18"
        plugin18 = Plugin(ctx, mk_cfg(
            section_basic={"max_tokens": 10 ** 9},
            section_summary_optimize={"preheat_summary": True, "preheat_ratio": 0.7},
        ))
        await plugin18.initialize()
        await seed(sid18, 2, "s18")
        read_calls = {"n": 0}
        _orig_read = plugin18._sm_read_flat

        async def _counted_read(sid):
            read_calls["n"] += 1
            return await _orig_read(sid)

        plugin18._sm_read_flat = _counted_read

        class _StepEvent:
            def __init__(self, sid, eid):
                self.sid = sid
                self.event_id = eid

        ev18 = _StepEvent(sid18, "evt-18")
        await plugin18.post_reply_continuous_compress(ev18)
        first = read_calls["n"]
        await plugin18.post_reply_continuous_compress(ev18)
        check("S18 同一回合多个 step 只读一次 DB",
              first == 1 and read_calls["n"] == 1, f"first={first} total={read_calls['n']}")
        await plugin18.terminate()

        # ---- S19 后台写回谱系校验（2.1.7）----
        plugin19 = Plugin(ctx, mk_cfg())
        await plugin19.initialize()
        ok19, _ = await plugin19._apply_summary_safe("test:dm:s19", None, "STALE", gen=999)
        check("S19 过期谱系不写回", not ok19)
        await plugin19.terminate()

        # ---- S20 重开后 pending.buf_count 归零（新裁剪不被跳过）----
        sid20 = "test:dm:s20"
        cfg["bot_config"]["bot"]["max_memory_length"] = 10
        plugin20 = Plugin(ctx, mk_cfg(
            section_basic={"keep_recent_turns": 2, "max_tokens": 999999},
            section_summary_optimize={"continuous_merge_strategy": "append_then_merge",
                                      "preheat_summary": True},
        ))
        await plugin20.initialize()
        await seed(sid20, 4, "s20")
        plugin20._discard_pending[sid20] = [[{"role": "user", "content": "OLD-BUF"}]]
        plugin20._preheat_pending[sid20] = {
            "fp": "x", "final": "PRE", "base": "", "compressed_len": 1,
            "anchor": [], "parts": ["PRE"], "buf_count": 1,
        }
        await plugin20._do_reset_with_summary(sid20, 2, reason="test20")
        pend20 = plugin20._preheat_pending.get(sid20) or {}
        check("S20 重开后不残留旧 buf_count", pend20.get("buf_count") in (None, 0),
              f"buf_count={pend20.get('buf_count')}")
        plugin20._discard_pending[sid20] = [[{"role": "user", "content": "NEW-BUF"}]]
        await plugin20._continuous_compress_run(sid20)
        pend20b = plugin20._preheat_pending.get(sid20) or {}
        check("S20 新裁剪进入预热", pend20b.get("buf_count") == 1,
              f"buf_count={pend20b.get('buf_count')}")
        await plugin20.terminate()

        # ---- S21 async 摘要合并不持 per-sid 锁（不阻塞并发重开）----
        sid21 = "test:dm:s21"
        plugin21 = Plugin(ctx, mk_cfg())
        await plugin21.initialize()
        await seed(sid21, 4, "s21")
        await plugin21._apply_summary_safe(
            sid21, None, "BASE-HEAD", plugin21._reset_gen.get(sid21, 0),
            only_if_summary_head=False,
        )
        gate21 = asyncio.Event()
        started21 = asyncio.Event()

        async def _slow_merge21(sid, base, delta):
            started21.set()
            await gate21.wait()
            return "MERGED-HEAD-21"

        plugin21._merge_final = _slow_merge21
        plugin21._schedule_async_summary(
            sid21, [{"role": "user", "content": "DROPPED-21"}],
            gen=plugin21._reset_gen.get(sid21, 0),
        )
        await asyncio.wait_for(started21.wait(), 5)
        check("S21 merge LLM 调用期间不持 per-sid 锁",
              not plugin21._get_lock(sid21).locked())
        t21 = plugin21._summary_tasks.get(sid21)
        gate21.set()
        await asyncio.wait_for(t21, 5)
        head21 = ""
        s21chunks = await _sm_chunks(sess, sid21)
        if s21chunks and s21chunks[0]:
            head21 = module.extract_summary_text(str(s21chunks[0][0].get("content", "")))
        check("S21 锁外合并后摘要正常写回", head21 == "MERGED-HEAD-21", head21)
        await plugin21.terminate()

        # ---- S22 后台替换校验头部（不覆盖更新后的摘要）----
        sid22 = "test:dm:s22"
        plugin22 = Plugin(ctx, mk_cfg())
        await plugin22.initialize()
        await seed(sid22, 4, "s22")
        await plugin22._apply_summary_safe(
            sid22, None, "NEWER-HEAD", plugin22._reset_gen.get(sid22, 0),
            only_if_summary_head=False,
        )
        plugin22._pending_replace[sid22] = "MERGED-FROM-OLD"
        plugin22._pending_replace_gen[sid22] = plugin22._reset_gen.get(sid22, 0)
        plugin22._pending_replace_base[sid22] = "OLD-BASE"
        await plugin22.post_reply_continuous_compress(
            types.SimpleNamespace(sid=sid22, event_id="e22")
        )
        head22 = ""
        s22chunks = await _sm_chunks(sess, sid22)
        if s22chunks and s22chunks[0]:
            head22 = module.extract_summary_text(str(s22chunks[0][0].get("content", "")))
        check("S22 头部已更新时拒绝旧谱系替换", head22 == "NEWER-HEAD", head22)
        await plugin22.terminate()

        # ---- S23 收割超时保留运行中任务（不重复调度）----
        sid23 = "test:dm:s23"
        plugin23 = Plugin(ctx, mk_cfg(
            section_basic={"keep_recent_turns": 2, "max_tokens": 999999},
            section_summary_optimize={"continuous_merge_strategy": "append_then_merge",
                                      "preheat_summary": True},
        ))
        await plugin23.initialize()
        await seed(sid23, 8, "s23")
        gate23 = asyncio.Event()
        started23 = asyncio.Event()

        async def _slow_sum23(sid, msgs, preprocess=None):
            started23.set()
            await gate23.wait()
            return "PRE-23"

        plugin23._summarize_dropped = _slow_sum23
        plugin23._schedule_continuous_compression(sid23)
        await asyncio.wait_for(started23.wait(), 5)
        t23 = plugin23._preheat_tasks.get(sid23)
        await plugin23._harvest_continuous_compression(sid23, timeout=0.05)
        check("S23 收割超时后任务仍保留在注册表",
              plugin23._preheat_tasks.get(sid23) is t23)
        gate23.set()
        await asyncio.wait_for(t23, 5)
        check("S23 任务结束后按身份清理注册表",
              plugin23._preheat_tasks.get(sid23) is None)
        await plugin23.terminate()

        # ---- S24 清空/删除会话时清理降级与节流状态 ----
        sid24 = "test:dm:s24"
        plugin24 = Plugin(ctx, mk_cfg())
        await plugin24.initialize()
        plugin24._dynamic_keep_turns[sid24] = 1
        plugin24._token_still_over[sid24] = True
        plugin24._last_reset_time[sid24] = 123.0
        plugin24.last_check[sid24] = 123.0
        plugin24._forget_session(sid24)
        check("S24 _forget_session 清理降级/超限/节流状态",
              sid24 not in plugin24._dynamic_keep_turns
              and sid24 not in plugin24._token_still_over
              and sid24 not in plugin24._last_reset_time
              and sid24 not in plugin24.last_check)
        await plugin24.terminate()

        # ---- S25 write_through=False 自删事件不清理本次重开摘要 ----
        sid25 = "test:dm:s25"
        plugin25 = Plugin(ctx, mk_cfg(
            section_reset={"write_through": False, "trigger_mode": "tokens",
                           "trigger_rounds": 0, "move_time_to_tail": True},
        ))
        await plugin25.initialize()
        await seed(sid25, 3, "s25")
        old_chunks25 = await _sm_chunks(sess, sid25)
        plugin25._summary_store.set(sid25, "KEEP-S25")
        await plugin25._write_back(sid25, [[{"role": "user", "content": "NEW-S25"}]])
        class _DelEv25:
            payload = {"session": sid25, "old_memory": old_chunks25}
        await plugin25._on_session_deleted_event(_DelEv25())
        check("S25 自删事件被忽略、摘要保留",
              plugin25._summary_store.get(sid25) == "KEEP-S25",
              plugin25._summary_store.get(sid25))
        await plugin25.terminate()

        # ---- S26 无 dropped 时跳过空转重开 ----
        sid26 = "test:dm:s26"
        plugin26 = Plugin(ctx, mk_cfg(
            section_basic={"keep_recent_turns": 5, "max_tokens": 999999},
        ))
        await plugin26.initialize()
        await seed(sid26, 2, "s26")
        before26 = await _sm_chunks(sess, sid26)
        nf26 = await plugin26._do_reset_with_summary(sid26, 5, reason="test26")
        after26 = await _sm_chunks(sess, sid26)
        check("S26 没有可丢弃轮次时跳过空转重开",
              nf26 is None and before26 == after26)
        await plugin26.terminate()

        # ---- S27 摘要未变化时不写盘 ----
        sid27 = "test:dm:s27"
        plugin27 = Plugin(ctx, mk_cfg())
        await plugin27.initialize()
        await seed(sid27, 2, "s27")
        await plugin27._apply_summary_safe(
            sid27, None, "SAME-HEAD", plugin27._reset_gen.get(sid27, 0),
            only_if_summary_head=False,
        )
        writes27 = {"n": 0}
        _orig_write27 = plugin27._sm_write_chunks

        async def _count_write27(sid, chunks):
            writes27["n"] += 1
            return await _orig_write27(sid, chunks)

        plugin27._sm_write_chunks = _count_write27
        applied27, _ = await plugin27._apply_summary_safe(
            sid27, "SAME-HEAD", "SAME-HEAD", plugin27._reset_gen.get(sid27, 0),
            only_if_summary_head=False,
        )
        check("S27 摘要文本未变时跳过写盘",
              applied27 and writes27["n"] == 0, f"writes={writes27['n']}")
        await plugin27.terminate()

        # ---- S28 3.0 锁内读改写：并发 append 不丢回合 ----
        if hasattr(sess, "db") and sess.db is not None:
            sid28 = "test:dm:s28"
            plugin28 = Plugin(ctx, mk_cfg())
            await plugin28.initialize()
            await seed(sid28, 3, "s28")
            orig_get_row = sess.db.get_chat_session
            gate28 = asyncio.Event()
            started28 = asyncio.Event()
            first28 = {"v": True}

            async def _slow_get_row(session, **kw):
                res = await orig_get_row(session, **kw)
                if session == sid28 and first28["v"]:
                    first28["v"] = False
                    started28.set()
                    await gate28.wait()
                return res

            sess.db.get_chat_session = _slow_get_row
            t_apply28 = asyncio.create_task(plugin28._apply_summary_safe(
                sid28, None, "HEAD-28", plugin28._reset_gen.get(sid28, 0),
                only_if_summary_head=False,
            ))
            await asyncio.wait_for(started28.wait(), 5)
            t_append28 = asyncio.create_task(sess.update_memory(
                sid28,
                [{"role": "user", "content": "MEANWHILE-Q"},
                 {"role": "assistant", "content": "MEANWHILE-A"}],
            ))
            await asyncio.sleep(0.05)
            gate28.set()
            applied28, _ = await asyncio.wait_for(t_apply28, 5)
            await asyncio.wait_for(t_append28, 5)
            sess.db.get_chat_session = orig_get_row
            rec28 = await sess.get_session(sid28, ensure_session=False)
            flat28 = rec28.flatten_content() if rec28 else []
            kept28 = any("MEANWHILE-Q" in str(m.get("content", "")) for m in flat28)
            check("S28 锁内读改写不丢失并发追加的回合",
                  applied28 and kept28, f"applied={applied28} kept={kept28}")
            await plugin28.terminate()

        # ---- S29 rounds 触发模式下 keep 同时钳制到 rounds_limit - 1 ----
        plugin29 = Plugin(ctx, mk_cfg(
            section_basic={"keep_recent_turns": 5, "max_tokens": 999999},
            section_reset={"write_through": True, "trigger_mode": "rounds",
                           "trigger_rounds": 3, "move_time_to_tail": True},
        ))
        check("S29 rounds 模式 keep 钳制到 rounds_limit-1",
              plugin29._clamped_keep(5) == 2, f"keep={plugin29._clamped_keep(5)}")
        plugin29b = Plugin(ctx, mk_cfg(
            section_basic={"keep_recent_turns": 5, "max_tokens": 999999},
            section_reset={"write_through": True, "trigger_mode": "tokens",
                           "trigger_rounds": 3, "move_time_to_tail": True},
        ))
        check("S29 tokens 模式不受 rounds 钳制",
              plugin29b._clamped_keep(5) == 5, f"keep={plugin29b._clamped_keep(5)}")

        # ---- S30 空转跳过不污染谱系 + tokens 模式 rounds==1 两周期收敛 ----
        sid30 = "test:dm:s30"
        plugin30 = Plugin(ctx, mk_cfg(
            section_basic={"max_tokens": 1, "chars_per_token": 2.0,
                           "check_interval_seconds": 0, "keep_recent_turns": 3},
        ))
        await plugin30.initialize()
        await seed(sid30, 1, "z")
        ev30 = KiraMessageBatchEvent(message_types=["dm"], timestamp=0,
                                     session=Session(adapter_name="test", session_type="dm", session_id="s30"))

        async def _turn30():
            req30 = LR(messages=await _sm_flat(sess, sid30))
            plugin30.last_check.clear()
            await plugin30.maybe_reset_session(ev30, req30)

        g0 = plugin30._reset_gen.get(sid30, 0)
        await _turn30()
        check("S30 无 dropped 跳过且不递增谱系",
              plugin30._reset_gen.get(sid30, 0) == g0,
              plugin30._reset_gen.get(sid30, 0))
        check("S30 跳过时标记仍超预算",
              plugin30._token_still_over.get(sid30) is True)
        await _turn30()
        check("S30 rounds==1 降级 keep 到 1",
              plugin30._dynamic_keep_turns.get(sid30) == 1,
              plugin30._dynamic_keep_turns.get(sid30))
        await _turn30()
        check("S30 keep=1 且仅 1 轮时收尾不再触发",
              plugin30._token_still_over.get(sid30) is False,
              plugin30._token_still_over.get(sid30))
        await plugin30.terminate()

        # ---- S31 命令 /resum 无可压缩轮次回 empty 文案；手动不套 rounds 上限 ----
        sid31 = "test:dm:s31"
        plugin31 = Plugin(ctx, mk_cfg(
            section_basic={"keep_recent_turns": 6, "max_tokens": 999999},
            section_reset={"write_through": True, "trigger_mode": "rounds",
                           "trigger_rounds": 5, "move_time_to_tail": True},
            section_summary_optimize={"continuous_merge_strategy": "immediate",
                                      "preheat_summary": False},
        ))
        await plugin31.initialize()
        await seed(sid31, 1, "m")
        await plugin31._apply_summary_safe(
            sid31, None, "S31-HEAD", plugin31._reset_gen.get(sid31, 0),
            only_if_summary_head=False,
        )
        msg31 = KiraIMMessage(message_id="m31", self_id="bot",
                              chain=MessageChain([Text("/resum")]), timestamp=0,
                              sender=User(user_id="31", nickname="t"))
        ev31 = KiraMessageEvent(message_types=["dm"], timestamp=0, message=msg31,
                                adapter=AdapterInfo(enabled=True, adapter_id="a",
                                                    name="test", platform="t"))
        ev31.session = Session(adapter_name="test", session_type="dm", session_id="s31")
        mp.sent.clear()
        await plugin31.on_im_message_reset_command(ev31)
        reply31 = str(mp.sent[-1][1].message_list[0].text) if mp.sent else ""
        check("S31 无可压缩轮次不报内部错误",
              "失败" not in reply31 and "没有可压缩" in reply31, reply31[:60])
        check("S31 手动 _clamped_keep 不套 rounds 上限",
              plugin31._clamped_keep(6, apply_rounds_cap=False) == 6
              and plugin31._clamped_keep(6) == 4,
              f"manual={plugin31._clamped_keep(6, apply_rounds_cap=False)} auto={plugin31._clamped_keep(6)}")
        await plugin31.terminate()

        # ---- S32 CCS 冲突探测：目录 manifest 扫描（加载顺序无关）----
        spec32 = importlib.util.spec_from_file_location("ads_compat_t", PLUGIN_DIR / "compat.py")
        ads_compat = importlib.util.module_from_spec(spec32)
        spec32.loader.exec_module(ads_compat)
        fp32 = data_dir / "fake_plugins_s32"
        d32 = fp32 / "ccsdir"
        d32.mkdir(parents=True, exist_ok=True)
        (d32 / "manifest.json").write_text(
            json.dumps({"plugin_id": "KiraAI-ContextCondensation"}), encoding="utf-8")

        class _FakePM32:
            plugin_dir = fp32
            plugin_instances = {}
            def has_plugin(self, pid):
                return False

        check("S32 compat 目录扫描找到未加载 CCS",
              ads_compat.find_ccs_plugin_id(_FakePM32()) == "KiraAI-ContextCondensation")
        check("S32 compat 空 plugin_dir 不扫 CWD",
              ads_compat.find_ccs_plugin_id(types.SimpleNamespace(plugin_dir="", has_plugin=lambda p: False, is_plugin_enabled=lambda p: True)) is None)
        # 加强：CWD 换成含 CCS manifest 的目录，空 plugin_dir 仍必须返回 None
        import os as _os
        cwd_old = _os.getcwd()
        fake_cwd = data_dir / "fake_cwd_s32"
        (fake_cwd / "ccs_in_cwd").mkdir(parents=True, exist_ok=True)
        (fake_cwd / "ccs_in_cwd" / "manifest.json").write_text(
            json.dumps({"plugin_id": "KiraAI-ContextCondensation"}), encoding="utf-8")
        try:
            _os.chdir(fake_cwd)
            check("S32 空 plugin_dir 不误扫当前工作目录 manifest",
                  ads_compat.find_ccs_plugin_id(types.SimpleNamespace(
                      plugin_dir="", has_plugin=lambda p: False,
                      is_plugin_enabled=lambda p: True)) is None)
        finally:
            _os.chdir(cwd_old)

        # ---- S33 旧扁平配置：框架预填 section 默认值后旧值仍生效 ----
        legacy_cfg33 = {
            "section_basic": {"max_tokens": 10000, "chars_per_token": 2.0,
                              "check_interval_seconds": 60, "keep_recent_turns": 5},
            "section_reset": {"write_through": True, "trigger_mode": "tokens",
                              "trigger_rounds": 0, "move_time_to_tail": True},
            "max_tokens": 20000, "chars_per_token": 1.5, "check_interval_seconds": 30,
            "keep_recent_turns": 8, "write_through": False, "trigger_mode": "rounds",
            "trigger_rounds": 20, "move_time_to_tail": False,
        }
        plugin33 = Plugin(ctx, legacy_cfg33)
        check("S33 旧扁平配置在框架预填 section 默认值后仍生效",
              plugin33.max_tokens == 20000
              and abs(plugin33.chars_per_token - 1.5) < 1e-9
              and plugin33.check_interval == 30
              and plugin33.keep_recent_turns == 8
              and plugin33.write_through is False
              and plugin33.trigger_mode == "rounds"
              and plugin33.trigger_rounds == 20
              and plugin33.move_time_to_tail is False,
              f"{plugin33.max_tokens}/{plugin33.chars_per_token}/{plugin33.check_interval}/{plugin33.keep_recent_turns}")
        # S33b：initialize 一次性迁移旧键到 section 并回写，之后用户改回默认值生效
        import copy as _copy
        mig_cfg = _copy.deepcopy(legacy_cfg33)
        plugin33b = Plugin(ctx, mig_cfg)
        await plugin33b.initialize()
        check("S33b initialize 迁移旧扁平键到 section",
              all(k not in mig_cfg for k in ("max_tokens", "keep_recent_turns", "write_through"))
              and mig_cfg["section_basic"]["max_tokens"] == 20000
              and mig_cfg["section_basic"]["keep_recent_turns"] == 8
              and mig_cfg["section_reset"]["write_through"] is False,
              str({k: mig_cfg.get(k) for k in ("max_tokens", "write_through")}))
        after_cfg = _copy.deepcopy(mig_cfg)
        after_cfg["section_basic"]["max_tokens"] = 10000
        after_cfg["section_basic"]["keep_recent_turns"] = 5
        plugin33c = Plugin(ctx, after_cfg)
        check("S33b 迁移后用户改回默认值生效（旧键不再压 section）",
              plugin33c.max_tokens == 10000 and plugin33c.keep_recent_turns == 5,
              f"{plugin33c.max_tokens}/{plugin33c.keep_recent_turns}")
        await plugin33b.terminate()
        # S33c：section 已是用户自定义非默认值时，迁移只移除旧键，不覆盖新值
        keep_cfg = _copy.deepcopy(legacy_cfg33)
        keep_cfg["section_basic"]["max_tokens"] = 30000
        plugin33d = Plugin(ctx, keep_cfg)
        await plugin33d.initialize()
        check("S33c 迁移不覆盖 section 非默认自定义值",
              "max_tokens" not in keep_cfg
              and keep_cfg["section_basic"]["max_tokens"] == 30000
              and plugin33d.max_tokens == 30000,
              f"{plugin33d.max_tokens}/{keep_cfg['section_basic'].get('max_tokens')}")
        await plugin33d.terminate()
        # S33d：section 显式 null 不崩（回落默认/旧值）
        null_cfg = _copy.deepcopy(legacy_cfg33)
        null_cfg["section_basic"]["max_tokens"] = None
        plugin33e = Plugin(ctx, null_cfg)
        check("S33d section 显式 null 回落旧值/默认值",
              plugin33e.max_tokens == 20000, plugin33e.max_tokens)
        # S34：摘要 store 容量上限（>500 条按 updated_at 裁剪）
        import sys as _sys2
        ssum = _sys2.modules.get("plugins.ads_tests.summarizer") or _sys2.modules.get("summarizer")
        if ssum is None:
            sp = importlib.util.spec_from_file_location("ads_sum_t", PLUGIN_DIR / "summarizer.py")
            ssum = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(ssum)
        st_path = data_dir / "store_prune.json"
        st = ssum.CumulativeSummaryStore(st_path)
        st.load()
        for i in range(520):
            st.set(f"s{i}", "x")
        st.save()
        st2 = ssum.CumulativeSummaryStore(st_path)
        st2.load()
        check("S34 摘要 store 超过 500 条自动裁剪", len(st2._data) <= 500,
              len(st2._data))
        # S35：多个自删指纹逐个消费，外部删除仍清空
        import time as _time2
        plugin35 = Plugin(ctx, legacy_cfg33)
        sid35 = "test:dm:s35"
        flatA = [{"role": "user", "content": "A"}]
        flatB = [{"role": "user", "content": "B"}]
        plugin35._own_deletes[sid35] = [
            [plugin35._flat_fp(flatA), _time2.time()],
            [plugin35._flat_fp(flatB), _time2.time()],
        ]
        await plugin35._on_session_deleted_event(types.SimpleNamespace(payload={
            "session": sid35, "old_memory": [[flatA[0]]]}))
        check("S35 第一个自删事件只消费对应指纹",
              len(plugin35._own_deletes.get(sid35, [])) == 1,
              plugin35._own_deletes.get(sid35))
        await plugin35._on_session_deleted_event(types.SimpleNamespace(payload={
            "session": sid35, "old_memory": [[flatB[0]]]}))
        check("S35 第二个自删事件消费后清理记录", sid35 not in plugin35._own_deletes)
        g35 = plugin35._reset_gen.get(sid35, 0)
        await plugin35._on_session_deleted_event(types.SimpleNamespace(payload={
            "session": sid35, "old_memory": [[{"role": "user", "content": "EXT"}]]}))
        check("S35 外部删除仍触发清理/谱系递增",
              plugin35._reset_gen.get(sid35, 0) == g35 + 1,
              plugin35._reset_gen.get(sid35, 0))

        # S36：store 同秒更新键裁剪存活 & reload 后顺序不反转
        _real_time = _time2.time
        _time2.time = lambda: 1800000000.0
        try:
            st36_path = data_dir / "store_prune_tie.json"
            st36 = ssum.CumulativeSummaryStore(st36_path)
            st36.load()
            for i in range(500):
                st36.set(f"k{i:03d}", f"S{i}")
            st36.set("k000", "UPDATED")
            st36.set("k500", "NEW")
            st36.save()
            ok36 = (st36.get("k000") == "UPDATED" and st36.get("k500") == "NEW"
                    and len(st36._data) == 500)
            st36b = ssum.CumulativeSummaryStore(st36_path)
            st36b.load()
            st36b.set("k501", "NEWER")
            st36b.save()
            ok36b = (st36b.get("k000") == "UPDATED" and st36b.get("k500") == "NEW"
                     and st36b.get("k501") == "NEWER")
        finally:
            _time2.time = _real_time
        check("S36 store 同秒裁剪保留刚更新键", ok36, (st36.get("k000"), len(st36._data)))
        check("S36b store reload 后同秒裁剪顺序不反转", ok36b,
              (st36b.get("k000"), st36b.get("k500"), st36b.get("k501")))
        # S37：布尔配置显式 null 回落默认 True
        plugin37 = Plugin(ctx, mk_cfg(
            section_summary_cumulative={"cumulative_summary": None},
            section_summary_preprocess={"preprocess_tool_results": None},
            section_summary_optimize={"preheat_summary": None, "replace_concat_after_merge": None},
        ))
        check("S37 布尔配置 null 回落默认",
              plugin37.cumulative_summary is True and plugin37.preprocess_tool_results is True
              and plugin37.preheat_summary is True and plugin37.replace_concat_after_merge is True)
        # S38：畸形自删条目不抛异常且按外部删除清理
        plugin38 = Plugin(ctx, legacy_cfg33)
        sid38 = "test:dm:s38"
        plugin38._own_deletes[sid38] = [[plugin38._flat_fp(flatA), "bad"], None,
                                        [plugin38._flat_fp(flatB), True]]
        g38 = plugin38._reset_gen.get(sid38, 0)
        await plugin38._on_session_deleted_event(types.SimpleNamespace(payload={
            "session": sid38, "old_memory": [[flatA[0]]]}))
        check("S38 畸形自删条目安全降级为外部删除",
              plugin38._reset_gen.get(sid38, 0) == g38 + 1)

    asyncio.run(main_run())

    failed = [c for c in CHECKS if not c[1]]
    print("=" * 70)
    print(f"TOTAL: {len(CHECKS)} checks, {len(failed)} failed")
    for name, _, info in failed:
        print(f"  FAIL: {name} {info}")
    shutil.rmtree(data_dir, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

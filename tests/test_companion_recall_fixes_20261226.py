from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    from .package_bootstrap import bootstrap_package
except ImportError:
    from package_bootstrap import bootstrap_package

ROOT = bootstrap_package()

from astrbot_plugin_memory_companion.core.models import EntityRef, MemoryRecord, SessionContext
from astrbot_plugin_memory_companion.core.portrait_service import PortraitService
from astrbot_plugin_memory_companion.core.retrieval import RetrievalEngine
from astrbot_plugin_memory_companion.core.service import MemoryCompanionService
from astrbot_plugin_memory_companion.core.store import MemoryStore
from astrbot_plugin_memory_companion.core.visibility import VisibilityPolicy


def _policy(*, allow_group_public_in_private: bool = False) -> VisibilityPolicy:
    return VisibilityPolicy(
        allow_self_timeline_everywhere=True,
        allow_group_public_in_private=allow_group_public_in_private,
        hide_pending_review=True,
        include_raw_events=False,
        enable_acl_rules=False,
    )


def _engine(
    store: MemoryStore,
    *,
    allow_group_public_in_private: bool = False,
) -> RetrievalEngine:
    return RetrievalEngine(
        store,
        _policy(allow_group_public_in_private=allow_group_public_in_private),
        retrieval_mode="basic",
        embedding_enabled=False,
        knowledge_graph_enabled=False,
    )


def _group_ctx(user_id: str = "u1") -> SessionContext:
    return SessionContext(
        session_id="qq:GroupMessage:g1",
        scope="group",
        platform="qq",
        group_id="g1",
        user_id=user_id,
        bot_id="b1",
        message_text="嗯",
    )


def _private_ctx(user_id: str = "u1", message_text: str = "我今天想喝无糖拿铁") -> SessionContext:
    return SessionContext(
        session_id=f"qq:FriendMessage:{user_id}",
        scope="private",
        platform="qq",
        user_id=user_id,
        bot_id="b1",
        message_text=message_text,
    )


def _record(**overrides) -> MemoryRecord:
    data = dict(
        id="mem-1",
        memory_type="conversation_summary",
        subject=EntityRef(kind="bot", id="b1", name="Bot"),
        object=EntityRef(kind="group", id="g1", name="群"),
        scope="group",
        group_id="g1",
        session_id="qq:GroupMessage:g1",
        platform="qq",
        visibility="group_public",
        lifecycle="stable_memory",
        review_status="auto",
        validity_status="active",
        owner_bot_id="b1",
        content="群里最近在聊旅行，大家想去大理。",
        importance=0.8,
        confidence=0.8,
    )
    data.update(overrides)
    return MemoryRecord(**data)


class _StoreCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.store = MemoryStore(Path(self._tmp.name) / "test.db")
        self.store.initialize()
        self.addCleanup(self.store.close)


class GroupRecallFloorTests(_StoreCase):
    async def test_group_summary_gets_a_slot_without_query_terms(self) -> None:
        await self.store.insert_memory(_record())
        engine = _engine(self.store)
        results, _blocked, slots = await engine.search_by_slots(
            "嗯",
            _group_ctx(),
            slot_limits={"conversation_summary": 1, "user_profile": 1, "stable_memory": 1},
            total_limit=3,
        )
        self.assertTrue(results)
        self.assertEqual(1, len(slots.get("conversation_summary", [])))

    async def test_group_current_speaker_profile_gets_a_slot_without_query_terms(self) -> None:
        await self.store.insert_memory(
            _record(
                id="profile-1",
                memory_type="user_profile",
                subject=EntityRef(kind="user", id="u1", name="阿灰"),
                object=EntityRef(kind="bot", id="b1", name="Bot"),
                content="阿灰喜欢喝无糖乌龙。",
                metadata={"profile_dimension": "preference", "profile_state": "active"},
            )
        )
        engine = _engine(self.store)
        results, _blocked, slots = await engine.search_by_slots(
            "嗯",
            _group_ctx("u1"),
            slot_limits={"conversation_summary": 1, "user_profile": 1, "stable_memory": 1},
            total_limit=3,
        )
        self.assertTrue(results)
        self.assertEqual(1, len(slots.get("user_profile", [])))

    async def test_group_shareable_private_birthday_is_visible_and_slotted(self) -> None:
        await self.store.insert_memory(
            _record(
                id="birthday-1",
                memory_type="assertion",
                scope="private",
                group_id="",
                session_id="qq:FriendMessage:u1",
                visibility="shareable",
                subject=EntityRef(kind="user", id="u1", name="阿灰"),
                content="农历九月十八",
                metadata={
                    "profile_dimension": "birthday",
                    "profile_state": "active",
                    "assertion_cross_scene": True,
                },
            )
        )
        engine = _engine(self.store)
        results, _blocked, slots = await engine.search_by_slots(
            "嗯",
            _group_ctx("u1"),
            slot_limits={"conversation_summary": 1, "user_profile": 1, "stable_memory": 1},
            total_limit=3,
        )
        self.assertTrue(results)
        self.assertEqual(1, len(slots.get("user_profile", [])))
        self.assertEqual("birthday-1", slots["user_profile"][0].memory.id)


class PrivateMemoryAssociationTests(_StoreCase):
    async def test_private_chat_gets_other_person_public_association(self) -> None:
        await self.store.insert_memory(
            _record(
                id="other-public",
                memory_type="conversation_summary",
                subject=EntityRef(kind="user", id="u2", name="小明"),
                object=EntityRef(kind="group", id="g1", name="群"),
                content="小明说他最近喜欢喝无糖拿铁。",
                metadata={"associations": [{"cue": "无糖拿铁", "content": "小明喜欢无糖拿铁"}]},
            )
        )
        await self.store.insert_memory(
            _record(
                id="other-private",
                memory_type="user_profile",
                subject=EntityRef(kind="user", id="u2", name="小明"),
                scope="private",
                group_id="",
                session_id="qq:FriendMessage:u2",
                visibility="private_pair",
                content="小明私聊里说他也喜欢无糖拿铁。",
            )
        )
        await self.store.insert_memory(
            _record(
                id="self-public",
                memory_type="user_profile",
                subject=EntityRef(kind="user", id="u1", name="阿灰"),
                content="阿灰喜欢喝无糖拿铁。",
            )
        )
        engine = _engine(self.store, allow_group_public_in_private=True)
        results, _blocked, slots = await engine.search_by_slots(
            "我今天想喝无糖拿铁",
            _private_ctx(),
            slot_limits={"memory_association": 1, "stable_memory": 2},
            total_limit=3,
        )
        self.assertTrue(results)
        association = slots.get("memory_association", [])
        self.assertEqual(1, len(association))
        item = association[0]
        self.assertEqual("other-public", item.memory.id)
        self.assertIn("另一个人的群公开记忆", item.memory.content)
        self.assertIn("memory_association", item.memory.tags)
        self.assertEqual("other-public", item.memory.id)

    async def test_private_association_requires_group_public_switch(self) -> None:
        await self.store.insert_memory(
            _record(
                id="other-public",
                subject=EntityRef(kind="user", id="u2", name="小明"),
                content="小明喜欢喝无糖拿铁。",
            )
        )
        engine = _engine(self.store)
        results, _blocked, slots = await engine.search_by_slots(
            "无糖拿铁",
            _private_ctx(),
            slot_limits={"memory_association": 1, "stable_memory": 2},
            total_limit=3,
        )
        self.assertEqual([], slots.get("memory_association", []))
        self.assertFalse(any(item.memory.id == "other-public" for item in results))

    async def test_private_association_is_not_added_in_group_scope(self) -> None:
        await self.store.insert_memory(
            _record(
                id="other-public",
                subject=EntityRef(kind="user", id="u2", name="小明"),
                content="小明喜欢喝无糖拿铁。",
            )
        )
        engine = _engine(self.store, allow_group_public_in_private=True)
        _results, _blocked, slots = await engine.search_by_slots(
            "无糖拿铁",
            _group_ctx(),
            slot_limits={"memory_association": 1, "stable_memory": 2},
            total_limit=3,
        )
        self.assertEqual([], slots.get("memory_association", []))

    def test_private_slot_limits_and_injection_section_expose_association(self) -> None:
        service = MemoryCompanionService(
            context=None,
            config={"retrieval": {"embedding_enabled": False}, "source_semantic": {"enabled": False}},
            plugin_root=ROOT,
            data_dir=Path(self._tmp.name),
        )
        self.addCleanup(service.close)
        self.assertEqual(1, service._slot_limits(6, scope="private").get("memory_association"))
        self.assertNotIn("memory_association", service._slot_limits(6, scope="group"))
        sections = service._slot_sections({"memory_association": [object()]})
        self.assertEqual([("memory_association", sections[0][1])], sections)


class ShareableWriteAndBackfillTests(_StoreCase):
    async def test_birthday_assertion_is_written_as_shareable(self) -> None:
        service = MemoryCompanionService(
            context=None,
            config={"retrieval": {"embedding_enabled": False}, "source_semantic": {"enabled": False}},
            plugin_root=ROOT,
            data_dir=Path(self._tmp.name),
        )
        self.addCleanup(service.close)
        ctx = SessionContext(
            session_id="qq:FriendMessage:u1",
            scope="private",
            platform="qq",
            user_id="u1",
            bot_id="b1",
            message_text="我生日是农历九月十八",
        )
        record = service._assertion_record(
            ctx,
            {
                "dimension": "birthday",
                "value": "农历九月十八",
                "qualifier": "",
                "polarity": "positive",
                "normalized_value": "农历九月十八",
                "durability": "stable",
                "refs": ["e1"],
                "epistemic_stance": "direct_fact",
                "about_who": "speaker_self",
                "sensitivity": "low",
                "cross_scene_safe": True,
            },
            summary_memory_id="sum-1",
            evidence=["我生日是农历九月十八"],
            promotable=True,
        )
        self.assertEqual("shareable", record.visibility)
        self.assertTrue(record.metadata.get("assertion_cross_scene"))

    async def test_shareable_backfill_is_idempotent(self) -> None:
        await self.store.insert_memory(
            _record(
                id="birthday-assertion",
                memory_type="assertion",
                scope="private",
                group_id="",
                session_id="qq:FriendMessage:u1",
                visibility="private_pair",
                subject=EntityRef(kind="user", id="u1", name="阿灰"),
                content="农历九月十八",
                sensitivity="internal",
                metadata={
                    "profile_dimension": "birthday",
                    "profile_state": "active",
                    "assertion_cross_scene": False,
                },
            )
        )
        self.assertEqual(1, await self.store.backfill_shareable_birthday_assertions())
        self.assertEqual(0, await self.store.backfill_shareable_birthday_assertions())
        row = self.store._conn.execute(
            "SELECT visibility, metadata FROM memories WHERE id=?", ("birthday-assertion",)
        ).fetchone()
        self.assertEqual("shareable", row["visibility"])
        self.assertIn('"assertion_cross_scene":true', row["metadata"])


class PendingReleaseTests(_StoreCase):
    async def test_only_cleanup_warning_summaries_are_released(self) -> None:
        safe = _record(
            id="pending-safe",
            lifecycle="short_term_candidate",
            review_status="pending",
            content="群里讨论了周末去爬山的事。",
            metadata={
                "quality_warnings": ["部分关键事实没有有效引用或不受原文支持，已从本批事实中剔除"],
            },
        )
        unsafe = _record(
            id="pending-unsafe",
            lifecycle="short_term_candidate",
            review_status="pending",
            content="群里讨论了晚上吃什么。",
            metadata={"quality_warnings": ["摘要正文与所引用消息缺乏对应"]},
        )
        await self.store.insert_memory(safe)
        await self.store.insert_memory(unsafe)
        self.assertEqual(1, await self.store.auto_release_pending_summaries())
        rows = {
            row["id"]: row
            for row in self.store._conn.execute(
                "SELECT id, review_status, lifecycle FROM memories"
            ).fetchall()
        }
        self.assertEqual("auto", rows["pending-safe"]["review_status"])
        self.assertEqual("stable_memory", rows["pending-safe"]["lifecycle"])
        self.assertEqual("pending", rows["pending-unsafe"]["review_status"])
        self.assertEqual("short_term_candidate", rows["pending-unsafe"]["lifecycle"])


class GroupPortraitTests(_StoreCase):
    async def test_group_scope_builds_a_portrait_dto_without_private_profile(self) -> None:
        service = PortraitService(self.store, {})
        dto = await service._self_built_profile_dto(
            _group_ctx("u1"), legacy_scope="group:qq:g1"
        )
        self.assertIsNotNone(dto)
        self.assertIn("group:qq:g1", dto["dto"]["bridge_status"]["namespace"])


if __name__ == "__main__":
    unittest.main()

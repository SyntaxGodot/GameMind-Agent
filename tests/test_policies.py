"""Unit tests for the policy implementations."""

from __future__ import annotations

import pytest
from gga_agent.actions.base import CanonicalAction
from gga_agent.obs.frame_adapter import FrameAdapter
from gga_agent.obs.text_adapter import TextAdapter
from gga_agent.obs.unified import UnifiedObservationBuilder
from gga_agent.policies.combat_trainer import CombatTrainer
from gga_agent.policies.heuristic import HeuristicPolicy
from gga_agent.policies.hybrid import HybridPolicy
from gga_agent.policies.llm_agent import LLMPolicy, OfflineBackend
from gga_agent.policies.memory import EpisodicMemory, ReflectiveMemory
from gga_agent.policies.ppo import PPOPolicy
from gga_agent.policies.reflection import ReflectionConfig, ReflectionLoop
from tests.conftest import FakeObservation


@pytest.fixture
def unified_obs(jpeg_frame: bytes):
    builder = UnifiedObservationBuilder(
        frame_adapter=FrameAdapter(stack=4),
        text_adapter=TextAdapter(),
    )
    obs = FakeObservation(image=jpeg_frame)
    return builder.build(obs)


def test_heuristic_random(unified_obs) -> None:
    policy = HeuristicPolicy(mode="random", seed=42)
    a1 = policy.act(unified_obs)
    policy.reset()
    a2 = policy.act(unified_obs)
    assert isinstance(a1, CanonicalAction)
    assert a1 == a2


def test_heuristic_scripted(unified_obs) -> None:
    script = (
        CanonicalAction(intent="press_key", keys=("Space",)),
        CanonicalAction(intent="wait", duration_ms=100),
    )
    policy = HeuristicPolicy(mode="scripted", script=script)
    a1 = policy.act(unified_obs)
    a2 = policy.act(unified_obs)
    a3 = policy.act(unified_obs)
    assert a1.keys == ("Space",)
    assert a2.intent == "wait"
    assert a3.keys == ("Space",)


def test_ppo_fallback_no_checkpoint(unified_obs) -> None:
    policy = PPOPolicy(checkpoint=None, seed=0)
    policy.reset()
    a = policy.act(unified_obs)
    assert isinstance(a, CanonicalAction)


def test_ppo_missing_checkpoint_warns(unified_obs, tmp_path) -> None:
    policy = PPOPolicy(checkpoint=tmp_path / "missing.zip")
    a = policy.act(unified_obs)
    assert isinstance(a, CanonicalAction)


def test_llm_offline_backend(unified_obs) -> None:
    policy = LLMPolicy(backend=OfflineBackend(), seed=0)
    policy.reset()
    a = policy.act(unified_obs)
    assert a.is_noop()


def test_llm_handles_bad_backend(unified_obs) -> None:
    class BadBackend:
        def decide(self, prompt: str):
            raise RuntimeError("boom")

        def reflect(self, prompt: str):
            return []

    policy = LLMPolicy(backend=BadBackend(), seed=0)
    a = policy.act(unified_obs)
    assert a.is_noop()


def test_episodic_memory(unified_obs) -> None:
    mem = EpisodicMemory(capacity=2)
    a = CanonicalAction(intent="click", x=1, y=2)
    mem.add(1, "p1", a)
    mem.add(2, "p2", a, refused=True, reason="bounds")
    mem.add(3, "p3", a)
    assert len(mem) == 2
    recent = mem.recent()
    assert [e.step for e in recent] == [2, 3]
    prompt = mem.as_prompt()
    assert "refused" in prompt


def test_reflective_memory_dedup() -> None:
    mem = ReflectiveMemory(capacity=5)
    mem.add("a")
    mem.add("a")
    mem.add("b")
    assert mem.notes() == ["a", "b"]


def test_reflection_loop() -> None:
    episodic = EpisodicMemory()
    reflective = ReflectiveMemory()
    calls = {"n": 0}

    def reflect_fn(prompt: str, mem: EpisodicMemory) -> list[str]:
        calls["n"] += 1
        return ["note-a", "note-b"]

    loop = ReflectionLoop(
        config=ReflectionConfig(every_n_steps=2, on_refusal_streak=99),
        episodic=episodic,
        reflective=reflective,
        reflect_fn=reflect_fn,
    )
    loop.record(refused=False)
    assert loop.should_reflect() is False
    loop.record(refused=False)
    assert loop.should_reflect() is True
    notes = loop.maybe_reflect()
    assert notes == ["note-a", "note-b"]
    assert calls["n"] == 1


def test_hybrid_policy_openers_and_combat(unified_obs) -> None:
    policy = HybridPolicy(use_vlm=False, seed=0)
    policy.reset()
    a1 = policy.act(unified_obs)
    a2 = policy.act(unified_obs)
    a3 = policy.act(unified_obs)
    assert a1.intent == "click"
    assert a2.intent == "click"
    assert a3.keys == ("Space",)

    a4 = policy.act(unified_obs)
    assert a4.keys == ("Enter",)
    a5 = policy.act(unified_obs)
    assert isinstance(a5, CanonicalAction)

    policy.observe_outcome(unified_obs, score=10.0)
    assert policy._combat_trainer._battle_active is True


def test_hybrid_policy_shooter_brief_and_skip_persistence(jpeg_frame: bytes) -> None:
    builder = UnifiedObservationBuilder(
        frame_adapter=FrameAdapter(stack=4),
        text_adapter=TextAdapter(),
    )
    obs = builder.build(
        FakeObservation(
            image=jpeg_frame,
            elapsed_s=1.0,
            info={
                "description": "Destroy rival ships. Maximize dollars.",
                "controls": "Click Play. Use WASD, move mouse to aim, hold left mouse button.",
                "width": 640,
                "height": 480,
            },
        )
    )
    policy = HybridPolicy(use_vlm=False, seed=1)
    first = policy.act(obs)
    assert first.intent == "click"
    assert policy._is_shooter is True
    assert any(kind == "aim_fire" for kind, _ in policy._arms)
    assert "a" in policy._keys and "d" in policy._keys

    # Exhaust remaining openers, then verify multi-tick hold returns noop (skip)
    for _ in range(3):
        policy.act(obs)
    next_action = policy.act(obs)
    assert isinstance(next_action, CanonicalAction)
    # Force a hold arm with remaining ticks and confirm skip is emitted while not stuck
    policy._left = 3
    policy._still = 0
    policy._trace.append(0)  # hold arm
    assert policy.act(obs).is_noop()


def test_combat_trainer_updates_weights(unified_obs) -> None:
    trainer = CombatTrainer()
    action = CanonicalAction(intent="click", x=10, y=20)
    before = trainer.get_combat_weight(action)
    trainer.observe(unified_obs, action, current_score=5.0)
    after = trainer.get_combat_weight(action)
    assert trainer._battle_active is True
    assert after > before

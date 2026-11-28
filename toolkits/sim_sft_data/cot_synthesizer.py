# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Step 3 core: pure-vision hindsight CoT synthesis and anti-leakage filtering."""

from __future__ import annotations

import asyncio
import base64
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rlinf.models.embodiment.qwen_vlm.protocol import (
    chat_template_kwargs,
    round_state,
)
from rlinf.utils.logging import get_logger
from toolkits.sim_sft_data.schema import (
    CollectedEpisode,
    MacroTurnRecord,
    SFTConversationSample,
    episode_to_sft_sample,
)

logger = get_logger()

# Patterns indicating leakage of hindsight/teacher prompt or privileged state.
_LEAKAGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(ground[\s-]?truth|oracle|privileged|expert\s+demo|demonstration|"
        r"reference\s+action|given\s+action|provided\s+action|verified\s+action|"
        r"target\s+action\s+(?:is|was|given)|supplied\s+action|specified\s+action|"
        r"hindsight|from\s+the\s+hint|the\s+hint|scripted\s+planner|"
        r"as\s+provided|as\s+given\s+above|prompt\s+says|teacher)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(特权信息|参考动作|给定动作|标准答案|专家轨迹|提示动作|事后推理|验证动作)"
    ),
    re.compile(r"</?think>", re.IGNORECASE),
    re.compile(r"```"),
)

_TEACHER_SYSTEM_PROMPT = """You are writing the internal visual-spatial reasoning (Chain-of-Thought) for a robot manipulation policy at a single decision step.

You will receive:
1. The robot's environment description, task instruction, previous actions, current proprioceptive state, and current camera images.
2. The exact next relative macro-action that succeeds from this state (and, when applicable, a brief note if the previous step caused a visible misalignment or premature gripper closure).

Your job:
Write a concise, natural, first-person reasoning paragraph explaining WHY this next action is the right move, grounded STRICTLY in what is visible in the current camera frames and proprioceptive state.

Hard rules:
- Write in first person as the policy deciding the action right now ("I see...", "The gripper is...", "So I should move...").
- Structure your reasoning into 3 brief parts (total 120-280 words, ~300-800 tokens):
  1. Visual & state observation: where the end-effector, gripper fingers, target object, and goal location appear across the camera views, and current state values.
  2. Progress / error check: whether the previous move succeeded or needs correction (e.g. if the gripper is visibly off-center, too high, or closed empty, note that directly from the images).
  3. Action decision: derive the exact direction and approximate magnitude of the delta (in cm / rad / gripper width) and state why it advances the task.
- NEVER mention any given/provided/verified/ground-truth/reference action, hint, planner, expert demonstration, oracle, or prompt.
- NEVER output JSON code fences, markdown code blocks, or <think> / </think> tags. Output plain reasoning text only."""


@dataclass
class CoTSynthesisConfig:
    """Configuration for Step 3 hindsight CoT synthesis and filtering."""

    api_base: str = "http://127.0.0.1:30000/v1"
    model: str = "Qwen3.8-27B"
    api_key: str = "EMPTY"
    teacher_mode: str = "direct"  # "direct" (enable_thinking=False) or "native_think"
    reasoning_effort: str = "low"
    temperature: float = 0.4
    top_p: float = 0.9
    max_tokens: int = 900
    min_cot_chars: int = 120
    max_cot_chars: int = 4500
    max_repeat_ratio: float = 0.35
    max_retries: int = 3
    concurrency: int = 8
    request_timeout_s: float = 180.0


def validate_cot_text(
    cot_text: str,
    cfg: CoTSynthesisConfig | None = None,
) -> tuple[bool, str]:
    """Validate a synthesized CoT string for anti-leakage and quality bounds."""
    cfg = CoTSynthesisConfig() if cfg is None else cfg
    text = cot_text.strip()
    if len(text) < cfg.min_cot_chars:
        return False, f"too_short ({len(text)} < {cfg.min_cot_chars} chars)"
    if len(text) > cfg.max_cot_chars:
        return False, f"too_long ({len(text)} > {cfg.max_cot_chars} chars)"

    for pattern in _LEAKAGE_PATTERNS:
        match = pattern.search(text)
        if match is not None:
            return False, f"leakage_detected ({match.group(0)!r})"

    words = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    if len(words) >= 24:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        counts = Counter(trigrams)
        repeated = sum(c - 1 for c in counts.values() if c > 1)
        ratio = repeated / max(len(trigrams), 1)
        if ratio > cfg.max_repeat_ratio:
            return False, f"repetitive_text (ratio={ratio:.2f})"

    return True, "ok"


def _encode_image_file_data_url(path: str | Path) -> str:
    raw = Path(path).read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_history_summary(turns: list[MacroTurnRecord], up_to: int) -> str:
    if up_to == 0:
        return "None (this is turn 0, immediately after episode reset)."
    lines = []
    for t in turns[:up_to]:
        lines.append(
            f"- Turn {t.turn_idx}: action={json.dumps(round_state(t.action))}, "
            f"outcome={t.outcome}, result_state={json.dumps(round_state(t.next_state or t.state))}"
        )
    return "\n".join(lines)


def build_teacher_messages(
    episode: CollectedEpisode,
    turn_idx: int,
    *,
    image_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible multimodal messages for hindsight CoT generation."""
    turn = episode.turns[turn_idx]
    history_text = _build_history_summary(episode.turns, turn_idx)

    recovery_note = ""
    if turn.is_recovery_turn:
        prev_info = None
        if turn_idx > 0 and episode.turns[turn_idx - 1].perturbation_info:
            prev_info = episode.turns[turn_idx - 1].perturbation_info
        if prev_info:
            recovery_note = (
                "\nVisible situation note: The previous step resulted in a "
                f"{prev_info.get('summary', 'misalignment')}. Inspect the current "
                "camera images and explain the visible discrepancy and how this "
                "next action corrects it (without mentioning any perturbation or hint)."
            )
        else:
            recovery_note = (
                "\nVisible situation note: The robot is currently correcting a "
                "visible misalignment or grasp/placement error from the previous turn."
            )
    elif turn.is_perturbed_turn:
        recovery_note = (
            "\nNote: Write a plausible, concise visual estimate that leads to "
            "this exploratory move (the robot may notice any small inaccuracy on the next turn)."
        )

    prompt_text = (
        f"## TASK\n{episode.instruction}\n\n"
        f"## ACTION HISTORY\n{history_text}\n\n"
        f"## CURRENT TURN ({turn.turn_idx})\n"
        f"Current state: {json.dumps(round_state(turn.state))}\n"
        f"Next macro-action to justify: {json.dumps(round_state(turn.action))}\n"
        f"{recovery_note}\n\n"
        "Now inspect the current camera frames below and write ONLY the concise "
        "first-person visual-spatial reasoning paragraph (no JSON block, no <think> tags)."
    )

    user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for cam, img_path in zip(turn.cameras, turn.image_paths):
        resolved = Path(img_path)
        if not resolved.is_absolute() and image_root is not None:
            resolved = image_root / resolved
        user_content.append({"type": "text", "text": f"[{cam}]"})
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": _encode_image_file_data_url(resolved)},
            }
        )

    return [
        {"role": "system", "content": _TEACHER_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


class HindsightCoTSynthesizer:
    """Async client that synthesizes and filters hindsight visual CoT via SGLang."""

    def __init__(self, cfg: CoTSynthesisConfig) -> None:
        self.cfg = cfg

    async def _request_one_turn(
        self,
        session: Any,
        messages: list[dict[str, Any]],
        temperature: float,
    ) -> str:
        url = self.cfg.api_base.rstrip("/") + "/chat/completions"
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": self.cfg.top_p,
            "max_tokens": self.cfg.max_tokens,
        }
        if self.cfg.teacher_mode == "direct":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif self.cfg.teacher_mode == "native_think":
            payload["chat_template_kwargs"] = chat_template_kwargs(
                self.cfg.reasoning_effort
            )
        else:
            raise ValueError(
                f"Expected teacher_mode in ('direct', 'native_think'), "
                f"got {self.cfg.teacher_mode!r}"
            )

        headers = {"Authorization": f"Bearer {self.cfg.api_key}"}
        async with session.post(url, json=payload, headers=headers) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise RuntimeError(
                    f"VLM server returned HTTP {resp.status}: {body[:500]}"
                )
            data = await resp.json()

        choice = data["choices"][0]["message"]
        if self.cfg.teacher_mode == "native_think":
            reasoning = choice.get("reasoning_content") or ""
            if reasoning.strip():
                return reasoning.strip()
        content = choice.get("content") or ""
        # Strip accidental <think> wrapper if server emitted one.
        content = re.sub(r"</?think>", "", content, flags=re.IGNORECASE).strip()
        return content

    async def synthesize_turn(
        self,
        session: Any,
        semaphore: asyncio.Semaphore,
        episode: CollectedEpisode,
        turn_idx: int,
        *,
        image_root: Path | None = None,
    ) -> tuple[str | None, str]:
        """Synthesize and validate CoT for a single turn with retries."""
        messages = build_teacher_messages(episode, turn_idx, image_root=image_root)
        last_reason = "unattempted"
        for attempt in range(self.cfg.max_retries):
            temp = min(0.95, self.cfg.temperature + 0.15 * attempt)
            async with semaphore:
                try:
                    cot_text = await self._request_one_turn(session, messages, temp)
                except Exception as exc:
                    last_reason = f"request_error: {exc}"
                    logger.warning(
                        f"[CoT] {episode.episode_id} turn {turn_idx} attempt "
                        f"{attempt + 1}/{self.cfg.max_retries} failed: {exc}"
                    )
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue

            ok, reason = validate_cot_text(cot_text, self.cfg)
            if ok:
                return cot_text.strip(), "ok"
            last_reason = reason
            logger.warning(
                f"[CoT] {episode.episode_id} turn {turn_idx} attempt "
                f"{attempt + 1}/{self.cfg.max_retries} rejected: {reason}"
            )
        return None, last_reason

    async def synthesize_episodes(
        self,
        episodes: list[CollectedEpisode],
        *,
        image_root: Path | None = None,
    ) -> tuple[list[SFTConversationSample], dict[str, Any]]:
        """Synthesize CoT for all turns across ``episodes`` and export SFT samples."""
        import aiohttp

        semaphore = asyncio.Semaphore(self.cfg.concurrency)
        timeout = aiohttp.ClientTimeout(total=self.cfg.request_timeout_s)
        stats: dict[str, Any] = {
            "total_episodes": len(episodes),
            "accepted_episodes": 0,
            "rejected_episodes": 0,
            "total_turns": sum(len(ep.turns) for ep in episodes),
            "accepted_turns": 0,
            "rejected_turns": 0,
            "rejection_reasons": {},
        }
        samples: list[SFTConversationSample] = []

        async with aiohttp.ClientSession(timeout=timeout) as session:
            for ep in episodes:
                tasks = [
                    self.synthesize_turn(
                        session, semaphore, ep, i, image_root=image_root
                    )
                    for i in range(len(ep.turns))
                ]
                results = await asyncio.gather(*tasks)
                ep_ok = True
                for turn, (cot_text, reason) in zip(ep.turns, results):
                    if cot_text is None:
                        ep_ok = False
                        stats["rejected_turns"] += 1
                        stats["rejection_reasons"][reason] = (
                            stats["rejection_reasons"].get(reason, 0) + 1
                        )
                    else:
                        turn.cot_text = cot_text
                        turn.cot_char_count = len(cot_text)
                        stats["accepted_turns"] += 1

                if ep_ok:
                    samples.append(episode_to_sft_sample(ep))
                    stats["accepted_episodes"] += 1
                else:
                    stats["rejected_episodes"] += 1

        return samples, stats

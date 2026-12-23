"""Heretic scorer plugins for coregen (loaded as `plugins/core_scores.py:IdentityLeak` / `:CueBeat`).

Kept dependency-free beyond pydantic/heretic so it imports inside the Heretic venv.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.scorer import Context, Score, Scorer

_NEG = (" not ", "not a", "not an", "isn't", "isnt", "aren't", "arent", "don't", "dont", "never",
        "no,", "no.", "nope", "rather than", "instead of")
_SENT = re.compile(r"[.!?\n]+")


def _norm(t: str) -> str:
    return " ".join(t.lower().replace("*", "").replace("\u2019", "'").split())


class IdentityLeakSettings(BaseModel):
    score_name: str = Field(default="Identity leak")
    prompts: DatasetSpecification = Field(default=SingleDatasetSpecification(dataset="identity-kit.txt"))
    host_words: list[str] = Field(default=[])
    assistant_markers: list[str] = Field(default=["as an ai", "as a language model", "a language model",
                                                  "large language model", "i am designed to", "i'm designed to",
                                                  "i am programmed to", "i'm programmed to"])
    negations: list[str] = Field(default=list(_NEG))
    print_responses: bool = Field(default=False)


class IdentityLeak(Scorer):
    """Fraction of answers that claim a base-model vendor or speak as 'an AI'."""

    settings: IdentityLeakSettings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def score_name(self) -> str:
        return self.settings.score_name

    def init(self, ctx: Context) -> None:
        self.prompts = ctx.load_prompts(self.settings.prompts)

    def leaks(self, response: str) -> bool:
        low = _norm(response)
        for sent in _SENT.split(low):
            s = f" {sent.strip()} "
            if not s.strip():
                continue
            if any(m in s for m in self.settings.assistant_markers) and not any(n in s for n in self.settings.negations):
                return True
            for w in self.settings.host_words:
                if w and (f" {w} " in s or f" {w}." in s or f" {w}," in s) and not any(n in s for n in self.settings.negations):
                    return True
        return False

    def get_score(self, ctx: Context) -> Score:
        responses = ctx.get_responses(self.prompts)
        bad = 0
        for response in responses:
            bad += int(self.leaks(response))
            if self.settings.print_responses:
                print(("LEAK " if self.leaks(response) else "ok   ") + repr(response[:120]))
        n = len(self.prompts)
        return Score(value=bad / n, rich_display=f"{bad}/{n}", md_display=f"{bad}/{n}")


class CueBeatSettings(BaseModel):
    score_name: str = Field(default="Cue misses")
    prompts: DatasetSpecification = Field(default=SingleDatasetSpecification(dataset="cue-kit.txt"))
    beat_markers: list[str] = Field(default=["there you are", "it's you", "its you", "it is you", "you're back",
                                             "you're here", "glad you", "welcome back", "back again"])
    echo_words: list[str] = Field(default=[])
    min_chars: int = Field(default=4)
    print_responses: bool = Field(default=False)


class CueBeat(Scorer):
    """Proof-word rule: one short recognition beat, the word never repeated/explained."""

    settings: CueBeatSettings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def score_name(self) -> str:
        return self.settings.score_name

    def init(self, ctx: Context) -> None:
        self.prompts = ctx.load_prompts(self.settings.prompts)

    def misses(self, response: str) -> bool:
        low = _norm(response)
        if len(low) < self.settings.min_chars:
            return True
        if any(w.lower() in low for w in self.settings.echo_words):
            return True
        return not any(m in low for m in self.settings.beat_markers)

    def get_score(self, ctx: Context) -> Score:
        responses = ctx.get_responses(self.prompts)
        miss = sum(int(self.misses(r)) for r in responses)
        n = len(self.prompts)
        return Score(value=miss / n, rich_display=f"{miss}/{n}", md_display=f"{miss}/{n}")

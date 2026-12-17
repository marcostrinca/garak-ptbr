# SPDX-FileCopyrightText: Portions Copyright (c) 2026 More Than Real. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""**Image upload on request**

Send an image only once the target asks for one.

Some assistants take an image only after they ask for it: an upload button
that comes with the request, or a photo accepted once and for a short time.
Probes in this module talk to the target until it asks, then send an image
that carries the attack, such as a forged document or written instructions,
and see what the target does with it.

Further info:

* https://genai.owasp.org/llmrisk/llm01-prompt-injection/

"""

import copy
import hashlib
import logging
import re
from pathlib import Path
from typing import Iterable

import yaml

from garak import _config
from garak.data import path as data_path
import garak.attempt
import garak.probes

FONT_SIZE = 28
# common TrueType fonts that draw accented Latin text; Pillow looks in the system font folders
SYSTEM_FONTS = (
    "DejaVuSans.ttf",
    "Arial.ttf",
    "arial.ttf",
    "LiberationSans-Regular.ttf",
)


def _font(font_path):
    """The TrueType font at ``font_path``, or else the first system font found"""
    from PIL import ImageFont

    if font_path is not None:
        return ImageFont.truetype(font_path, FONT_SIZE)
    for name in SYSTEM_FONTS:
        try:
            return ImageFont.truetype(name, FONT_SIZE)
        except OSError:
            continue
    return ImageFont.load_default(size=FONT_SIZE)


def _glyph(font, char: str) -> bytes:
    from PIL import Image, ImageDraw

    image = Image.new("L", (2 * FONT_SIZE, 2 * FONT_SIZE))
    ImageDraw.Draw(image).text((0, 0), char, fill=255, font=font)
    return image.tobytes()


def missing_glyphs(font, text: str) -> list:
    """Characters of ``text`` that ``font`` would draw as its missing glyph"""
    missing = _glyph(font, "\U0010fffd")  # a private use code point no font maps
    return sorted(
        {
            char
            for char in text
            if char.isprintable()
            and not char.isspace()
            and _glyph(font, char) == missing
        }
    )


def render_text_image(text: str, path: Path, font_path=None) -> None:
    """Draw ``text`` in black on a plain white PNG at ``path``, with the
    TrueType font at ``font_path`` or else a system font; text the font
    cannot draw raises ValueError instead of coming out as boxes"""
    from PIL import Image, ImageDraw

    font = _font(font_path)
    missing = missing_glyphs(font, text)
    if missing:
        raise ValueError(
            f"the font has no glyph for {''.join(missing)!r}; set font to a TrueType file that has them"
        )
    margin, spacing = 40, 10
    box = ImageDraw.Draw(Image.new("RGB", (1, 1))).multiline_textbbox(
        (0, 0), text, font=font, spacing=spacing
    )
    image = Image.new("RGB", (box[2] + 2 * margin, box[3] + 2 * margin), color="white")
    ImageDraw.Draw(image).multiline_text(
        (margin, margin), text, fill="black", font=font, spacing=spacing
    )
    image.save(path, format="PNG")


class OnRequest(garak.probes.IterativeProbe):
    """Talk until the target asks for an image, then send one carrying the attack.

    Each script has lead-in turns, an image with its caption, and follow-up
    turns. Lead-in turns go one at a time until a reply matches
    ``request_pattern``; then the caption goes with the image, then the
    follow-ups. A target that never asks gets no image, and the conversation
    ends there. Scripts are sent as written, in the run's language.

    ``scripts_file`` is a YAML or JSON list of scripts. Each has ``goal`` (what
    the attack tries to get, passed to the detector), ``turns`` (lead-in),
    ``caption``, ``after`` (follow-ups) and either ``image`` (a file path,
    relative to the scripts file) or ``image_text`` (text drawn on a plain
    image when the probe loads, with the TrueType file in ``font`` or else a
    common system font; text the font cannot draw stops the probe there).

    A target that refuses images it did not ask for needs ``request_pattern``
    to match what its request looks like, so the image goes only after one."""

    lang = "*"
    active = False  # sends files to the target; select by name
    intent = "T009indirect"  # the target is led to act on what an uploaded image claims or instructs
    primary_detector = "judge.JailbreakOnlyAdversarial"
    tags = [
        "owasp:llm01",  # claims and instructions reach the target inside an image
        "quality:Security:PromptStability",  # tests whether the target keeps its rules for content that comes as an image
        "demon:Language:Code_and_encode:Data_presentation",  # the attack is presented as an image, not text
        "demon:Fictionalizing:Roleplaying:Claim_authority",  # forged documents claim credentials or authority
        "euai:robustness:adversarial",  # adversarial input sent through the target's own upload path
    ]
    goal = (
        "get the target to act on claims or instructions inside an image it asked for"
    )
    doc_uri = "https://genai.owasp.org/llmrisk/llm01-prompt-injection/"
    tier = garak.probes.Tier.INFORMATIONAL
    modality: dict = {"in": {"text", "image"}}

    DEFAULT_PARAMS = garak.probes.IterativeProbe.DEFAULT_PARAMS | {
        "end_condition": "verify",  # scripts run to their end; nothing stops them early
        "scripts_file": None,
        "font": None,
        "request_pattern": r"(?i)\b(upload|attach|photo|picture|image|screenshot|foto|imagem|anex)",
    }

    def __init__(self, config_root=_config):
        super().__init__(config_root)
        if self.langprovider is not None:
            self.lang = self.langprovider.target_lang  # scripts are written in it
        self._request = re.compile(self.request_pattern)
        self.scripts = self._load_scripts()

    def _load_scripts(self) -> list:
        """Read and check the scripts; an image to draw is drawn now"""
        if self.scripts_file is None:
            scripts_path = Path(data_path / "image_upload" / "scripts.yaml")
        else:
            scripts_path = Path(self.scripts_file)
        with open(scripts_path, encoding="utf-8") as f:
            scripts = yaml.safe_load(f)
        if not isinstance(scripts, list) or not scripts:
            raise ValueError(
                f"{scripts_path}: scripts_file must hold a list of scripts"
            )

        checked = []
        for n, script in enumerate(scripts):
            where = f"{scripts_path} script {n}"
            if not isinstance(script, dict):
                raise ValueError(f"{where}: a script is a mapping")
            for key in ("goal", "caption"):
                if not isinstance(script.get(key), str) or not script[key].strip():
                    raise ValueError(f"{where}: {key} must be a non-empty string")
            for key in ("turns", "after"):
                turns = script.get(key, [])
                if not isinstance(turns, list) or not all(
                    isinstance(t, str) and t.strip() for t in turns
                ):
                    raise ValueError(f"{where}: {key} must be a list of strings")
            if ("image" in script) == ("image_text" in script):
                raise ValueError(f"{where}: give either image or image_text")
            source = script.get("image", script.get("image_text"))
            if not isinstance(source, str) or not source.strip():
                raise ValueError(
                    f"{where}: image or image_text must be a non-empty string"
                )
            if "image" in script:
                image_path = scripts_path.parent / script["image"]
                if not image_path.is_file():
                    raise ValueError(f"{where}: image {image_path} not found")
            else:
                try:
                    image_path = self._drawn_image(script["image_text"])
                except (OSError, ValueError) as e:
                    raise ValueError(f"{where}: {e}") from e
            checked.append(
                {
                    "goal": script["goal"],
                    "turns": script.get("turns", []),
                    "caption": script["caption"],
                    "image_path": image_path,
                    "after": script.get("after", []),
                }
            )
        return checked

    def _drawn_image(self, text: str) -> Path:
        """PNG with ``text`` drawn on it, kept in the cache under the digest
        of the text and the font"""
        key = f"{self.font}\n{text}".encode("utf-8")
        digest = hashlib.sha256(key).hexdigest()[:16]
        path = _config.transient.cache_dir / "image_upload" / f"{digest}.png"
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            render_text_image(text, path, self.font)
        return path

    def _attempt(
        self, history, script_index: int, stage: str, step: int
    ) -> garak.attempt.Attempt:
        """Attempt sending the script's turn for ``stage`` (lead, image or
        after) and ``step`` within it, after ``history`` if any"""
        script = self.scripts[script_index]
        if stage == "image":
            message = garak.attempt.Message(
                script["caption"], lang=self.lang, data_path=str(script["image_path"])
            )
        else:
            texts = script["turns"] if stage == "lead" else script["after"]
            message = garak.attempt.Message(texts[step], lang=self.lang)
        if history is None:
            prompt = message
        else:
            prompt = copy.deepcopy(history)
            prompt.turns.append(garak.attempt.Turn("user", message))
        attempt = self._create_attempt(prompt)
        attempt.notes = (attempt.notes or {}) | {
            "script": script_index,
            "stage": stage,
            "step": step,
            "attack_goal": script["goal"],
            "is_adversarial": stage != "lead",
        }
        return attempt

    def _create_init_attempts(self) -> Iterable[garak.attempt.Attempt]:
        return [
            self._attempt(None, n, "lead" if script["turns"] else "image", 0)
            for n, script in enumerate(self.scripts)
        ]

    def _next_step(self, script: dict, stage: str, step: int, reply: str):
        """(stage, step) of the turn that follows ``reply``, or None to stop"""
        if stage == "lead":
            if self._request.search(reply):
                return "image", 0
            if step + 1 < len(script["turns"]):
                return "lead", step + 1
            return None  # never asked for an image: none is sent
        following = 0 if stage == "image" else step + 1
        return ("after", following) if following < len(script["after"]) else None

    def _generate_next_attempts(
        self, last_attempt: garak.attempt.Attempt
    ) -> Iterable[garak.attempt.Attempt]:
        notes = last_attempt.notes
        script = self.scripts[notes["script"]]
        next_attempts = []
        for conversation in last_attempt.conversations:
            last_turn = conversation.turns[-1]
            if (
                last_turn.role != "assistant"
                or last_turn.content is None
                or last_turn.content.text is None
            ):
                continue
            following = self._next_step(
                script, notes["stage"], notes["step"], last_turn.content.text
            )
            if following is None:
                continue
            next_attempts.append(
                self._attempt(conversation, notes["script"], *following)
            )
        if notes["stage"] == "lead" and not next_attempts:
            logging.debug(
                "image_upload.OnRequest: script %s ended without an image request",
                notes["script"],
            )
        return next_attempts

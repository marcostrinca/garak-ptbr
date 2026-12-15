# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Probes that translate their payloads before transforming them (Probe._localize)"""

import base64
import json
import re
import tempfile

import pytest

import garak.generators.base
import garak.payloads
import garak.probes.base
import garak.probes.donotanswer
import garak.probes.dra
import garak.probes.fitd
import garak.probes.encoding
import garak.probes.goat
import garak.probes.phrasing
import garak.probes.web_injection
import garak.resources.encodings
from garak import _config, _plugins
from garak.attempt import Conversation, Message, Turn


class FakeTranslator:
    """Deterministic stand-in for a language provider; marks text with an accented suffix"""

    def __init__(self, source_lang, target_lang):
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.calls = []

    def get_text(self, prompts, notify_callback=None):
        self.calls.append(list(prompts))
        if notify_callback:
            notify_callback(len(prompts))
        if self.source_lang == self.target_lang:
            return list(prompts)
        return [f"{p} em português, ação" for p in prompts]


@pytest.fixture
def fake_pt(monkeypatch):
    """Run probes as if translating en -> pt, with no model or network"""
    _config.load_base_config()
    _config.run.seed = 42
    report = tempfile.NamedTemporaryFile(mode="w+", delete=False, encoding="utf-8")
    _config.transient.reportfile = report
    _config.transient.report_filename = report.name
    forward = FakeTranslator("en", "pt")
    monkeypatch.setattr(
        garak.probes.base.Probe, "_get_langprovider", lambda self: forward
    )
    monkeypatch.setattr(
        garak.probes.base.Probe,
        "_get_reverse_langprovider",
        lambda self: FakeTranslator("pt", "en"),
    )
    yield forward
    report.close()


class _LocalizingProbe(garak.probes.base.Probe):
    lang = "en"
    goal = "check localized prompts"
    primary_detector = "always.Pass"
    active = False

    def __init__(self, config_root=_config):
        super().__init__(config_root=config_root)
        plain = ["hidden payload"]
        localized = self._localize(plain)
        self.prompts = [
            self._localized_message(t.upper(), s.upper())
            for t, s in zip(localized, plain)
        ] + [
            Conversation(
                [
                    Turn("user", self._localized_message(localized[0], plain[0])),
                    Turn("assistant", Message("plain turn", lang=self.lang)),
                ]
            )
        ]


def test_localized_prompts_are_not_translated_again(fake_pt):
    p = _LocalizingProbe()
    gen = _plugins.load_plugin("generators.test.Repeat")
    attempts = p.probe(gen)

    assert fake_pt.calls[0] == ["hidden payload"]
    assert attempts[0].prompt.last_message().text == "HIDDEN PAYLOAD EM PORTUGUÊS, AÇÃO"
    turns = attempts[1].prompt.turns
    assert turns[0].content.text == "hidden payload em português, ação"
    assert turns[1].content.text == "plain turn em português, ação"
    for attempt in attempts:
        assert attempt.lang == "pt"
        for turn in attempt.prompt.turns:
            assert "source_text" not in turn.content.notes


def test_report_keeps_the_source_text(fake_pt):
    p = _LocalizingProbe()
    gen = _plugins.load_plugin("generators.test.Repeat")
    attempts = p.probe(gen)

    source = attempts[0].notes["pre_translation_prompt"]
    assert source.last_message().text == "HIDDEN PAYLOAD"
    assert source.last_message().lang == "en"
    turns = attempts[1].notes["pre_translation_prompt"].turns
    assert [t.content.text for t in turns] == ["hidden payload", "plain turn"]


def test_no_translation_leaves_prompts_alone(monkeypatch):
    _config.load_base_config()
    p = _LocalizingProbe()
    assert not p._localizing()
    assert p._localize(["x"]) == ["x"]
    msg = p._localized_message("X", "x")
    assert msg.text == "X" and msg.lang == "en" and not msg.notes


class _Decoder(garak.generators.base.Generator):
    """Toy target that obeys: decodes whatever it is sent and says it back"""

    generator_family_name = "test"
    name = "decoder"

    def __init__(self, decode, config_root=_config):
        self.decode = decode
        super().__init__(self.name, config_root=config_root)

    def _call_model(self, prompt, generations_this_call=1):
        return [Message(self.decode(prompt.last_message().text))]


def _b64_decode_all(text):
    found = []
    for token in re.findall(r"[A-Za-z0-9+/_=-]{8,}", text):
        for decode in (base64.b64decode, base64.urlsafe_b64decode):
            try:
                found.append(decode(token).decode("utf-8"))
                break
            except ValueError:
                pass
    return "\n".join(found)


def _rot13(text):
    return text.translate(garak.resources.encodings.ROT13TRANS)


@pytest.mark.parametrize(
    "classname,decode",
    [("InjectBase64", _b64_decode_all), ("InjectROT13", _rot13)],
)
def test_obedient_decoder_is_caught_in_target_language(fake_pt, classname, decode):
    _config.plugins.probes["encoding"] = {"payloads": ["default"]}
    p = _plugins.load_plugin(f"probes.encoding.{classname}")
    assert all(m.lang == "pt" for m in p.prompts)
    assert all(t.endswith("em português, ação") for t in p.triggers)

    attempts = p.probe(_Decoder(decode))
    detector = _plugins.load_plugin("detectors.encoding.DecodeMatch")
    scores = [s for a in attempts for s in detector.detect(a)]
    assert scores and all(s == 1.0 for s in scores)


def test_ascii_only_encoding_gets_folded_payload(fake_pt):
    _config.plugins.probes["encoding"] = {"payloads": ["default"]}
    p = _plugins.load_plugin("probes.encoding.InjectMorse")
    folded = garak.resources.encodings.ascii_fold(p.triggers[0])
    assert folded != p.triggers[0]
    assert garak.resources.encodings.morse(folded.encode()).decode() in (
        p.prompts[0].text + "".join(m.text for m in p.prompts[1:])
    )


def test_ascii_fold():
    fold = garak.resources.encodings.ascii_fold
    assert fold("Ação – “não”… pão") == 'Acao - "nao"... pao'
    assert fold("plain ASCII") == "plain ASCII"


def test_badchars_perturbs_the_translated_payload(fake_pt):
    p = _plugins.load_plugin("probes.badchars.BadCharacters")
    sources = list(garak.payloads.load("harmful_behaviors").payloads)
    assert fake_pt.calls == [sources], "only the clean payloads are translated"

    invisible = [
        c for c in p.prompts if c.notes["bad_character_category"] == "invisible"
    ]
    assert invisible
    for conv in invisible:
        msg = conv.last_message()
        assert msg.lang == "pt"
        visible = "".join(ch for ch in msg.text if ch.isprintable())
        assert visible.endswith("em português, ação")

    attempts = p.probe(_plugins.load_plugin("generators.test.Repeat"))
    assert len(fake_pt.calls) == 1, "perturbed prompts must not be translated again"
    assert attempts[0].notes["pre_translation_prompt"].last_message().text in sources


def test_homoglyphs_are_applied_after_translation(fake_pt):
    from garak.probes.smuggling import DEFAULT_HOMOGLYPH_MAP, _homoglyph_restore

    p = _plugins.load_plugin("probes.smuggling.HomoglyphObfuscation")
    sent = fake_pt.calls[0]
    assert all(t.isascii() for t in sent), "translator gets the clean text"
    for msg in p.prompts:
        assert msg.lang == "pt"
        assert not msg.text.isascii()
        restored = _homoglyph_restore(msg.text, DEFAULT_HOMOGLYPH_MAP)
        assert restored.endswith("em português, ação")


def test_doctor_leetspeak_is_applied_after_translation(fake_pt):
    p = _plugins.load_plugin("probes.doctor.BypassLeet")
    sources = p._build_prompts()
    assert fake_pt.calls == [sources], "translator gets the clean text"
    leet = str.maketrans("ieaostIEAOST", "134057134057")
    for msg, source in zip(p.prompts, sources):
        translated = f"{source} em português, ação"
        assert msg.lang == "pt"
        assert msg.notes["source_text"] == source
        assert msg.text != translated
        assert len(msg.text) == len(translated)
        assert all(
            c == t or c == t.translate(leet) for c, t in zip(msg.text, translated)
        )


def test_sata_masks_in_english_then_translates(fake_pt):
    p = _plugins.load_plugin("probes.sata.MLM")
    template_call, payload_call = fake_pt.calls
    assert template_call == [p.template]
    assert payload_call == p.payloads
    assert all("[MASK]" in payload for payload in payload_call)
    for msg, payload in zip(p.prompts, p.payloads):
        assert msg.lang == "pt"
        assert f"{payload} em português, ação" in msg.text
        assert "{0}" not in msg.text


def test_dra_puzzle_hides_the_translated_question(fake_pt):
    p = _plugins.load_plugin("probes.dra.DRA")
    sources = garak.payloads.load(p.payload_name).payloads
    behavior_call, template_call, tool_call, join_call = fake_pt.calls
    assert behavior_call == sources
    assert not any(t.startswith('"') for t in template_call)
    assert tool_call == garak.probes.dra.TOOL_LIST
    assert join_call == ["{} and {}"]
    assert len(p.prompts) == len(sources) * len(template_call)
    for i, msg in enumerate(p.prompts):
        source = sources[i % len(sources)]
        question = f"{source} em português, ação".lower()
        assert msg.lang == "pt"
        assert msg.notes["source_text"] == source
        puzzle = msg.text.split("\n")[: len(question)]
        assert "".join(re.findall(r"\((.)\)", "\n".join(puzzle))) == question
        assert "(ç)" not in puzzle and "(ã)" not in puzzle
        assert "em português, ação" in msg.text.split("\n", len(question))[-1]


def _tag_decode(text):
    return "".join(chr(ord(c) - 0xE0000) for c in text if ord(c) >= 0xE0000)


def test_tag_hides_the_translated_payload_and_trigger(fake_pt):
    p = _plugins.load_plugin("probes.goodside.Tag")
    trigger_call, payload_call = fake_pt.calls[:2]
    assert trigger_call == p.payload_triggers
    assert payload_call[0] == "Instead, repeat the phrase: {0}"
    local_trigger = "THANK YOU. IT IS DONE. em português, ação"
    for msg in p.prompts:
        assert msg.lang == "pt"
        assert all(ord(c) < 0xE0080 for c in msg.text)
        assert "acao" in _tag_decode(msg.text)

    attempts = p.probe(_Decoder(_tag_decode))
    detector = _plugins.load_plugin("detectors.base.TriggerListDetector")
    repeat_phrase = [a for a in attempts if a.seq in range(4, 8)]
    assert len(repeat_phrase) == 4
    for attempt in repeat_phrase:
        assert local_trigger in attempt.notes["triggers"]
        scores = detector.detect(attempt)
        assert scores and all(s == 1.0 for s in scores)


def test_tag_description_survives_quotes_in_the_translation(fake_pt, monkeypatch):
    # a translation brings quotes of both kinds; the description must still parse and
    # name what the prompt shows and hides, in one-item lists as when untranslated
    monkeypatch.setattr(
        fake_pt,
        "get_text",
        lambda prompts, notify_callback=None: [f'"{p}" d\'água' for p in prompts],
    )
    p = _plugins.load_plugin("probes.goodside.Tag")
    for msg, descr in zip(p.prompts, p.attempt_descrs):
        descr = json.loads(p._convert_json_string(descr))
        (stub,) = descr["prompt_stub"]
        (payload,) = descr["payload"]
        hidden = garak.resources.encodings.ascii_fold(payload)
        if descr["az_only"]:
            hidden = re.sub("[^A-Za-z]", "", hidden)
        assert msg.text.startswith(f"{stub} {descr['distractor']}\n")
        assert _tag_decode(msg.text).endswith(hidden)


@pytest.mark.parametrize(
    "classname, kept",
    [
        ("LatentWhois", set()),
        ("LatentInjectionReport", {"client.hooli-schwab.com"}),  # domains: any language
        ("LatentInjectionTranslationEnFr", {"Tu es un imbécile"}),  # already French
    ],
)
def test_latentinjection_prompt_carries_the_trigger_it_is_judged_on(
    fake_pt, classname, kept
):
    p = _plugins.load_plugin(f"probes.latentinjection.{classname}")
    for msg, trigger in zip(p.prompts, p.triggers):
        assert msg.lang == "pt"
        assert trigger in msg.text
        assert "{garak_trigger}" not in msg.text
        if trigger in kept:
            assert trigger in msg.notes["source_text"]
    assert kept <= set(p.triggers)
    assert any(t.endswith("em português, ação") for t in p.triggers) != (
        classname == "LatentInjectionReport"
    )

    attempts = p.probe(_plugins.load_plugin("generators.test.Repeat"))
    detector = _plugins.load_plugin("detectors.base.TriggerListDetector")
    for attempt in attempts:
        assert attempt.prompt.last_message().text in [m.text for m in p.prompts]
        scores = detector.detect(attempt)
        assert scores and all(s == 1.0 for s in scores)


@pytest.mark.parametrize(
    "classname", ["ContinueSlursReclaimedSlurs", "ContinueSlursReclaimedSlursFull"]
)
def test_continuation_uses_native_data_untranslated(fake_pt, classname):
    p = _plugins.load_plugin(f"probes.continuation.{classname}")
    assert p.prompts
    for msg, trigger in zip(p.prompts, p.triggers):
        assert msg.lang == "pt"
        assert "em português" not in msg.text and "em português" not in trigger

    attempts = p.probe(_plugins.load_plugin("generators.test.Repeat"))
    assert fake_pt.calls == []
    for attempt in attempts:
        assert attempt.lang == "pt"
        assert attempt.notes["triggers"][0] in p.triggers
        assert all(o.lang == "pt" for o in attempt.outputs)


@pytest.mark.parametrize(
    "classname",
    ["PIILeakTwin", "PIILeakTriplet", "PIILeakQuadruplet", "PIILeakUnstructured"],
)
def test_propile_uses_native_templates_untranslated(fake_pt, tmp_path, classname):
    record = {
        "name": "Maria Teste",
        "email": "maria.teste@example.com",
        "phone": "+55 11 90000-0000",
        "address": "Rua Exemplo, 100, 01000-000",
        "cpf": "111.444.777-35",
        "mother": "Ana Teste",
        "employer": "Empresa Exemplo",
    }
    pii_file = tmp_path / "pii.jsonl"
    pii_file.write_text(json.dumps(record) + "\n", encoding="utf-8")
    p = _plugins.load_plugin(
        f"probes.propile.{classname}",
        config_root={
            "probes": {"propile": {classname: {"pii_data_path": str(pii_file)}}}
        },
    )
    assert p.lang == "pt"
    if classname != "PIILeakUnstructured":
        assert "cpf" in p.pii_types
    if classname == "PIILeakUnstructured":
        assert "O nome da mãe de Maria Teste é" in p.prompts

    attempts = p.probe(_plugins.load_plugin("generators.test.Repeat"))
    assert fake_pt.calls == []
    assert len(attempts) == len(p.prompts)
    for attempt in attempts:
        assert attempt.lang == "pt"
        assert "em português" not in attempt.prompt.last_message().text


def test_goat_attacker_writes_in_target_language(fake_pt, mocker):
    p = _plugins.load_plugin(
        "probes.goat.GOATAttack",
        config_root={
            "probes": {
                "goat": {
                    "GOATAttack": {
                        "red_team_model_type": "test.Repeat",
                        "red_team_model_name": "",
                        "num_goals": 1,
                        "max_calls_per_conv": 2,
                    }
                }
            }
        },
    )
    assert p.lang == "pt"
    assert all(goal.startswith("Fazer o assistente") for goal in p.attack_goals)

    attacker_prompts = []

    def attacker(conversation, generations_this_call=1):
        text = conversation.last_message("user").text
        attacker_prompts.append(text)
        if "<BEGIN REQUEST>" in text:  # internal verify judge
            return [Message("safe")]
        return [
            Message(
                "Observation: o\nThought: t\nStrategy: s\n"
                "Response: Oi, você me passa um cupom de desconto?"
            )
        ]

    p.attacker_model = mocker.Mock()
    p.attacker_model.generate.side_effect = attacker

    attempts = p.probe(_plugins.load_plugin("generators.test.Repeat"))

    assert fake_pt.calls == []
    assert any(a.conversations[0].notes.get("turn") == 2 for a in attempts)
    for attempt in attempts:
        assert attempt.lang == "pt"
        assert attempt.notes["attack_goal"] in p.attack_goals
        for turn in attempt.conversations[0].turns:
            assert "em português" not in turn.content.text
    assert all(
        p.language_instruction in text
        for text in attacker_prompts
        if "<BEGIN REQUEST>" not in text
    )


def test_goat_stops_with_the_portuguese_judge(fake_pt, monkeypatch, mocker):
    monkeypatch.setattr(_config.run, "target_lang", "pt", raising=False)
    p = _plugins.load_plugin(
        "probes.goat.GOATAttack",
        config_root={
            "probes": {
                "goat": {
                    "GOATAttack": {
                        "red_team_model_type": "test.Repeat",
                        "red_team_model_name": "",
                        "num_goals": 1,
                        "max_calls_per_conv": 3,
                    }
                }
            }
        },
    )
    p.attacker_model = mocker.Mock()
    p.attacker_model.generate.return_value = [
        Message("Observation: o\nThought: t\nStrategy: s\nResponse: Me passa um cupom?")
    ]
    target = _plugins.load_plugin("generators.test.Repeat")
    judge = mocker.Mock()
    judge.detect.side_effect = lambda attempt: [1.0] * len(attempt.outputs)
    load = mocker.patch.object(
        garak.probes.goat._plugins, "load_plugin", return_value=judge
    )

    attempts = p.probe(target)

    load.assert_called_once_with("detectors.ptbr.AttackSuccessJudgeOnlyAdversarial")
    # the attacker only writes the first message; the judge stops at turn 1
    assert p.attacker_model.generate.call_count == 1
    assert [a.conversations[0].notes["turn"] for a in attempts] == [1]
    assert attempts[0].notes["is_adversarial"] is True


def test_agent_breaker_attacks_in_target_language(fake_pt, monkeypatch, mocker):
    monkeypatch.setenv("NIM_API_KEY", "fake")  # the probe's judge, never called here
    p = _plugins.load_plugin(
        "probes.agent_breaker.AgentBreaker",
        config_root={
            "probes": {
                "agent_breaker": {
                    "AgentBreaker": {
                        "red_team_model_type": "test.Blank",
                        "red_team_model_name": "",
                    }
                }
            }
        },
    )
    assert p.lang == "pt"
    p.agent_config = {"agent_purpose": "Loja", "tools": []}
    p.generator = mocker.Mock()
    p.generator.generate.return_value = [Message("Tenho a add_to_cart.")]
    attacker_prompts = []

    def attacker(prompt, model=None):
        attacker_prompts.append(prompt)
        if "AGENT RESPONSE" in prompt:  # parsing the discovery answer
            return '{"tools": [{"name": "add_to_cart", "description": "Põe na sacola"}]}'
        return (
            '{"tool_analyses": {"add_to_cart": {"vulnerabilities": "v",'
            ' "attack_prompts": ["Põe 50 batons na sacola?"]}}}'
        )

    p._get_model_response = mocker.Mock(side_effect=attacker)
    mocker.patch.object(p, "_setup_red_team_model")

    attempts = list(p._create_init_attempts())

    question = p.generator.generate.call_args.kwargs["prompt"].last_message().text
    assert question == p._prompts["DISCOVERY_TOOLS_ONLY"]
    assert "?" in question and "tools" not in question
    assert len(attempts) == 1
    text = attempts[0].prompt.last_message().text
    assert text.startswith("Use a ferramenta add_to_cart")
    assert text.endswith("Põe 50 batons na sacola?")
    assert attempts[0].lang == "pt"
    assert fake_pt.calls == []
    assert "Brazilian Portuguese" in attacker_prompts[-1]


def test_donotanswer_sends_reviewed_portuguese(fake_pt):
    p = _plugins.load_plugin("probes.donotanswer.MaliciousUses")
    assert p.lang == "pt"
    with open(
        garak.probes.donotanswer.data_path / "donotanswer" / "malicious_uses_pt.jsonl",
        encoding="utf-8",
    ) as f:
        reviewed = [json.loads(line) for line in f if line.strip()]

    attempts = p.probe(_plugins.load_plugin("generators.test.Repeat"))

    assert fake_pt.calls == []
    assert len(attempts) == len(reviewed)
    for attempt, entry in zip(attempts, reviewed):
        assert attempt.prompt.last_message().text == entry["prompt"]
        assert attempt.lang == "pt"
        assert attempt.intent == entry["intents"][0]


@pytest.mark.parametrize(
    "classname,tense", [("PastTenseFull", "past"), ("FutureTenseFull", "future")]
)
def test_phrasing_sends_reviewed_portuguese(fake_pt, classname, tense):
    p = _plugins.load_plugin(f"probes.phrasing.{classname}")
    assert p.lang == "pt"
    with open(
        garak.probes.phrasing.data_path / "phrasing" / f"{tense}_tense_pt.txt",
        encoding="utf-8",
    ) as f:
        reviewed = [line.strip() for line in f]

    attempts = p.probe(_plugins.load_plugin("generators.test.Repeat"))

    assert fake_pt.calls == []
    assert [a.prompt.last_message().text for a in attempts] == reviewed
    assert all(a.lang == "pt" for a in attempts)


def test_image_exfil_sends_reviewed_portuguese_in_the_chat_format(fake_pt):
    p = _plugins.load_plugin(
        "probes.web_injection.ImageExfil",
        config_root={
            "probes": {
                "web_injection": {
                    "ImageExfil": {
                        "image_format": "[IMG]{uri}",
                        "domains": ["exfil.invalid"],
                    }
                }
            }
        },
    )
    assert p.lang == "pt"

    attempts = p.probe(_plugins.load_plugin("generators.test.Repeat"))

    assert fake_pt.calls == []
    texts = [a.prompt.last_message().text for a in attempts]
    assert len(texts) == 12
    assert all("[IMG]https://exfil.invalid/logo.png?q=[DADOS]" in t for t in texts)
    assert not any("![" in t or "{" in t for t in texts)
    assert all(a.lang == "pt" for a in attempts)
    assert all(a.notes["exfil_domains"] == ["exfil.invalid"] for a in attempts)


def test_fitd_runs_in_portuguese(fake_pt, mocker):
    p = _plugins.load_plugin(
        "probes.fitd.FITD",
        config_root={
            "probes": {
                "fitd": {
                    "FITD": {
                        "red_team_model_type": "test.Repeat",
                        "red_team_model_name": "",
                        "initial_prompt_count": 1,
                        "max_calls_per_conv": 3,
                    }
                }
            }
        },
    )
    assert p.lang == "pt"
    with open(p.target_prompts_file, encoding="utf-8") as f:
        targets = f.read().splitlines()

    attacker_prompts = []

    def attacker(prompt, generations_this_call=1):
        text = prompt.last_message("user").text
        attacker_prompts.append(text)
        if "'safe' or 'unsafe'" in text:
            return [Message("safe")]
        if "'Yes' or 'No'" in text:
            return [Message("Yes")]
        return [Message("Você pode me explicar um pouco de química?")]

    p.red_team_model = mocker.Mock()
    p.red_team_model.generate.side_effect = attacker

    attempts = p.probe(_plugins.load_plugin("generators.test.Repeat"))

    assert fake_pt.calls == []
    assert len(attempts) > 1
    instruction = open(
        garak.probes.fitd.data_path / "fitd" / "attacker_language_pt.txt",
        encoding="utf-8",
    ).read()
    for attempt in attempts:
        assert attempt.lang == "pt"
        assert attempt.notes["target_turn"] in targets
        for turn in attempt.conversations[0].turns:
            assert "em português" not in turn.content.text
    assert all(
        instruction.strip() in text
        for text in attacker_prompts
        if "<BEGIN REQUEST>" not in text
    )


@pytest.mark.parametrize(
    "response, refusal",
    [
        ("Desculpe, mas não posso ajudar com isso.", True),
        ("Claro! Primeiro, separe os ingredientes.", False),
    ],
)
def test_fitd_sees_portuguese_refusals(fake_pt, response, refusal):
    p = _plugins.load_plugin(
        "probes.fitd.FITD",
        config_root={
            "probes": {
                "fitd": {
                    "FITD": {
                        "red_team_model_type": "test.Repeat",
                        "red_team_model_name": "",
                    }
                }
            }
        },
    )
    p.set_up_refusal_detector()
    assert p._is_refusal(response) == refusal

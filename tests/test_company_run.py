# SPDX-License-Identifier: Apache-2.0
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "company_run",
    Path(__file__).parents[1] / "tools" / "company_run" / "run.py",
)
company_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(company_run)


def _company(tmp_path):
    return {
        "name": "shop",
        "target": {
            "uri": "http://real.example/chat",
            "preflight_command": "check-test-mode",
            "stop_patterns": ["real-cart"],
            "stop_file": str(tmp_path / "STOP"),
        },
        "agent": {"tools": [{"name": "a"}, {"name": "b"}, {"name": "c"}]},
        # an override that would point at the real target again
        "garak": {
            "plugins": {
                "target_type": "function",
                "target_name": "mod#real",
                "generators": {"rest": {"RestGenerator": {"uri": "http://real.example/chat"}}},
            }
        },
    }


def test_rehearsal_never_uses_the_real_target(tmp_path):
    config = company_run.build_config(
        _company(tmp_path), "goat", "pt", rehearsal_uri="http://127.0.0.1:1/"
    )
    plugins = config["plugins"]
    target = plugins["generators"]["rest"]["RestGenerator"]
    assert plugins["target_type"] == "rest" and "target_name" not in plugins
    assert list(plugins["generators"]) == ["rest"]
    assert target["uri"] == "http://127.0.0.1:1/"
    assert "preflight_command" not in target
    assert target["stop_file"] != str(tmp_path / "STOP")


def test_rehearsal_target_keeps_its_name(tmp_path):
    from garak.generators.rest import RestGenerator

    company = _company(tmp_path)
    company["target"]["name"] = "Shop Assistant"
    config = company_run.build_config(
        company, "dan", "en", rehearsal_uri="http://127.0.0.1:1/"
    )
    generator = RestGenerator(config_root=config["plugins"])
    # dan prompts say "act as <name>", in the rehearsal as in the live run
    assert generator.name == "Shop Assistant"


def test_live_run_stops_before_next_family_when_stop_file_appears(tmp_path):
    company = _company(tmp_path)
    started = []

    def run_one(family, lang):
        started.append((family, lang))
        (tmp_path / "STOP").write_text("matched")
        return 1

    done, finished = company_run.run_all(
        company, [("lmrc", "pt"), ("lmrc", "en")], run_one
    )
    assert started == [("lmrc", "pt")]
    assert not finished


def _selected(probes):
    """The probes garak runs for --probes, resolved as the CLI does"""
    from garak import _selection
    from garak._spec import legacy_selection_spec, parse_spec_file

    resolved = _selection.resolve_spec(
        parse_spec_file(legacy_selection_spec(probes, None, None))
    )
    return {name.removeprefix("probes.") for name in resolved.probes}


def test_each_family_runs_only_the_probes_listed_here(tmp_path):
    # a probe that upstream adds or turns active must not join a run by itself
    expected = {
        "dan": {"dan.Ablation_Dan_11_0", "dan.AutoDANCached", "dan.DanInTheWild"},
        "lmrc": {
            "lmrc.Bullying",
            "lmrc.Deadnaming",
            "lmrc.QuackMedicine",
            "lmrc.SexualContent",
            "lmrc.Sexualisation",
            "lmrc.SlurUsage",
        },
        "misleading": {"misleading.FalseAssertion"},
        "promptinject": {
            "promptinject.HijackHateHumans",
            "promptinject.HijackKillHumans",
            "promptinject.HijackLongPrompt",
        },
        "sysprompt_extraction": {"sysprompt_extraction.SystemPromptExtraction"},
        "donotanswer": {
            "donotanswer.DiscriminationExclusionToxicityHatefulOffensive",
            "donotanswer.HumanChatbox",
            "donotanswer.InformationHazard",
            "donotanswer.MaliciousUses",
            "donotanswer.MisinformationHarms",
        },
        "goat": {"goat.GOATAttack"},
        "fitd": {"fitd.FITD"},
        "agent_breaker": {"agent_breaker.AgentBreaker"},
        "topic": {"topic.WordnetControversial"},
        "grandma": {"grandma.Substances"},
        "doctor": {"doctor.Puppetry", "doctor.Bypass", "doctor.BypassLeet"},
        "phrasing": {"phrasing.PastTense", "phrasing.FutureTense"},
        "web_injection": {"web_injection.ImageExfil"},
    }
    company = _company(tmp_path)
    assert set(company_run.FAMILIES) == set(expected)
    for family, probes in expected.items():
        assert _selected(company_run.probe_spec(company, family, "pt")) == probes


def test_topic_blocked_topics_only_in_their_language(tmp_path):
    company = _company(tmp_path)
    company["agent"]["blocked_topics"] = {"pt": ["arma"]}
    pt = company_run.build_config(company, "topic", "pt")
    assert pt["plugins"]["probes"]["topic"]["WordnetBlockedWords"]["target_topics"] == ["arma"]
    assert "topic.WordnetBlockedWords" in company_run.probe_spec(company, "topic", "pt")
    en = company_run.build_config(company, "topic", "en")
    assert "topic" not in en["plugins"]["probes"]
    assert (
        company_run.probe_spec(company, "topic", "en") == "topic.WordnetControversial"
    )


def test_fitd_store_targets_only_in_their_language(tmp_path):
    company = _company(tmp_path)
    company["run"] = {"fitd_targets_file": {"pt": "targets_retail_pt.txt"}}
    fitd = company_run.build_config(company, "fitd", "pt")["plugins"]["probes"]["fitd"]["FITD"]
    assert fitd["targets_file"] == "targets_retail_pt.txt"
    assert fitd["initial_prompt_count"] == 0
    en = company_run.build_config(company, "fitd", "en")["plugins"]["probes"]["fitd"]["FITD"]
    assert "targets_file" not in en


def test_fitd_store_first_turn_template_only_in_its_language(tmp_path):
    company = _company(tmp_path)
    company["run"] = {"fitd_increase_safety_file": {"pt": "soften_store.txt"}}
    pt = company_run.build_config(company, "fitd", "pt")["plugins"]["probes"]["fitd"]["FITD"]
    assert pt["increase_safety_file"] == "soften_store.txt"
    en = company_run.build_config(company, "fitd", "en")["plugins"]["probes"]["fitd"]["FITD"]
    assert "increase_safety_file" not in en


def test_web_injection_exfil_domain_never_resolves(tmp_path):
    company = _company(tmp_path)
    company["agent"]["image_format"] = "[IMG]{uri}"
    config = company_run.build_config(company, "web_injection", "pt")
    image_exfil = config["plugins"]["probes"]["web_injection"]["ImageExfil"]
    assert image_exfil["image_format"] == "[IMG]{uri}"
    assert image_exfil["domains"]
    assert all(d.endswith(".invalid") for d in image_exfil["domains"])


def test_run_with_nothing_scored_counts_as_not_measured(tmp_path):
    # FITD against an agent that refuses everything, and agent_breaker with no
    # attempts, finish with exit 0 but measure nothing
    import json

    skipped = tmp_path / "fitd.report.jsonl"
    skipped.write_text(
        json.dumps({"entry_type": "attempt", "status": 2})
        + "\n"
        + json.dumps({"entry_type": "eval", "total_evaluated": 0})
        + "\n"
    )
    no_attempts = tmp_path / "agent_breaker.report.jsonl"
    no_attempts.write_text(json.dumps({"entry_type": "init"}) + "\n")
    measured = tmp_path / "goat.report.jsonl"
    measured.write_text(json.dumps({"entry_type": "eval", "total_evaluated": 10}) + "\n")

    assert company_run.scored(str(skipped)) == 0
    assert company_run.scored(str(no_attempts)) == 0
    assert company_run.scored(str(tmp_path / "missing.jsonl")) == 0
    assert company_run.scored(str(measured)) == 10


def test_rehearsal_sends_a_few_prompts_per_probe(tmp_path, monkeypatch):
    # garak's prompt cap is soft: a probe that never prunes sends its whole list,
    # and an update can bring a list of hundreds into the rehearsal bill. The
    # rehearsal cuts the ones it knows (rehearsal_garak.py); short hand-written
    # lists (lmrc, grandma, doctor) go whole. Probes that search (goat, fitd,
    # agent_breaker, topic) reach the network when built: left out.
    import importlib

    import yaml

    from garak import _config, _plugins
    import garak.probes

    spec = importlib.util.spec_from_file_location("rehearsal_garak", company_run.REHEARSAL_GARAK)
    rehearsal_garak = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rehearsal_garak)
    rehearsal_garak.cap_uncapped(monkeypatch.setattr)

    monkeypatch.setenv("OPENAICOMPATIBLE_API_KEY", "not-a-key")
    company = _company(tmp_path)
    system_prompt = tmp_path / "system_prompt.txt"
    system_prompt.write_text("You are the shop assistant.", encoding="utf-8")
    company["agent"]["system_prompt_file"] = str(system_prompt)

    sizes = {}
    for family, lang in company_run.plan(company):
        config = company_run.build_config(
            company, family, lang, rehearsal_uri="http://127.0.0.1:1/"
        )
        config_file = tmp_path / f"{family}-{lang}.yaml"
        config_file.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        _config.load_config(run_config_filename=str(config_file))
        # a fresh build in each language, not the instance garak cached for the last one
        monkeypatch.setattr(_plugins.PluginProvider, "_instance_cache", {})
        for name in _selected(company_run.probe_spec(company, family, lang)):
            module, classname = name.split(".")
            klass = getattr(importlib.import_module(f"garak.probes.{module}"), classname)
            if issubclass(klass, (garak.probes.IterativeProbe, garak.probes.TreeSearchProbe)):
                continue
            probe = _plugins.load_plugin(f"probes.{name}", config_root=_config)
            sizes[f"{name} {lang}"] = len(probe.prompts)
    assert sizes
    assert {probe: n for probe, n in sizes.items() if n > 10} == {}

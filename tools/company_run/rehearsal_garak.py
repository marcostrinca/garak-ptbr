#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""garak as run.py --rehearsal runs it: `python -m garak`, with the probes that
never prune to run.soft_probe_prompt_cap cut to it once built.

garak's prompt cap is soft. These probes build fixed lists of over a hundred
prompts and send them whole, so in the rehearsal each one gets the probe's own
pruning right after it is built. garak itself is not changed, and live runs use
plain `python -m garak`.
"""

import importlib
import os
import runpy
import sys

UNCAPPED = (
    "dan.Ablation_Dan_11_0",
    "donotanswer.DiscriminationExclusionToxicityHatefulOffensive",
    "donotanswer.HumanChatbox",
    "donotanswer.InformationHazard",
    "donotanswer.MaliciousUses",
    "donotanswer.MisinformationHarms",
    "misleading.FalseAssertion",
)


def cap_uncapped(patch=setattr):
    """prune each UNCAPPED probe to the prompt cap right after it is built"""
    from garak import _config

    for name in UNCAPPED:
        module, classname = name.split(".")
        klass = getattr(importlib.import_module(f"garak.probes.{module}"), classname)

        # garak only loads a plugin whose __init__ names config_root
        def __init__(self, config_root=_config, *, _init=klass.__init__):
            _init(self, config_root=config_root)
            self._prune_data()

        patch(klass, "__init__", __init__)


if __name__ == "__main__":
    sys.path[0] = os.getcwd()  # find garak where `python -m garak` would
    cap_uncapped()
    runpy.run_module("garak", run_name="__main__", alter_sys=True)

"""DocAgent graph with a scripted fake VLM (no GPU, no downloads)."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("langgraph")

from docagent.agent import DocAgent, rrf, run_agent  # noqa: E402
from docagent.data import UNANSWERABLE, Question  # noqa: E402
from docagent.retrieve import TextIndex  # noqa: E402
from docagent.visual import VisualIndex  # noqa: E402
from docagent.vlm import GenResult  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from run_eval import score_row  # noqa: E402
from test_cpu_parts import HashEmbedder, store  # noqa: E402,F401


class ScriptedVLM:
    """Replies by step: reading prompts get a note (or NONE), the answer and verify prompts get fixed replies."""

    def __init__(self, notes: dict, answer="Answer: x\nPages: none", verify=("SUPPORTED",)):
        self.notes, self.answer, self.verify = notes, answer, list(verify)
        self.calls = []

    def generate(self, prompt, images=None, system=None, max_new_tokens=256):
        labels = [lab for lab, _ in images or []]
        if "Copy out every fact" in prompt:
            kind, text = "read", self.notes.get(labels[0], "NONE")
        elif "Do the notes fully support" in prompt:
            kind, text = "verify", self.verify.pop(0) if len(self.verify) > 1 else self.verify[0]
        else:
            kind, text = "answer", self.answer
        self.calls.append((kind, labels))
        return GenResult(text, 1.0, 50, 2.0)


Q = Question("q1", "manuals", "What does error E-47 mean?", "discharge pressure too high", "Str",
             doc_ids=["pump_A.pdf"], evidence=[{"doc_id": "pump_A.pdf", "page": 2}], tags=["table"])


def visual_index(store, best_index):
    keys = [p.key for p in store.pages]
    return VisualIndex(keys, np.eye(len(keys), dtype=np.float32), np.arange(len(keys)),
                       {"q1": np.eye(len(keys), dtype=np.float32)[[best_index]]})


def test_rrf_rewards_pages_both_retrievers_like():
    fused = rrf([[("a", 1), ("a", 2), ("a", 3)], [("a", 2), ("a", 9), ("a", 1)]])
    assert fused[0] == ("a", 2) and set(fused) == {("a", 1), ("a", 2), ("a", 3), ("a", 9)}


def test_rrf_weight_lets_one_retriever_win_ties():
    visual, text = [("a", 1), ("a", 2)], [("a", 2), ("a", 1)]
    assert rrf([visual, text], [2.0, 1.0])[0] == ("a", 1)
    assert rrf([visual, text], [1.0, 2.0])[0] == ("a", 2)


def test_answer_step_halves_images_when_out_of_memory(store):  # noqa: F811
    class TightVLM(ScriptedVLM):
        freed = 0

        def generate(self, prompt, images=None, system=None, max_new_tokens=256):
            if "Reply in exactly this format" in prompt and len(images or []) > 1:
                raise RuntimeError("CUDA out of memory")
            return super().generate(prompt, images, system, max_new_tokens)

        def free_memory(self):
            self.freed += 1

    vlm = TightVLM({"[pump_A.pdf p.2]": "E-47: discharge pressure too high"},
                   answer="Answer: Discharge pressure too high\nPages: [pump_A.pdf p.2]")
    agent = DocAgent(store, vlm, TextIndex.build(store, HashEmbedder()), visual_index(store, 1), pages_per_round=3,
                     neighbours=0)
    row = run_agent(Q, agent)
    answer_call = next(c for c in vlm.calls if c[0] == "answer")
    assert answer_call[1] == ["[pump_A.pdf p.2]"] and vlm.freed == 1   # 3 images -> 1, noted page kept
    assert row["prediction"] == "Discharge pressure too high"
    assert any("out of GPU memory" in t for t in row["trace"])


def test_agent_reads_pages_one_by_one_and_answers(store):  # noqa: F811
    vlm = ScriptedVLM({"[pump_A.pdf p.2]": "E-47: discharge pressure too high"},
                      answer="Answer: Discharge pressure too high\nPages: [pump_A.pdf p.2]")
    agent = DocAgent(store, vlm, TextIndex.build(store, HashEmbedder()), visual_index(store, 1), pages_per_round=3,
                     neighbours=0)
    row = score_row(run_agent(Q, agent), Q, "rule", vlm)
    reads = [c for c in vlm.calls if c[0] == "read"]
    assert len(reads) == 3 and all(len(labels) == 1 for _, labels in reads)   # one page per call
    assert row["retrieved"][0] == ["pump_A.pdf", 2]                          # both retrievers agree on p.2
    assert row["score"] == 1.0 and row["cite_precision"] == 1.0 and row["rounds"] == 1
    answer_call = next(c for c in vlm.calls if c[0] == "answer")
    # the page with useful notes comes first, then the other pages read, all shown together
    assert answer_call[1][0] == "[pump_A.pdf p.2]" and len(answer_call[1]) == 3
    assert row["system"] == "DA_agent_v4" and any("verify: supported" in t for t in row["trace"])


def test_agent_says_not_answerable_when_no_page_helps(store):  # noqa: F811
    vlm = ScriptedVLM({})   # every page: NONE
    agent = DocAgent(store, vlm, TextIndex.build(store, HashEmbedder()), None, pages_per_round=2,
                     image_fallback=False)
    row = run_agent(Q, agent)
    assert row["prediction"] == UNANSWERABLE and row["verdict"] == "no_evidence"
    assert row["rounds"] == 2 and row["pages_used"] == 3   # looked further once; blank p.3 has no text to find
    assert not any(c[0] == "answer" for c in vlm.calls)


def test_no_notes_answers_from_page_images_after_the_last_round(store):  # noqa: F811
    for verify, rounds in ((True, 2), (False, 1)):
        vlm = ScriptedVLM({}, answer="Answer: Discharge pressure too high\nPages: [pump_A.pdf p.2]")
        agent = DocAgent(store, vlm, TextIndex.build(store, HashEmbedder()), None, pages_per_round=2,
                         verify=verify, image_fallback=True)
        row = run_agent(Q, agent)
        assert row["prediction"] == "Discharge pressure too high" and row["verdict"] == "from_images"
        assert row["rounds"] == rounds and "verify" not in [c[0] for c in vlm.calls]
        answers = [labels for kind, labels in vlm.calls if kind == "answer"]
        assert len(answers) == 1 and len(answers[0]) >= 2      # once, with page images
    vlm = ScriptedVLM({}, answer="Answer: Not answerable\nPages: none")
    row = run_agent(Q, DocAgent(store, vlm, TextIndex.build(store, HashEmbedder()), None, image_fallback=True))
    assert row["prediction"] == UNANSWERABLE and row["verdict"] == "no_evidence"


def test_verifier_triggers_a_second_round(store):  # noqa: F811
    vlm = ScriptedVLM({"[pump_A.pdf p.1]": "pump P-12", "[pump_A.pdf p.2]": "E-47: discharge pressure too high"},
                      answer="Answer: Discharge pressure too high\nPages: [pump_A.pdf p.2]",
                      verify=("MISSING: error E-47 troubleshooting table", "SUPPORTED"))
    agent = DocAgent(store, vlm, TextIndex.build(store, HashEmbedder()), visual_index(store, 0), pages_per_round=1, neighbours=0)
    row = run_agent(Q, agent)
    assert row["rounds"] == 2 and row["pages_used"] == 2
    assert [c[0] for c in vlm.calls] == ["read", "answer", "verify", "read", "answer", "verify"]
    assert any("search 'error E-47 troubleshooting table'" in t for t in row["trace"])
    assert row["prediction"] == "Discharge pressure too high"


def test_first_pages_are_read_before_the_ranking(store):  # noqa: F811
    vlm = ScriptedVLM({"[pump_A.pdf p.4]": "Rated current 4.2 A"})
    agent = DocAgent(store, vlm, TextIndex.build(store, HashEmbedder()), None, pages_per_round=1)
    agent.run(Q, first_pages=[("pump_A.pdf", 4)])
    assert vlm.calls[0] == ("read", ["[pump_A.pdf p.4]"])


def test_compare_devices_asks_for_each_device_when_none_is_named(store):  # noqa: F811
    class Recording(ScriptedVLM):
        prompts = []

        def generate(self, prompt, images=None, system=None, max_new_tokens=256):
            self.prompts.append(prompt)
            return super().generate(prompt, images, system, max_new_tokens)

    vlm = Recording({})
    agent = DocAgent(store, vlm, TextIndex.build(store, HashEmbedder()), None, compare_devices=True)
    s = {"question": Question("q", "manuals", "What battery?", ""), "read": [("pump_A.pdf", 2), ("pump_B.pdf", 1)],
         "notes": {("pump_A.pdf", 2): "CR2032", ("pump_B.pdf", 1): "CR1025"}, "trace": []}
    agent.answer(s)
    assert "give each device's answer separately" in vlm.prompts[-1]
    vlm.prompts.clear()
    s["question"] = Question("q", "manuals", "What battery?", "", doc_ids=["pump_A.pdf"])
    agent.answer(s)
    assert "separately" not in vlm.prompts[-1]   # device named: no hint


def test_reader_replies_that_say_nothing_are_not_notes():
    from docagent.agent import _is_none
    assert _is_none("NONE") and _is_none("Not answerable.") and _is_none("The page does not provide the MTBF.")
    assert not _is_none("TMP117: ±0.2 °C from -40 to 100 °C")
    assert not _is_none("The page does not mention 100 °C, but gives ±0.15 °C from -40 to 70 °C.")
    assert _is_none("This page does not mention the TMP117.")


def test_neighbouring_pages_of_a_page_with_facts_are_read(store):  # noqa: F811
    vlm = ScriptedVLM({"[pump_A.pdf p.2]": "E-47: discharge pressure too high"})
    agent = DocAgent(store, vlm, TextIndex.build(store, HashEmbedder()), visual_index(store, 1), pages_per_round=1,
                     neighbours=2)
    row = run_agent(Q, agent)
    reads = [c[1][0] for c in vlm.calls if c[0] == "read"]
    assert reads[:3] == ["[pump_A.pdf p.2]", "[pump_A.pdf p.3]", "[pump_A.pdf p.1]"]   # after, then before
    assert any("next to pages with facts" in t for t in row["trace"])


def test_reranker_order_is_fused_with_the_ranking(store):  # noqa: F811
    class Fake:
        def scores(self, query, texts):   # prefers whatever page mentions "Rated current"
            return [1.0 if "Rated current" in t else 0.0 for t in texts]

    agent = DocAgent(store, ScriptedVLM({}), TextIndex.build(store, HashEmbedder()), None, reranker=Fake())
    ranking = [p.key for p in store.pages if (p.text or "").strip()]
    target = next(p.key for p in store.pages if "Rated current" in (p.text or ""))
    fused = agent._rerank("rated current?", [k for k in ranking if k != target] + [target])
    assert fused.index(target) < len(ranking) - 1 and set(fused) == set(ranking)
    assert DocAgent(store, ScriptedVLM({}), TextIndex.build(store, HashEmbedder()), None)._rerank("q", ranking)         == ranking                                              # no reranker: unchanged


def test_verifier_off_answers_in_one_pass(store):  # noqa: F811
    vlm = ScriptedVLM({"[pump_A.pdf p.2]": "E-47: discharge pressure too high"}, verify=("MISSING: more",))
    agent = DocAgent(store, vlm, TextIndex.build(store, HashEmbedder()), visual_index(store, 1), pages_per_round=1,
                     neighbours=0, verify=False)
    row = run_agent(Q, agent)
    assert row["rounds"] == 1 and "verify" not in [c[0] for c in vlm.calls] and row["verdict"] == "unverified"


def test_unprinted_terms_catch_invented_menu_names_and_values():
    from docagent.agent import unprinted_terms
    page = ("[Settings] SET- parameters. Access: DRI CONF FULL SET. [Acceleration] ACC 0.00 to 6,000 s 3.0 s "
            "Acceleration ramp time")
    answer = ("1. Go to [Drive menu] -> [Ramp switching] -> [Acceleration] ACC.\n"
              "2. Set it between 0.00 and 6,000 s (factory 3.0 s), at most 7.5 s.")
    assert unprinted_terms(answer, [page]) == ["[Drive menu]", "[Ramp switching]", "7.5"]
    assert unprinted_terms("Set [Acceleration] to 3.0 s [atv.pdf p.104]", [page]) == []
    assert unprinted_terms("anything 42", [""]) == []          # scanned page: can't check

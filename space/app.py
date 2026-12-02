"""DocAgent on a Hugging Face ZeroGPU Space: the same demo as demo/app.py, always online.

The GPU is lent for one call at a time, so:
- the models are loaded once here, at import, on "cuda" (ZeroGPU emulates it until a GPU is lent);
- only the agent and the symptom lookup run inside @spaces.GPU. Exact fault codes come from the
  catalog and use no GPU time;
- nothing a GPU call changes in memory is kept (it runs in a forked process), so "Add a manual" and
  the background catalog build are off. Everything is read from files built beforehand.

scripts/build_space.py assembles the folder to upload.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("DOCAGENT_ROOT", str(ROOT))
os.environ.setdefault("DOCAGENT_4BIT", "0")                                  # 48 GB: no need to compress the model
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")  # vlm.py turns it on for the T4s
sys.path[:0] = [str(ROOT), str(ROOT / "demo")]

import spaces  # noqa: E402  must come before torch

import gradio as gr  # noqa: E402

import app_demo as base  # noqa: E402  demo/app.py under another name (this file is app.py)
from docagent.config import CFG  # noqa: E402

# Visitors without an account get 120 s a day and a call must fit in what is left, so ask for little.
AGENT_SECONDS = int(os.environ.get("DOCAGENT_AGENT_SECONDS", "60"))
SYMPTOM_SECONDS = 15


def _load_vlm():
    from transformers import AutoModelForImageTextToText, AutoProcessor
    import torch

    from docagent.vlm import VLM
    vlm = VLM.__new__(VLM)   # VLM.__init__ asks the GPU what it supports; there is none yet at import
    vlm.torch, vlm.max_pixels = torch, CFG.max_pixels_per_page
    vlm.model = AutoModelForImageTextToText.from_pretrained(CFG.vlm_model, dtype=torch.bfloat16).to("cuda").eval()
    vlm.processor = AutoProcessor.from_pretrained(CFG.vlm_model)
    vlm.model_id, vlm.load_in_4bit = CFG.vlm_model, False
    return vlm


def _load_colqwen():
    from transformers import ColQwen2ForRetrieval, ColQwen2Processor
    import torch

    from docagent.visual import COLQWEN_MODEL, ColQwen
    col = ColQwen.__new__(ColQwen)
    col.torch = torch
    col.model = ColQwen2ForRetrieval.from_pretrained(COLQWEN_MODEL, dtype=torch.bfloat16).to("cuda").eval()
    col.processor = ColQwen2Processor.from_pretrained(COLQWEN_MODEL)
    return col


def _load_reranker():
    from docagent.retrieve import Reranker
    return Reranker(device="cuda")


def _load_embedder():
    from docagent.retrieve import BGEEmbedder
    return BGEEmbedder(device="cpu")   # one short question at a time


class SpaceDemo(base.Demo):
    can_upload = False
    load_embedder = staticmethod(_load_embedder)
    load_colqwen = staticmethod(_load_colqwen)
    load_vlm = staticmethod(_load_vlm)
    load_reranker = staticmethod(_load_reranker)

    # Module-level functions do the work: ZeroGPU pickles the arguments, and the models must not be pickled.
    def _agent(self, text, doc_ids, where, first_pages=None, note=""):
        return _gpu_agent(text, doc_ids, where, first_pages, note)

    def _likely_faults(self, text, doc_ids, max_rows=90):
        if not self._symptom_rows(text, doc_ids, max_rows):
            return []              # not a symptom: don't ask for a GPU at all
        return _gpu_symptom(text, doc_ids, max_rows)

    def _pages(self, keys, n=4):
        shots = super()._pages(keys, n)
        for img, _ in shots:
            img.load()             # the images travel back from the GPU process
        return shots


@spaces.GPU(duration=AGENT_SECONDS)
def _gpu_agent(text, doc_ids, where, first_pages, note):
    return base.Demo._agent(DEMO, text, doc_ids, where, first_pages, note)


@spaces.GPU(duration=SYMPTOM_SECONDS)
def _gpu_symptom(text, doc_ids, max_rows):
    return base.Demo._likely_faults(DEMO, text, doc_ids, max_rows)


DEMO = SpaceDemo(build_catalog=False)
demo = base.build_ui(DEMO, upload_tab=False)

if __name__ == "__main__":
    demo.queue().launch(**base.look("launch"))

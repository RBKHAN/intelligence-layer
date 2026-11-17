"""Hugging Face Spaces entrypoint (Gradio SDK — free tier).

Named `space_app.py` (not `app.py`) so it does not shadow the `app/` Python package.
Local FastAPI UI remains at `uvicorn app.main:app`.

Free HF accounts can only host Gradio on **ZeroGPU** (CPU Basic needs PRO).
We register a tiny @spaces.GPU keepalive for ZeroGPU startup checks, but Sync/Ask
run on CPU so visitor/creator ZeroGPU quota is not consumed.
"""

from __future__ import annotations

import logging
import os

# Must run before torch / sentence-transformers / gradio import on ZeroGPU Spaces.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TORCH_DEVICE", "cpu")
os.environ.setdefault("GRADIO_SSR_MODE", "false")
# Cloud vectors + light ONNX embeddings (fits ZeroGPU CPU path).
os.environ.setdefault("VECTOR_BACKEND", "pinecone")
os.environ.setdefault("EMBEDDING_BACKEND", "fastembed")
os.environ.setdefault("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
os.environ.setdefault("PINECONE_DIMENSION", "384")
os.environ.setdefault("PINECONE_CREATE_INDEX", "true")

import gradio as gr

from app.deps import get_ask_service, get_settings, get_sync_service
from core.models.api import AskRequest, SyncRequest

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("intelligence-layer.space")

get_settings.cache_clear()

try:
    import spaces
except ImportError:  # local
    spaces = None  # type: ignore[assignment]


def _format_citations(response) -> str:
    if not response.citations:
        return "_No citations._"
    lines: list[str] = []
    for c in response.citations:
        label = c.title or c.entity_id
        head = f"- **{c.entity_type}**: {label}"
        if c.url:
            head += f" — [{c.url}]({c.url})"
        lines.append(head)
        if c.snippet:
            lines.append(f"  - {c.snippet[:240]}")
    return "\n".join(lines)


def _format_tokens(response) -> str:
    tokens = response.tokens
    if not tokens or not tokens.optimization:
        return "_No token data._"
    opt = tokens.optimization
    saved = opt.tokens_saved
    pct = opt.reduction_pct
    lines = [
        f"**Optimized context:** {opt.optimized_context_tokens}",
        f"**Native context:** {opt.naive_context_tokens}",
    ]
    if saved > 0 or pct > 0:
        lines.append(f"**Saved:** {saved} tokens ({pct}%)")
    if opt.note and tokens.source == "no-retrieval":
        lines.append(f"_{opt.note}_")
    return "\n".join(lines)


def run_sync() -> str:
    """CPU path — sync uses GITHUB_REPOS from Space secrets / env (not user input)."""
    try:
        settings = get_settings()
        scope = ", ".join(settings.github_repos_list or []) or "all repos"
        result = get_sync_service().sync(SyncRequest())
        return (
            f"Synced **{result.repos_synced}** repos ({scope}) — "
            f"{result.nodes_upserted} nodes, {result.edges_upserted} edges, "
            f"{result.chunks_upserted} evidence chunks."
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Sync failed")
        return f"**Sync failed:** {exc}"


def run_ask(question: str, groq_key: str) -> tuple[str, str, str, str]:
    """CPU path — does not use ZeroGPU quota."""
    query = (question or "").strip()
    if not query:
        return "Enter a question.", "", "", ""
    key = (groq_key or "").strip() or None
    try:
        response = get_ask_service().ask(
            AskRequest(use_case="github", query=query, groq_api_key=key)
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Ask failed")
        return f"**Error:** {exc}", "", "", ""

    confidence = f"{response.confidence:.0%}"
    return (
        response.answer,
        confidence,
        _format_citations(response),
        _format_tokens(response),
    )


def _gpu_keepalive() -> str:
    """Satisfies ZeroGPU startup scan; never used by the UI."""
    return "ok"


if spaces is not None:
    _gpu_keepalive = spaces.GPU(duration=1)(_gpu_keepalive)  # noqa: F811


with gr.Blocks(title="Intelligence Layer") as demo:
    gr.Markdown(
        """
# Intelligence Layer
GitHub context, retrieved — not dumped.

1. Click **Sync** (ingests the repo configured by `GITHUB_REPOS` into Aura + Pinecone).
2. Ask about that synced repo. Paste a Groq key if `GROQ_API_KEY` is not a Space secret.
"""
    )
    with gr.Row():
        sync_btn = gr.Button("Sync GitHub → graph + vectors", variant="secondary")
        sync_status = gr.Markdown("_Not synced yet in this session._")
    sync_btn.click(fn=run_sync, outputs=sync_status)

    groq_key = gr.Textbox(
        label="Groq API key (optional if Space secret is set)",
        type="password",
        placeholder="gsk_…",
    )
    question = gr.Textbox(
        label="Question",
        lines=2,
        placeholder="What files exist in owner/repo?",
    )
    ask_btn = gr.Button("Ask", variant="primary")

    answer = gr.Markdown(label="Answer")
    confidence = gr.Textbox(label="Confidence", interactive=False)
    citations = gr.Markdown(label="Citations")
    tokens = gr.Markdown(label="Token optimization")

    ask_btn.click(
        fn=run_ask,
        inputs=[question, groq_key],
        outputs=[answer, confidence, citations, tokens],
    )
    question.submit(
        fn=run_ask,
        inputs=[question, groq_key],
        outputs=[answer, confidence, citations, tokens],
    )

    # Hidden ZeroGPU keepalive (startup requires a registered @spaces.GPU handler)
    with gr.Row(visible=False):
        _keep_btn = gr.Button("keepalive")
        _keep_out = gr.Textbox()
    _keep_btn.click(fn=_gpu_keepalive, outputs=_keep_out)


if __name__ == "__main__":
    # ssr_mode=False: Gradio 5 Node SSR sidecar stops on Spaces and kills the app.
    demo.queue(default_concurrency_limit=2).launch(
        server_name="0.0.0.0",
        server_port=7860,
        ssr_mode=False,
    )

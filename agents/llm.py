"""Shared LLM access for the agents, a thin wrapper around fau-llm-api.py."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_api_lock = threading.Lock()
_api_instance = None


class LlmCancelled(BaseException):
    """Raised when the user stops the run.

    It is a BaseException so the agents' "except
    Exception" fallbacks do not catch it.
    """


class LlmClient:
    """One shared FauLlmApi client with timing and safe fallbacks.

    All agent roles use the same model, which the user can change in the UI.
    """

    def __init__(self):
        spec = importlib.util.spec_from_file_location(
            "fau_llm_api", REPO_ROOT / "fau-llm-api.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self._api = mod.FauLlmApi()
        self._mod = mod
        import os

        # default model; the env var can change
        # it and a saved UI choice wins over both
        default = os.getenv("STRONG_MODEL", "deepseek-ai/DeepSeek-V4-Flash-0731")
        self.fast = default
        self.strong = default
        self.reasoning = os.getenv("REFLECTOR_MODEL", default)
        # kept for callers that want the fast lane
        self.mistral_small = "RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8"
        self.deepseekv4 = "deepseek-ai/DeepSeek-V4-Flash-0731"
        self.gptoss = "gpt-oss-120b"
        self.mistral = "mistralai/Mistral-Medium-3.5-128B"
        # provider of the selected model (UI), or None
        self.selected_provider: str | None = None
        # called with {model, provider, error} when
        # an LLM call fails (shown in the chat)
        self.error_callback = None
        # bumped on Stop; calls from an older generation are dropped
        self._gen = 0
        # user model selection (UI): persisted selection wins over env
        saved = _load_model_selection()
        if saved:
            model, provider = saved
            if self._api.register_model(model, provider) \
                    or any(p.serves(model) for p in self._api.providers):
                self.apply_model(model, persist=False)
                self.selected_provider = provider

    # ------------------------------------------------------------------ #
    # Model selection from the UI: one model runs the whole pipeline.
    # Models that are not in the static list are registered at runtime.
    # ------------------------------------------------------------------ #
    _SEL_LOCK = threading.Lock()

    def register_user_model(self, model_id: str, provider: str) -> bool:
        """Runtime-register a model on the named provider (id serves itself)."""
        return self._api.register_model(model_id, provider)

    def apply_model(self, model_id: str, provider: str | None = None,
                    persist: bool = True, pin: bool = False) -> bool:
        """Use model_id for every LLM role.

        Returns False and changes nothing if no provider serves the
        model. With pin, every call goes to that provider only.
        """
        with self._SEL_LOCK:
            old_pins = dict(self._api.pins)
            self._api.unpin_all()
            if pin and provider:
                # pin first: Groq and AcademicCloud
                # only serve a model while it is pinned
                self._api.pin_model(model_id, provider)
            if provider:
                # only the named provider, checked against its live model list
                self._api.register_model(model_id, provider)
            elif not any(p.serves(model_id) for p in self._api.providers):
                # unknown provider: try each UI provider (validated)
                for name in ("cerebras", "fau", "nvidia", "openrouter",
                             "orcarouter"):
                    self._api.register_model(model_id, name)
            if not any(self._api.resolve_for(p, model_id) is not None
                       for p in self._api.providers):
                logger.warning("apply_model: no provider serves %r", model_id)
                self._api.pins.clear()
                self._api.pins.update(old_pins)
                return False
            self.fast = model_id
            self.strong = model_id
            self.reasoning = model_id
            if provider:
                self.selected_provider = provider
            if persist:
                _save_model_selection(
                    model_id, provider or _infer_provider(self._api, model_id)
                )
            logger.info("pipeline model roles → %r", model_id)
            return True

    def current_model(self) -> str:
        return self.strong

    def pin_selection(self) -> None:
        """Pin the current model to its selected provider."""
        if self.selected_provider and self.strong not in self._api.pins:
            self._api.unpin_all()
            self._api.pin_model(self.strong, self.selected_provider)

    def enable_ui_lanes(self) -> list[str]:
        """Add the Groq and AcademicCloud providers
        and restore a saved selection that uses them."""
        from agents.ui_lanes import install

        names = install(self)
        saved = _load_model_selection()
        if saved and saved[1] in names:
            self.apply_model(saved[0], provider=saved[1], persist=False,
                             pin=True)
        return names

    # ------------------------------------------------------------------ #
    # Cancel (UI Stop): stop waiting at once,
    # close the HTTP clients and send nothing more
    # ------------------------------------------------------------------ #
    def cancel_all(self) -> None:
        self._gen += 1
        self._api.close_clients()

    def _abortable(self, fn):
        gen = self._gen
        box: dict = {}
        done = threading.Event()
        abort = self._mod._ABORT

        def work():
            abort.check = lambda: self._gen != gen
            try:
                box["v"] = fn()
            except BaseException as exc:  # noqa: BLE001
                box["e"] = exc
            finally:
                abort.check = None
                done.set()

        threading.Thread(target=work, daemon=True,
                         name="llm-call").start()
        while not done.wait(0.25):
            if self._gen != gen:
                raise LlmCancelled("cancelled by user")
        if self._gen != gen or isinstance(box.get("e"),
                                          self._mod.CallAborted):
            raise LlmCancelled("cancelled by user")
        if "e" in box:
            raise box["e"]
        return box["v"]

    def _report_error(self, model: str, exc: BaseException) -> None:
        cb = self.error_callback
        if cb is None:
            return
        try:
            cb({"model": model,
                "provider": self._api.pins.get(model)
                or self.selected_provider,
                "error": f"{type(exc).__name__}: {exc}"[:600]})
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ #
    # Context windows, used by Tier 2 to size its chunk batches
    # ------------------------------------------------------------------ #
    CONTEXT_FALLBACK = 32768
    _CTX_FIELDS = ("max_input_tokens", "context_length", "max_model_len",
                   "context_window")
    _ctx_lock = threading.Lock()
    _ctx_catalogs: dict[str, dict[str, int]] = {}

    def _provider_contexts(self, provider) -> dict[str, int]:
        """Return {model id: input token limit}
        from a provider's /v1/models (cached)."""
        with self._ctx_lock:
            if provider.name in self._ctx_catalogs:
                return self._ctx_catalogs[provider.name]
        out: dict[str, int] = {}
        try:
            for m in provider.client().models.list(timeout=20.0).data:
                extra = {**(getattr(m, "model_extra", None) or {}),
                         **getattr(m, "__dict__", {})}
                for f in self._CTX_FIELDS:
                    v = extra.get(f)
                    if isinstance(v, (int, float)) and v > 0:
                        out[m.id] = int(v)
                        break
        except Exception as exc:  # noqa: BLE001
            logger.info("context windows of %s unavailable: %s",
                        provider.name, exc)
        with self._ctx_lock:
            self._ctx_catalogs[provider.name] = out
        return out

    def context_window(self, model: str) -> int:
        """Return the smallest input limit any provider
        states for the model, else CONTEXT_FALLBACK."""
        limits = []
        for p in self._api.providers:
            try:
                if not p.serves(model):
                    continue
                pm = p.resolve(model) or model
            except Exception:  # noqa: BLE001
                continue
            v = self._provider_contexts(p).get(pm)
            if v:
                limits.append(v)
        return min(limits) if limits else self.CONTEXT_FALLBACK

    def structured(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_model: Type[T],
        temperature: float = 0.1,
        timeout: float | None = 90.0,
        retries: int = 2,
        wall_budget: float = 220.0,
    ) -> Optional[T]:
        """Structured LLM call. Returns None
        if everything fails (never raises).

        wall_budget limits the total time, so callers can fall back in time.
        """
        import time as _time

        deadline = _time.monotonic() + wall_budget
        last_exc = None
        corrected = False      # one corrective re-ask after a parse failure
        for attempt in range(retries + 1):
            if _time.monotonic() > deadline:
                logger.warning(
                    "LLM wall budget exhausted for %s", model
                )
                break
            per_call_timeout = timeout
            if per_call_timeout is not None:
                per_call_timeout = min(
                    per_call_timeout,
                    max(5.0, deadline - _time.monotonic()),
                )
            try:
                t0 = _time.perf_counter()
                out = self._abortable(lambda: self._api.chat_completions_api(
                    model=model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    response_model=response_model,
                    timeout=per_call_timeout,
                ))
                dt = _time.perf_counter() - t0
                logger.debug("LLM %s ok in %.1fs", model, dt)
                return out
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                logger.warning(
                    "LLM call failed (attempt %d/%d): %s",
                    attempt + 1, retries + 1, exc,
                )
                from pydantic import ValidationError

                if isinstance(exc, ValidationError):
                    # the reply could not be parsed: ask once
                    # more with the parse error, then give up
                    if corrected:
                        break
                    corrected = True
                    user_prompt = (
                        f"{user_prompt}\n\nYOUR PREVIOUS REPLY COULD NOT BE "
                        f"PARSED ({str(exc).splitlines()[0][:200]}). Reply "
                        "again with ONLY one complete JSON object matching "
                        "the schema — no prose, no markdown, every string "
                        "and bracket closed; keep reasoning fields short.")
        logger.error("LLM call exhausted retries: %s", last_exc)
        self._report_error(
            model, last_exc or TimeoutError("LLM wall budget exhausted"))
        return None

    def text(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        timeout: float | None = 120.0,
        wall_budget: float = 150.0,
    ) -> Optional[str]:
        import time as _time

        deadline = _time.monotonic() + wall_budget
        try:
            per_call_timeout = timeout
            if per_call_timeout is not None:
                per_call_timeout = min(
                    per_call_timeout, max(5.0, deadline - _time.monotonic())
                )
            return self._abortable(lambda: self._api.chat_completions_api(
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                timeout=per_call_timeout,
            ))
        except Exception as exc:  # noqa: BLE001
            logger.error("LLM text call failed: %s", exc)
            self._report_error(model, exc)
            return None

    def text_stream(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        timeout: float | None = 120.0,
        wall_budget: float = 240.0,
        on_token=None,
    ):
        """Streaming text call that yields tokens as they arrive.

        If streaming fails, it falls back to the
        normal call and splits its text into pieces.
        """
        import time as _time

        deadline = _time.monotonic() + wall_budget
        gen = self._gen

        def _stopped():
            if self._gen != gen:
                raise LlmCancelled("cancelled by user")

        try:
            api = self._api
            cands = api._candidates(model)
            for provider in api._pick_order(cands, model):
                _stopped()
                if getattr(provider, "routers", None) is not None:
                    # Groq and AcademicCloud use the buffered path below
                    continue
                if provider.cooldown_remaining() > 0:
                    continue
                provider_model = api.resolve_for(provider, model)
                if provider_model is None:
                    continue
                if not provider.try_enter():
                    continue
                try:
                    provider.rate_gate_acquire(
                        provider_model,
                        # per-model rate limits: if the
                        # window is full, skip this provider
                        non_blocking=provider_model in provider.model_rate_gates,
                    )
                    kwargs = self._mod._provider_kwargs(
                        provider, provider_model, temperature, timeout
                    )
                    stream = provider.client().chat.completions.create(
                        model=provider_model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        stream=True,
                        **kwargs,
                    )
                    full: list[str] = []
                    got_any = False
                    for event in stream:
                        if self._gen != gen:
                            close = getattr(stream, "close", None)
                            if close:
                                close()
                            raise LlmCancelled("cancelled by user")
                        if event.choices and event.choices[0].delta \
                                and event.choices[0].delta.content:
                            got_any = True
                            piece = event.choices[0].delta.content
                            full.append(piece)
                            if on_token:
                                on_token(piece)
                            yield piece
                    if not got_any:
                        raise RuntimeError("empty stream")
                    provider.record_success()
                    return
                except self._mod._GateBusy:
                    # per-model RPM window full: skip provider, no penalty
                    provider.record_gate_skip(provider_model)
                except Exception as exc:  # noqa: BLE001
                    _stopped()   # client closed by a stop: not a failure
                    provider.record_failure(exc, provider_model)
                    logger.warning(
                        "stream on %s failed (%s) — trying next/fallback",
                        provider.name, exc,
                    )
                    self._report_error(model, exc)
                finally:
                    provider.exit()
                if _time.monotonic() > deadline:
                    break
        except Exception as exc:  # noqa: BLE001
            logger.error("text_stream provider path failed: %s", exc)
            self._report_error(model, exc)
        _stopped()

        # buffered fallback, split into pieces so streaming still works
        text = self.text(
            model, system_prompt, user_prompt,
            temperature=temperature, timeout=timeout,
            wall_budget=max(5.0, deadline - _time.monotonic()),
        )
        if text:
            for i in range(0, len(text), 24):
                piece = text[i : i + 24]
                if on_token:
                    on_token(piece)
                yield piece


import os as _os
# default providers if LLM_PROVIDERS is not set
if not _os.environ.get("LLM_PROVIDERS"):
    _os.environ["LLM_PROVIDERS"] = "cerebras,fau,nvidia,openrouter,orcarouter"

# saved model selection from the UI (CHAT_STATE_DIR can move it)
from agents.state_dir import state_path as _state_path  # noqa: E402

_MODEL_SELECTION_FILE = _state_path(REPO_ROOT / ".pipeline_model.json")
_SEL_FILE_LOCK = threading.Lock()


def _infer_provider(api, model_id: str) -> str:
    """Which provider already serves this model (registered/roster)."""
    for p in api.providers:
        if p.serves(model_id):
            return p.name
    return "nvidia"


def _save_model_selection(model_id: str, provider: str) -> None:
    with _SEL_FILE_LOCK:
        try:
            _MODEL_SELECTION_FILE.write_text(
                json.dumps(
                    {"model": model_id, "provider": provider,
                     "ts": time.time()}, indent=2
                )
            )
        except OSError as exc:
            logger.warning("model selection not saved: %s", exc)


def _load_model_selection() -> Optional[tuple[str, str]]:
    with _SEL_FILE_LOCK:
        try:
            data = json.loads(_MODEL_SELECTION_FILE.read_text())
            m, p = data.get("model"), data.get("provider", "nvidia")
            if isinstance(m, str) and m:
                return m, (p if isinstance(p, str) and p else "nvidia")
            return None
        except (OSError, ValueError):
            return None


def get_llm() -> LlmClient:
    global _api_instance
    with _api_lock:
        if _api_instance is None:
            _api_instance = LlmClient()
        return _api_instance


# --------------------------------------------------------------------------- #
# Shared embedders: one jina-v3 and one BM42 model per
# process. All agents must use these to save memory.
# --------------------------------------------------------------------------- #
_embed_lock = threading.Lock()
_dense_embedder = None
_sparse_embedder = None


def get_dense_embedder():
    """Return the shared jina-v3 dense embedder (thread safe)."""
    global _dense_embedder
    with _embed_lock:
        if _dense_embedder is None:
            from retrieval.embeddings import DenseEmbedder

            _dense_embedder = DenseEmbedder()
        return _dense_embedder


def get_sparse_embedder():
    """Process-wide shared BM42 SparseEmbedder."""
    global _sparse_embedder
    with _embed_lock:
        if _sparse_embedder is None:
            from retrieval.embeddings import SparseEmbedder

            _sparse_embedder = SparseEmbedder()
        return _sparse_embedder


# Layer-2 embedders: Qwen3-Embedding-4B (FAU API) and
# German BM25, shared by the chunk probe and Layer 2
_raw_dense_embedder = None
_raw_sparse_embedder = None


def get_raw_dense_embedder():
    """Process-wide shared Layer-2 raw-chunk dense query embedder."""
    global _raw_dense_embedder
    with _embed_lock:
        if _raw_dense_embedder is None:
            from retrieval.embeddings import RawDenseEmbedder

            _raw_dense_embedder = RawDenseEmbedder()
        return _raw_dense_embedder


def get_raw_sparse_embedder():
    """Process-wide shared Layer-2 raw-chunk BM25 embedder."""
    global _raw_sparse_embedder
    with _embed_lock:
        if _raw_sparse_embedder is None:
            from retrieval.embeddings import RawSparseEmbedder

            _raw_sparse_embedder = RawSparseEmbedder()
        return _raw_sparse_embedder

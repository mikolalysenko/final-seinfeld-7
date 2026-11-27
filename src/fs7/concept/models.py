"""Image models the runner can call. One call makes one image.

* `openai` (primary): the OpenAI Images API, pinned to one model id for a whole
  pass (MODEL). With reference images it uses the edits endpoint (all images
  as `image[]`), without them generations. Pay-as-you-go: every call's token
  usage is priced from PRICES and recorded. The key is read from
  ~/.config/fs7/openai-api-key at call time (guard.api_key) and never stored.
* `codex`: Codex CLI's built-in image generation on the ChatGPT subscription
  (`codex exec -i REF …`), one Codex agent per image told to copy its image
  to a path we choose. No per-call cost; shares the subscription's limits.
* `local`: FLUX.2 [klein] 4B (Apache-2.0) through mflux on the Mac mini, with
  reference images through its edit mode. Weights in ~/nas/mini/cache/huggingface.
"""

from __future__ import annotations

import base64
import io
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import guard

MODEL = "gpt-image-2.6-sunburst"         # pinned for the T115 first pass (docs/ART.md)
FALLBACK_MODEL = "gpt-image-2.6-flare"

# USD per 1M tokens, https://developers.openai.com/api/docs/pricing (read 2026-11-07, standard tier)
PRICES = {
    "gpt-image-2.6-sunburst": {"text_in": 5.00, "image_in": 8.00, "image_out": 30.00, "text_out": 0.0},
    "gpt-image-2.6-flare": {"text_in": 5.00, "image_in": 8.00, "image_out": 30.00, "text_out": 0.0},
    "gpt-image-2.5-sunburst": {"text_in": 5.00, "image_in": 8.00, "image_out": 30.00, "text_out": 0.0},
    "gpt-image-2.5-flare": {"text_in": 5.00, "image_in": 8.00, "image_out": 30.00, "text_out": 0.0},
    "gpt-image-2": {"text_in": 5.00, "image_in": 8.00, "image_out": 30.00, "text_out": 0.0},
    "gpt-image-1.5": {"text_in": 5.00, "image_in": 8.00, "image_out": 32.00, "text_out": 10.00},
    "gpt-image-1-mini": {"text_in": 2.00, "image_in": 2.50, "image_out": 8.00, "text_out": 0.0},
}
LOCAL_MODEL = "flux2-klein-4b"
MFLUX = "mflux==0.24.0"
HF_HOME = Path("~/nas/mini/cache/huggingface").expanduser()


class BackendError(RuntimeError):
    pass


class RefusedError(BackendError):
    """The API's safety system refused the prompt (HTTP 400 moderation_blocked / safety). Not retried:
    the runner falls back to the trait-only prompt instead (docs/ART.md, T117)."""


def is_refusal(status: int | None, code: str | None, msg: str) -> bool:
    low = (msg or "").lower()
    return status == 400 and (code in ("moderation_blocked", "content_policy_violation") or "safety system" in low
                              or "moderation" in low or "content policy" in low)


@dataclass
class Job:
    prompt: str
    refs: list[Path] = field(default_factory=list)
    size: str = "1536x1024"
    quality: str = "medium"
    seed: int | None = None
    background: str = "opaque"           # transparent answers hide noise under alpha 0; sheets want a ground


@dataclass
class Result:
    png: bytes
    backend: str
    model: str
    seconds: float
    usage: dict | None = None
    cost_usd: float = 0.0
    request_id: str | None = None
    extra: dict = field(default_factory=dict)


def cost(model: str, usage: dict | None) -> float:
    """USD for one call from its usage (input text/image tokens, output image/text tokens)."""
    if not usage or model not in PRICES:
        return 0.0
    p = PRICES[model]
    ind = usage.get("input_tokens_details") or {}
    outd = usage.get("output_tokens_details") or {}
    text_in = ind.get("text_tokens", 0) or 0
    image_in = ind.get("image_tokens", 0) or 0
    if not ind:
        text_in = usage.get("input_tokens", 0) or 0
    image_out = outd.get("image_tokens", usage.get("output_tokens", 0)) or 0
    text_out = outd.get("text_tokens", 0) or 0
    return round((text_in * p["text_in"] + image_in * p["image_in"] + image_out * p["image_out"]
                  + text_out * p["text_out"]) / 1e6, 6)


class OpenAIImages:
    backend = "openai"

    def __init__(self, model: str = MODEL, retries: int = 4):
        self.model = model
        self.retries = retries

    def _client(self):
        from openai import OpenAI
        return OpenAI(api_key=guard.api_key(), max_retries=0, timeout=900)

    def run(self, job: Job) -> Result:
        import openai
        client = self._client()
        waits: list[str] = []
        t0 = time.monotonic()
        for attempt in range(self.retries + 1):
            files = [open(p, "rb") for p in job.refs]
            try:
                kw = dict(model=self.model, prompt=job.prompt, size=job.size, quality=job.quality, n=1,
                          output_format="png", background=job.background)
                if files:
                    raw = client.images.with_raw_response.edit(image=files, **kw)
                else:
                    raw = client.images.with_raw_response.generate(**kw)
                break
            except (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError) as e:
                if attempt == self.retries:
                    raise BackendError(f"{self.model}: {type(e).__name__} after {attempt + 1} tries") from None
                wait = min(120, 10 * 2 ** attempt)
                waits.append(f"{type(e).__name__} -> waited {wait}s")
                time.sleep(wait)
            except openai.APIStatusError as e:
                msg = getattr(e, "message", "") or str(e)
                code = getattr(e, "code", None)
                if is_refusal(e.status_code, code, msg):
                    raise RefusedError(f"{self.model}: refused (HTTP {e.status_code} {code or ''}): {msg[:400]}") \
                        from None
                raise BackendError(f"{self.model}: HTTP {e.status_code}: {msg[:400]}") from None
            finally:
                for f in files:
                    f.close()
        seconds = time.monotonic() - t0
        r = raw.parse()
        usage = r.usage.model_dump() if getattr(r, "usage", None) else None
        b64 = r.data[0].b64_json if r.data else None
        if not b64:
            raise BackendError(f"{self.model}: no image in the response")
        headers = {k.lower(): v for k, v in raw.headers.items()
                   if k.lower().startswith(("x-ratelimit", "openai-processing-ms"))}
        return Result(base64.b64decode(b64), self.backend, self.model, seconds, usage, cost(self.model, usage),
                      raw.headers.get("x-request-id"),
                      {"waits": waits, "headers": headers, "size": r.size, "quality": r.quality})


class CodexImages:
    """One `codex exec` per image; the agent is told exactly which prompt to give
    its image tool and where to put the result."""
    backend = "codex"

    def __init__(self, model: str | None = None, codex: str = "codex", timeout: float = 1200):
        self.model = model or "codex-image_gen"
        self.codex = shutil.which(codex) or str(Path("~/.local/bin/codex").expanduser())
        self.timeout = timeout

    def instructions(self, job: Job) -> str:
        roles = "".join(f"\nAttached image {i}: use it as the prompt describes image {i}." for i in
                        range(1, len(job.refs) + 1))
        return ("Use your built-in image generation tool exactly once, with the attached images as reference "
                "images, to make one image of size " + job.size + " from this prompt, used verbatim:\n<<<\n"
                + job.prompt + "\n>>>" + roles + "\nThen copy the generated PNG from where the tool saved it "
                "($CODEX_HOME/generated_images/...) to ./out.png in the current directory with cp. Do not edit "
                "or crop it. Reply with only the word done.")

    def run(self, job: Job) -> Result:
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="fs7-concept-") as tmp:
            cmd = [self.codex, "exec", "--skip-git-repo-check", "--ephemeral", "-s", "workspace-write", "-C", tmp,
                   "--json"]
            for p in job.refs:
                cmd += ["-i", str(p)]
            cmd.append(self.instructions(job))
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout, stdin=subprocess.DEVNULL)
            out = Path(tmp) / "out.png"
            if not out.exists():
                err = [ln for ln in p.stdout.splitlines() if '"error"' in ln or "turn.failed" in ln]
                raise BackendError("codex: no image" + (f": {err[-1][:300]}" if err else f" (exit {p.returncode})"))
            png = out.read_bytes()
        return Result(png, self.backend, self.model, time.monotonic() - t0, None, 0.0, None,
                      {"note": "ChatGPT subscription; no per-call price"})


class LocalImages:
    """FLUX.2 [klein] 4B via mflux (a separate uvx environment; weights on the NAS)."""
    backend = "local"

    def __init__(self, model: str = LOCAL_MODEL, quantize: int = 8, steps: int = 4):
        self.model = model
        self.quantize = quantize
        self.steps = steps

    def run(self, job: Job) -> Result:
        w, h = job.size.lower().split("x")
        seed = job.seed if job.seed is not None else int.from_bytes(os.urandom(3), "big")
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="fs7-concept-") as tmp:
            pf = Path(tmp) / "prompt.txt"
            pf.write_text(job.prompt)
            out = Path(tmp) / "out.png"
            tool = "mflux-generate-flux2-edit" if job.refs else "mflux-generate-flux2"
            cmd = ["uvx", "--from", MFLUX, tool, "--model", self.model, "-q", str(self.quantize), "--prompt-file",
                   str(pf), "--width", w, "--height", h, "--steps", str(self.steps), "--seed", str(seed),
                   "--output", str(out)]
            if job.refs:
                cmd += ["--image-paths", *[str(p) for p in job.refs]]
            env = {**os.environ, "HF_HOME": str(HF_HOME), "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "0")}
            p = subprocess.run(cmd, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL)
            if not out.exists():
                raise BackendError(f"local {self.model}: no image (exit {p.returncode}): {p.stderr[-400:]}")
            png = out.read_bytes()
        return Result(png, self.backend, self.model, time.monotonic() - t0, None, 0.0, None,
                      {"seed": seed, "steps": self.steps, "quantize": self.quantize})


class MockImages:
    """Tests: a flat image and made-up usage; no network. `refuse`: prompts containing this text are
    refused the way the API's safety system refuses them."""
    backend = "mock"

    def __init__(self, model: str = "mock-image", refuse: str | None = None):
        self.model = model
        self.refuse = refuse
        self.calls: list[Job] = []

    def run(self, job: Job) -> Result:
        from PIL import Image
        self.calls.append(job)
        if self.refuse and self.refuse in job.prompt:
            raise RefusedError(f"{self.model}: refused (HTTP 400 moderation_blocked): rejected by the safety system")
        w, h = (int(x) for x in job.size.split("x"))
        buf = io.BytesIO()
        Image.new("RGB", (w, h), (200, 120, 90)).save(buf, "PNG")
        usage = {"input_tokens": 100, "input_tokens_details": {"text_tokens": 60, "image_tokens": 40},
                 "output_tokens": 400, "output_tokens_details": {"image_tokens": 400, "text_tokens": 0},
                 "total_tokens": 500}
        return Result(buf.getvalue(), self.backend, self.model, 0.01, usage, cost("gpt-image-2.6-sunburst", usage),
                      "req_mock")


def get(backend: str, model: str | None = None):
    if backend == "openai":
        return OpenAIImages(model or MODEL)
    if backend == "codex":
        return CodexImages(model)
    if backend == "local":
        return LocalImages(model or LOCAL_MODEL)
    if backend == "mock":
        return MockImages(model or "mock-image")
    raise ValueError(f"unknown model backend {backend!r} (openai, codex, local)")

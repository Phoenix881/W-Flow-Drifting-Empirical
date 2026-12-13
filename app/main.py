"""Loopback-only Gradio Blocks application with a bounded inference endpoint."""
import argparse
from html import escape
import json
import logging
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from urllib.parse import urlsplit

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"

import gradio as gr
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.catalog import discover
from app.inference import Inference, validate_request
from app.readers import Readers, references
from app.rendering import images, media, scatter, video
from app.results import dashboard, representative_target, source_files

ASSETS = Path(__file__).parent / "assets"
MAX_REQUEST = 4096


def create_app():
    torch.set_num_threads(2)
    catalog = discover()
    inference = Inference(catalog)
    readers = Readers(catalog)
    work = Lock()
    evidence = source_files()
    study = dashboard()
    reference = representative_target()
    public = [entry.public() for entry in catalog.values()]
    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    api.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @api.get("/lab-assets/{name}")
    def asset(name: str):
        if name in ("site.css", "site.js"):
            return FileResponse(ASSETS / name)
        return JSONResponse({"error": "Asset not available."}, status_code=404)

    @api.get("/lab-api/evidence/{name}")
    def result_file(name: str):
        if name in evidence:
            return FileResponse(evidence[name])
        return JSONResponse({"error": "Evidence file not available."}, status_code=404)

    @api.get("/lab-api/catalog")
    def metadata():
        return {"models": public, "reference": reference,
                "figures": study["figures"], "runs": study["runs"],
                "pairs": study["pairs"], "seeds": study["seeds"]}

    @api.get("/lab-api/results")
    def results():
        return study

    @api.get("/lab-api/references")
    def real_examples():
        try:
            return [dict(label=label, split="validation", gif=media(gif, "image/gif"))
                    for label, gif in references()]
        except (OSError, ValueError, KeyError):
            return []

    def generate(payload):
        if not work.acquire(blocking=False):
            return JSONResponse({"error": "Another generation is running. Try again shortly."}, status_code=409)
        try:
            try:
                entries, seed, count, weights = validate_request(payload, catalog)
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
            start = perf_counter()
            outputs = [inference.generate(entry, seed, count, weights) for entry in entries]
            lab = entries[0].lab
            if lab != "synthetic":
                for draws, stats in outputs:
                    stats["predictions"] = readers.classify(lab, draws)
            render_start = perf_counter()
            series = []
            for entry, (draws, stats) in zip(entries, outputs):
                encoded = {}
                if lab == "image":
                    encoded = images(draws)
                    encoded["items"] = [images(item) for item in draws.split(1)]
                elif lab == "video":
                    encoded = video(draws, *entry.timing)
                    encoded["items"] = [video(item, *entry.timing) for item in draws.split(1)]
                series.append({"id": entry.id, **stats, **encoded})
            plot = None
            if lab == "synthetic":
                plot = scatter(entries[0], [(e.config["method"], pair[0])
                                            for e, pair in zip(entries, outputs)], count, seed)
            return JSONResponse(dict(lab=lab, seed=seed, count=count, weights=weights, device="cpu",
                                     series=series, plot=plot, render_ms=1000*(perf_counter()-render_start),
                                     total_ms=1000*(perf_counter()-start)))
        except Exception as exc:
            logging.warning("Generation failed (%s): %s", type(exc).__name__, exc)
            return JSONResponse({"error": "Checkpoint unavailable or invalid. Check the local artifact and restart."},
                                status_code=422)
        finally:
            work.release()

    @api.post("/lab-api/generate")
    async def sampling(request: Request):
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"error": "Use the local website to request samples."}, status_code=403)
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            return JSONResponse({"error": "Expected JSON."}, status_code=415)
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_REQUEST:
                return JSONResponse({"error": "Request is too large."}, status_code=413)
            data.extend(chunk)
        try:
            payload = json.loads(data)
        except (ValueError, UnicodeError):
            return JSONResponse({"error": "Invalid JSON."}, status_code=400)
        return await run_in_threadpool(generate, payload)

    @api.middleware("http")
    async def disable_file_routes(request, call_next):
        if request.url.path.startswith(("/gradio_api/upload", "/gradio_api/file", "/gradio_api/stream")):
            return JSONResponse({"error": "File operations are unavailable."}, status_code=404)
        return await call_next(request)

    with gr.Blocks(title="W-Flow Laboratory", analytics_enabled=False, fill_width=True) as blocks:
        credit = os.environ.get("WFLOW_DEMO_CREDIT", "Karim Abilgaziyev · W-Flow and Drifting")
        layout = (ASSETS / "site.html").read_text(encoding="utf-8").replace("{{credit}}", escape(credit))
        gr.HTML(layout, elem_id="laboratory-shell",
                show_label=False, container=False, apply_default_css=False, js_on_load=None)
    return gr.mount_gradio_app(
        api, blocks, path="/", allowed_paths=[], show_error=False,
        css="footer {display:none!important}", footer_links=[], enable_monitoring=False,
        theme=gr.themes.Base(font=["system-ui", "sans-serif"], font_mono=["monospace"]),
        head='<link rel="stylesheet" href="/lab-assets/site.css">'
             '<script type="module" src="/lab-assets/site.js"></script>',
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, server_header=False)


if __name__ == "__main__":
    main()

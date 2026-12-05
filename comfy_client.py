"""Minimal ComfyUI HTTP client (standard library only)."""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path


class Comfy:
    def __init__(self, server: str = "http://127.0.0.1:8188") -> None:
        self.server = server.rstrip("/")
        self.client_id = uuid.uuid4().hex

    def _req(self, path: str, data: bytes | None = None, headers: dict | None = None):
        req = urllib.request.Request(self.server + path, data=data, headers=headers or {})
        try:
            return urllib.request.urlopen(req, timeout=60)
        except urllib.error.HTTPError as e:
            sys.exit(f"ComfyUI returned HTTP {e.code} for {path}:\n{e.read().decode('utf-8', 'replace')}")
        except urllib.error.URLError as e:
            sys.exit(f"Cannot reach ComfyUI at {self.server} ({e.reason}). Is it running?")

    def get_json(self, path: str):
        with self._req(path) as r:
            return json.load(r)

    def run(self, prompt: dict, poll: float = 1.0) -> dict:
        """Queue an API-format prompt and block until it finishes."""
        body = json.dumps({"prompt": prompt, "client_id": self.client_id}).encode()
        with self._req("/prompt", body, {"Content-Type": "application/json"}) as r:
            pid = json.load(r)["prompt_id"]
        while True:
            hist = self.get_json(f"/history/{pid}")
            entry = hist.get(pid)
            if entry:
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    msgs = [m for m in status.get("messages", []) if m[0] == "execution_error"]
                    sys.exit(f"Generation failed: {json.dumps(msgs, indent=2)[:2000]}")
                if status.get("completed"):
                    return entry
            time.sleep(poll)

    def download_first_image(self, entry: dict, dest: Path) -> Path:
        for node_out in entry.get("outputs", {}).values():
            for img in node_out.get("images", []):
                if img.get("type") != "output":
                    continue
                q = urllib.parse.urlencode({k: img[k] for k in ("filename", "subfolder", "type")})
                with self._req(f"/view?{q}") as r:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(r.read())
                return dest
        sys.exit("The job finished but produced no image.")


def text_to_image_prompt(text: str, *, width: int, height: int, seed: int, steps: int = 8,
                         sampler: str = "euler", unet: str, clip: str, clip_type: str, vae: str,
                         prefix: str = "idea-to-short/scene") -> dict:
    """API graph for a plain text-to-image job (turbo models: cfg 1, zeroed negative)."""
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip, "type": clip_type, "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": text}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "6": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
            "seed": seed, "steps": steps, "cfg": 1.0, "sampler_name": sampler, "scheduler": "simple",
            "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": prefix}},
    }

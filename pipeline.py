#!/usr/bin/env python3
"""idea-to-short: a cloud LLM plans, your local GPU renders, the script edits.

  prompt   print the planning prompt (paste it into any chat LLM, save the JSON reply)
  plan     ask an OpenAI-compatible API for the plan directly (xAI, OpenAI, LM Studio, Ollama...)
  render   generate one image per scene with a local ComfyUI server
  edit     turn the images into a captioned vertical video (Ken Burns motion + crossfades)
  run      render + edit
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from comfy_client import Comfy, text_to_image_prompt  # noqa: E402

MOTIONS = ("zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down")

PLANNER_PROMPT = """You are the creative director of a short vertical video (9:16).
Turn the idea below into a shot plan. Reply with ONE JSON object and nothing else:

{{
  "title": "short title",
  "style": "visual style appended to every image prompt (camera, film stock, lighting, palette)",
  "scenes": [
    {{
      "prompt": "detailed English description of a single still image, no text or logos in it",
      "caption": "on-screen caption, max ~40 characters, in {language}",
      "duration": 2.5,
      "motion": "zoom_in | zoom_out | pan_left | pan_right | pan_up | pan_down"
    }}
  ]
}}

Rules:
- {scenes} scenes, total length about {seconds} seconds (durations 1.5-4 s).
- Every prompt must stand alone (repeat key details such as location and colors) so the
  scenes look like one place; do not refer to "the same" or "previous".
- No real people's names, brands or logos. People, if any, are anonymous adults.
- The first caption hooks the viewer; the last one is a clear closing line.

Idea: {idea}
"""

PROVIDERS = {
    "xai": "https://api.x.ai/v1",
    "openai": "https://api.openai.com/v1",
    "lmstudio": "http://127.0.0.1:1234/v1",
    "ollama": "http://127.0.0.1:11434/v1",
}


# --------------------------------------------------------------------------- plan
def load_plan(path: Path) -> dict:
    plan = json.loads(path.read_text(encoding="utf-8"))
    return validate_plan(plan)


def validate_plan(plan: dict) -> dict:
    if not isinstance(plan.get("scenes"), list) or not plan["scenes"]:
        sys.exit("Plan has no scenes.")
    for i, s in enumerate(plan["scenes"], 1):
        if not s.get("prompt"):
            sys.exit(f"Scene {i} has no prompt.")
        s.setdefault("caption", "")
        s["duration"] = float(s.get("duration", 2.5))
        if s.get("motion") not in MOTIONS:
            s["motion"] = MOTIONS[(i - 1) % 2]
    plan.setdefault("title", "untitled")
    plan.setdefault("style", "")
    return plan


def extract_json(text: str) -> dict:
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    raw = fenced.group(1) if fenced else text[text.find("{"): text.rfind("}") + 1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        sys.exit(f"The model reply was not valid JSON ({e}).\n---\n{text[:1500]}")


def ask_llm(base_url: str, model: str, prompt: str, api_key: str | None, timeout: int = 180) -> str:
    body = json.dumps({
        "model": model,
        "temperature": 0.7,
        "messages": [
            {"role": "system", "content": "You reply with valid JSON only."},
            {"role": "user", "content": prompt},
        ],
    }).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"LLM API returned HTTP {e.code}:\n{e.read().decode('utf-8', 'replace')[:1500]}")
    except urllib.error.URLError as e:
        sys.exit(f"Cannot reach the LLM API at {base_url} ({e.reason}).")
    return data["choices"][0]["message"]["content"]


# --------------------------------------------------------------------------- render
def render(plan: dict, work: Path, a) -> list[Path]:
    comfy = Comfy(a.server)
    images = []
    for i, scene in enumerate(plan["scenes"], 1):
        dest = work / f"scene_{i:02d}.png"
        images.append(dest)
        if dest.exists() and not a.force:
            print(f"[{i}/{len(plan['scenes'])}] exists, skipping ({dest.name})")
            continue
        text = f"{scene['prompt']} {plan['style']}".strip()
        prompt = text_to_image_prompt(text, width=a.width, height=a.height, seed=a.seed + i, steps=a.steps,
                                      sampler=a.sampler, unet=a.unet, clip=a.clip, clip_type=a.clip_type,
                                      vae=a.vae)
        t0 = time.perf_counter()
        comfy.download_first_image(comfy.run(prompt), dest)
        print(f"[{i}/{len(plan['scenes'])}] {dest.name} in {time.perf_counter() - t0:.1f}s")
    return images


# --------------------------------------------------------------------------- edit
def find_font(explicit: str | None) -> str:
    candidates = [explicit] if explicit else []
    candidates += [
        "C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf",       # Windows (Korean-capable)
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",                          # macOS
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",                 # Linux
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    sys.exit("No usable font found; pass --font path/to/font.ttf")


def ease(t: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * min(max(t, 0.0), 1.0))


def caption_layer(text: str, W: int, H: int, font_path: str):
    """RGBA overlay with the caption in a rounded translucent box, lower third."""
    from PIL import Image, ImageDraw, ImageFont

    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if not text:
        return layer
    font = ImageFont.truetype(font_path, size=round(W * 0.062))
    draw = ImageDraw.Draw(layer)
    max_w = W * 0.82
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=font) <= max_w or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    lines.append(line)
    asc, desc = font.getmetrics()
    lh = asc + desc
    gap = round(lh * 0.25)
    block_h = len(lines) * lh + (len(lines) - 1) * gap
    block_w = max(draw.textlength(ln, font=font) for ln in lines)
    pad_x, pad_y = round(W * 0.045), round(W * 0.03)
    cx, top = W / 2, H * 0.72
    box = (cx - block_w / 2 - pad_x, top - pad_y, cx + block_w / 2 + pad_x, top + block_h + pad_y)
    draw.rounded_rectangle(box, radius=round(W * 0.03), fill=(0, 0, 0, 150))
    y = top
    for ln in lines:
        draw.text((cx, y), ln, font=font, fill=(255, 255, 255, 255), anchor="ma")
        y += lh + gap
    return layer


class Clip:
    """One scene: a still image with Ken Burns motion and a fading caption."""

    def __init__(self, img_path: Path, scene: dict, W: int, H: int, fps: int, font: str):
        from PIL import Image

        self.W, self.H, self.fps = W, H, fps
        self.n = max(1, round(scene["duration"] * fps))
        self.motion = scene["motion"]
        src = Image.open(img_path).convert("RGB")
        scale = max(W * 1.25 / src.width, H * 1.25 / src.height, 1.0)
        self.img = src.resize((round(src.width * scale), round(src.height * scale)), Image.LANCZOS)
        self.caption = caption_layer(scene.get("caption", ""), W, H, font)
        self.cap_start, self.cap_end = 0, self.n

    def set_transitions(self, t_in: int, t_out: int) -> None:
        self.cap_start, self.cap_end = t_in, self.n - t_out

    def frame(self, k: int):
        from PIL import Image

        t = ease(k / max(1, self.n - 1))
        iw, ih = self.img.size
        fit = min(iw / self.W, ih / self.H)           # largest W:H crop that fits
        full_w, full_h = self.W * fit, self.H * fit
        if self.motion in ("zoom_in", "zoom_out"):
            z = 1 + 0.18 * (t if self.motion == "zoom_in" else 1 - t)
            cw, ch = full_w / z, full_h / z
            x0, y0 = (iw - cw) / 2, (ih - ch) / 2
        else:
            cw, ch = full_w / 1.12, full_h / 1.12
            span_x, span_y = iw - cw, ih - ch
            p = t if self.motion in ("pan_right", "pan_down") else 1 - t
            x0 = span_x * p if self.motion.startswith("pan_l") or self.motion.startswith("pan_r") else span_x / 2
            y0 = span_y * p if self.motion in ("pan_up", "pan_down") else span_y / 2
        frame = self.img.transform((self.W, self.H), Image.EXTENT, (x0, y0, x0 + cw, y0 + ch), Image.BILINEAR)
        # Captions stay out of crossfades: fade in after the incoming transition, fade out
        # before the outgoing one, so two captions never overlap.
        fade = 0.25 * self.fps
        alpha = min(1.0, max(0.0, (k - self.cap_start) / fade), max(0.0, (self.cap_end - k) / fade))
        if alpha > 0:
            cap = self.caption
            if alpha < 1:
                cap = cap.copy()
                cap.putalpha(cap.getchannel("A").point(lambda v: int(v * alpha)))
            frame = Image.alpha_composite(frame.convert("RGBA"), cap).convert("RGB")
        return frame


def edit(plan: dict, images: list[Path], out: Path, a) -> None:
    import av
    from PIL import Image

    W, H, fps = a.video_width, a.video_height, a.fps
    font = find_font(a.font)
    clips = [Clip(p, s, W, H, fps, font) for p, s in zip(images, plan["scenes"])]
    T = round(a.crossfade * fps)
    for i, clip in enumerate(clips):
        clip.set_transitions(T if i > 0 else 0, T if i < len(clips) - 1 else 0)

    out.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(out), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
    stream.options = {"crf": "20", "preset": "medium"}

    def emit(img):
        for packet in stream.encode(av.VideoFrame.from_image(img)):
            container.mux(packet)

    total = 0
    for i, clip in enumerate(clips):
        start = T if i > 0 else 0                       # first T frames were used by the crossfade
        end = clip.n - T if i < len(clips) - 1 else clip.n
        for k in range(start, end):
            emit(clip.frame(k))
            total += 1
        if i < len(clips) - 1:
            nxt = clips[i + 1]
            for j in range(T):
                emit(Image.blend(clip.frame(clip.n - T + j), nxt.frame(j), (j + 1) / (T + 1)))
                total += 1
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    print(f"saved {out}  ({total / fps:.1f}s, {W}x{H} @ {fps}fps)")


# --------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("prompt", help="print the planning prompt for any chat LLM")
    pl = sub.add_parser("plan", help="get a plan from an OpenAI-compatible API")
    for s in (pr, pl):
        s.add_argument("idea")
        s.add_argument("--scenes", type=int, default=6)
        s.add_argument("--seconds", type=int, default=15)
        s.add_argument("--language", default="English", help="caption language")
    pl.add_argument("--provider", choices=sorted(PROVIDERS), help="preset base URL")
    pl.add_argument("--base-url", help="any OpenAI-compatible endpoint, e.g. http://127.0.0.1:1234/v1")
    pl.add_argument("--model", required=True)
    pl.add_argument("--api-key-env", default="LLM_API_KEY", help="environment variable holding the key")
    pl.add_argument("-o", "--output", type=Path, default=Path("plan.json"))

    for name in ("render", "edit", "run"):
        s = sub.add_parser(name)
        s.add_argument("plan", type=Path)
        s.add_argument("--work", type=Path, help="scene image folder (default: <plan>_scenes)")
        if name in ("render", "run"):
            s.add_argument("--server", default="http://127.0.0.1:8188")
            s.add_argument("--width", type=int, default=768)
            s.add_argument("--height", type=int, default=1344)
            s.add_argument("--seed", type=int, default=1000)
            s.add_argument("--steps", type=int, default=8)
            s.add_argument("--sampler", default="euler")
            s.add_argument("--unet", default="krea2_turbo_int8_convrot.safetensors")
            s.add_argument("--clip", default="qwen3vl_4b_int8_convrot.safetensors")
            s.add_argument("--clip-type", default="krea2")
            s.add_argument("--vae", default="qwen_image_vae.safetensors")
            s.add_argument("--force", action="store_true", help="re-render scenes that already exist")
        if name in ("edit", "run"):
            s.add_argument("-o", "--output", type=Path, help="video path (default: <plan>.mp4)")
            s.add_argument("--video-width", type=int, default=720)
            s.add_argument("--video-height", type=int, default=1280)
            s.add_argument("--fps", type=int, default=30)
            s.add_argument("--crossfade", type=float, default=0.5, help="seconds")
            s.add_argument("--font", help="TTF/TTC font for captions")

    a = p.parse_args(argv)

    if a.cmd in ("prompt", "plan"):
        text = PLANNER_PROMPT.format(idea=a.idea, scenes=a.scenes, seconds=a.seconds, language=a.language)
        if a.cmd == "prompt":
            print(text)
            return
        base = a.base_url or (PROVIDERS.get(a.provider) if a.provider else None)
        if not base:
            sys.exit("Give --provider or --base-url.")
        plan = validate_plan(extract_json(ask_llm(base, a.model, text, os.environ.get(a.api_key_env))))
        a.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved {a.output}  ({len(plan['scenes'])} scenes, "
              f"{sum(s['duration'] for s in plan['scenes']):.1f}s)")
        return

    plan = load_plan(a.plan)
    work = a.work or a.plan.with_name(a.plan.stem + "_scenes")
    if a.cmd in ("render", "run"):
        images = render(plan, work, a)
    else:
        images = [work / f"scene_{i:02d}.png" for i in range(1, len(plan["scenes"]) + 1)]
        missing = [p.name for p in images if not p.is_file()]
        if missing:
            sys.exit(f"Missing scene images in {work}: {', '.join(missing)} (run 'render' first)")
    if a.cmd in ("edit", "run"):
        edit(plan, images, a.output or a.plan.with_suffix(".mp4"), a)


if __name__ == "__main__":
    main()

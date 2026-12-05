# idea-to-short

**One idea in, a captioned vertical video out.** A cloud LLM does the thinking, your own GPU
does the heavy rendering, and a small Python script does the editing.

<p align="center"><img src="examples/preview.gif" alt="demo video preview" width="216"></p>

![six scenes of the demo](examples/storyboard.jpg)

*Demo: "a 15-second promo for a tiny café in a rainy Seoul alley". Plan written by an LLM,
6 scenes rendered locally on an AMD Radeon RX 6900 XT, edited automatically.
[English](examples/rainy-cafe.mp4) · [Korean captions](examples/rainy-cafe-ko.mp4)*

## How it works

```
 idea ──► LLM planner ──► plan.json ──► ComfyUI (local GPU) ──► scene PNGs ──► editor ──► MP4
          any chat model    title, style,    one still per scene     Ken Burns motion,
          or API            scenes, captions                         crossfades, captions
```

| Stage | Runs on | Why there |
| --- | --- | --- |
| Plan | a cloud LLM (any chat UI or an OpenAI-compatible API) or a local one | creative structure and copy are where big models shine, and it is one cheap request |
| Render | your GPU through ComfyUI | dozens of high-res images cost nothing extra and never leave your machine |
| Edit | Python + PyAV (FFmpeg) | deterministic, scriptable, no editor needed |

The plan is a small JSON file, so you can read and tweak it before spending GPU time:

```json
{
  "title": "Rainy Alley Café",
  "style": "cinematic photography, shot on 35mm film, Kodak Portra 400, ...",
  "scenes": [
    { "prompt": "A narrow Seoul back alley at blue-hour dusk in light rain, ...",
      "caption": "Rain outside?", "duration": 2.5, "motion": "zoom_in" }
  ]
}
```

`motion` is one of `zoom_in`, `zoom_out`, `pan_left`, `pan_right`, `pan_up`, `pan_down`.

## Usage

```powershell
# 1a. No API key? Print the planning prompt, paste it into any chat LLM, save the reply as plan.json
python pipeline.py prompt "15-second promo for a tiny café in a rainy Seoul alley" --language Korean

# 1b. Or call an OpenAI-compatible API directly (key read from $env:LLM_API_KEY)
python pipeline.py plan "..." --provider xai      --model <model-name>
python pipeline.py plan "..." --provider openai   --model <model-name>
python pipeline.py plan "..." --provider lmstudio --model <local-model>     # no key needed
python pipeline.py plan "..." --base-url http://host:port/v1 --model <name>

# 2. Render + edit (ComfyUI must be running)
python pipeline.py run plan.json            # -> plan.mp4, scenes in plan_scenes/

# or step by step: re-render one scene by deleting its PNG, then edit again
python pipeline.py render plan.json
python pipeline.py edit plan.json -o final.mp4 --crossfade 0.4
```

Rendering is resumable: existing scene images are reused unless you pass `--force`, so you
can swap captions or timing (like the Korean version above) without touching the GPU.

## Requirements

- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) running locally, with a text-to-image
  model. Defaults are the Krea 2 Turbo INT8 set from
  [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2)
  (`--unet`, `--clip`, `--clip-type`, `--vae` to use anything else).
- Python 3.9+ with `pip install pillow av` (the editor; planning and rendering are standard library).
- A font with your caption language. Korean/CJK fonts are found automatically on Windows,
  macOS and common Linux installs; otherwise pass `--font`.

## Tested on

| | |
| --- | --- |
| GPU | AMD Radeon RX 6900 XT 16 GB (RDNA2), Windows 11 |
| ComfyUI | 0.43.0 via [comfyui-rocm](https://github.com/patientx-cfz/comfyui-rocm), PyTorch 2.14 + ROCm 10.1, `--enable-dynamic-vram` |
| Timing | 6 scenes at 768×1344, 8 steps: **≈ 44 s per scene, ≈ 4.5 min total**; editing the 13 s video: **≈ 13 s** |

The API planner was tested against a mock OpenAI-compatible server (request shape, auth
header, JSON extraction from fenced replies). The demo plan itself was written by Claude in
a chat session, i.e. path 1a.

## Roadmap

- [ ] Image-to-video model per scene instead of Ken Burns stills, where VRAM allows
- [ ] Background music and voice-over track
- [ ] Person-preserving compositing: drop the same product or person into every scene
- [ ] Batch mode: one idea → several variants (hooks, languages, aspect ratios)

## Responsible use

Generated people are anonymous; don't use the tool to depict real people without consent or
to make misleading ads. Check the license of the image model you use before commercial use.

## License

MIT – see [LICENSE](LICENSE).

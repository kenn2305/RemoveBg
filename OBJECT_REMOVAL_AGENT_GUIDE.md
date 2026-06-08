# Agent Guide: Object Removal In Video

This guide is for future agents extending `E:\Tool_xoa_nen` from "human background removal" to "selected object removal in video".

The current project uses Robust Video Matting (RVM). RVM is good for human matting, but it is not the right model for arbitrary objects. For object removal, the correct pipeline is:

1. Let the user choose the exact object to remove.
2. Segment and track that object through the video.
3. Inpaint the masked area so the background is reconstructed.
4. Encode the final video with the original resolution, FPS, and audio when possible.

Do not implement fully automatic deletion as the default behavior. It can remove the wrong object. The default UX must be user-guided: the user selects the object, the AI tracks it.

## Product Behavior

### Default mode: user-selected object removal

The tool should work like this:

1. User opens a video.
2. Tool shows a preview frame.
3. User chooses the object to remove by drawing a box and/or clicking points.
4. Tool creates a mask for that object on the prompt frame.
5. Tool shows a mask preview overlay before processing the whole video.
6. User confirms or adjusts the prompt.
7. Tool tracks the selected object across frames.
8. Tool inpaints the masked region.
9. Tool exports a high-quality MP4 with original resolution/FPS and original audio if FFmpeg is available.

### Optional future mode: auto-detect candidates

Auto-detection may be added later, but only as a candidate picker:

1. Tool detects possible objects.
2. Tool shows numbered candidates.
3. User selects one or more candidates.
4. Tool previews masks.
5. User confirms before deletion.

Never silently remove automatically detected objects without confirmation.

## Recommended Models

### Mask selection and video tracking: SAM 2

Use Meta Segment Anything Model 2 (SAM 2).

Primary sources:

- Meta SAM 2: https://ai.meta.com/research/sam2/
- SAM 2 GitHub: https://github.com/facebookresearch/sam2
- SAM 2 paper: https://arxiv.org/abs/2408.00714

Why SAM 2:

- Supports promptable object segmentation using boxes, points, and masks.
- Supports video object segmentation and mask propagation.
- Works for general objects, not only humans.
- Suitable for fixed objects and moderately moving objects.

Recommended checkpoints:

- High quality: `sam2.1_hiera_large.pt`
- Balanced: `sam2.1_hiera_base_plus.pt`
- Lower VRAM: `sam2.1_hiera_small.pt` or `sam2.1_hiera_tiny.pt`

### Video inpainting: ProPainter first, LaMa fallback

Preferred:

- ProPainter or another temporal video inpainting engine.

Fallback:

- LaMa image inpainting per frame, only for static-camera/fixed-object cases.

Sources:

- ProPainter GitHub: https://github.com/sczhou/ProPainter
- LaMa GitHub: https://github.com/advimman/lama
- LaMa paper: https://openaccess.thecvf.com/content/WACV2022/papers/Suvorov_Resolution-Robust_Large_Mask_Inpainting_With_Fourier_Convolutions_WACV_2022_paper.pdf

Important:

- Per-frame inpainting can flicker. Use video inpainting whenever possible.
- For "fixed object in fixed camera" video, a simpler static mask + LaMa fallback can be acceptable.

## Project Architecture

Add separate modules. Do not mix object removal logic into `src/processor.py`, which is the RVM human matting pipeline.

Recommended files:

```text
src/
  object_prompt.py        # prompt data types, box/point parsing, validation
  object_mask.py          # SAM 2 mask creation and video propagation
  object_inpaint.py       # ProPainter/LaMa wrappers
  object_remover.py       # full pipeline orchestration
  video_io.py             # optional shared video decode/encode helpers
```

Update existing files:

```text
src/config.py             # add remove_object mode and model paths
app.py                    # add object-removal UI
main.py                   # add CLI options
requirements.txt          # add optional dependencies or document separate install
README.md                 # user-facing instructions
scripts/
  install_object_removal.bat
```

## Configuration To Add

Add these to `src/config.py` or a dedicated `src/object_config.py`:

```python
OBJECT_REMOVAL_MODE = "remove_object"

SAM2_DIR = MODELS_DIR / "sam2"
SAM2_CHECKPOINTS_DIR = SAM2_DIR / "checkpoints"
SAM2_DEFAULT_CHECKPOINT = SAM2_CHECKPOINTS_DIR / "sam2.1_hiera_large.pt"
SAM2_DEFAULT_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"

PROPAINTER_DIR = MODELS_DIR / "ProPainter"

OBJECT_WORK_DIR_PREFIX = ".object_work_"
DEFAULT_MASK_DILATE = 9
DEFAULT_MASK_FEATHER = 5
DEFAULT_INPAINT_ENGINE = "propainter"
```

Also extend output modes:

```python
OUTPUT_MODES["remove_object"] = "Remove selected object from video"
```

If adding this mode would confuse the current RVM UI, keep it in a separate object-removal tab instead of the existing output-mode combo.

## Data Structures

Create `src/object_prompt.py`.

Recommended prompt model:

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class ObjectPrompt:
    frame_index: int = 0
    box: tuple[int, int, int, int] | None = None
    positive_points: tuple[tuple[int, int], ...] = ()
    negative_points: tuple[tuple[int, int], ...] = ()

    def validate(self, width: int, height: int) -> None:
        ...
```

Rules:

- At least one of `box` or `positive_points` is required.
- Box format is `x1,y1,x2,y2`.
- Coordinates must be clamped/validated against frame dimensions.
- `x2 > x1` and `y2 > y1`.
- `frame_index` must be inside video frame range.

CLI parser:

```python
def parse_box(text: str) -> tuple[int, int, int, int]:
    parts = [int(p.strip()) for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError("Box must be x1,y1,x2,y2")
    return tuple(parts)
```

## Pipeline

### Step 1. Decode video

Goal:

- Extract frames with original width/height.
- Preserve FPS as accurately as possible.
- Keep original audio for later muxing.

Use PyAV or FFmpeg. The current project already has `src/ffmpeg.py` to locate FFmpeg, including WinGet-installed FFmpeg when PATH is not refreshed.

Do not use `%TEMP%` for intermediate files. This project has already hit Windows permission problems with Python temp folders. Put all temporary work under the output folder.

Recommended work folder:

```text
output/.<input_stem>_object_work_<uuid>/
  frames/frame_000000.png
  masks/mask_000000.png
  previews/preview_000000.png
  inpainted/frame_000000.png
```

Cleanup:

- Delete work folder after successful output.
- Keep work folder if debug mode is enabled or if an error occurs.

### Step 2. Prompt frame extraction

The UI should show a frame before running the full pipeline.

Minimum viable UI:

- Button: "Choose prompt frame"
- Preview area showing the selected frame
- Input field: `x1,y1,x2,y2`
- Button: "Preview mask"
- Button: "Confirm and remove"

Better UI:

- Draw rectangle directly on frame preview.
- Left click = positive point.
- Right click = negative point.
- Reset prompt button.
- Zoom support for precise selection.

Important:

- The user chooses what to remove.
- The tool must not decide and remove objects without confirmation.

### Step 3. Build mask on prompt frame

In `src/object_mask.py`, implement:

```python
def create_prompt_mask(
    frames_dir: Path,
    prompt: ObjectPrompt,
    checkpoint: Path,
    config: str,
    device: str,
) -> np.ndarray:
    ...
```

Output:

- `np.ndarray` mask with shape `(height, width)`.
- Values are `0` for keep and `255` for remove.

Preview overlay:

- Create an image where mask area is red/transparent over the frame.
- Show this preview in the UI before full processing.

### Step 4. Propagate mask through video

Implement:

```python
def propagate_object_masks(
    frames_dir: Path,
    prompt: ObjectPrompt,
    masks_dir: Path,
    *,
    checkpoint: Path,
    config: str,
    device: str,
    mask_dilate: int,
    mask_feather: int,
    fixed_object_mode: bool,
) -> list[Path]:
    ...
```

SAM 2 pseudo:

```python
predictor = build_sam2_video_predictor(config, checkpoint, device=device)
state = predictor.init_state(video_path=str(frames_dir))
predictor.add_new_points_or_box(
    inference_state=state,
    frame_idx=prompt.frame_index,
    obj_id=1,
    box=np.array(prompt.box, dtype=np.float32) if prompt.box else None,
    points=np.array(prompt.positive_points + prompt.negative_points, dtype=np.float32),
    labels=np.array([1] * len(prompt.positive_points) + [0] * len(prompt.negative_points)),
)
for frame_idx, obj_ids, masks in predictor.propagate_in_video(state):
    mask = mask_for_obj_id(masks, obj_ids, obj_id=1)
    save_mask(mask)
```

Mask post-processing:

1. Convert logits/bool mask to 0/255 grayscale.
2. Dilate mask by `mask_dilate` pixels.
3. Feather edges with Gaussian blur if the inpainting engine benefits from soft edges.
4. Save debug overlay every N frames.

Fixed-object optimization:

- If camera is static and object is fixed, produce a stable mask.
- Option A: use the prompt-frame mask for all frames.
- Option B: propagate with SAM 2 and compute a union mask or median mask.
- Use stable mask only when it improves output. If the camera moves, stable mask will fail.

### Step 5. Inpaint

Implement in `src/object_inpaint.py`:

```python
def inpaint_video(
    frames_dir: Path,
    masks_dir: Path,
    output_frames_dir: Path,
    *,
    engine: str,
    propainter_dir: Path,
    chunk_size: int,
    device: str,
) -> list[Path]:
    ...
```

Engine behavior:

- `propainter`: temporal video inpainting. Preferred.
- `lama`: per-frame inpainting. Fallback only.
- `none/debug`: copy input frames and overlay masks for debugging.

ProPainter requirements:

- Do not hardcode absolute paths.
- Use configured `PROPAINTER_DIR`.
- Validate that repo/checkpoints exist before running.
- Run with chunks for long videos.
- Fail with a clear message if not installed.

LaMa requirements:

- Use only if available.
- Warn that temporal flicker is possible.
- Best for fixed camera and static object.

### Step 6. Encode final video

Use FFmpeg found by `src.ffmpeg.find_ffmpeg("ffmpeg")`.

MP4 command:

```powershell
ffmpeg -y -framerate <fps> -i inpainted/frame_%06d.png -i input.mp4 ^
  -map 0:v:0 -map 1:a? ^
  -c:v libx264 -crf 16 -preset medium -pix_fmt yuv420p ^
  -c:a aac -b:a 192k -shortest output.mp4
```

Requirements:

- Preserve original width/height.
- Preserve original average FPS when possible.
- Mux original audio if present.
- Use CRF 16 for best quality, CRF 18 for smaller output.
- Use `yuv420p` for broad compatibility.

Do not crop the video unless the user explicitly chooses crop mode.

## UI Implementation Plan

The current app is PySide6/Qt in `app.py`.

Add either a new tab or a separate group box. Prefer a new tab if UI becomes crowded.

Required controls:

- Mode selector or tab: "Remove Object"
- Input video picker
- Output path picker
- Prompt frame selector: spinbox or slider
- Preview frame display
- Box input: `x1,y1,x2,y2`
- Button: "Preview Mask"
- Button: "Confirm Mask"
- Button: "Remove Object"
- Options:
  - SAM 2 checkpoint/model size
  - Inpainting engine: `propainter`, `lama`
  - Mask dilate pixels
  - Mask feather pixels
  - Fixed-object mode checkbox
  - Keep debug frames checkbox

Recommended interaction:

1. User selects input video.
2. App auto extracts first frame preview.
3. User draws box or enters box.
4. User clicks "Preview Mask".
5. App runs SAM 2 on the prompt frame only.
6. App shows red overlay.
7. User adjusts if needed.
8. User clicks "Remove Object".
9. Full pipeline runs in a worker thread.

Validation:

- If no prompt exists, disable "Remove Object".
- If SAM 2 checkpoint is missing, show setup instructions.
- If FFmpeg is missing, block MP4 encode or offer PNG sequence debug output.
- If ProPainter is missing and engine is ProPainter, show setup instructions.

Do not block the Qt UI thread. Use `QThread`, matching the current `ProcessWorker` pattern.

## CLI Implementation Plan

Add options to `main.py`:

```python
@click.option("--box", default=None, help="Object box: x1,y1,x2,y2")
@click.option("--prompt-frame", type=int, default=0)
@click.option("--positive-points", default=None, help="Positive points: x,y;x,y")
@click.option("--negative-points", default=None, help="Negative points: x,y;x,y")
@click.option("--mask-dilate", type=int, default=9)
@click.option("--mask-feather", type=int, default=5)
@click.option("--fixed-object", is_flag=True, default=False)
@click.option("--inpaint-engine", type=click.Choice(["propainter", "lama", "debug"]), default="propainter")
@click.option("--keep-workdir", is_flag=True, default=False)
```

Usage:

```powershell
python main.py input.mp4 --mode remove_object --box 100,120,250,310 -o output.mp4 --quality sharp
```

Debug mask only:

```powershell
python main.py input.mp4 --mode remove_object --box 100,120,250,310 --inpaint-engine debug --keep-workdir
```

## Installation Script For Object Removal

Do not overload the default `install.bat` with every heavy object-removal dependency. Create:

```text
scripts/install_object_removal.bat
```

Suggested tasks:

1. Activate venv.
2. Install SAM 2 dependencies.
3. Clone or download SAM 2 into `models/sam2`.
4. Download selected SAM 2 checkpoint.
5. Clone ProPainter into `models/ProPainter`.
6. Download ProPainter checkpoints.
7. Run a small smoke test.

The exact SAM 2/ProPainter install commands may change. Use the current official GitHub instructions when implementing.

## MVP Milestones

### Milestone 1: CLI mask generation only

Goal:

- `--mode remove_object --box x1,y1,x2,y2`
- Decode frames.
- Generate masks using SAM 2.
- Save masks and overlays.
- No inpainting yet.

Acceptance:

- Masks have same resolution as input frames.
- Prompt object is white in mask.
- Background is black.
- Overlay preview is visually correct.

### Milestone 2: CLI full removal

Goal:

- Add ProPainter wrapper.
- Inpaint masked frames.
- Encode MP4.

Acceptance:

- Output opens in VLC/Windows media player.
- Width/height/FPS match input.
- Audio exists if input had audio.
- Removed object is not visible in test clip.

### Milestone 3: Desktop UI with text box prompt

Goal:

- Add object-removal UI.
- User enters box manually.
- Preview mask.
- Run full removal.

Acceptance:

- UI does not freeze.
- User can preview before confirming.
- Error messages are clear.

### Milestone 4: Draw box on preview

Goal:

- User draws rectangle directly on frame.
- Optional positive/negative points.

Acceptance:

- Coordinates map correctly from scaled preview to original frame.
- Zoom/resize does not corrupt coordinates.

### Milestone 5: Candidate auto-detect mode

Goal:

- Optional candidate masks for user selection.

Acceptance:

- User must confirm selected candidates.
- No silent deletion.

## Testing Checklist

### Environment

- `src.ffmpeg.find_ffmpeg("ffmpeg")` returns a path.
- `src.ffmpeg.find_ffmpeg("ffprobe")` returns a path.
- SAM 2 checkpoint exists.
- ProPainter/LaMa engine exists if selected.

### Mask tests

- Static object, static camera.
- Static object, moving camera.
- Object partially occluded.
- Object near frame edge.
- Small object.
- Multiple similar objects, confirm the selected one is tracked.

### Inpaint tests

- 10-frame smoke test.
- 100-frame short clip.
- Clip with audio.
- Clip with 24 FPS, 29.97 FPS, 30 FPS.
- HD input, 1080p input if GPU permits.

### FFprobe verification

```powershell
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,avg_frame_rate,pix_fmt output.mp4
ffprobe -v error -select_streams a:0 -show_entries stream=codec_name output.mp4
```

### Visual verification

- No crop.
- No resolution loss.
- Removed region is plausible.
- No strong temporal flicker.
- Audio sync is acceptable.

## Known Risks

- SAM 2 may drift if the object is occluded or exits/re-enters frame.
- Add prompt refinement on later frames if drift occurs.
- LaMa fallback may flicker because it is frame-by-frame.
- Video inpainting is VRAM-heavy.
- Very large masks are harder to inpaint convincingly.
- Reflective/transparent objects are harder to remove.
- If the background behind the object was never visible, the inpaint result is hallucinated.

## Implementation Rules

- Keep RVM human background removal working.
- Add object removal as a separate mode/path.
- Do not remove or downgrade FFmpeg helper logic.
- Do not use `%TEMP%` for heavy intermediate frames.
- Do not crop unless explicitly requested.
- Preserve input resolution.
- Preserve FPS.
- Preserve audio when possible.
- Give clear setup errors instead of silent failure.
- Prefer preview/confirmation over fully automatic deletion.


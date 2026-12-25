# SAM 2.1 video tracking demo

This local PyQt app for macOS and Windows uses the video predictor from [Meta’s official SAM 2 repository](https://github.com/facebookresearch/sam2).

Tracking runs on the Apple GPU (MPS) when available, otherwise on the CPU.

## Run the demo

Set up the environment first (see below).

On macOS, double-click `Start SAM 2.1.command`, or run this command from the workspace in Terminal.

```sh
.venv/bin/python sam2_gui.py
```

On Windows, double-click `Start SAM 2.1.cmd`, or run this command from the workspace in PowerShell.

```powershell
.\.venv-win\Scripts\python.exe .\sam2_gui.py
```

1. Click **Open video** and select a local file.
2. Use the timeline to find a frame where the object is visible. Drag a tight box around it.
3. Choose **Tiny** (default), **Small**, **Base Plus**, or **Large** from **SAM 2.1 model**. Click **Track object** to track forward and backward from your selection across the full video.
4. Click **Play result** or scrub the results. The green overlay shows the predicted mask. Change **Speed** from 0.25× to 8× at any time during playback.
5. Click **Export MP4** to save the full result at its original speed with the overlay and the first source audio track when available. The H.264 video uses the preview resolution (up to 960 pixels on the long side) and holds each analyzed frame until the next sample.

To try another model on the same object, select it and click **Track object** again. The result checkbox identifies the model that produced the current overlay. Uncheck it to select a different object or frame.

**Frames to analyze per second** defaults to 3. Higher values give smoother results and take more time. Check **Analyze every frame** to process every frame in the video. The first, selected, and last frames are always included. The app stores temporary frames on disk during tracking and playback.

## Recreate the environment

### macOS

Run these commands from the workspace with Git and [`uv`](https://docs.astral.sh/uv/) available. The four checkpoints need about 1.5 GB.

```sh
[ -d official-sam2 ] || git clone --depth 1 https://github.com/facebookresearch/sam2.git official-sam2
for variant in tiny small base_plus large; do
  file="sam2.1_hiera_$variant.pt"
  path="official-sam2/checkpoints/$file"
  [ -f "$path" ] || { curl --fail --location --output "$path.part" \
    "https://dl.fbaipublicfiles.com/segment_anything_2/092824/$file" && mv "$path.part" "$path"; }
done
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch torchvision PyQt6 opencv-python-headless imageio-ffmpeg setuptools wheel
SAM2_BUILD_CUDA=0 uv pip install --python .venv/bin/python --no-build-isolation -e ./official-sam2
```

### Windows

Run these PowerShell commands from the workspace with Git, Python 3.12, and `uv` available. Skip the clone if the repository is already present.

```powershell
git clone --depth 1 https://github.com/facebookresearch/sam2.git official-sam2
foreach ($variant in 'tiny','small','base_plus','large') {
    $file = "sam2.1_hiera_$variant.pt"
    $path = "official-sam2/checkpoints/$file"
    if (-not (Test-Path -LiteralPath $path)) {
        curl.exe --fail --location --output "$path.part" "https://dl.fbaipublicfiles.com/segment_anything_2/092824/$file"
        if ($LASTEXITCODE -ne 0) { throw "Download failed for $file" }
        Move-Item -LiteralPath "$path.part" -Destination $path
    }
}
uv venv --python 3.12 .venv-win
uv pip install --python .venv-win/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-win/Scripts/python.exe PyQt6 opencv-python-headless imageio-ffmpeg setuptools wheel
$env:SAM2_BUILD_CUDA = '0'
uv pip install --python .venv-win/Scripts/python.exe --no-build-isolation -e .\official-sam2
```

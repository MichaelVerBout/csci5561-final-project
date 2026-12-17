"""Generates ../rtmo_sp_finetune_colab.ipynb. Edit cells here, then run: python notebooks/tools/build_colab_notebook.py"""
import json

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": s.strip("\n").splitlines(keepends=True)})


md(r"""
# Fine-tune RTMO-s for single-person pose (CSCI 5561 final project)

This notebook fine-tunes the released **RTMO-s** model (Lu et al., CVPR 2024; body7 weights) on
COCO images that contain **exactly one person**, at a **smaller input size** (416 by default instead of 640),
with an extra augmentation (`DeskCrop`) that cuts people off between the chest and the hips, like a laptop
webcam looking at someone sitting at a desk. The architecture is unchanged; only the training data,
input size and augmentation change.

**How to run:** `Runtime → Change runtime type → GPU`, then run the cells top to bottom.

* Leave `QUICK_TEST = True` for a first check (1 epoch on 300 images, about 10–15 minutes including setup).
* Set `QUICK_TEST = False` for the real run (30 epochs on ~19k images; a few hours on a T4, faster on L4/A100).

Everything that must survive a disconnect (checkpoints, logs, the exported ONNX model) is written to
Google Drive under `DRIVE_DIR`. **If the runtime disconnects:** reconnect and run all cells again from the top.
Setup and data download take ~10 minutes, and the training cell automatically resumes from the last saved epoch.

### Follow-up runs (after the first 416 run)

Each row is a separate run; change only these settings (keep `QUICK_TEST = False`). They write to different
folders, so they can run at the same time in separate Colab sessions. Each takes ~2 hours on an A100.

| Run | `INPUT_SIZE` | `DESK_CROP_PROB` | `LR` | `RUN_TAG` | `RUN_BASELINE` | Question it answers |
|---|---|---|---|---|---|---|
| A | 320 | 0.5 | 1e-4 | `''` | `True` | Does fine-tuning help even more at the smallest input? |
| B | 416 | 0.0 | 1e-4 | `'nodesk'` | `False` | How much of the gain comes from the desk-crop augmentation? |
| C | 416 | 0.5 | 2e-5 | `'lr2e-5'` | `False` | Does a gentler learning rate keep general accuracy while still adapting? |
""")

md("## 1. Settings")
code(r"""
QUICK_TEST = True          # True: 1 epoch on 300 images to check that everything works

INPUT_SIZE = 416           # model input size in pixels (multiple of 32), e.g. 416 or 320
EPOCHS = 30
BATCH_SIZE = 32            # 32 fits a 16 GB T4 with --amp; 64 is fine on an A100
LR = 1e-4
DESK_CROP_PROB = 0.5       # probability of the chest-to-hips crop augmentation
MAX_TRAIN_IMAGES = 0       # 0 = all ~19k single-person COCO train images
RUN_TAG = ''               # extra name for this run, e.g. 'nodesk' -> rtmo-s_sp_416_nodesk
RUN_BASELINE = True        # evaluate the released model first (only needed once per input size)

REPO_URL = 'https://github.com/MichaelVerBout/csci5561-final-project.git'
REPO_BRANCH = 'main'
MMPOSE_COMMIT = '759b39c13fea6ba094afc1fa932f51dc1b11cbf9'
DRIVE_DIR = '/content/drive/MyDrive/rtmo_sp'

# ---------------------------------------------------------------------------
import os, subprocess

if QUICK_TEST:
    EPOCHS, MAX_TRAIN_IMAGES = 1, 300

RUN_NAME = (f'rtmo-s_sp_{INPUT_SIZE}' + (f'_{RUN_TAG}' if RUN_TAG else '')
            + ('_quicktest' if QUICK_TEST else ''))
WORK_DIR = f'{DRIVE_DIR}/work_dirs/{RUN_NAME}'
REPO = '/content/csci5561-final-project'
VENV_PY = '/content/venv/bin/python'
DATA = '/content/data/'          # must end with '/'

# Colab's PYTHONPATH and inline matplotlib backend break the separate Python 3.10 env.
BASE_ENV = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
BASE_ENV['MPLBACKEND'] = 'Agg'

def sh(cmd, env=None, cwd=None):
    # Run a shell command, stream its output, and stop the notebook if it fails.
    print('$', cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, executable='/bin/bash', cwd=cwd,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**BASE_ENV, **(env or {})})
    for line in p.stdout:
        print(line, end='', flush=True)
    if p.wait() != 0:
        raise RuntimeError(f'command failed with exit code {p.returncode}: {cmd}')

print('run name :', RUN_NAME)
print('work dir :', WORK_DIR)
""")

md("## 2. Check the GPU and mount Google Drive")
code(r"""
sh('nvidia-smi --query-gpu=name,memory.total --format=csv')
from google.colab import drive
drive.mount('/content/drive')
os.makedirs(WORK_DIR, exist_ok=True)
""")

md("## 3. Get the code (our repo + MMPose at a pinned commit)")
code(r"""
if os.path.isdir(REPO):
    sh(f'git fetch origin {REPO_BRANCH} && git checkout {REPO_BRANCH} && git pull --ff-only', cwd=REPO)
else:
    sh(f'git clone --branch {REPO_BRANCH} {REPO_URL} {REPO}')

MMPOSE = f'{REPO}/third_party/mmpose'
if not os.path.isdir(MMPOSE):
    sh(f'git clone https://github.com/open-mmlab/mmpose.git {MMPOSE}')
sh(f'git checkout -q {MMPOSE_COMMIT} && git log -1 --oneline', cwd=MMPOSE)
sh('git log -1 --oneline', cwd=REPO)
""")

md(r"""
## 4. Install the training environment (~3–5 minutes)

MMPose's RTMO code needs `mmcv` 2.1 and `mmdet` 3.3, which only have prebuilt GPU packages for PyTorch 2.1 and
Python ≤ 3.11. Colab's own Python is newer, so we create a separate Python 3.10 environment with `uv` and run all
training commands with it. Nothing here changes Colab's default Python.
""")
code(r"""
sh('pip -q install uv')
sh('uv venv /content/venv --python 3.10 --seed -q')
UV = f'uv pip install -q --python {VENV_PY}'
sh(f'{UV} torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121')
sh(f'{UV} numpy==1.26.4 opencv-python-headless==4.9.0.80 mmengine==0.10.4 "setuptools<70" '
   'onnx==1.16.2 onnxruntime==1.19.2 pycocotools==2.0.8 xtcocotools==1.14.3 '
   'json_tricks munkres scipy matplotlib pillow terminaltables shapely tqdm')
sh(f'{UV} https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/'
   'mmcv-2.1.0-cp310-cp310-manylinux1_x86_64.whl')
sh(f'{UV} mmdet==3.3.0 --no-deps')
sh(f'{UV} --no-deps --no-build-isolation -e {MMPOSE}')
sh(f'{VENV_PY} -c "import torch, mmcv, mmcv.ops, mmdet, mmpose; '
   'print(\'torch\', torch.__version__, \'cuda\', torch.cuda.is_available(), '
   'torch.cuda.get_device_name(0) if torch.cuda.is_available() else \'-\'); '
   'print(\'mmcv\', mmcv.__version__, \'mmdet\', mmdet.__version__, \'mmpose\', mmpose.__version__)"')
""")

md(r"""
## 5. Download the single-person COCO subsets (~5 minutes)

We only download the COCO images we use, not the full 18 GB training set:
an image is kept when it contains exactly one person annotation (≥ 6 labelled keypoints for training,
≥ 1 for validation). That gives ~19k training images and 921 validation images.
""")
code(r"""
ANN = f'{DATA}coco/annotations'
os.makedirs(ANN, exist_ok=True)
if not os.path.exists(f'{ANN}/person_keypoints_train2017.json'):
    sh(f'curl -sSL -o {DATA}ann.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip')
    sh(f'unzip -q -o {DATA}ann.zip "annotations/person_keypoints_*" -d {DATA}coco && rm {DATA}ann.zip')

workers = 64
sh(f'{VENV_PY} -m rtmo_sp.make_coco_subset --ann {ANN}/person_keypoints_val2017.json '
   f'--out {ANN}/sp_val2017.json --min-kpts 1 --download-to {DATA}coco/val2017 --workers {workers}', cwd=REPO)
sh(f'{VENV_PY} -m rtmo_sp.make_coco_subset --ann {ANN}/person_keypoints_train2017.json '
   f'--out {ANN}/sp_train2017.json --min-kpts 6 --max-images {MAX_TRAIN_IMAGES} '
   f'--download-to {DATA}coco/train2017 --workers {workers}', cwd=REPO)
""")

md("## 6. Shared settings for training, testing and export")
code(r"""
TRAIN_ENV = {
    'PYTHONPATH': REPO,
    'RTMO_SP_DATA': DATA,
    'RTMO_SP_SIZE': str(INPUT_SIZE),
    'RTMO_SP_EPOCHS': str(EPOCHS),
    'RTMO_SP_BATCH': str(BATCH_SIZE),
    'RTMO_SP_WORKERS': str(min(8, os.cpu_count())),
    'RTMO_SP_LR': str(LR),
    'RTMO_SP_DESKCROP': str(DESK_CROP_PROB),
}
CONFIG = 'rtmo_sp/configs/rtmo-s_sp_coco.py'
PRETRAINED = ('https://download.openmmlab.com/mmpose/v1/projects/rtmo/'
              'rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.pth')

def test(checkpoint, size, tag):
    # Evaluate a checkpoint on the single-person val subset at a given input size.
    env = {**TRAIN_ENV, 'RTMO_SP_SIZE': str(size)}
    out = f'{WORK_DIR}/test_{tag}'
    sh(f'{VENV_PY} third_party/mmpose/tools/test.py {CONFIG} {checkpoint} --work-dir {out} '
       f'2>&1 | grep -E "coco/AP|Traceback|Error" ; test ${{PIPESTATUS[0]}} -eq 0', env=env, cwd=REPO)
""")

md(r"""
## 7. Baseline: the released model before fine-tuning

Accuracy of the unmodified RTMO-s on the same validation images, at its native 640 input and at our smaller size.
This is the "before" number for the report. Skip this cell when resuming.
""")
code(r"""
if RUN_BASELINE:
    test(PRETRAINED, 640, 'baseline_640')
    if INPUT_SIZE != 640:
        test(PRETRAINED, INPUT_SIZE, f'baseline_{INPUT_SIZE}')
else:
    print('skipped (RUN_BASELINE = False)')
""")

md(r"""
## 8. Fine-tune

Resumes automatically if this run already has a checkpoint on Drive. Training log lines appear every 50 iterations;
validation runs every 5 epochs and at the end, and the best checkpoint (by COCO AP) is kept.
""")
code(r"""
resume = os.path.exists(f'{WORK_DIR}/last_checkpoint')
print('resuming from', open(f'{WORK_DIR}/last_checkpoint').read() if resume else 'released RTMO-s weights')
sh(f'{VENV_PY} third_party/mmpose/tools/train.py {CONFIG} --work-dir {WORK_DIR} --amp'
   + (' --resume' if resume else ''), env=TRAIN_ENV, cwd=REPO)
""")

md("## 9. Evaluate the best checkpoint and export it to ONNX")
code(r"""
import glob
best = sorted(glob.glob(f'{WORK_DIR}/best_coco_AP_epoch_*.pth'), key=os.path.getmtime)[-1]
print('best checkpoint:', best)
test(best, INPUT_SIZE, f'finetuned_{INPUT_SIZE}')

ONNX = f'{WORK_DIR}/{RUN_NAME}.onnx'
sh(f'{VENV_PY} -m rtmo_sp.export_onnx --config {CONFIG} --checkpoint {best} '
   f'--size {INPUT_SIZE} --out {ONNX}', env=TRAIN_ENV, cwd=REPO)
sh(f'ls -la {WORK_DIR}')
""")

md(r"""
## 10. What to send back

Share the Drive folder printed above (`DRIVE_DIR/work_dirs/<run name>`). The important files are:

* `<run name>.onnx` – the fine-tuned model, ready for the laptop benchmark and the browser demo
* `best_coco_AP_epoch_*.pth` – the PyTorch checkpoint (needed to export other sizes later)
* `test_*/` and the timestamped folder – logs with the before/after accuracy numbers
""")

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
import os
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                   'rtmo_sp_finetune_colab.ipynb')
with open(out, 'w') as f:
    json.dump(nb, f, indent=1)
print('wrote', out, len(cells), 'cells')

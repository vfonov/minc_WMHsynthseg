#! /usr/bin/env python3
# -*- coding: utf-8 -*-
"""WMH-SynthSeg (and other UNet3D checkpoints) in PyTorch as a drop-in replacement for `python -m apply_seg_onnx`.

Same command line, JSON configs, preprocessing (1 mm resampling, pad/trim, normalization, flip TTA), output files
(segmentation, -S, -F fuzzy maps, --measure csv) and batch modes (--bi/--bo, --li/--lo, --recover, --crash) as
apply_seg_onnx: its own parser and pipeline are used and only the network evaluation runs in PyTorch (whole volume,
one sample at a time). For the WMH-SynthSeg network family (pytorch-3dunet UNet3D, `unet3d/`):
  - model: a .pth/.pt checkpoint from --model or the config's "models"; for configs that name an ONNX model, the
    config key "torch_model" (prefixed with --model_prefix like "models"); the WMH-SynthSeg ONNX names
    (WMH-SynthSeg_v10_231110[_new].onnx) default to WMH-SynthSeg_v10_231110.pth in the same folder. The U-Net
    shape (input channels, features per level, levels, output channels) is read from the checkpoint; GroupNorm
    groups and layer order default to WMH-SynthSeg's (8, "gcl"), override with "torch_unet":
    {"num_groups": .., "layer_order": ..};
  - whole-volume inference only (config "whole": true); `tiled_groupnorm*` keys are ignored (no tiling needed);
  - one model (no ensembles / majority vote), segmentation output (no `continuous` / `dist`).
Without --config the WMH-SynthSeg pad config next to this script (wmh_synthseg_torch_default.json) is used.
Needs apply_seg_onnx on PYTHONPATH (numpy parts only; onnxruntime is imported by it but not used to run anything).
"""
import os
import sys

import warnings

import numpy as np
import torch

if not any(a in ('-v', '--verbose') for a in sys.argv[1:]):
    warnings.filterwarnings('ignore', category=FutureWarning, module='torch')  # torch.jit.script deprecation

from unet3d.model import UNet3D
from apply_wmh_synthseg import DEFAULT_MODEL

try:
    from apply_seg_onnx import inference
except ImportError as e:
    sys.exit(f"apply_seg_onnx is needed (add its folder to PYTHONPATH): {e}")

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wmh_synthseg_torch_default.json')
IGNORED_KEYS = ('tiled_groupnorm', 'tiled_groupnorm_float64')
# ONNX exports of WMH-SynthSeg -> its PyTorch checkpoint (configs written for apply_seg_onnx keep working)
KNOWN_ONNX = {'WMH-SynthSeg_v10_231110_new.onnx': DEFAULT_MODEL, 'WMH-SynthSeg_v10_231110.onnx': DEFAULT_MODEL}
UNET_DEFAULTS = {'num_groups': 8, 'layer_order': 'gcl'}

_state = {'model_prefix': None, 'settings': {}}


def load_model(model_file, device, unet_opts=None):
    """UNet3D with the shape of the checkpoint (raw state dict or {'model_state_dict': ...})."""
    ckpt = torch.load(model_file, map_location='cpu', weights_only=False)
    sd = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    n_levels = len({k.split('.')[1] for k in sd if k.startswith('encoders.')})
    f_maps = [int(sd[f'encoders.{i}.basic_module.SingleConv2.conv.weight'].shape[0]) for i in range(n_levels)]
    in_ch = int(sd['encoders.0.basic_module.SingleConv1.conv.weight'].shape[1])
    out_ch = int(sd['final_conv.weight'].shape[0])
    opts = dict(UNET_DEFAULTS, **(unet_opts or {}))
    model = UNet3D(in_ch, out_ch, final_sigmoid=False, f_maps=f_maps, num_levels=n_levels,
                   is_segmentation=False, is3d=True, **opts)
    model.load_state_dict(sd)
    return model.to(device).eval(), dict(in_channels=in_ch, out_channels=out_ch, f_maps=f_maps, **opts)


class TorchSession:
    """Minimal onnxruntime.InferenceSession stand-in: run([out_name], {'scan': x}) -> [logits] (numpy float32).
    Samples of a batch are run one at a time (a whole T1 needs ~25-40 GB GPU per sample)."""

    def __init__(self, model_file, device, verbose=False):
        self.device = device
        self.model, shape = load_model(model_file, device, _state['settings'].get('torch_unet'))
        if verbose:
            print(f"PyTorch model {model_file} on {device}: {shape}", file=sys.stderr)

    def run(self, output_names, inputs):
        x = inputs['scan']
        outs = []
        with torch.inference_mode():
            for i in range(x.shape[0]):
                xi = torch.from_numpy(np.ascontiguousarray(x[i:i + 1], dtype=np.float32)).to(self.device)
                outs.append(self.model(xi).float().cpu().numpy())
                del xi
        if self.device.type == 'cuda':
            # the GPU may be shared: do not keep the cached blocks between calls
            torch.cuda.empty_cache()
        return [np.concatenate(outs, axis=0)]


def torch_model_file(models, settings=None):
    """The checkpoint to load: a .pth/.pt model, else "torch_model", else the checkpoint of a known ONNX name."""
    settings = _state['settings'] if settings is None else settings
    if not isinstance(models, list):
        models = [models]
    if len(models) != 1:
        raise ValueError(f"PyTorch: exactly one model expected, got {models}")
    m = models[0]
    if m.endswith(('.pth', '.pt')):
        return m
    if settings.get('torch_model'):
        return (_state['model_prefix'] or '') + settings['torch_model']
    if os.path.basename(m) in KNOWN_ONNX:
        return os.path.join(os.path.dirname(m), KNOWN_ONNX[os.path.basename(m)])
    raise ValueError(f"PyTorch: {m} is not a .pth/.pt checkpoint; give one with --model or the config key 'torch_model'")


def make_torch_sessions(models, cpu=True, threads=0, device_id=None, use_tf32=False, tiled=None,
                        tiled_float64=True, verbose=False):
    """Replaces inference.make_onnx_sessions (same signature)."""
    if threads > 0:
        torch.set_num_threads(threads)
    torch.backends.cudnn.allow_tf32 = use_tf32
    torch.backends.cuda.matmul.allow_tf32 = use_tf32
    device = torch.device('cpu' if cpu else f'cuda:{device_id or 0}')
    return [TorchSession(torch_model_file(models), device, verbose=verbose)]


_segment_with_onnx_batched = inference.segment_with_onnx_batched


def segment_with_torch_batched(in_scans, out_segs, settings, **kw):
    """Checks that the settings describe WMH-SynthSeg whole-volume segmentation, then runs the apply_seg_onnx
    pipeline with PyTorch sessions."""
    settings = dict(settings)
    bad = []
    if not settings.get('whole', False):
        bad.append("'whole' must be true (patch inference is not supported)")
    for k in ('continuous', 'dist', 'majority'):
        if settings.get(k, False):
            bad.append(f"'{k}' is not supported")
    if bad:
        raise ValueError("PyTorch: " + "; ".join(bad))
    ignored = [k for k in IGNORED_KEYS if k in settings]
    if ignored and kw.get('verbose', False):
        print(f"Ignored (no tiling in PyTorch): {ignored}", file=sys.stderr)
    for k in ignored:
        settings.pop(k)
    torch_model_file(settings.get('models'), settings)  # validate before loading anything
    _state['settings'] = settings
    return _segment_with_onnx_batched(in_scans, out_segs, settings, **kw)


def main():
    if '--config' not in sys.argv and not any(a.startswith('--config=') for a in sys.argv[1:]) \
            and not any(a in ('-h', '--help') for a in sys.argv[1:]):
        sys.argv[1:1] = ['--config', DEFAULT_CONFIG]
    _state['model_prefix'] = inference.parse_options().model_prefix
    inference.make_onnx_sessions = make_torch_sessions
    inference.segment_with_onnx_batched = segment_with_torch_batched
    inference.main()


if __name__ == '__main__':
    main()

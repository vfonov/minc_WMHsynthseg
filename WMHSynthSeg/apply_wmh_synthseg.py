#! /usr/bin/env python3
# -*- coding: utf-8 -*-
"""WMH-SynthSeg in PyTorch with the command line of apply_seg_onnx.

The pipeline is fixed and reproduces `minc_wmh_synthseg.py --trim`: MINC on the native grid, NIfTI aligned to
RAS and resampled to 1 mm, x/max, centre trim to multiples of 32, whole volume + flip-X TTA, FreeSurfer label
values. Only the run-time options of apply_seg_onnx are available.
"""
import argparse
import csv
import os
import sys
import time
import traceback

import numpy as np
import torch

from unet3d.model import UNet3D
from utils_io import MRIread, MRIwrite
from utils import myzoom_torch, align_volume_to_ref
from minc.io import format_history

DEFAULT_MODEL = 'WMH-SynthSeg_v10_231110.pth'

LABEL_VALUES = [0, 14, 15, 16, 24, 77, 85, 2, 3, 4, 7, 8, 10, 11, 12, 13, 17, 18, 26, 28, 41, 42, 43, 46,
                47, 49, 50, 51, 52, 53, 54, 58, 60]
LABEL_NAMES = ['background', '3rd-ventricle', '4th-ventricle', 'brainstem', 'extracerebral_CSF', 'WMH', 'optic-chiasm',
               'left-white-matter', 'left-cortex', 'left-lateral-ventricle', 'left-cerebellum-white-matter', 'left-cerebellum-cortex',
               'left-thalamus', 'left-caudate', 'left-putamen', 'left-pallidum', 'left-hippocampus', 'left-amygdala', 'left-accumbens', 'left-ventral-DC',
               'right-white-matter', 'right-cortex', 'right-lateral-ventricle', 'right-cerebellum-white-matter', 'right-cerebellum-cortex',
               'right-thalamus', 'right-caudate', 'right-putamen', 'right-pallidum', 'right-hippocampus', 'right-amygdala', 'right-accumbens', 'right-ventral-DC']
N_NEUTRAL_LABELS = 7
N_LABELS = len(LABEL_VALUES)
QUANT = 32
REF_RES = np.array([1.0, 1.0, 1.0])
# label value -> name, background excluded (as labels_desc of apply_seg_onnx)
LABELS_DESC = {v: n for v, n in zip(LABEL_VALUES[1:], LABEL_NAMES[1:])}


def parse_options():
    parser = argparse.ArgumentParser(description='Apply WMH-SynthSeg using PyTorch',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help="pretrained model (.pth)")

    parser.add_argument("--model_prefix", type=str,
                        help="Add prefix to model name")

    parser.add_argument("input", type=str, nargs='?',
                        help="Input minc or nifti file")

    parser.add_argument("output", type=str, nargs='?',
                        help="Output minc or nifti file")

    parser.add_argument("--bi", type=str, nargs='+',
                        help="Batch inputs")

    parser.add_argument("--bo", type=str, nargs='+',
                        help="Batch outputs")

    parser.add_argument("--li", type=str,
                        help="Batch inputs in file")

    parser.add_argument("--lo", type=str,
                        help="Batch outputs in file")

    parser.add_argument("--minibatch_size", type=int, default=1,
                        help="Accepted for compatibility with apply_seg_onnx; scans are always processed one at a time")

    parser.add_argument('--progress', action="store_true", default=False,
                        help='Show progress bar')

    parser.add_argument('--cpu', action="store_true", dest="cpu", default=False,
                        help='Do everything in cpu')

    parser.add_argument("--device_id", type=int, default=0,
                        help="Devide ID")

    parser.add_argument('-q', '--quiet', action="store_true", default=False,
                        help='Suppress warnings')

    parser.add_argument('-F', '--fuzzy',
                        help='Output fuzzy volume(s)')

    parser.add_argument('-T', '--threads', type=int, default=0,
                        help='Number of threads to use')

    parser.add_argument('--measure', default=None,
                        help='Perform volumetric measurements, store in file')

    parser.add_argument('--recover', action="store_true", default=False,
                        help='Recover from incomplete batch mode')

    parser.add_argument('--crash', action="store_true", default=False,
                        help='Crash on error')

    parser.add_argument('--use_tf32', action="store_true", default=False,
                        help='Use TF32 precision in CUDA')

    return parser.parse_args()


def load_model(model_file, device):
    model = UNet3D(1, N_LABELS + 4 + 1 + 1, final_sigmoid=False, f_maps=64, layer_order='gcl',
                   num_groups=8, num_levels=5, is_segmentation=False, is3d=True).to(device)
    checkpoint = torch.load(model_file, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def segment_scan(model, input_file, device, fuzzy=False):
    """
    Segment one scan, same operations as minc_wmh_synthseg.py --trim.
    Returns:
        (segmentation with FreeSurfer label values (uint8), class probabilities (N_LABELS, ...) or None,
         affine of the output grid); arrays in the voxel order of MRIread/MRIwrite
    """
    softmax = torch.nn.Softmax(dim=0)
    label_values = torch.tensor(LABEL_VALUES, device=device)

    image, aff, minc_volume = MRIread(input_file)
    image_torch = torch.tensor(np.squeeze(image).astype(np.float32), device=device)

    while len(image_torch.shape) > 3:
        image_torch = torch.mean(image_torch, dim=-1)

    if not minc_volume:
        image_torch, aff2 = align_volume_to_ref(image_torch, aff, aff_ref=np.eye(4), return_aff=True, n_dims=3)
    else:
        aff2 = aff

    # intensity normalization
    image_torch = image_torch / torch.max(image_torch)

    if not minc_volume:
        # upscaling to target resolution
        voxsize = np.sqrt(np.sum(aff2 ** 2, axis=0))[:-1]
        factors = voxsize / REF_RES
        upscaled = myzoom_torch(image_torch, factors, device=device)
        aff_upscaled = aff2.copy()
        for j in range(3):
            aff_upscaled[:-1, j] = aff_upscaled[:-1, j] / factors[j]
        aff_upscaled[:-1, -1] = aff_upscaled[:-1, -1] - np.matmul(aff_upscaled[:-1, :-1], 0.5 * (factors - 1))
    else:
        # MINC is segmented on its own grid
        upscaled = image_torch
        aff_upscaled = aff2.copy()

    trim_sz = (np.floor(np.array(upscaled.shape) / QUANT) * QUANT).astype(int)
    shift = ((upscaled.shape - trim_sz) // 2).astype(int)
    trim = tuple(slice(int(s), int(s + t)) for s, t in zip(shift, trim_sz))
    upscaled_trim = upscaled[trim].contiguous()

    nlat = (N_LABELS - N_NEUTRAL_LABELS) // 2
    vflip = np.concatenate([np.arange(N_NEUTRAL_LABELS),
                            np.arange(N_NEUTRAL_LABELS + nlat, N_LABELS),
                            np.arange(N_NEUTRAL_LABELS, N_NEUTRAL_LABELS + nlat)])

    # the first prediction is reduced to its probabilities before the flipped pass, to limit peak memory
    pred = model(upscaled_trim[None, None, ...]).detach()
    pred_seg_p = 0.5 * softmax(pred[0, 0:N_LABELS, ...])
    del pred
    pred = torch.flip(model(torch.flip(upscaled_trim, [0])[None, None, ...]), [2]).detach()
    pred_seg_p = pred_seg_p + 0.5 * softmax(pred[0, vflip, ...])
    del pred

    pred_seg = label_values[torch.argmax(pred_seg_p, 0)].cpu().numpy()

    # trimmed away voxels are background
    seg = np.zeros(tuple(upscaled.shape), dtype=np.uint8)
    seg[trim] = pred_seg

    prob = None
    if fuzzy:
        prob = np.zeros((N_LABELS, *upscaled.shape), dtype=np.float32)
        prob[0] = 1.0
        prob[(slice(None), *trim)] = pred_seg_p.cpu().numpy()

    return seg, prob, aff_upscaled


def measure_volumes(seg, aff, labels_desc, out_seg_f=None, in_scan=None, load_output=False):
    """Volumes of labels in a segmentation (same output as apply_seg_onnx); NaN when there is no segmentation."""
    if load_output and seg is None and out_seg_f is not None:
        seg, aff, _ = MRIread(out_seg_f)

    results = {'scan': in_scan, 'segmentation': out_seg_f}
    if seg is None:
        for il, l in labels_desc.items():
            results[l] = float('NaN')
    else:
        voxel_volume = np.abs(np.linalg.det(np.asarray(aff)[:3, :3]))
        for il, l in labels_desc.items():
            results[l] = np.sum(seg == il) * voxel_volume
    return results


def save_measurements(measure, all_measurements):
    with open(measure, 'w') as f:
        writers = csv.DictWriter(f, fieldnames=sorted(all_measurements[0].keys()))
        writers.writeheader()
        for m in all_measurements:
            writers.writerow(m)


def segment_with_torch_batched(in_scans, out_segs, model, device,
    history=None,
    fuzzy=None,
    progress=False,
    measure=None,
    recover=False,
    crash=False):
    """
    Segment a list of scans, one at a time.
    Args:
        fuzzy: prefix for per-class probability maps (<prefix>_<class>.<ext>; <prefix>_<scan>_<class>.<ext>
               when several scans are given; same format as the output segmentation)
        measure: csv file for label volumes
        recover: skip scans whose output already exists (volumes are measured from the existing output)
        crash: re-raise errors instead of skipping the failed scan
    """
    assert len(out_segs) == len(in_scans), "Number of output segments must match number of input scans"
    all_measurements = []

    if progress:
        from tqdm import tqdm
        prog = tqdm(total=len(in_scans), desc="Processing scans", unit="scan")

    for b, (in_scan, out_seg) in enumerate(zip(in_scans, out_segs)):
        try:
            if not os.path.exists(in_scan):
                print(f"Skipping {in_scan}: input file does not exist", file=sys.stderr)
                if measure is not None:
                    all_measurements += [measure_volumes(None, None, LABELS_DESC, out_seg_f=out_seg, in_scan=in_scan)]
            elif os.path.exists(out_seg) and recover:
                if measure is not None:
                    all_measurements += [measure_volumes(None, None, LABELS_DESC, out_seg_f=out_seg, in_scan=in_scan, load_output=True)]
            else:
                seg, prob, out_aff = segment_scan(model, in_scan, device, fuzzy=fuzzy is not None)
                ref_fname = in_scan if in_scan.endswith('.mnc') else None

                if fuzzy is not None:
                    fuzzy_prefix = fuzzy if len(in_scans) == 1 else f"{fuzzy}_{b}"
                    fuzzy_ext = '.mnc' if out_seg.endswith('.mnc') else '.nii.gz'  # same format as the segmentation
                    for f in range(prob.shape[0]):
                        MRIwrite(prob[f], out_aff, fuzzy_prefix + '_{}{}'.format(f, fuzzy_ext), dtype=np.float32,
                                 history=history, ref_fname=ref_fname)

                MRIwrite(seg, out_aff, out_seg, dtype=np.uint8, history=history, ref_fname=ref_fname)

                if measure is not None:
                    all_measurements += [measure_volumes(seg, out_aff, LABELS_DESC, out_seg_f=out_seg, in_scan=in_scan)]

        except KeyboardInterrupt as e:
            raise e
        except Exception as e:
            print(f"Error processing scan {in_scan}: {e}", file=sys.stderr)
            print(traceback.format_exc(), file=sys.stderr)
            if crash:
                raise e # if crash flag is set, otherwise just skip to next scan
            if measure is not None:
                all_measurements += [measure_volumes(None, None, LABELS_DESC, out_seg_f=out_seg, in_scan=in_scan)]

        if device.type == 'cuda':
            # the GPU may be shared: do not keep the cached blocks between scans
            torch.cuda.empty_cache()

        if progress:
            prog.update(1)

    if progress:
        prog.close()

    if measure is not None and len(all_measurements) > 0:
        save_measurements(measure, all_measurements)


def main():
    _history = format_history(sys.argv)
    params = parse_options()

    if params.input is not None and params.output is not None:
        in_scans, out_segs = [params.input], [params.output]
        opts = dict(measure=params.measure, fuzzy=params.fuzzy, crash=True)
    elif params.bi is not None and params.bo is not None:
        in_scans, out_segs = params.bi, params.bo
        opts = dict(progress=params.progress)
    elif params.li is not None and params.lo is not None:
        # read lists of input and output files
        with open(params.li, 'r') as f:
            in_scans = [line.strip() for line in f if line.strip()]
        with open(params.lo, 'r') as f:
            out_segs = [line.strip() for line in f if line.strip()]
        opts = dict(progress=params.progress, measure=params.measure, recover=params.recover, crash=params.crash)
    else:
        print("Run with --help")
        return

    model_file = params.model
    if params.model_prefix is not None:
        model_file = params.model_prefix + model_file

    device = torch.device('cpu' if params.cpu else f'cuda:{params.device_id}')
    if params.threads > 0:
        torch.set_num_threads(params.threads)
    torch.backends.cudnn.allow_tf32 = params.use_tf32
    torch.backends.cuda.matmul.allow_tf32 = params.use_tf32

    start_time = time.time()
    with torch.no_grad():
        model = load_model(model_file, device)
        segment_with_torch_batched(in_scans, out_segs, model, device, history=_history, **opts)
    elapsed_time = time.time() - start_time

    if params.li is not None and params.input is None and not params.progress and not params.quiet:
        print(f"Processed {len(in_scans)} scans in {elapsed_time:.2f} seconds")
        if len(in_scans) > 0:
            print(f"Average time per scan: {elapsed_time/len(in_scans):.4f} seconds")


if __name__ == '__main__':
    main()

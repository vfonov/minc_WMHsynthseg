# MINC version of WMHsynthseg

## PyTorch runner with the apply_seg_onnx command line

`WMHSynthSeg/apply_wmh_synthseg.py` runs the same fixed pipeline as `minc_wmh_synthseg.py --trim`
(MINC on its own grid; NIfTI aligned to RAS and resampled to 1 mm; x/max; centre trim to multiples of 32;
whole volume + flip-X TTA; FreeSurfer label values) with the run-time options of `apply_seg_onnx`:

    python WMHSynthSeg/apply_wmh_synthseg.py [--model WMH-SynthSeg_v10_231110.pth] [--model_prefix DIR/] in.mnc out.mnc
    python WMHSynthSeg/apply_wmh_synthseg.py --li inputs.txt --lo outputs.txt --measure volumes.csv [--recover] [--progress]

Other options: `--bi/--bo`, `--cpu`, `--device_id`, `-T`, `--use_tf32` (off by default; the legacy script uses
the torch default, on), `-F prefix` (class probabilities), `--crash`, `-q`. A whole T1 (160x256x256) needs
about 30 GB of GPU memory.


## PyTorch drop-in replacement for apply_seg_onnx

`WMHSynthSeg/apply_seg_torch_wmh.py` has the full command line of `python -m apply_seg_onnx` and reads the same
JSON configs (e.g. `synthseg_wmh_pad.json`, `synthseg_wmh_trim.json`): it uses the apply_seg_onnx parser and
pipeline (1 mm resampling, pad/trim, normalization, flip TTA, `-S`, `-F`, `--measure`, batch modes, output
formats) and runs only the network in PyTorch, on the whole volume. Needs `apply_seg_onnx` on `PYTHONPATH`.

    PYTHONPATH=/path/to/apply_seg_onnx python WMHSynthSeg/apply_seg_torch_wmh.py \
        --config synthseg_wmh_pad.json --model_prefix DIR/ in.mnc out.mnc [--measure v.csv] [-S] [--use_tf32]

Model: a `.pth`/`.pt` checkpoint from `--model` or the config's `models`; configs that name an ONNX model can give
the checkpoint as `"torch_model"` (prefixed with `--model_prefix`); the WMH-SynthSeg ONNX names map to
`WMH-SynthSeg_v10_231110.pth` in the same folder, so the apply_seg_onnx configs work unchanged. Any UNet3D
(`unet3d/`) checkpoint loads: input channels, features per level, levels and output channels come from the
checkpoint; GroupNorm groups and layer order default to 8 / `gcl` (`"torch_unet": {"num_groups": .., "layer_order": ..}`).
The config must be whole-volume (`"whole": true`), one model, no `continuous`/`dist`/`majority`; `tiled_groupnorm*`
keys are ignored. Without
`--config`, `WMHSynthSeg/wmh_synthseg_torch_default.json` (= the pad config) is used. Scans of a batch (and the
flipped TTA copy) go through the network one at a time: a T1 needs 33-45 GB of GPU memory.

# Original readme for WMHsynthseg is below:
# mri_WMHsynthseg

This README documents how to download and install the atlas file required by the
mri_WMHsynthseg utility. General usage and utility description can be found at:
    
    https://surfer.nmr.mgh.harvard.edu/fswiki/WMH-SynthSeg

This utility requires an atlas file that does not ship with the standard install
of FreeSurfer. This is done in an effort to keep the size of the installer
reasonable. The utility expects the atlas file, 'WMH-SynthSeg_v10_231110.pth',  
to be installed under $FREESURFER_HOME/models, and can be downloaded from an ftp
server.

Downloading the atlas:
    Linux:
        wget https://ftp.nmr.mgh.harvard.edu/pub/dist/lcnpublic/dist/WMH-SynthSeg/WMH-SynthSeg_v10_231110.pth 

    MacOS:
        curl -o WMH-SynthSeg_v10_231110.pth https://ftp.nmr.mgh.harvard.edu/pub/dist/lcnpublic/dist/WMH-SynthSeg/WMH-SynthSeg_v10_231110.pth 

Installing the atlas (same for both Linux and MacOS):
    cp WMH-SynthSeg/WMH-SynthSeg_v10_231110.pth $FREESURFER_HOME/models

You should now see 'WMH-SynthSeg_v10_231110.pth' under $FREESURFER_HOME/models
This can be confirmed, by running:
    ls $FREESURFER_HOME/models | grep WMH-SynthSeg_v10_231110.pth | wc -l

The above command should print '1' to the terminal if the model is in the proper
location.
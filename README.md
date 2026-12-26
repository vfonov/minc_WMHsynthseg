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

`apply_seg_torch_wmh.py` (full `apply_seg_onnx` command line and configs, 1 mm resampling) moved to the
`py_deep_seg` repository.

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
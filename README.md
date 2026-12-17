# reg-fetal-brain-atlas

A deep-learning model for deformable registration of inter-subject fetal brain MRI. This model was used to register dHCP subjects from 20-38 weeks GA and build an unbiased Fetal Brain MRI Atlas from 22-36 weeks GA in a reference-based approach.

This repository contains the registration model. Given a **fixed** and a **moving** image, the network predicts the deformation that aligns the moving brain with the fixed one. Training is unsupervised (no labels needed for the loss).

| File | What it does |
|---|---|
| `preprocessing/register-mirtk.sh` | affine alignment of all subjects to the 36-week template (MIRTK) |
| `register_pair.py` | register one pair of images with a trained model |
| `train_baseline.py` | settings and paths for training |
| `src/` | models, networks, losses, data loaders and helper functions |

Run all commands from the main folder of the repository: the paths in the code are relative to it.

## Installation

```bash
git clone https://github.com/helenass97/reg-fetal-brain-atlas.git
cd reg-fetal-brain-atlas
conda create -n fetal-reg python=3.12 -y
conda activate fetal-reg
pip install -r requirements.txt
```

Preprocessing also needs [MIRTK](https://github.com/BioMedIA/MIRTK). Training needs an NVIDIA GPU; `register_pair.py` also runs on the CPU.

## 1. Preprocessing

The network was trained on brain-masked images **affinely registered to the 36-week dHCP atlas**, so that all brains have the same position and overall size. New images need the same step.

Put the brain-masked images in this structure (or change the three paths at the top of the script):

```
data/dhcp-orig/
    sub-XXX_ses-XXX/
        sub-XXX_ses-XXX_preproc_masked.nii.gz
        sub-XXX_ses-XXX-label.nii.gz    
```

```bash
bash preprocessing/register-mirtk.sh
```

Each subject gets a folder in `data/preprocessing` with the aligned image (`_aligned.nii.gz`, 256 x 256 x 256 at 0.5 mm) and the affine transformation (`_affine.dof`). The code resamples to 128 x 128 x 128 at 1 mm for the network.

The template, `data/preprocessing/templates/t2-t36.00.nii.gz`, is the 36-week image of the [dHCP fetal atlas](https://gin.g-node.org/kcl_cdb/fetal_brain_mri_atlas) padded to 256 x 256 x 256.

## 2. Register two images

Put the trained model in `best-model/`, then:

```bash
ALIGNED=data/preprocessing

python register_pair.py \
    --fixed  $ALIGNED/sub-001_ses-1/sub-001_ses-1_aligned.nii.gz \
    --moving $ALIGNED/sub-002_ses-1/sub-002_ses-1_aligned.nii.gz \
    --checkpoint best-model/latest.ckpt \
    --output results-pair
```

To warp the labels of the moving image too, add `--moving_label $ALIGNED/sub-002_ses-1/sub-002_ses-1_label_aligned.nii.gz`.

| Output | Content |
|---|---|
| `moved_img.nii.gz` | moving image aligned to the fixed one, 0.5 mm |
| `moved_label.nii.gz` | the warped labels |
| `disp_field_pos.nii.gz`, `disp_field_neg.nii.gz` | forward and inverse displacement field, in voxels of the 1 mm grid |

To bring the warped labels from the template space back to the original size and position of the fixed subject:

```bash
mirtk transform-image results-pair/moved_label.nii.gz moved_label_original.nii.gz \
    -dofin_i $ALIGNED/sub-001_ses-1/sub-001_ses-1_affine.dof \
    -target data/original/sub-001_ses-1/sub-001_ses-1.nii.gz -labels all
```

## 3. Training

1. Make the CSV files with the training/validation paths (columns `t2w,lab,lab_vent,ga`, see `examples/example.csv`):

   | Setting in `train_baseline.py` | Content |
   |---|---|
   | `train_csv`, `fixed_csv` | moving and fixed training subjects (can be the same file) |
   | `valid_csv`, `fixed_csv_val` | moving and fixed validation subjects |

   `lab` and `lab_vent` are binary masks of the cortical plate and the ventricles.

2. Set the paths, age range and loss weights in `train_baseline.py`, then run:

   ```bash
   python train_baseline.py
   ```

The `check-...` folder contains `latest.ckpt` (saved after each epoch), `latest_best_loss.ckpt` (lowest validation loss) and example figures. Running the command again continues from `latest.ckpt`; to start from scratch, use another `checkpoint_dir` or delete that file.

## Credits and licence

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Based on the registration code by Irina Grigorescu (King's College London): Grigorescu et al., *Attention-driven multi-channel deformable registration of structural and microstructural neonatal data*, PIPPI 2022, https://doi.org/10.1007/978-3-031-17117-8_7. The network follows Krebs et al., [2018](https://arxiv.org/abs/1804.07172) and [2019](https://arxiv.org/abs/1812.07460); some layers are adapted from [VoxelMorph](https://github.com/voxelmorph/voxelmorph).

dHCP atlas: https://doi.org/10.12751/g-node.ysgsy1

This is research software, not for clinical use.

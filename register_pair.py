##############################################################################
#
# register_pair.py
#
# Register one moving image to one fixed image with a trained model.
# Both images must first be aligned to the 36w template (preprocessing/register-mirtk.sh)
#
# python register_pair.py --fixed sub1_aligned.nii.gz --moving sub2_aligned.nii.gz \
#                         --checkpoint best-model/latest-20k-32-38GA.ckpt --output results-pair
#
##############################################################################
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
import torch.nn.functional as F
import torchio

from src import models as md
from src import utils
from src.networks import VecInt, SpatialTransformer

parser = argparse.ArgumentParser()
parser.add_argument('--fixed', required=True, help='fixed T2w image, aligned to the 36w template')
parser.add_argument('--moving', required=True, help='moving T2w image, aligned to the 36w template')
parser.add_argument('--checkpoint', required=True, help='trained model (.ckpt)')
parser.add_argument('--output', required=True, help='output folder')
parser.add_argument('--moving_label', default=None, help='labels of the moving image, warped with it (optional)')
parser.add_argument('--smooth', type=float, default=0.9, help='same sigma (ssz) as used in training')
opt = parser.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
vol_size = (128, 128, 128)
os.makedirs(opt.output, exist_ok=True)

# Load the images (256x256x256 at 0.5mm, or 128x128x128 at 1mm)
############################################################
to_ras = torchio.transforms.ToCanonical()
fixed = to_ras(torchio.ScalarImage(opt.fixed))
moving = to_ras(torchio.ScalarImage(opt.moving))

if fixed.spatial_shape not in [(256, 256, 256), (128, 128, 128)] or fixed.spatial_shape != moving.spatial_shape \
        or not np.allclose(fixed.affine, moving.affine, atol=1e-3):
    raise SystemExit('The images are not on the same 256x256x256 grid. '
                     'Align both to the 36w template first (preprocessing/register-mirtk.sh)')

# Same preprocessing as in src/dataloaders.py
############################################################
preprocessing = torchio.Compose([torchio.transforms.Resample((1, 1, 1)),
                                 torchio.transforms.ZNormalization(),
                                 torchio.transforms.RescaleIntensity(out_min_max=(0.0, 1.0)),
                                 torchio.transforms.CropOrPad(target_shape=vol_size, padding_mode=0)])
fixed_1mm = preprocessing(fixed)
t2w_fix = fixed_1mm.data[None].float().to(device)
t2w_mov = preprocessing(moving).data[None].float().to(device)

# Load the trained network
############################################################
Reg = md.define_Net(input_nc=2, output_nc=3, n_features=[32], net_name='baseline3D',
                    vol_size=vol_size, smooth=opt.smooth, gpu_ids=[], device=device).to(device)
checkpoint = utils.load_checkpoint(opt.checkpoint, device)
Reg.load_state_dict({k.replace('module.', '', 1): v for k, v in checkpoint['Reg'].items()})
Reg.eval()

integrate = VecInt(inshape=vol_size, nsteps=4, is_half=True, device=device)
transform = SpatialTransformer(size=vol_size, device=device)

with torch.no_grad():
    # is_train=False: no random sampling, so the result is always the same
    _, _, _, vel = Reg(torch.cat([t2w_fix, t2w_mov], dim=1), is_train=False)
    disp_field_pos, _ = integrate(vel)
    disp_field_neg, _ = integrate(-vel)
    moved_1mm = transform(t2w_mov, disp_field_pos)

    # Warp the original image (and labels) at the input resolution
    size = fixed.spatial_shape
    disp_field_full = F.interpolate(disp_field_pos, size=size, mode='trilinear',
                                    align_corners=False) * (size[0] / vol_size[0])
    moved = SpatialTransformer(size=size, device=device)(moving.data[None].float().to(device), disp_field_full)

    if opt.moving_label is not None:
        label = to_ras(torchio.LabelMap(opt.moving_label))
        if label.spatial_shape != size or not np.allclose(label.affine, moving.affine, atol=1e-3):
            raise SystemExit('The labels are not on the same grid as the moving image')
        moved_label = SpatialTransformer(size=size, mode='nearest', device=device)(
            label.data[None].float().to(device), disp_field_full)
        utils.save_label_nifti(moved_label, os.path.join(opt.output, 'moved_label.nii.gz'), affine=fixed.affine)

# Save the results
############################################################
utils.save_nifti(moved, os.path.join(opt.output, 'moved_img.nii.gz'), affine=fixed.affine)
utils.save_nifti(disp_field_pos, os.path.join(opt.output, 'disp_field_pos.nii.gz'), affine=fixed_1mm.affine, is_ddf=True)
utils.save_nifti(disp_field_neg, os.path.join(opt.output, 'disp_field_neg.nii.gz'), affine=fixed_1mm.affine, is_ddf=True)

args = utils.ArgumentsTrainInferenceRegistration(n_features=[32], checkpoint_dir=opt.output)
utils.plot_mov_fix_moved(args, 0, t2w_fix, t2w_mov, moved_1mm, disp_field_pos, disp_field_neg,
                         vol_size_=vol_size, device_=device, extra_title_='pair')
print('Saved in', opt.output)

# ============================================================================
#
#    Copyright 2020-2023 Irina Grigorescu
#    Copyright 2020-2023 King's College London
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
#
# ============================================================================

##############################################################################
#
# utils.py
#
##############################################################################
import torch
import numpy as np
import copy
from src import units
import matplotlib.pyplot as plt
import nibabel as nib

# ==================================================================================================================== #
#
#  PLOTTING FUNCTIONS
#
# ==================================================================================================================== #
def save_nifti(tensor, out_path, affine=None, is_ddf=False):

    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu()

    if is_ddf:
        if tensor.ndim == 5:
            tensor = tensor.permute(0,2,3,4,1)[0]
        elif tensor.ndim == 4:
            tensor = tensor.permute(1,2,3,0)

    else:
        if tensor.ndim == 5:
            tensor = tensor[0,0]
        elif tensor.ndim == 4:
            tensor = tensor[0]

    volume = tensor.numpy().astype(np.float32)

    if affine is None:
        raise ValueError(
            "Affine must be provided to preserve voxel spacing"
        )

    nifti = nib.Nifti1Image(volume, affine)

    nib.save(nifti, out_path)


def save_label_nifti(tensor, out_path, affine=None):
    """
    Save segmentation labels as NIfTI.

    tensor:
        torch.Tensor [1,1,D,H,W] or [1,D,H,W]

    Labels are saved as uint8 with nearest-neighbour semantics.
    """

    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu()

    if tensor.ndim == 5:
        tensor = tensor[0, 0]   # [D,H,W]
    elif tensor.ndim == 4:
        tensor = tensor[0]      # [D,H,W]

    volume = tensor.numpy().astype(np.uint8)

    if affine is None:
        raise ValueError(
            "Affine must be provided to preserve label spatial information"
        )

    nifti = nib.Nifti1Image(volume, affine)

    # Make sure NIfTI knows this is a label image
    nifti.header.set_data_dtype(np.uint8)

    nib.save(nifti, out_path)


def plot_mov_fix_moved(args_, epoch_,
                       imgs_fix_, imgs_mov_, imgs_moved_,
                       disp_field_pos_, disp_field_neg_,
                       vol_size_=(128, 128, 128), device_='cpu', extra_title_='full'):
    nr = imgs_fix_.shape[1] + 1
    nc = 4

    n_ch = min(
    imgs_fix_.shape[1],
    imgs_mov_.shape[1],
    imgs_moved_.shape[1]
)

    if nr > 4:
        plt.figure(figsize=(nr * nc, 2 * nr * nc))
    else:
        plt.figure(figsize=(2 * nr * nc, nr * nc))

    for jj in np.arange(n_ch): # np.arange(0, imgs_fix_.shape[1]):
        # # # # # Fixed
        plt.subplot(nr, nc, nc * jj + 1)
        plt.imshow(
            np.rot90(imgs_fix_.cpu().data.numpy()[0, jj, :, :, args_.crop_depth // 2]),
            vmin=0.0, vmax=1.0, cmap='Greys_r')
        plt.xticks([])
        plt.yticks([])
        plt.title('E ' + str(epoch_))
        plt.ylabel('fix')
        plt.colorbar()

        # # # # # Moving
        plt.subplot(nr, nc, nc * jj + 2)
        plt.imshow(
            np.rot90(imgs_mov_.cpu().data.numpy()[0, jj, :, :, args_.crop_depth // 2]),
            vmin=0.0, vmax=1.0, cmap='Greys_r')
        plt.xticks([])
        plt.yticks([])
        plt.ylabel('mov')
        plt.colorbar()

        # # # # # Warped
        plt.subplot(nr, nc, nc * jj + 3)
        plt.imshow(
            np.rot90(imgs_moved_.cpu().data.numpy()[0, jj, :, :, args_.crop_depth // 2]),
            vmin=0.0, vmax=1.0, cmap='Greys_r')
        plt.xticks([])
        plt.yticks([])
        plt.ylabel('moved')
        plt.colorbar()

        # # # # # Fix-Mov
        plt.subplot(nr, nc, nc * jj + 4)
        plt.imshow(
            np.rot90(imgs_fix_.cpu().data.numpy()[0, jj, :, :, args_.crop_depth // 2]) -
            np.rot90(imgs_moved_.cpu().data.numpy()[0, jj, :, :, args_.crop_depth // 2]),
            vmin=-0.5, vmax=0.5, cmap='bwr')
        plt.xticks([])
        plt.yticks([])
        plt.ylabel('fix-moved')
        plt.colorbar()

    plt.subplot(nr, nc, nc * imgs_fix_.shape[1] + 2)
    plt.imshow(np.rot90(np.sqrt(
        disp_field_pos_.cpu().data.numpy()[0, 0, :, :, args_.crop_depth // 2] ** 2 +
        disp_field_pos_.cpu().data.numpy()[0, 1, :, :, args_.crop_depth // 2] ** 2 +
        disp_field_pos_.cpu().data.numpy()[0, 2, :, :, args_.crop_depth // 2] ** 2)),
        vmin=0, cmap='viridis')
    plt.colorbar()
    plt.xticks([])
    plt.yticks([])
    plt.ylabel('disp field magnitude')


    # # # JACOBIANS
    jacobian_determinant = units.calculate_jacobian_determinant(disp_field_neg_, vol_size_, device_)
    jacobian_determinant = jacobian_determinant[:, :, 4: -4, 4: -4, 4: -4]
    neg_jacobian = len(jacobian_determinant[jacobian_determinant < 0.0])
    zero_jacobian = len(jacobian_determinant[jacobian_determinant == 0.0])
    pos_jacobian = len(jacobian_determinant[jacobian_determinant > 0.0])

    plt.subplot(nr, nc, nc * imgs_fix_.shape[1] + 3)
    cmap1 = copy.copy(plt.cm.bwr)
    cc1 = plt.imshow(np.rot90(jacobian_determinant[0, 0, :, :, args_.crop_depth // 2]), cmap=cmap1)
    cc1.cmap.set_under('cyan')
    cc1.set_clim(0.0000001, 2.0)
    plt.colorbar(extend='min')
    plt.xticks([])
    plt.yticks([])
    plt.ylabel('jac det')
    plt.title('Jn=' + str(neg_jacobian) + '|z=' + str(zero_jacobian) + '|p=' + str(pos_jacobian))

    plt.subplot(nr, nc, nc * imgs_fix_.shape[1] + 4)
    to_plot = np.rot90(np.log(jacobian_determinant)[0, 0, :, :, args_.crop_depth // 2])
    plt.imshow(to_plot, vmin=-1, vmax=1, cmap='bwr')  # coolwarm')
    plt.colorbar()
    plt.xticks([])
    plt.yticks([])
    plt.ylabel('log jac det')

    plt.savefig(args_.checkpoint_dir + '/Example_' + extra_title_ + '_E' + str(epoch_ + 1) + '.png',
                dpi=100, bbox_inches='tight', transparent=False)
    plt.close('all')


def plot_losses_train(args, losses_train, title_plot):
    n_epochs_losses = len(losses_train)
    keys_losses = losses_train[0].keys()
    keys_stem_losses = [x.split('_train')[0] for x in list(keys_losses) if 'train' in x]
    keys_misc_losses = [x for x in list(keys_losses) if ('train' not in x) and ('valid' not in x)]
    keys_all_losses = keys_stem_losses + keys_misc_losses
    n_keys_losses = len(keys_all_losses)


    plt.figure(figsize=(16, 3 * n_keys_losses))
    for id_, stem_ in enumerate(keys_all_losses):
        print(stem_)

        if 'loss' in stem_:
            # PLOT LOSSES NORMAL
            plt.subplot(n_keys_losses, 2, id_*2 + 1)
            plt.fill_between(np.arange(1, n_epochs_losses),
                             [x - y for x, y in zip([np.mean(x[stem_ + '_train']) for x in losses_train[1:]],
                                                    [np.std(x[stem_ + '_train']) for x in losses_train[1:]])],
                             [x + y for x, y in zip([np.mean(x[stem_ + '_train']) for x in losses_train[1:]],
                                                    [np.std(x[stem_ + '_train']) for x in losses_train[1:]])],
                             alpha=0.2)
            plt.fill_between(np.arange(1, n_epochs_losses),
                             [x - y for x, y in zip([np.mean(x[stem_ + '_valid']) for x in losses_train[1:]],
                                                    [np.std(x[stem_ + '_valid']) for x in losses_train[1:]])],
                             [x + y for x, y in zip([np.mean(x[stem_ + '_valid']) for x in losses_train[1:]],
                                                    [np.std(x[stem_ + '_valid']) for x in losses_train[1:]])],
                             alpha=0.2)
            plt.plot(np.arange(0, n_epochs_losses),
                     [np.mean(x[stem_ + '_train']) for x in losses_train],
                     c='b', label='train')
            plt.plot(np.arange(0, n_epochs_losses),
                     [np.mean(x[stem_ + '_valid']) for x in losses_train],
                     c='r', label='valid')
            plt.grid(visible=True, which='major', color='k', linestyle='-', alpha=0.6)
            plt.grid(visible=True, which='minor', color='k', linestyle='-', alpha=0.2)
            plt.legend()
            plt.xlabel('epochs')
            plt.ylabel(stem_)

            # PLOT LOSSES SEMILOGY
            plt.subplot(n_keys_losses, 2, id_*2 + 2)
            plt.fill_between(np.arange(1, n_epochs_losses),
                             [x - y for x, y in zip([np.mean(x[stem_ + '_train']) for x in losses_train[1:]],
                                                    [np.std(x[stem_ + '_train']) for x in losses_train[1:]])],
                             [x + y for x, y in zip([np.mean(x[stem_ + '_train']) for x in losses_train[1:]],
                                                    [np.std(x[stem_ + '_train']) for x in losses_train[1:]])],
                             alpha=0.2)
            plt.fill_between(np.arange(1, n_epochs_losses),
                             [x - y for x, y in zip([np.mean(x[stem_ + '_valid']) for x in losses_train[1:]],
                                                    [np.std(x[stem_ + '_valid']) for x in losses_train[1:]])],
                             [x + y for x, y in zip([np.mean(x[stem_ + '_valid']) for x in losses_train[1:]],
                                                    [np.std(x[stem_ + '_valid']) for x in losses_train[1:]])],
                             alpha=0.2)
            plt.semilogy(np.arange(0, n_epochs_losses),
                     [np.mean(x[stem_ + '_train']) for x in losses_train],
                     c='b', label='train')
            plt.semilogy(np.arange(0, n_epochs_losses),
                     [np.mean(x[stem_ + '_valid']) for x in losses_train],
                     c='r', label='valid')
            plt.grid(visible=True, which='major', color='k', linestyle='-', alpha=0.6)
            plt.grid(visible=True, which='minor', color='k', linestyle='-', alpha=0.2)
            plt.legend()
            plt.xlabel('epochs')
            plt.ylabel(stem_)

        else:
            # PLOT LR
            plt.subplot(n_keys_losses, 2, id_ * 2 + 2)
            plt.plot(np.arange(0, n_epochs_losses),
                     [np.mean(x[stem_]) for x in losses_train], label='lr')
            plt.grid(visible=True, which='major', color='k', linestyle='-', alpha=0.6)
            plt.grid(visible=True, which='minor', color='k', linestyle='-', alpha=0.2)
            plt.legend()
            plt.xlabel('epochs')
            plt.ylabel(stem_)

    plt.savefig(args.results_dir + '/' + title_plot + str(n_epochs_losses) + '.png',
                dpi=300, bbox_inches='tight', transparent=False)
    # plt.show()
    plt.close('all')


# ==================================================================================================================== #
#
#  CLASS FOR ARGUMENTS
#
# ==================================================================================================================== #
class ArgumentsTrainInferenceRegistration():
    """
    Arguments for the experiments
    """
    def __init__(self,
                 n_features,
                 epochs=100,
                 decay_epoch=1,
                 batch_size=1,
                 lr=0.002,
                 gpu_ids=0,
                 crop_height=128,
                 crop_width=128,
                 crop_depth=128,
                 lamda_t2w=1.0,
                 lamda_lab=1.0, lamda_kld=1.0, lamda_ddf=1.0,
                 lamda_rec=5000,
                 multichdata='10',
                 smooth=1.2,
                 loss_type='NCC',
                 validation_steps=5,
                 training=False,
                 testing=False,
                 n_channels_var=1,
                 root_dir_dHCP='/path/to/your/data/',
                 csv_dir='/path/to/your/csv/file/',
                 train_csv='data_train.csv',
                 valid_csv='data_validate.csv',
                 fixed_csv='data_train_fix.csv',
                 fixed_csv_val='data_validate_fix.csv',
                 results_dir='/path/to/the/results/folder/',
                 checkpoint_dir='/path/to/the/checkpoints/folder/',
                 exp_name='test',
                 reg_net='baseline3D',
                 input_nc=1,
                 output_nc=3,
                 is_augment=False,
                 is_halfway=False,
                 use_labels=False):

        self.epochs = epochs
        self.decay_epoch = decay_epoch
        self.batch_size = batch_size
        self.lr = lr
        self.validation_steps = validation_steps
        self.gpu_ids = gpu_ids
        self.crop_height = crop_height
        self.crop_width = crop_width
        self.crop_depth = crop_depth
        self.exp_name = exp_name
        self.lamda_t2w = lamda_t2w
        self.lamda_lab = lamda_lab
        self.lamda_kld = lamda_kld
        self.lamda_ddf = lamda_ddf
        self.lamda_rec = lamda_rec
        self.multichdata = multichdata
        self.smooth = smooth
        self.loss_type = loss_type
        self.n_channels_var = n_channels_var
        self.training = training
        self.testing = testing
        self.root_dir_dHCP = root_dir_dHCP
        self.csv_dir = csv_dir
        self.train_csv = train_csv
        self.valid_csv = valid_csv
        self.fixed_csv = fixed_csv
        self.fixed_csv_val = fixed_csv_val
        self.results_dir = results_dir
        self.checkpoint_dir = checkpoint_dir
        self.n_features = n_features
        self.reg_net = reg_net
        self.input_nc = input_nc
        self.output_nc = output_nc
        self.is_augment = is_augment
        self.is_halfway = is_halfway
        self.use_labels = use_labels


# ==================================================================================================================== #
#
#  HELPER FUNCTIONS
#
# ==================================================================================================================== #
def print_networks(nets, names):
    """
    Print network parameters
    Link: https://github.com/arnab39/cycleGAN-PyTorch/blob/ecdc9735e426992056c70e78f3143bb6d538e48c/utils.py

    :param nets:
    :param names:
    :return:
    """
    print('    ------------Number of Parameters---------------')

    for i, net in enumerate(nets):
        num_params = 0
        for param in net.parameters():
            num_params += param.numel()
        print('    [Network %s] Total number of parameters : %.3f M' % (names[i], num_params / 1e6))

    print('    -----------------------------------------------')


def save_checkpoint(state, save_path):
    """
    To save the checkpoint

    Link: https://github.com/arnab39/cycleGAN-PyTorch/blob/ecdc9735e426992056c70e78f3143bb6d538e48c/utils.py
    :param state:
    :param save_path:
    :return:
    """
    torch.save(state, save_path)


def load_checkpoint(ckpt_path, map_location=None):
    """
    To load the checkpoint

    Link: https://github.com/arnab39/cycleGAN-PyTorch/blob/ecdc9735e426992056c70e78f3143bb6d538e48c/utils.py
    :param ckpt_path:
    :param map_location:
    :return:
    """
    ckpt = torch.load(ckpt_path, map_location=map_location)
    print('    [*] Loading checkpoint from %s succeed!' % ckpt_path)
    return ckpt


def cuda(xs):
    """
    Make cuda tensor

    Link: https://github.com/arnab39/cycleGAN-PyTorch/blob/ecdc9735e426992056c70e78f3143bb6d538e48c/utils.py
    :param xs:
    :return:
    """
    if torch.cuda.is_available():
        if not isinstance(xs, (list, tuple)):
            return xs.cuda()
        else:
            return [x.cuda() for x in xs]

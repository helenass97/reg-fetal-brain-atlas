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
# units.py
#
##############################################################################
import numpy as np
import torch
import torch.nn.functional as F


# ====================================================================================================================
#
#  Building blocks needed for the registration networks
#
# ====================================================================================================================
# New version, using separable convolutions and grouped conv for faster smoothing
def smooth_field(dense_field, sigma, spatial_rank, device='cpu'):
    """
    Fast Gaussian smoothing using separable convolutions + grouped conv.
    """
    if sigma <= 0:
        raise NotImplementedError

    # --- build 1D Gaussian kernel ---
    tail = int(sigma * 2)
    coords = torch.arange(-tail, tail + 1, device=device).float()
    g1d = torch.exp(-0.5 * (coords ** 2) / (sigma ** 2))
    g1d = g1d / g1d.sum()

    channels = dense_field.shape[1]

    if spatial_rank == 3:
        # reshape kernels for separable conv
        kx = g1d.view(1, 1, -1, 1, 1).repeat(channels, 1, 1, 1, 1)
        ky = g1d.view(1, 1, 1, -1, 1).repeat(channels, 1, 1, 1, 1)
        kz = g1d.view(1, 1, 1, 1, -1).repeat(channels, 1, 1, 1, 1)

        padding = tail

        # apply separable convolution (grouped)
        out = F.conv3d(dense_field, kx, padding=(padding, 0, 0), groups=channels)
        out = F.conv3d(out, ky, padding=(0, padding, 0), groups=channels)
        out = F.conv3d(out, kz, padding=(0, 0, padding), groups=channels)

        return out

    elif spatial_rank == 2:
        kx = g1d.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
        ky = g1d.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)

        padding = tail

        out = F.conv2d(dense_field, kx, padding=(padding, 0), groups=channels)
        out = F.conv2d(out, ky, padding=(0, padding), groups=channels)

        return out

    else:
        k = g1d.view(1, 1, -1).repeat(channels, 1, 1)
        return F.conv1d(dense_field, k, padding=tail, groups=channels)
    
    

def calculate_jacobian(displacement, vol_size, device='cpu'):
    """
    This function calculates Jacobian of the deformation field, given a displacement field

    :param displacement:
    :return:
    """
    if len(vol_size) == 2:
        identity_grid = get_identity_deformation_field(vol_size).to(device)

        # Make the displacement field into a deformation field
        def_field = displacement + identity_grid

        dDdx = spatial_gradient_v2(def_field, spatial_axis=0) / 2.0
        dDdy = spatial_gradient_v2(def_field, spatial_axis=1) / 2.0

        dDdx = F.pad(input=dDdx, pad=[0, 0, 1, 1], mode='constant', value=0)
        dDdy = F.pad(input=dDdy, pad=[1, 1, 0, 0], mode='constant', value=0)

        Jac = torch.cat([dDdx, dDdy], dim=1)

        return Jac

    elif len(vol_size) == 3:
        identity_grid = get_identity_deformation_field(vol_size).to(device)

        # Make the displacement field into a deformation field
        def_field = displacement + identity_grid

        dDdx = spatial_gradient_v2(def_field, spatial_axis=0) / 2.0
        dDdy = spatial_gradient_v2(def_field, spatial_axis=1) / 2.0
        dDdz = spatial_gradient_v2(def_field, spatial_axis=2) / 2.0

        dDdx = F.pad(input=dDdx, pad=(0, 0, 0, 0, 1, 1), mode='constant', value=0)
        dDdy = F.pad(input=dDdy, pad=(0, 0, 1, 1, 0, 0), mode='constant', value=0)
        dDdz = F.pad(input=dDdz, pad=(1, 1, 0, 0, 0, 0), mode='constant', value=0)

        Jac = torch.cat([dDdx, dDdy, dDdz], dim=1)

        return Jac
    else:
        print('Method not implemented for spatial rank != 2 or 3')
        raise NotImplementedError


def calculate_jacobian_determinant(displacement, vol_size, device='cpu'):
    """
    Function that calculates the Jacobian determinant of a displacement field

    :param displacement:
    :param vol_size:
    :param device:
    :return:
    """
    nb = displacement.size()[0]
    Jac = calculate_jacobian(displacement, vol_size, device)

    if len(vol_size) == 2:
        Jac = Jac.permute(0, 2, 3, 1).view(-1, 2, 2)
    elif len(vol_size) == 3:
        Jac = Jac.permute(0, 2, 3, 4, 1).view(-1, 3, 3)
    else:
        print('Method not implemented for spatial rank != 2 or 3')
        raise NotImplementedError

    jac_det = np.linalg.det(Jac.cpu().data.numpy())

    return jac_det.reshape((nb, 1, *vol_size))


def get_identity_deformation_field(size):
    """
    Function that creates a sampling grid
    :param size:
    :return:
    """
    vectors = [torch.arange(0, s) for s in size]
    grids = torch.meshgrid(vectors)
    grid = torch.stack(grids)        # y, x, z
    grid = torch.unsqueeze(grid, 0)  # add batch
    grid = grid.type(torch.FloatTensor)

    return grid


def spatial_gradient_v2(img, spatial_axis):
    """
    Function that computes image spatial gradients.

    Link: https://niftynet.readthedocs.io/en/dev/_modules/niftynet/layer/spatial_gradient.html#SpatialGradientLayer

    Computing spatial gradient of ``input_tensor`` along
    ``self.spatial_axis``.

    output is equivalent to convolve along ``spatial_axis`` with a
     kernel: ``[-1, 0, 1]``

    This layer assumes the first and the last dimension of the input
    tensor represent batch and feature channels.
    Therefore ``spatial_axis=1`` is computing gradient along the
    third dimension of input tensor, i.e., ``input_tensor[:, :, :, y, ...]``

    Given the input with shape ``[B, C, X, Y, Z]``, and ``spatial_axis=1``
    the output shape is:  [B, C, X, Y-2, Z]

    Setting do_cropping to True makes the output tensor has the same
    dimensionality for different ``spatial_axis``.

    :param input_tensor: a batch of images with a shape of
        ``[Batch, Channel, x[, y, z, ... ]]``
    :return: spatial gradients of ``input_tensor``
    """

    spatial_rank = len(img.shape) - 2
    # print(spatial_rank)
    spatial_size = list(img.shape[2:])
    # print(spatial_size)

    # remove two elements along the gradient dim only
    spatial_size[spatial_axis] = spatial_size[spatial_axis] - 2
    spatial_begins = [0] * spatial_rank

    spatial_begins[spatial_axis] = 2
    begins_0 = [x for x in spatial_begins]

    spatial_begins[spatial_axis] = 0
    begins_1 = [x for x in spatial_begins]

    sizes_0 = spatial_size
    sizes_1 = spatial_size

    if spatial_rank == 2:
        y1 = img[:, :,
             begins_0[0]:begins_0[0] + sizes_0[0],
             begins_0[1]:begins_0[1] + sizes_0[1]]

        y2 = img[:, :,
             begins_1[0]:begins_1[0] + sizes_1[0],
             begins_1[1]:begins_1[1] + sizes_1[1]]
    elif spatial_rank == 3:
        y1 = img[:, :,
             begins_0[0]:begins_0[0] + sizes_0[0],
             begins_0[1]:begins_0[1] + sizes_0[1],
             begins_0[2]:begins_0[2] + sizes_0[2]]

        y2 = img[:, :,
             begins_1[0]:begins_1[0] + sizes_1[0],
             begins_1[1]:begins_1[1] + sizes_1[1],
             begins_1[2]:begins_1[2] + sizes_1[2]]
    else:
        print('Method not implemented for spatial rank != 2 or 3')
        raise NotImplementedError

    return y1 - y2

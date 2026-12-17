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
# networks.py
#
##############################################################################
import torch
import torch.nn as nn
import torch.nn.functional as F

from functools import partial
from torch.autograd import Variable

from src.units import smooth_field, calculate_jacobian


# ==================================================================================================================== #
#
#  3D Image Registration Networks
#
#  SOME BUILDING BLOCKS FROM HERE:
#  Link: https://github.com/voxelmorph/voxelmorph/blob/dev/voxelmorph/torch/layers.py
#
# ==================================================================================================================== #
class VecInt(nn.Module):
    """
    Integrates a vector field via scaling and squaring.

    Code adapted from Voxelmorph
    Link: https://github.com/voxelmorph/voxelmorph/blob/dev/voxelmorph/torch/layers.py
    """

    def __init__(self, inshape, nsteps, device='cpu', is_half=False):
        super().__init__()

        assert nsteps >= 0, 'nsteps should be >= 0, found: %d' % nsteps

        self.nsteps = nsteps
        self.scale = 1.0 / (2 ** self.nsteps)

        self.transformer = SpatialTransformer(inshape, device=device)

        self.is_half = is_half  
        self.inshape = inshape
        self.device = device

    def forward(self, vec, jac_fin=None):

        vec_half, jac_fin_half = None, None
        vec = vec * self.scale

        for i in range(self.nsteps):

            vec = vec + self.transformer(vec, vec)

            if jac_fin is not None:
                if len(self.inshape) == 3:
                    jac_temp = torch.reshape(calculate_jacobian(vec,
                                                                self.inshape,
                                                                self.device).permute(0, 2, 3, 4, 1),
                                             (1, *self.inshape, 3, 3))
                elif len(self.inshape) == 2:
                    jac_temp = torch.reshape(calculate_jacobian(vec,
                                                                self.inshape,
                                                                self.device).permute(0, 2, 3, 1),
                                             (1, *self.inshape, 2, 2))
                else:
                    print('Method not implemented for spatial rank != 2 or 3')
                    raise NotImplementedError

                jac_fin = jac_fin @ jac_temp

            if i == self.nsteps // 2:
                vec_half = vec
                jac_fin_half = jac_fin

        if self.is_half:
            if jac_fin is not None:
                return vec, vec_half, jac_fin, jac_fin_half
            else:
                return vec, vec_half
        else:
            if jac_fin is not None:
                return vec, jac_fin
            else:
                return vec



class SpatialTransformer(nn.Module):
    """
    N-D Spatial Transformer

    Code adapted from Voxelmorph
    Link: https://github.com/voxelmorph/voxelmorph/blob/dev/voxelmorph/torch/layers.py
    """

    def __init__(self, size, mode='bilinear', device='cpu'):
        super().__init__()

        self.mode = mode
        self.device = device

        # create sampling grid
        vectors = [torch.arange(0, s) for s in size]
        grids = torch.meshgrid(vectors)
        grid = torch.stack(grids)
        grid = torch.unsqueeze(grid, 0)
        grid = grid.type(torch.FloatTensor).to(self.device)

        # registering the grid as a buffer cleanly moves it to the GPU, but it also
        # adds it to the state dict. this is annoying since everything in the state dict
        # is included when saving weights to disk, so the model files are way bigger
        # than they need to be. so far, there does not appear to be an elegant solution.
        # see: https://discuss.pytorch.org/t/how-to-register-buffer-without-polluting-state-dict
        self.register_buffer('grid', grid)

    def forward(self, src, flow):
        # new locations
        new_locs = self.grid + flow
        shape = flow.shape[2:]

        # need to normalize grid values to [-1, 1] for resampler
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        # move channels dim to last position
        # also not sure why, but the channels need to be reversed
        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]

        return F.grid_sample(src, new_locs, mode=self.mode, align_corners=True)


# ====================================================================================================================
class MyKrebsRegOrigNetwork(nn.Module):
    """
    Single and multi-channel image registration network, based on the work by Krebs et al.

    The main papers are:
    1) Krebs et al., Unsupervised probabilistic deformation modeling for robust diffeomorphic registration, 2018.
       --- https://arxiv.org/abs/1804.07172

    2) Krebs et al., Learning a probabilistic model for diffeomorphic registration, 2019
       --- https://arxiv.org/abs/1812.07460

    """

    def __init__(self, in_channels=2, out_channels=2,
                 inshape=(128, 128), zsize=32, smsize=0.9,
                 is_3D=False, is_dropout=False, name='baseline2D', device='cpu'):

        super(MyKrebsRegOrigNetwork, self).__init__()

        self.name = name
        print('Network chosen is {}'.format(name))

        # other params
        self.is_3D = is_3D
        self.spatial_rank = len(inshape)
        self.device = device
        self.steps = 4
        self.is_dropout = is_dropout
        self.integrate = VecInt(inshape=inshape, nsteps=self.steps, is_half=True) if self.steps > 0 else None
        self.transformer = SpatialTransformer(size=inshape, device=self.device)

        self.inshape_s1 = tuple([x for x in inshape])
        self.inshape_s2 = tuple([x // 2 for x in inshape])
        self.inshape_s3 = tuple([x // 4 for x in inshape])
        self.inshape_s4 = tuple([x // 8 for x in inshape]) # added
        self.inshape_bneck = tuple([x // 16 for x in inshape])
        # self.inshape_bneck = tuple([x // 8 for x in inshape])

        # Get partial functions for 3D or 2D and set fully connected layers
        if self.is_3D:
            conv = partial(nn.Conv3d)
            convT = partial(nn.ConvTranspose3d)
            batchnorm = partial(nn.BatchNorm3d)
            instancenorm = partial(nn.InstanceNorm3d)

            # fully connected layers for the latent space
            self.fcmu = nn.Linear(4 * self.inshape_bneck[0] * self.inshape_bneck[1] * self.inshape_bneck[2], zsize)
            self.fclogvar = nn.Linear(4 * self.inshape_bneck[0] * self.inshape_bneck[1] * self.inshape_bneck[2], zsize)
            self.fcz = nn.Linear(zsize, self.inshape_s4[0] * self.inshape_s4[1] * self.inshape_s4[2]) # changed
            # self.fcz = nn.Linear(zsize, self.inshape_s3[0] * self.inshape_s3[1] * self.inshape_s3[2])

            self.mode = 'trilinear'

        else:
            conv = partial(nn.Conv2d)
            convT = partial(nn.ConvTranspose2d)
            batchnorm = partial(nn.BatchNorm2d)
            instancenorm = partial(nn.InstanceNorm2d)

            # fully connected layers for the latent space
            self.fcmu = nn.Linear(4 * self.inshape_bneck[0] * self.inshape_bneck[1], zsize)
            self.fclogvar = nn.Linear(4 * self.inshape_bneck[0] * self.inshape_bneck[1], zsize)
            self.fcz = nn.Linear(zsize, self.inshape_s4[0] * self.inshape_s4[1]) # changed

            self.mode = 'bilinear'

        # activations
        self.tanh = nn.Tanh()

        # dropout
        self.drop = nn.Dropout(p=0.5, inplace=True)

        # encoder
        self.conv1 = conv(in_channels=in_channels, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.conv2 = conv(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1)
        self.conv3 = conv(in_channels=32, out_channels=32, kernel_size=3, stride=2, padding=1)
        self.conv4 = conv(in_channels=32, out_channels=32, kernel_size=3, stride=2, padding=1)
        self.conv5 = conv(in_channels=32, out_channels=4, kernel_size=3, stride=2, padding=1)
        # original
        # self.conv3 = conv(in_channels=32, out_channels=32, kernel_size=3, stride=2, padding=1)
        # self.conv4 = conv(in_channels=32, out_channels=4, kernel_size=3, stride=2, padding=1)

        # decoder
        self.uconv1 = convT(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.uconv2 = convT(in_channels=32+in_channels//2, out_channels=32,
                            kernel_size=4, stride=2, padding=1)
        self.uconv3 = convT(in_channels=32+in_channels//2, out_channels=32,
                            kernel_size=4, stride=2, padding=1)
        self.uconv4 = convT(in_channels=32+in_channels//2, out_channels=32,
                            kernel_size=4, stride=2, padding=1)

        # self.uconv3 = convT(in_channels=32+in_channels//2, out_channels=32,
        #                     kernel_size=4, stride=2, padding=1)

        # velocity field
        self.vconv1 = conv(in_channels=32+in_channels//2, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.vconv2 = conv(in_channels=16, out_channels=8, kernel_size=3, stride=1, padding=1)
        self.vconv3 = conv(in_channels=8, out_channels=out_channels, kernel_size=3, stride=1, padding=1)

        # self.vconv2 = conv(in_channels=16, out_channels=out_channels, kernel_size=3, stride=1, padding=1)
        self.smoothing = smooth_field
        self.smsize = smsize

    def reparameterize_(self, mu, logvar, is_train=True):
        if is_train:
            std = logvar.mul(0.5).exp_()
            eps = Variable(torch.randn_like(std))
            return mu + torch.mul(eps, std)
        else:
            return mu  # torch.zeros_like(mu)   # mu

    def encode_(self, input):
        # encoder
        x = F.leaky_relu(self.conv1(input), negative_slope=0.2)
        x = F.leaky_relu(self.conv2(x), negative_slope=0.2)
        x = F.leaky_relu(self.conv3(x), negative_slope=0.2)
        x = F.leaky_relu(self.conv4(x), negative_slope=0.2)
        x = F.leaky_relu(self.conv5(x), negative_slope=0.2) # changed


        # latent space
        x = x.reshape(x.shape[0], -1)
        x_mu = self.fcmu(x)
        x_logvar = self.fclogvar(x)

        return x_mu, x_logvar

    def decode_(self, input, x_z):
        # mov, fix
        fix = input[:, :input.shape[1] // 2, ...]  # first fix
        mov = input[:, input.shape[1] // 2:, ...]  # second mov

        # Scaled mov - to be concatenated
        mov_s1 = mov
        mov_s2 = F.interpolate(mov, size=self.inshape_s2, mode=self.mode, align_corners=False)
        mov_s3 = F.interpolate(mov, size=self.inshape_s3, mode=self.mode, align_corners=False)
        mov_s4 = F.interpolate(mov, size=self.inshape_s4, mode=self.mode, align_corners=False)

        # Apply the self.fcz here
        if self.is_3D:
            x_z = self.fcz(x_z).view(-1, 1, self.inshape_s4[0], self.inshape_s4[1], self.inshape_s4[2])
        else:
            x_z = self.fcz(x_z).view(-1, 1, self.inshape_s4[0], self.inshape_s4[1])

        # Decode part
        x = torch.cat([F.leaky_relu(self.uconv1(x_z), negative_slope=0.2), mov_s4], dim=1)
        x = torch.cat([F.leaky_relu(self.uconv2(x), negative_slope=0.2), mov_s3], dim=1)
        x = torch.cat([F.leaky_relu(self.uconv3(x), negative_slope=0.2), mov_s2], dim=1)
        x = torch.cat([F.leaky_relu(self.uconv4(x), negative_slope=0.2), mov_s1], dim=1)

        # velocity field
        vel = F.leaky_relu(self.vconv1(x), negative_slope=0.2)
        vel = self.vconv3(F.leaky_relu(self.vconv2(vel), negative_slope=0.2))
        vel = self.tanh(vel)
        # vel = self.tanh(self.vconv2(vel))

        # smoothing is before integration s=3.9 => ksize=15
        vel = self.smoothing(dense_field=vel, sigma=self.smsize,
                             spatial_rank=self.spatial_rank, device=self.device)

        return vel


    def forward(self, input_, is_train=True):
        # encoder
        x_mu, x_logvar = self.encode_(input_)

        # re-parametrize
        x_z = self.reparameterize_(x_mu, x_logvar, is_train)

        # decoder
        vel = self.decode_(input_, x_z)

        return x_mu, x_logvar, x_z, vel

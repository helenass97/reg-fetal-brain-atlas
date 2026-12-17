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
# models.py
#
##############################################################################
import os
import time
import torch
from torch import nn
from torch.nn import init

import torchio

from src.networks import MyKrebsRegOrigNetwork, VecInt, SpatialTransformer
from src.dataloaders import ImageRegistrationDataLoaderTorchio as ImgRegDataLoader

import src.utils as utils
import src.losses as losses


# ==================================================================================================================== #
#
#  Helper functions for networks and models
#
# ==================================================================================================================== #
def init_weights(net):
    """
    Initialises the weights of a network
    Link:  https://github.com/arnab39/cycleGAN-PyTorch/blob/ecdc9735e426992056c70e78f3143bb6d538e48c/arch/ops.py

    :param net:
    :return:
    """
    def init_func(m):
        classname = m.__class__.__name__

        if hasattr(m, 'weight') and classname.find('Conv') != -1:
            init.kaiming_normal_(m.weight, mode='fan_out')

            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias, 0.0)

        elif hasattr(m, 'weight') and classname.find('Linear') != -1:
            init.kaiming_normal_(m.weight, mode='fan_out')

            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias, 0.0)

        elif (classname.find('BatchNorm') != -1) or (classname.find('GroupNorm') != -1):
            init.constant_(m.weight, 1.0)
            init.constant_(m.bias, 0.0)

    print('    >> Network initialized with kaiming_normal_.')

    net.apply(init_func)


def init_network(net, gpu_ids=[]):
    """
    Initialise network
    Link:  https://github.com/arnab39/cycleGAN-PyTorch/blob/ecdc9735e426992056c70e78f3143bb6d538e48c/arch/ops.py

    :param net:
    :param gpu_ids:
    :return:
    """
    if len(gpu_ids) > 0:
        assert (torch.cuda.is_available())
        net.cuda(gpu_ids[0])
        net = torch.nn.DataParallel(net, gpu_ids)
    init_weights(net)
    return net


def set_grad(nets, requires_grad=False):
    """
    Set gradients
    Link:  https://github.com/arnab39/cycleGAN-PyTorch/blob/ecdc9735e426992056c70e78f3143bb6d538e48c/arch/ops.py

    :param nets:
    :param requires_grad:
    :return:
    """
    for net in nets:
        for param in net.parameters():
            param.requires_grad = requires_grad


def define_Net(input_nc, output_nc, n_features, net_name, vol_size, smooth=1.2,
               is_dropout=True, gpu_ids=[0], device='cpu'):
    """
    Define the network (call the appropriate class based on the string provided)

    :param input_nc:
    :param output_nc:
    :param n_features:
    :param net_name:
    :param vol_size:
    :param smooth:
    :param is_dropout:
    :param gpu_ids:
    :param device:
    :return:
    """

    if net_name == 'baseline2D':
        net = MyKrebsRegOrigNetwork(in_channels=input_nc, out_channels=output_nc,
                                    inshape=vol_size, zsize=n_features[0], smsize=smooth,
                                    is_3D=False, is_dropout=is_dropout, name='baseline2D', device=device)

    elif net_name == 'baseline3D':
        net = MyKrebsRegOrigNetwork(in_channels=input_nc, out_channels=output_nc,
                                    inshape=vol_size, zsize=n_features[0], smsize=smooth,
                                    is_3D=True, is_dropout=is_dropout, name='baseline3D', device=device)

    else:

        raise NotImplementedError('Model name [%s] is not recognized' % net_name)

    return init_network(net, gpu_ids)


# ==================================================================================================================== #
#
#  Image registration baseline
#
# ==================================================================================================================== #
class BaselineImageRegistration(object):
    """
    Class for baseline image registration (single-/multi-channel)
    """

    # ============================================================================
    def __init__(self, args):

        # Parameters setup
        #####################################################
        self.vol_size = (args.crop_height, args.crop_width, args.crop_depth)

        if args.gpu_ids is not None:
            self.device = 'cuda'
        else:
            self.device = 'cpu'

        self.integrate = VecInt(inshape=self.vol_size, nsteps=4, is_half=True, device=self.device)
        self.transform = SpatialTransformer(size=self.vol_size, device=self.device)
        self.transform_labels = SpatialTransformer(size=self.vol_size, mode='nearest', device=self.device)

        # Define the registration network
        #####################################################
        self.Reg = define_Net(input_nc=args.input_nc,
                              output_nc=args.output_nc,
                              n_features=args.n_features,
                              net_name=args.reg_net,
                              smooth=args.smooth,
                              vol_size=self.vol_size,
                              device=self.device)

        utils.print_networks([self.Reg], ['Reg'])

        # Define Loss criterias
        #####################################################
        self.MSE = nn.MSELoss()
        self.L1 = nn.L1Loss()

        if args.loss_type == "NCC":
            self.RecLoss = losses.NCCLoss(device=self.device)
        elif args.loss_type == "LNCC":
            self.RecLoss = losses.LNCCLoss(device=self.device)
        elif args.loss_type == "NCC+LNCC":
            print('Using  NCC+LNCC Loss')
            # Define rec losses for switching between NCC and LNCC
            self.NCCLoss = losses.NCCLoss(device=self.device)
            self.LNCCLoss = losses.LNCCLoss(device=self.device)
            # control when to switch
            self.ncc_pretrain_epochs = 300 
        else:
            print('[WARNING] Loss type not implemented. Reverting to global NCC.')
            self.RecLoss = losses.NCCLoss(device=self.device)

            
        self.DDFLoss = losses.DDFLoss(device=self.device)
        self.lambda_kld_max =  args.lamda_kld
        self.kl_warmup_epochs = 50 
        self.KLDLoss = losses.KLDLoss(device=self.device)
        self.DiceLoss = losses.DiceLoss(device=self.device)

        # Optimizers
        #####################################################
        self.r_optimizer = torch.optim.Adam(self.Reg.parameters(), lr=args.lr, weight_decay=1e-5)

        self.r_lr_scheduler = torch.optim.lr_scheduler.CyclicLR(self.r_optimizer,
                                                                base_lr=args.lr / 1000.0,
                                                                max_lr=args.lr,
                                                                mode='triangular2',
                                                                step_size_up=args.epochs // 6,
                                                                cycle_momentum=False)

        # DATA Loaders
        #####################################################
        iregdloader_train = ImgRegDataLoader(
            csv_file=os.path.join(args.csv_dir, args.train_csv),
            root_dir=args.root_dir_dHCP,
            output_size=self.vol_size,
            multichdata=args.multichdata,
            is_augment=True,
            shuffle=True)

        iregdloader_valid = ImgRegDataLoader(
            csv_file=os.path.join(args.csv_dir, args.valid_csv),
            root_dir=args.root_dir_dHCP,
            output_size=self.vol_size,
            multichdata='11', 
            is_augment=False,
            shuffle=False)

        iregdloader_train_fix = ImgRegDataLoader(
            csv_file=os.path.join(args.csv_dir, args.fixed_csv),
            root_dir=args.root_dir_dHCP,
            output_size=self.vol_size,
            multichdata=args.multichdata, # '10' for T2w only, '11' to train with labels
            is_augment=True, 
            shuffle=True,
            is_cgmfix=True)
        
        iregdloader_valid_fix = ImgRegDataLoader(
            csv_file=os.path.join(args.csv_dir, args.fixed_csv_val),
            root_dir=args.root_dir_dHCP,
            output_size=self.vol_size,
            multichdata='11', 
            is_augment=False,
            shuffle=False,
            is_cgmfix=True)
        

        self.dataloaders = {
            'train': iregdloader_train.make_patches_dataloader(num_workers=12,
                                                               queue_length=32,
                                                               samples_per_volume=1,
                                                               batch_size=1),
            'valid': iregdloader_valid.make_patches_dataloader(num_workers=1,
                                                               queue_length=1,
                                                               samples_per_volume=1,
                                                               batch_size=1),
            'fix-train': iregdloader_train_fix.make_patches_dataloader(num_workers=1,
                                                                 queue_length=1,
                                                                 samples_per_volume=1,
                                                                 batch_size=1),
            'fix-valid': iregdloader_valid_fix.make_patches_dataloader(num_workers=1,
                                                        queue_length=1,
                                                        samples_per_volume=1,
                                                        batch_size=1)
        }

        # Check if results folder exists
        #####################################################
        if not os.path.isdir(args.results_dir):
            os.makedirs(args.results_dir)

        # Try loading checkpoint
        #####################################################
        if not os.path.isdir(args.checkpoint_dir):
            os.makedirs(args.checkpoint_dir)

        self.best_loss = 1e10
        if os.path.isfile('%s/latest.ckpt' % (args.checkpoint_dir)): 
            ckpt = utils.load_checkpoint('%s/latest.ckpt' % (args.checkpoint_dir))
            self.start_epoch = ckpt['epoch']
            self.losses_train = ckpt['losses_train']
            self.Reg.load_state_dict(ckpt['Reg'])
            self.r_optimizer.load_state_dict(ckpt['r_optimizer'])
            self.best_loss = ckpt.get('best_loss', 1e10)
            self.r_lr_scheduler.last_epoch = self.start_epoch  
        else:
            print(' [*] No checkpoint!')
            self.start_epoch = 0
            self.losses_train = []


    # ============================================================================
    def train(self, args):
        """
        Train the network
        :param args:
        :return:
        """

        # Variables for train
        #####################################################
        best_reconstruction_loss = self.best_loss  
        n_valid = min(2, args.validation_steps) 
        plot_step = 50
        img_input_once = None

        # Train 
        #####################################################
        for epoch in range(self.start_epoch, args.epochs):

            # Print learning rate for each epoch
            lr = self.r_optimizer.param_groups[0]['lr']
            print('LEARNING RATE = %.7f' % lr)

            # Save time to calculate how long it took
            start_time = time.time()

            # Metrics to store during training
            metrics = {'rec_loss_train': [], 'rec_loss_valid': [],
                       'kld_loss_train': [], 'kld_loss_valid': [],
                       'ddf_loss_train': [], 'ddf_loss_valid': [],
                       'total_loss_train': [], 'total_loss_valid': [],
                       'dice_loss_train': [], 'dice_loss_valid': [], 
                       'dice_vent_loss_train': [], 'dice_vent_loss_valid': [], 
                       'lr': [lr]}

            # Set plotted to false at the start of each epoch
            plotted = False

            # For each epoch set the validation losses to 0
            rec_loss_valid = 0.0
            ddf_loss_valid = 0.0
            kld_loss_valid = 0.0
            dice_loss_valid = 0.0  
            dice_vent_loss_valid = 0.0 

            if epoch < self.kl_warmup_epochs:
                self.lambda_kld = self.lambda_kld_max * min(1.0, epoch / self.kl_warmup_epochs)
            else:
                self.lambda_kld = self.lambda_kld_max

            # ---- LOSS SWITCH ----
            if args.loss_type == "NCC+LNCC":
                if epoch < self.ncc_pretrain_epochs:
                    self.RecLoss = self.NCCLoss
                    if epoch == 0:
                        print("Using NCC loss (pretraining phase)")
                else:
                    self.RecLoss = self.LNCCLoss
                    if epoch == self.ncc_pretrain_epochs:
                        print("Switching to LNCC loss")


            # Go through each data point TRAIN/VALID
            #####################################################
            for phase in ['train', 'valid']:

                for i, (data_point, data_point_fix) in enumerate(zip(self.dataloaders[phase], self.dataloaders["fix-" + phase])):

                    if i > 1 :
                        break

                    # step
                    len_dataloader = len(self.dataloaders[phase])
                    print('Dataloader length:', len_dataloader, '...for phase:', phase)
                    step = epoch * len_dataloader + i + 1

                    # Fetch data T2w|cGM
                    ##################################################
                    moving_images = []
                    fixed_images, loss_weights = [], []
                    affine_points = data_point['t2w'].affine

                    # T2W
                    if args.multichdata[0] == '1':
                        
                        t2w_mov = utils.cuda(data_point['t2w'][torchio.DATA][None])  
                        t2w_fix = utils.cuda(data_point_fix['t2w'][torchio.DATA][None]) 

                        fixed_images.append(t2w_fix)
                        loss_weights.append(args.lamda_t2w)
                        moving_images.append(t2w_mov)

                        if phase == 'valid':
                            moving_lab = utils.cuda(data_point['lab'][torchio.DATA][None])
                            fixed_lab  = utils.cuda(data_point_fix['lab'][torchio.DATA][None])
                            moving_lab_vent = utils.cuda(data_point['lab_vent'][torchio.DATA][None])
                            fixed_lab_vent = utils.cuda(data_point_fix['lab_vent'][torchio.DATA][None]) 

                        # adds labels of the moving image to the fixed images
                        if args.use_labels is True:
                            print('Using labels for training')
                            cgm_fix = utils.cuda(data_point_fix['lab'][torchio.DATA][None])
                            lab_mov = data_point['lab'][torchio.DATA][None]
                            cgm_mov = torch.zeros_like(lab_mov)
                            cgm_mov = (lab_mov > 0).float()
                            cgm_mov = utils.cuda(cgm_mov)
                            fixed_images.append(cgm_fix)
                            moving_images.append(cgm_mov)
                            loss_weights.append(args.lamda_lab)
                        #    

                    ##################################################
                    # PREPARE INPUT DATA
                    ##################################################
                    img_input = torch.cat(fixed_images + moving_images, dim=1).float().to(self.device) 
                    print('input imgs train:', img_input.shape)

                    nmodalities = img_input.shape[1] // 2

                    if epoch == self.start_epoch and i == 0 and phase == 'valid' and img_input_once is None:
                        img_input_once = utils.cuda(img_input)
                        labels_once = (moving_lab, fixed_lab, moving_lab_vent, fixed_lab_vent, affine_points)

                    # TRAIN
                    ##################################################
                    if phase == 'train':
                        self.Reg.train()

                        # Forward pass through registration network
                        ##################################################
                        if self.Reg.module.name == "baseline2D" or self.Reg.module.name == "baseline3D":
                            x_mu, x_logvar, x_z, vel = self.Reg(img_input)

                        else:
                            print("[WARNING] The module specified does not exist")
                            print("Try one of : baseline2D baseline3D")

                        # Do a train loop
                        ##################################################
                        (rec_loss, kld_loss, ddf_loss, total_loss, dice_loss, dice_loss_ventricles), _, _ = \
                               self.train_validate_loop(args, img_input, vel, x_mu, x_logvar, nmodalities, loss_weights)
                        
                        
                        metrics['rec_loss_train'].append(rec_loss.item())
                        metrics['kld_loss_train'].append(kld_loss.item())
                        metrics['ddf_loss_train'].append(ddf_loss.item())
                        metrics['dice_loss_train'].append(dice_loss.item()) 
                        metrics['dice_vent_loss_train'].append(dice_loss_ventricles.item())
                        metrics['total_loss_train'].append(total_loss.item())

                        # Update network
                        ###################################################
                        self.r_optimizer.zero_grad()
                        total_loss.backward()
                        self.r_optimizer.step()


                    # VALIDATE
                    #######################################################
                    else:
                        img_input = utils.cuda(img_input_once) 
                        moving_lab, fixed_lab, moving_lab_vent, fixed_lab_vent, affine_points = labels_once

                        self.Reg.eval()

                        with torch.no_grad():
                            # Forward pass through registration network
                            ##################################################
                            if self.Reg.module.name == "baseline2D" or self.Reg.module.name == "baseline3D":
                                x_mu, x_logvar, x_z, vel = self.Reg(img_input, is_train=False)

                            else:
                                print("[WARNING] The module specified does not exist")
                                print("Try one of : baseline2D baseline3D")

                        # Do a validation loop
                        ##################################################
                        (rec_loss, kld_loss, ddf_loss, total_loss, dice_loss, dice_loss_ventricles), \
                            (warpfull_mov, disp_field_pos, disp_field_neg), \
                            (warphalf_mov, warphalf_fix, disp_half_pos, disp_half_neg) = \
                               self.train_validate_loop(args, img_input, vel, x_mu, x_logvar, nmodalities, loss_weights)

                        # ---- Compute Dice for validation only ----
                        # warp label
                        warp_label = self.transform_labels(
                            moving_lab.float(),
                            disp_field_pos
                        )

                        warp_label_vent = self.transform_labels(
                            moving_lab_vent.float(),
                            disp_field_pos
                        )

                        warp_label = torch.round(warp_label)
                        warp_label_vent = torch.round(warp_label_vent)

                        # compute dice cortex
                        dice_loss = self.DiceLoss.loss(
                            warp_label,
                            fixed_lab.float()
                        )

                        # compute dice ventricles
                        dice_loss_ventricles = self.DiceLoss.loss(
                            warp_label_vent,
                            fixed_lab_vent
                        ) 

                        metrics['rec_loss_valid'].append(rec_loss.item())
                        metrics['kld_loss_valid'].append(kld_loss.item())
                        metrics['ddf_loss_valid'].append(ddf_loss.item())
                        metrics['dice_loss_valid'].append(dice_loss.item()) 
                        metrics['dice_vent_loss_valid'].append(dice_loss_ventricles.item())
                        metrics['total_loss_valid'].append(total_loss.item())

                        # Save valid losses here:
                        rec_loss_valid += rec_loss.item()
                        ddf_loss_valid += ddf_loss.item()
                        kld_loss_valid += kld_loss.item()
                        dice_loss_valid += dice_loss.item() 
                        dice_vent_loss_valid += dice_loss_ventricles.item() 

                        # Plot some images
                        #######################################################
                        if epoch % plot_step == 0 and not plotted:
                            plotted = True
                            utils.plot_mov_fix_moved(args, epoch,
                                               img_input[:, :nmodalities, ...],
                                               img_input[:, nmodalities:, ...],
                                               warpfull_mov,
                                               disp_field_pos, disp_field_neg,
                                               vol_size_=self.vol_size, device_=self.device, extra_title_='full')
                            
                            if args.is_halfway:
                                utils.plot_mov_fix_moved(args, epoch,
                                                         img_input[:, :nmodalities, ...],
                                                         warphalf_mov, warphalf_fix,
                                                         disp_half_pos, disp_half_neg,
                                                         vol_size_=self.vol_size, device_=self.device,
                                                         extra_title_='half')
                                

                            # SAVE 3D IMAGES TO COMPARE:
                            if epoch % 100 == 0: 
                                save_dir = os.path.join(args.results_dir, f"epoch_{epoch:03d}")
                                os.makedirs(save_dir, exist_ok=True)

                                # Number of modalities
                                nmodalities = img_input.shape[1] // 2

                                fixed  = img_input[:, :nmodalities, ...]
                                moving = img_input[:, nmodalities:, ...]
                                warped = warpfull_mov 
                                print('warped shape:', warped.shape) 

                                for m in range(nmodalities):

                                    # ---- FIXED ----
                                    if m == 1 and args.multichdata[1] == '1':   
                                        utils.save_label_nifti(
                                            fixed[:, m:m+1, ...],
                                            os.path.join(save_dir, f"fixed_label.nii.gz"), affine=affine_points
                                        )
                                    else:
                                        utils.save_nifti(
                                            fixed[:, m:m+1, ...],
                                            os.path.join(save_dir, f"fixed_img.nii.gz"), affine=affine_points
                                        )

                                    # ---- MOVING ----
                                    if m == 1 and args.multichdata[1] == '1':   
                                        utils.save_label_nifti(
                                            moving[:, m:m+1, ...],
                                            os.path.join(save_dir, f"moving_label.nii.gz"), affine=affine_points
                                        )
                                    else:
                                        utils.save_nifti(
                                            moving[:, m:m+1, ...],
                                            os.path.join(save_dir, f"moving_img.nii.gz"), affine=affine_points
                                        )

                                    # ---- WARPED ----
                                    utils.save_nifti(
                                        warped[:, 0, ...],
                                        os.path.join(save_dir, f"warped_img.nii.gz"), affine=affine_points
                                    )

                                    # Save labels
                                    utils.save_label_nifti(
                                        fixed_lab,
                                        os.path.join(save_dir, "fixed_label.nii.gz"), affine=affine_points
                                    )

                                    utils.save_label_nifti(
                                        moving_lab,
                                        os.path.join(save_dir, "moving_label.nii.gz"), affine=affine_points
                                    )

                                    utils.save_label_nifti(
                                        warp_label.byte(),
                                        os.path.join(save_dir, "warped_label.nii.gz"), affine=affine_points
                                    )


                        # Save best after all validation steps
                        #######################################################
                        if i >= (n_valid - 1):
                            rec_loss_valid /= n_valid
                            ddf_loss_valid /= n_valid
                            kld_loss_valid /= n_valid
                            dice_loss_valid /= n_valid 
                            dice_vent_loss_valid /= n_valid 

                            print('AVG REC LOSS VALID | ', rec_loss_valid)
                            print('AVG DDF LOSS VALID | ', ddf_loss_valid)
                            print('AVG KLD LOSS VALID | ', kld_loss_valid)
                            print('AVG DICE LOSS VALID | ', dice_loss_valid) 
                            print('AVG DICE LOSS VENTRICLES VALID | ', dice_vent_loss_valid) 

                            # Save best
                            if best_reconstruction_loss > rec_loss_valid and epoch > 0:
                                best_reconstruction_loss = rec_loss_valid
                                print("Best Reconstruction Valid Loss %.2f" % (best_reconstruction_loss))

                                # Override the latest checkpoint for best generator loss
                                utils.save_checkpoint({'epoch': epoch + 1,
                                                       'Reg': self.Reg.state_dict(),
                                                       'r_optimizer': self.r_optimizer.state_dict(),
                                                       'losses_train': self.losses_train},
                                                      '%s/latest_best_loss.ckpt' % (args.checkpoint_dir))

                                # Write in a file
                                with open('%s/README' % (args.checkpoint_dir), 'w') as f:
                                    f.write('Epoch: %d | Rec Loss: %f' % (epoch + 1, rec_loss_valid))

                            # Stop early -- Don't go through all the validation set
                            break

                    # PRINT STATS
                    ###################################################
                    time_elapsed = time.time() - start_time
                    print(
                        "%s Epoch: (%3d) (%5d/%5d) (%3d) | Total Loss: %.2e | Rec Loss:%.2e | KLD Loss:%.2e | DDF Loss:%.2e | %.0fm %.2fs" %
                        (phase.upper(), epoch, i + 1, len_dataloader, step,
                         total_loss.item(), rec_loss.item(), kld_loss.item(), ddf_loss.item(), time_elapsed // 60,
                         time_elapsed % 60))

            # Append the metrics to losses_train
            ######################################
            self.losses_train.append(metrics)

            # Update learning rates 
            ########################
            self.r_lr_scheduler.step() 

            # Override the latest checkpoint at the end of an epoch
            #######################################################
            utils.save_checkpoint({'epoch': epoch + 1,
                                   'Reg': self.Reg.state_dict(),
                                   'r_optimizer': self.r_optimizer.state_dict(),
                                   'losses_train': self.losses_train,
                                   'best_loss': best_reconstruction_loss},
                                  '%s/latest.ckpt' % (args.checkpoint_dir))

            torch.cuda.empty_cache()

        return self.losses_train


    def train_validate_loop(self, args_, img_input_, vel_, x_mu_, x_logvar_, nmodalities_, loss_weights_):

        # Transform vel_ field into displacement field
        ##################################################
        flow_pos, flow_neg = vel_, -vel_

        # Scaling and squaring
        disp_field_pos_, disp_half_pos_ = self.integrate(flow_pos)
        disp_field_neg_, disp_half_neg_ = self.integrate(flow_neg)

        # Warp the moving all the way 
        ##################################################
        if args_.multichdata[1] == '1':
            # moving image (e.g. T2w)
            moving_img = img_input_[:, nmodalities_:nmodalities_ + 1, ...]
            # moving label
            moving_lab = img_input_[:, nmodalities_ + 1:nmodalities_ + 2, ...]
            # warp separately
            warpfull_mov_ = self.transform(moving_img, disp_field_pos_)
            warpfull_mov_label = self.transform(moving_lab, disp_field_pos_) 
            print('warp for image and label seperately')

        else:
            # moving image (e.g. T2w) - warp everything together
            warpfull_mov_ = self.transform(img_input_[:, nmodalities_:, ...], disp_field_pos_)
            print('warp for all modalities together')


        # and the moving and fixed halfway (this is more time consuming)
        #############################
        if args_.is_halfway:
            warphalf_mov_ = self.transform(img_input_[:, nmodalities_:, ...], disp_half_pos_)
            warphalf_fix_ = self.transform(img_input_[:, :nmodalities_, ...], disp_half_neg_)

        # Reconstruction Loss
        ###################################################
        rec_loss_ = self.RecLoss.loss(
            img_input_[:, :1, ...],   # fixed T2w only
            warpfull_mov_          # warped moving T2w
        )
        print('warpfull_mov_ shape:', warpfull_mov_.shape) # this should be (1, 1, D, H, W) if only T2w is used for reconstruction loss

        if args_.is_halfway:
            rec_loss_ = self.RecLoss.loss(warphalf_fix_[:, :1, ...],
                                          warphalf_mov_[:, :1, ...])

        # Smoothness Loss
        ###################################################
        ddf_loss_ = self.DDFLoss.loss(disp_field_pos_, loss_type='be') * args_.lamda_ddf

        # KLD Loss
        ###################################################
        kld_loss_ = self.KLDLoss.loss(x_mu_, x_logvar_) * self.lambda_kld if self.lambda_kld > 0 else torch.tensor(0.0).to(self.device) 

        # DICE Loss for labels 
        ###################################################

        if args_.multichdata[1] == '1' and args_.use_labels is True:
            # moving label
            fixed_lab = img_input_[:, 1, ...] 
            dice_loss_ = self.DiceLoss.loss(warpfull_mov_label, fixed_lab) * args_.lamda_lab
            dice_loss_ventricles = torch.tensor(0.0).to(self.device) 
        else:
            print('DICE loss not used for training, set to 0')
            dice_loss_ = torch.tensor(0.0).to(self.device)
            dice_loss_ventricles = torch.tensor(0.0).to(self.device)


        # Total Loss
        ###################################################
        if args_.multichdata[1] == '1' and args_.use_labels is True: # if using labels for training, then include the DICE loss in the total loss
            total_loss_ = args_.lamda_rec * (rec_loss_ + ddf_loss_) + kld_loss_ + dice_loss_
            print('total loss with DICE')
        else:  
            total_loss_ = args_.lamda_rec * (rec_loss_ + ddf_loss_) + kld_loss_
            print('total loss without DICE')

        # Return losses and intermediate values
        ###################################################
        if args_.is_halfway:
            return (rec_loss_, kld_loss_, ddf_loss_, total_loss_, dice_loss_, dice_loss_ventricles),\
                   (warpfull_mov_, disp_field_pos_, disp_field_neg_), \
                   (warphalf_mov_, warphalf_fix_, disp_half_pos_, disp_half_neg_)
        else:
            return (rec_loss_, kld_loss_, ddf_loss_, total_loss_, dice_loss_, dice_loss_ventricles), \
                   (warpfull_mov_, disp_field_pos_, disp_field_neg_), \
                   (None, None, None, None)
        
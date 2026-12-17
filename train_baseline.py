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
from src.utils import ArgumentsTrainInferenceRegistration, plot_losses_train
from src import models as md
import matplotlib
matplotlib.use("Agg")

# ==================================================================================================================== #
#
#  TRAIN the single- and multi- channel baseline image registration
#
# ==================================================================================================================== #
 
N_epochs = 20000

# Prepare arguments
############################################################

# Lambdas as weights to different losses
########################################
l_t2w = [1]
l_lab = [0] * len(l_t2w)     # lab - to train with labs = 1
l_kld = [1] * len(l_t2w)     # kld
l_ddf = [0.01] * len(l_t2w)  # ddf

l_rec = [50000] * len(l_t2w)

zsz = [32] * len(l_t2w)     # z latent space size
ssz = [0.9] * len(l_t2w)     # recommended sigmas for smoothing: 0.9 (kernel 3x3x3) ; 1.5 (kernel 7x7x7), 2.5 (kernl 11x11x11), 3.5 (kernel 15x15x15) - for diffeomorphic transformations, higher smoothing is needed to ensure diffeomorphism

loss_type = ["NCC+LNCC"]

for i in range(len(l_t2w)):

    exp_current = 'bline_'
    multichdata = ''
    calcchdata = ''

    for _, (ttype_name, ttype) in enumerate(zip(['t2w', 'lab'],
                                                [l_t2w, l_lab])):
        if ttype[i] != 0:
            exp_current += ttype_name + '_'
            multichdata += '1'
            calcchdata += '1'

        else:
            multichdata += '0'
            calcchdata += '0'

    exp = exp_current + 'sm' + str(ssz[i]) + '_zs' + str(zsz[i]) + '_l' + str(l_rec[i]) + '_' + loss_type[i] + '/'
    input_channels = sum([1 for x in calcchdata if x == '1']) * 2

    print(i, exp, input_channels)
    print(multichdata, exp_current[:-1])
    print('3D_' + exp)
    print('\n')

    # # # Prepare arguments
    args = ArgumentsTrainInferenceRegistration(n_features=[zsz[i]],
                                               epochs=N_epochs,
                                               decay_epoch=1,
                                               lr=0.001,
                                               gpu_ids=0,
                                               crop_height=128, 
                                               crop_width=128, 
                                               crop_depth=128 , 
                                               lamda_t2w=l_t2w[i],  # t2w
                                               lamda_lab=l_lab[i],  # lab - DICE loss
                                               lamda_kld=l_kld[i],  # kld
                                               lamda_ddf=l_ddf[i],  # ddf
                                               lamda_rec=l_rec[i],  # how rec weights against kld
                                               smooth=ssz[i],
                                               loss_type=loss_type[i], 
                                               validation_steps=1000,
                                               training=True,  # True for training, False for inference
                                               multichdata=multichdata,
                                               root_dir_dHCP='./data/preprocessing', 
                                               train_csv='train-labels-moving.csv', # moving images train
                                               valid_csv='val-labels-moving.csv', # moving images validation
                                               fixed_csv='train-labels-fixed.csv', # fixed images train
                                               fixed_csv_val='val-labels-fixed.csv', # fixed images validation
                                               results_dir='./results-' + exp,
                                               checkpoint_dir='./checkpoint-' + exp,
                                               exp_name=exp_current[:-1],
                                               reg_net='baseline3D',
                                               input_nc=input_channels,
                                               output_nc=3,
                                               is_halfway=True, 
                                               use_labels=False)

    args.gpu_ids = [0]

    if args.training:
        print("Training")
        model = md.BaselineImageRegistration(args)

        # Run train
        ###################
        losses_train = model.train(args)

        # Plot losses
        ###################
        plot_losses_train(args, losses_train, 'fig_losses_train_E')

    
    if args.training is False:
        print("To test the model on a pair of images use register_pair.py")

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
# dataloaders.py
#
##############################################################################

from __future__ import print_function, division
import os
import torch
import torchio
from torchvision.transforms import Compose
import numpy as np
import pandas as pd


def remove_nans(x):
    x[torch.isnan(x)] = 0
    return x


class ImageRegistrationDataLoaderTorchio():
    """
    T2w data loader for image registration using TorchIO
    """

    def __init__(self, csv_file, root_dir, output_size, multichdata='10',
                 is_augment=False, shuffle=False, is_cgmfix=False):
        """
        Constructor
        :param csv_file: Path to the csv file with GA, AS, gender, filename
        :param root_dir: Path to data
        :param output_size: tuple (w,h,d)
        :param multichdata: string xx (0|1 t2w, 0|1 lab) e.g. 11 returns t2w and lab
        :param is_augment: True | False
        :param shuffle: if True reshuffles indices for every get item
        """
        self.data_file = pd.read_csv(csv_file)
        self.csv_file = csv_file
        self.input_folder = root_dir
        self.output_size = output_size
        self.shuffle = shuffle
        self.multichdata = multichdata
        self.indices = np.arange(len(self.data_file))   # indices of the data [0 ... N-1]
        self.is_augment = is_augment
        self.is_cgmfix = is_cgmfix

        self.subjects_list = self.get_subjects()
        self.transform = self.get_transform()

        self.subjects_dataset = torchio.SubjectsDataset(subjects=self.subjects_list,
                                                        transform=self.transform)


    def make_patches_dataloader(self, num_workers=4, queue_length=150, samples_per_volume=1, batch_size=1):
        queue_length = queue_length
        samples_per_volume = samples_per_volume

        sampler = torchio.data.UniformSampler(self.output_size)

        patches_queue = torchio.Queue(
            self.subjects_dataset,
            queue_length,
            samples_per_volume,
            sampler,
            num_workers=num_workers,
            shuffle_subjects=self.shuffle,
            shuffle_patches=False,
        )

        return patches_queue  # DataLoader(patches_queue, batch_size=batch_size)


    def get_transform(self):
        preprocessing = self.get_preprocessing()
        augmentation = self.get_augmentation()

        # Put them all together
        if self.is_augment:
            return Compose(preprocessing + augmentation)
        else:
            return Compose(preprocessing)


    def get_augmentation(self):
        to_motion = torchio.transforms.RandomMotion(degrees=2.0,
                                                    translation=2.0,  # 3.0
                                                    num_transforms=1,
                                                    p=0.75)
        to_spike = torchio.transforms.RandomSpike(num_spikes=1,
                                                  intensity=0.2,
                                                  p=0.75)

        # Choose to do motion, spike or both [NO AFFINE]
        aug_img = [torchio.transforms.OneOf([to_motion,
                                             to_spike,
                                             torchio.transforms.Compose([to_motion, to_spike])])]

        return aug_img


    def get_preprocessing(self):
        # Remove NaNs
        nans_remove = torchio.transforms.Lambda(remove_nans)
        # Canonical reorientation and resampling
        to_ras = torchio.transforms.ToCanonical()
        # Resampling to isotropic resolution - skip this if data already in that resolution
        to_iso = torchio.transforms.Resample((1, 1, 1)) 
        # Z-Normalisation
        to_znorm = torchio.transforms.ZNormalization(exclude=['lab'])
        # Rescaling
        to_rescl = torchio.transforms.RescaleIntensity(out_min_max=(0.0, 1.0),
                                                       exclude=['lab'])
        # Crop or pad
        to_crop_pad = torchio.transforms.CropOrPad(target_shape=self.output_size,
                                                   padding_mode=0) #'minimum')

        return [nans_remove, to_ras, to_iso, to_znorm, to_rescl, to_crop_pad]


    def get_subjects(self):
        subjects = []

        for item in self.indices:
            # Get values from CSV
            t2w_val = self.data_file.iloc[item, 0]
            lab_val = self.data_file.iloc[item, 1]
            lab_vent_val = self.data_file.iloc[item, 2]
            ga_baby = float(self.data_file.iloc[item, 3])

            # Ensure values are strings
            if not isinstance(t2w_val, str) or not isinstance(lab_val, str) or not isinstance(lab_vent_val, str):
                print(f"Row {item} has non-string values: t2w={t2w_val}, lab={lab_val}, lab_vent={lab_vent_val}")
                continue

            t2w_name = os.path.join(self.input_folder, t2w_val)
            lab_name = os.path.join(self.input_folder, lab_val)
            lab_vent_name = os.path.join(self.input_folder, lab_vent_val)

            # Skip subject if file does not exist
            if self.multichdata[0] == '1' and not os.path.exists(t2w_name):
                print('t2w not exist')
                # print name of the file that does not exist
                print(t2w_name, t2w_val)

                continue
            if self.multichdata[1] == '1' and not os.path.exists(lab_name):
                print('lab not exist')
                # print name of the file that does not exist
                print(lab_name, lab_val)
                continue
            if self.multichdata[1] == '1' and not os.path.exists(lab_vent_name):
                print('lab vent not exist')
                continue

            if self.is_cgmfix:
                subj_name = t2w_val.split('.nii')[0]
            else:
                subj_name = t2w_val.split('_T2w')[0]

            # Check and load data
            subject_dict = {'ga': ga_baby, 'name': subj_name}

            if self.multichdata[0] == '1' and os.path.exists(t2w_name):
                subject_dict['t2w'] = torchio.ScalarImage(t2w_name)
            if self.multichdata[1] == '1' and os.path.exists(lab_name):
                subject_dict['lab'] = torchio.LabelMap(lab_name)
            if self.multichdata[1] == '1' and os.path.exists(lab_vent_name):
                subject_dict['lab_vent'] = torchio.LabelMap(lab_vent_name)

            subject = torchio.Subject(subject_dict)
            subjects.append(subject)

        return subjects

import os
import torch
import torchio


def store_images_as_nii(subject, visualization_parameters, path, name):
    """
    store parameter maps as nifti images
    Args:
        subject: Subject
        visualization_parameters: visualization parameters
        path: str of where to store parameter maps
        name: str of parameter map name

    """

    target_folder = path + '/parameter_maps/'
    os.makedirs(target_folder, exist_ok=True)
    images_dict = subject.get_images_dict()
    if 'signal_mask' in images_dict.keys():
        signal_mask = subject.get('signal_mask')
        for key in images_dict.keys():
            image = torch.mul(signal_mask.data, subject.get(key).data)
            image_to_save = torchio.Image(tensor=image)
            image_to_save.save(target_folder + name + '_' + key + ".nii.gz")
    else:
        for key in images_dict.keys():
            if 'TRoverT1' in key:
                try:
                    TRoverT1_map = subject.get(key).data
                    T1map = torch.divide(torch.tensor(visualization_parameters['TR']), TRoverT1_map)
                    newkey = key.replace('TRoverT1', 'T1')
                    subject.add_image(torchio.Image(tensor=T1map), newkey)
                    subject.get('prediction_T1').save(target_folder + name + '_' + newkey + ".nii.gz")
                except:
                    subject.get(key).save(target_folder + name + '_' + key + ".nii.gz")

            else:
                subject.get(key).save(target_folder + name + '_' + key + ".nii.gz")


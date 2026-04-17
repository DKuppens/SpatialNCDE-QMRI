import torch

def flatten_data_structure(data):
    """
    flattens data structure
    Args:
        data: dict of data organized per type, application, study and per patient

    Returns:
        data_over_studies: list of dicts containing signals and corresponding bvalues

    """
    train_set = []
    validation_set = []
    test_set = []
    for type, data_per_type in data.items():
        for application, data_per_application in data_per_type.items():
            for study, data_per_study in data_per_application.items():
                if application == 'train':
                    train_set += data_per_study
                if application == 'validation':
                    validation_set += data_per_study
                if application == 'test':
                    test_set += data_per_study
    return train_set, validation_set, test_set


def multiple_lists_to_list_of_dicts(list_a, name_list_a, list_b, name_list_b, list_c=None, name_list_c=None):
    """
    combine multiple lists to a list of dicts
    Args:
        list_a: list a
        name_list_a: key name in dict
        list_b: list b
        name_list_b: key name in dict

    Returns:
        new_list: list of dicts

    """
    new_list = []
    if list_c is None:
        for idx, (el_a, el_b) in enumerate(zip(list_a, list_b)):
            new_dict = {name_list_a: el_a, name_list_b: el_b}
            new_list.append(new_dict)
    else:
        for idx, (el_a, el_b, el_c) in enumerate(zip(list_a, list_b, list_c)):
            new_dict = {name_list_a: el_a, name_list_b: el_b, name_list_c: el_c}
            new_list.append(new_dict)
    return new_list


def flatten_patch(tensor):
    if len(tensor.shape) == 6:
        tensor_reordered = torch.permute(tensor, [3, 4, 5, 0, 1, 2])
    elif len(tensor.shape) == 5:
        tensor_reordered = torch.permute(tensor, [2, 3, 4, 0, 1])

    tensor_flattened = torch.flatten(tensor_reordered, start_dim=0, end_dim=3)
    return tensor_flattened


def unflatten_patch(flattened_tensor, desired_shape):
    flattened_tensor_reshaped = torch.reshape(flattened_tensor, desired_shape)
    flattened_tensor_reshaped_reordered = torch.permute(flattened_tensor_reshaped, [3, 4, 0, 1, 2])
    return flattened_tensor_reshaped_reordered

import torch

def pad_img(signals, min_patch_size=4, excl_dim=2):

    padding = [0, 0]

    # Determine how much padding is needed in each dimension
    for dim, size in enumerate(signals.shape[2:]):
        # The slice dimension does not need to be padded
        if dim == excl_dim:
            padding.append(0)
            continue
        # Determine how much padding is using modulo of image dimensions and minimal patch size
        req_padding = min_patch_size - (size % min_patch_size)
        # If dimensions match up no padding is needed
        if req_padding == min_patch_size:
            req_padding = 0
        padding.append(req_padding)

    # Get dimensions of padded tensors
    new_dims = [padding + size for padding, size in zip(padding, signals.shape)]

    # Create padded tensors for mask and signals
    padded_signals = torch.zeros(new_dims)
    padded_signals[..., :signals.shape[2], :signals.shape[3], :signals.shape[4]] = signals
    padded_signal_list = []

    # In 2D case we need a list over the slice dimensions to loop over.
    if excl_dim is not None:
        for i in range(padded_signals.shape[excl_dim+2]):
            if excl_dim == 0:
                x_coords = (i, i+1)
                y_coords = (0, signals.shape[3])
                z_coords = (0, signals.shape[4])
                padded_signal_list.append((padded_signals[..., i:i+1, :, :], (x_coords, y_coords, z_coords)))
            elif excl_dim == 1:
                x_coords = (0, signals.shape[2])
                y_coords = (i, i + 1)
                z_coords = (0, signals.shape[4])
                padded_signal_list.append((padded_signals[..., :, i:i+1, :], (x_coords, y_coords, z_coords)))
            elif excl_dim == 2:
                x_coords = (0, signals.shape[2])
                y_coords = (0, signals.shape[3])
                z_coords = (i, i + 1)
                padded_signal_list.append((padded_signals[..., :, :, i:i+1], (x_coords, y_coords, z_coords)))
    else:
        x_coords = (0, signals.shape[2])
        y_coords = (0, signals.shape[3])
        z_coords = (0, signals.shape[4])
        padded_signal_list.append((padded_signals.unsqueeze(1), (x_coords, y_coords, z_coords)))

    return padded_signal_list

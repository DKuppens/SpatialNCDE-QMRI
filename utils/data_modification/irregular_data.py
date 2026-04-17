import torch


def prepare_multi_channel_patch(xvals, signals, max_xvals):
    batch: list = []
    batch_bval_masks: list = []

    for xval, signal in zip(xvals, signals):
        xval: torch.Tensor = torch.unique(xval)
        # Only take unpadded signal
        signal = signal[:xval.shape[0]]
        bval_mask: torch.Tensor = torch.ones_like(signal)

        # Shape xvals to signal tensor shape
        xval = xval[:, None, None, None].expand(-1, *signal.shape[1:])

        # Cumulative measures
        n_measures = [i + 1 for i in range(xval.shape[0])]
        n_measures = torch.Tensor(n_measures)[:, None, None, None].expand(-1, *signal.shape[1:])

        # Combine the channels
        multi_channel_data = torch.stack((xval, signal, n_measures))[None, ...]
        # How much to expand the dimensions
        n_ext = max_xvals - multi_channel_data.shape[2]
        # Repeat data for last b value
        ext = [multi_channel_data[:, :, -1, ...].unsqueeze(2) for _ in range(n_ext)]
        mask_ext = [torch.zeros_like(bval_mask[0, :, :, :]).unsqueeze(0) for _ in range(n_ext)]
        if ext:
            multi_channel_data = torch.concat([multi_channel_data] + ext, dim=2)  # Extend data
        if bval_mask.shape[0] < max_xvals:
            bval_mask = torch.concat([bval_mask] + mask_ext, dim=0)
        batch.append(multi_channel_data.float())
        batch_bval_masks.append(bval_mask[None, ...])

    new_batch = torch.movedim(torch.concat(batch, dim=0), 1, 2)
    batch_bval_masks = torch.concat(batch_bval_masks, dim=0)

    return new_batch, batch_bval_masks

def prepare_multi_channel_observations(batch_times_channels: list):
    """
    Args:
        batch_times_channels: input is composed of: [[times], [channels]] ith times[i] and measures[i] lists of the
        respective sampling time and measurement of batch element i. First get all the times that the batch element
        was sampled at, across all channels.

    Returns:
        stacked tensor (time, observation, mask) together into a tensor of shape (length, channels).
    """

    times_per_channel = batch_times_channels[0]
    channels = batch_times_channels[1]
    times_over_channels = torch.unique(torch.cat(times_per_channel))
    times_over_channels, indices = times_over_channels.sort()
    filled_channels = []
    observational_masks = []
    # Now add NaNs to each channel where the other channel was sampled.
    for channel, time_per_channel in zip(channels, times_per_channel):
        channel_filled = torch.full_like(times_over_channels, float('nan'))
        for idx, timepoint in enumerate(times_over_channels):
            if timepoint in time_per_channel:
                if channel[time_per_channel == timepoint].shape[0] > 1:
                    truncated_seq_length = channel_filled[idx:].shape[0]
                    total_seq_length = channel[time_per_channel == timepoint].shape[0]
                    channel_filled[idx:] = channel[time_per_channel == timepoint][total_seq_length - truncated_seq_length:]
                    break
                else:
                    channel_filled[idx] = channel[time_per_channel == timepoint]
        filled_channels.append(channel_filled)

    # Add observational masks
    for filled_channel in filled_channels:
        observational_mask = (~torch.isnan(filled_channel)).cumsum(dim=0)
        observational_masks.append(observational_mask)

    # Stack (time, observation, mask) together into a tensor of shape (length, channels).
    list_to_be_stacked = [times_over_channels]
    for channel in filled_channels:
        list_to_be_stacked.append(channel)
    for mask in observational_masks:
        list_to_be_stacked.append(mask)
    return torch.stack(list_to_be_stacked).T


def fill_forward(batch_elements: list):
    filled_batch_elements = []
    max_length = max([el.size(0) for el in batch_elements])
    for batch_element in batch_elements:
        try:
            filled_batch_elements.append(torch.cat([batch_element, batch_element[-1].unsqueeze(0).expand(
                max_length - batch_element.size(0), batch_element.size(1))]))
        except IndexError:
            filled_batch_elements.append(torch.cat([batch_element, batch_element[-1].unsqueeze(0).expand(
                max_length - batch_element.size(0))]))
    return filled_batch_elements

def batch_elements(batch_elements: list):
    batch = torch.stack(batch_elements)
    return batch


def patch_elements(batch_elements: list, nb_xvals: int, batch_size: int,
                   patch_size: int = 3, excl_dim: int = None):
    batch_shape = [batch_size, patch_size, patch_size, patch_size, nb_xvals, 3]
    if excl_dim is not None:
        batch_shape[1 + excl_dim] = 1
    batch = torch.reshape(torch.stack(batch_elements), batch_shape)
    batch = torch.permute(batch, [0, 4, 5, 1, 2, 3])
    return batch


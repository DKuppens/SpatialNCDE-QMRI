import torch

from typing import Union


def pad_img_whole(
        img: torch.Tensor,
        min_patch_size: int,
        padding: int,
        excl_dim: Union[int, None]
) -> tuple[torch.Tensor, list]:

    if min_patch_size == 1:
        return img, [0, 0, 0]

    padded_img: torch.Tensor = img

    req_paddings: list = []
    for i, dim in enumerate(img.shape[2:]):
        # If the image is not divisible by the minimum patch size, pad it
        if i == excl_dim:
            req_paddings.append(0)
            continue
        # Image dimensions will be dim + 2 * padding, determine remainder when dividing this by patch size
        # Then determine the required padding by subtracting this from the minimal patch size
        excess: int = ((dim + (2 * padding)) % min_patch_size)
        req_padding: int = min_patch_size - excess if excess > 0 else 0
        req_paddings.append(req_padding)
        selection_dim: int = i + 2
        padded_img: torch.Tensor = pad_dim(padded_img, selection_dim, padding, uneven=req_padding)

    # Return the required padding, so it can be taken into account in the main prediction loop
    return padded_img, req_paddings


def pad_dim(
        img: torch.Tensor,
        dim: int,
        padding: int,
        uneven: int = 0
) -> torch.Tensor:

    """

    :param img: Image to pad
    :param dim: Dimension along which to pad the input image
    :param padding: How much the image will already be padded
    :param uneven: Parameter to account for possible need for uneven padding
    :return: Padded image
    """

    concat_tensors: list = []

    # Determine which indices need to be mirrored
    # Uneven ensures we can pad whole images properly
    if padding != 0:
        left_idxs: torch.Tensor = torch.tensor([i for i in range(padding)])
        # Select and mirror the required indices
        left_mirroring: torch.Tensor = torch.index_select(img, dim, index=left_idxs).flip(dims=(dim, ))
        concat_tensors.append(left_mirroring)

    concat_tensors.append(img)

    if padding + uneven != 0:
        # Repeat, but as the indices count down it is not necessary to flip to mirror
        right_idxs: torch.Tensor = torch.tensor([img.shape[dim] - 1 - i for i in range(padding + uneven)])
        right_mirroring: torch.Tensor = torch.index_select(img, dim, index=right_idxs)
        concat_tensors.append(right_mirroring)
    # Concatenate the image with the mirrored paddings to get the padded image
    img: torch.Tensor = torch.concat(concat_tensors, dim=dim)

    return img


def pad_img(
        img: torch.Tensor,
        padding: Union[int, tuple],
        excl_dim: Union[int, None] = None,
) -> torch.Tensor:

    """

    Takes a tensor representing a scan sequence and pads it so that each pixel in the original
    image have an equal number of comparison. The padding is done by mirroring the image.

    :param img: Input image -> shape: (channels, n_bvals, W, H, D)
    :param padding: How much the image needs to be added
    :param excl_dim: The dimensions to exclude from the padding, if none will exlcude no dimension
    :return: Padded image -> shape: (channels, n_bvals, W + 2 * patch_size, H + 2 * patch_size, D + 2 * patch_size)
    """

    slice_img: torch.Tensor = img
    for i in range(3):
        if excl_dim == i:
            continue
        # Determines if the padding is equal for all dimensions or not
        padding: int = padding if type(padding) is int else padding[i]
        slice_img: torch.Tensor = pad_dim(slice_img, dim=i+2, padding=padding)

    return slice_img

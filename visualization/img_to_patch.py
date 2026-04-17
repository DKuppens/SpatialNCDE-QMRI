import math
import torch

def determine_padding(index, step_count, padding):

    if padding == 0:
        left_padding = 0
        right_padding = 0
    elif padding < index < (step_count - padding - 1):
        left_padding = padding
        right_padding = padding
    elif index < padding and index < (step_count - padding - 1):
        left_padding = 0
        right_padding = padding
    elif index > padding and index > (step_count - padding - 1):
        left_padding = padding
        right_padding = 0
    else:
        left_padding = 0
        right_padding = 0

    return left_padding, right_padding


def img_to_patches(img, patch_size=16, excl_dim=2, padding=0):

    """
    Converts an image into 3D patches of specified size

    :param img: Input image
    :param patch_size: Size of patch
    :return: list of tuples: (patch, (starting_coord, ending_coord), ...)
    """

    # TODO: Check if this errors for non ViT model
    _, _,  x, y, z = img.shape

    # Determine how steps there are in each dimension given the patch size
    x_steps = x if excl_dim == 0 else math.floor(x/patch_size)
    y_steps = y if excl_dim == 1 else math.floor(y/patch_size)
    z_steps = z if excl_dim == 2 else math.floor(z/patch_size)

    # Set the patch size for the slice dimensions to 1
    x_patch_size = 1 if excl_dim == 0 else patch_size
    y_patch_size = 1 if excl_dim == 1 else patch_size
    z_patch_size = 1 if excl_dim == 2 else patch_size

    img_patches = []

    # Loop over all steps
    for i in range(x_steps):
        for j in range(y_steps):
            for k in range(z_steps):
                # Get the specified patch

                x_left_padding, x_right_padding = determine_padding(i, x_steps, padding)
                y_left_padding, y_right_padding = determine_padding(j, y_steps, padding)
                z_left_padding, z_right_padding = determine_padding(k, z_steps, padding)
                patch = img[
                        ...,
                        i*x_patch_size - x_left_padding:i*x_patch_size + x_patch_size + x_right_padding,
                        j*y_patch_size - y_left_padding:j*y_patch_size + y_patch_size + y_right_padding,
                        k*z_patch_size - z_left_padding:k*z_patch_size + z_patch_size + z_right_padding
                ]
                # Store the coordinates of the specified patch
                x_coords = (i*x_patch_size, i*x_patch_size + x_patch_size)
                y_coords = (j*y_patch_size, j*y_patch_size + y_patch_size)
                z_coords = (k*z_patch_size, k*z_patch_size + z_patch_size)

                x_padding = (x_left_padding, x_right_padding)
                y_padding = (y_left_padding, y_right_padding)
                z_padding = (z_left_padding, z_right_padding)

                img_patches.append((patch, (x_coords, y_coords, z_coords), (x_padding, y_padding, z_padding)))

    # Account for the cases where the image resolution is not nicely dividable by the patch size
    if x % patch_size and excl_dim != 0:
        for j in range(y_steps):
            for k in range(z_steps):
                y_left_padding, y_right_padding = determine_padding(j, y_steps, padding)
                z_left_padding, z_right_padding = determine_padding(k, z_steps, padding)

                patch = img[
                        ...,
                        -patch_size:,
                        j*y_patch_size - y_left_padding:j*y_patch_size+y_patch_size + y_right_padding,
                        k*z_patch_size - z_left_padding:k*z_patch_size+z_patch_size + z_right_padding
                ]
                x_coords = (x-patch_size, x)
                y_coords = (j * y_patch_size, j * y_patch_size + y_patch_size)
                z_coords = (k * z_patch_size, k * z_patch_size + z_patch_size)

                x_padding = (0, 0)
                y_padding = (y_left_padding, y_right_padding)
                z_padding = (z_left_padding, z_right_padding)

                img_patches.append((patch, (x_coords, y_coords, z_coords), (x_padding, y_padding, z_padding)))
    if y % patch_size and excl_dim != 1:
        for i in range(x_steps):
            for k in range(z_steps):
                x_left_padding, x_right_padding = determine_padding(i, x_steps, padding)
                z_left_padding, z_right_padding = determine_padding(k, z_steps, padding)

                patch = img[
                        ...,
                        i*x_patch_size - x_left_padding:i*x_patch_size+x_patch_size + x_right_padding,
                        -patch_size:,
                        k*z_patch_size - z_left_padding:k*z_patch_size+z_patch_size + z_right_padding
                ]

                x_coords = (i * x_patch_size, i * x_patch_size + x_patch_size)
                y_coords = (y - patch_size, y)
                z_coords = (k * z_patch_size, k * z_patch_size + z_patch_size)

                x_padding = (x_left_padding, x_right_padding)
                y_padding = (0, 0)
                z_padding = (z_left_padding, z_right_padding)

                img_patches.append((patch, (x_coords, y_coords, z_coords), (x_padding, y_padding, z_padding)))
    if z % patch_size and excl_dim != 2:
        for i in range(x_steps):
            for j in range(y_steps):
                x_left_padding, x_right_padding = determine_padding(i, x_steps, padding)
                y_left_padding, y_right_padding = determine_padding(j, y_steps, padding)

                patch = img[
                        ...,
                        i*x_patch_size - x_left_padding:i*x_patch_size+x_patch_size + x_right_padding,
                        j*y_patch_size - y_left_padding:j*y_patch_size+y_patch_size + y_right_padding,
                        -patch_size:
                ]

                x_coords = (i * x_patch_size, i * x_patch_size + x_patch_size)
                y_coords = (j * y_patch_size, j * y_patch_size + y_patch_size)
                z_coords = (z - patch_size, z)

                x_padding = (x_left_padding, x_right_padding)
                y_padding = (y_left_padding, y_right_padding)
                z_padding = (0, 0)

                img_patches.append((patch, (x_coords, y_coords, z_coords), (x_padding, y_padding, z_padding)))

    return img_patches


if __name__ == '__main__':

    img = torch.ones((10, 176, 176, 15))
    tmp = torch.zeros_like(img)

    patches_list = img_to_patches(img)

    for patch, coords in patches_list:
        (xmin, xmax), (ymin, ymax), (zmin, zmax) = coords

        tmp[:, xmin:xmax, ymin:ymax, zmin:zmax] = patch

    print((tmp-img).sum())

    print(len(patches_list))
    for i in range(0, len(patches_list), 16):
        print(i, i+16)
        tmp = patches_list[i:i+16]
        if i+16 > len(patches_list):
            print(len(tmp))
import numpy as np
import torch
import torchio
from torchio.transforms import Transform
import cv2


class StrictSignalMask(Transform):

    def __init__(self,
                 bval_threshold=180,
                 bval_erosion_kernel=(3, 3),
                 slice_opening_kernel=(5, 5),
                 slice_closing_kernel=(9, 9),
                 slice_threshold=80,
                 total_threshold=140,
                 total_erosion_kernel=(15, 15),
                 combine_mask=True,
                 **kwargs):
        super().__init__(**kwargs)

        self.bval_threshold = bval_threshold
        self.bval_erosion_kernel = (bval_erosion_kernel, bval_erosion_kernel)

        self.slice_opening_kernel = (slice_opening_kernel, slice_opening_kernel)
        self.slice_closing_kernel = (slice_closing_kernel, slice_closing_kernel)
        self.slice_threshold = slice_threshold

        self.total_threshold = total_threshold
        self.total_erosion_kernel = (total_erosion_kernel, total_erosion_kernel)

        self.combine_mask = combine_mask


    def apply_transform(self, subject):

        images_dict = subject.get_images_dict()
        signals = images_dict['signals'].numpy()
        signal_mask = self.signal_mask(signals,
                                       bval_threshold=self.bval_threshold,
                                       bval_erosion_kernel=self.bval_erosion_kernel,
                                       slice_opening_kernel=self.slice_opening_kernel,
                                       slice_closing_kernel=self.slice_closing_kernel,
                                       slice_threshold=self.slice_threshold,
                                       total_threshold=self.total_threshold,
                                       total_erosion_kernel=self.total_erosion_kernel)
        subject.add_image(torchio.Image(tensor=torch.Tensor(np.expand_dims(signal_mask, 0))), "signal_mask")

        if self.combine_mask:
            valid_mask = subject.get_images_dict().get('valid_mask', torch.ones(signal_mask.shape)).numpy().squeeze()
            valid_mask_combination = np.logical_and(valid_mask, signal_mask)

            subject.add_image(torchio.Image(tensor=torch.Tensor(np.expand_dims(valid_mask_combination, 0))), "valid_mask")

        return subject

    @staticmethod
    def signal_mask(signals,
                    bval_threshold=180,
                    bval_erosion_kernel=(3, 3),
                    slice_opening_kernel=(5, 5),
                    slice_closing_kernel=(9, 9),
                    slice_threshold=80,
                    total_threshold=140,
                    total_erosion_kernel=(15, 15)):

        blobs = []

        # Check for shape in each slice
        for slice_idx in range(signals.shape[-1]):

            bvals_eroded = []

            # Average mask per slice over bvals
            for bval in range(signals.shape[0]):
                # Extract a single slice
                single_slice = signals[bval, ..., slice_idx]

                # Normalize the image to [0, 255]
                single_slice_norm = single_slice / single_slice.max() * 255

                # Apply first thresholding step, inter slice
                _, single_slice_mask = cv2.threshold(single_slice_norm, bval_threshold,
                                                     255, cv2.THRESH_BINARY_INV)

                # Erode the obtained mask to remoce some noise
                single_slice_eroded = cv2.erode(single_slice_mask, bval_erosion_kernel)

                bvals_eroded.append(single_slice_eroded)

            # Get average mask of slice over bvalues
            bvals_eroded = np.array(bvals_eroded)
            bvals_eroded_mean = bvals_eroded.mean(axis=0)

            # Apply some more outlier removal through morphology operations
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, slice_opening_kernel)
            blob = cv2.morphologyEx(bvals_eroded_mean, cv2.MORPH_OPEN, kernel)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, slice_closing_kernel)
            blob = cv2.morphologyEx(blob, cv2.MORPH_CLOSE, kernel)
            # Threshold the obtained average mask to get a single mask for the slice
            _, thresholded_blob = cv2.threshold(blob, slice_threshold, 255, cv2.THRESH_BINARY)

            blobs.append(thresholded_blob)

        # Compute mean of the masks over the slices
        blobs_mean = np.array(blobs).mean(axis=0)
        # Threshold the average mask and erode it to remove outliers
        _, mask = cv2.threshold(blobs_mean, total_threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.erode(mask, total_erosion_kernel)

        # Repeat the mask for each slice.
        mask = np.transpose(np.array([mask for _ in range(signals.shape[-1])]), (1, 2, 0))

        return mask
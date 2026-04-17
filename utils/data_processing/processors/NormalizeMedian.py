import numpy as np
import torch
import torchio
from torchio.transforms import Transform


class NormalizeMedian(Transform):

    def __init__(self, xval_threshold, **kwargs):
        self.xval_threshold = xval_threshold
        super().__init__(**kwargs)

    def apply_transform(self, subject):

        images_dict = subject.get_images_dict()
        signals = images_dict["signals"].numpy()

        xvals = np.squeeze(images_dict["xvals"].numpy())

        signals = self.normalize_median(signals, xvals, self.xval_threshold)

        subject.add_image(torchio.Image(tensor=torch.Tensor(signals)), "signals")

        return subject

    @staticmethod
    def normalize_median(signals, xvals, xval_threshold):
        if len(xvals.shape) == 3:
            xvals = xvals[:, 0, 0].squeeze()
        if len(xvals.shape) == 4:
            xvals = xvals[:, 0, 0, 0].squeeze()

        mean_S0 = np.nanmean(signals[xvals <= xval_threshold, ...], axis=0)
        median_S0 = np.nanmedian(mean_S0[mean_S0 > 0])

        normalized_signals = signals / median_S0
        normalized_signals[np.isnan(normalized_signals)] = 0

        return normalized_signals

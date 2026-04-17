import numpy as np
import torch
import torchio
from torchio.transforms import Transform


class NormalizeSignals(Transform):

    def __init__(self, xval_threshold, **kwargs):
        self.xval_threshold = xval_threshold
        super().__init__(**kwargs)

    def apply_transform(self, subject):
        """
        normalize signals Image of subject
        Args:
            subject: Subject

        Returns:
            subject: Subject
        """
        images_dict = subject.get_images_dict()
        signals = images_dict['signals'].numpy()
        xvals = np.squeeze(images_dict['xvals'].numpy())
        signals, zero_mask = self.normalize_signals(signals, xvals, self.xval_threshold)
        subject.add_image(torchio.Image(tensor=torch.Tensor(signals)), 'signals')
        subject.add_image(torchio.Image(tensor=torch.Tensor(zero_mask).unsqueeze(0)), "zero_mask")

        if "noiseless_signals" in images_dict.keys():
            noiseless_signals = images_dict["noiseless_signals"].numpy()
            noiseless_signals, _ = self.normalize_signals(noiseless_signals, xvals, self.xval_threshold)
            subject.add_image(torchio.Image(tensor=torch.Tensor(noiseless_signals)), "noiseless_signals")

        return subject

    @staticmethod
    def normalize_signals(signals, xvals, xval_threshold):
        """
         normalize signals
         Args:
             signals: signals array to normalize
             xvals: xval array
             xval_threshold: threshold below which bvals are considered b0

         Returns:
             normalized_signals: normalized signals array

         """
        if len(xvals.shape) == 3:
            xvals = xvals[:, 0, 0].squeeze()
        if len(xvals.shape) == 4:
            xvals = xvals[:, 0, 0, 0].squeeze()

        # get average b0 signals and set signals with S0 of 0 to nan
        mean_S0 = np.nanmean(signals[xvals <= xval_threshold, :, :, :], axis=0)
        signals[:, mean_S0 == 0] = np.nan

        # normalize signals to S0 intensity
        normalized_signals = signals / mean_S0

        zero_mask = np.ones_like(mean_S0)
        zero_mask[mean_S0 == 0] = 0

        normalized_signals[np.isnan(normalized_signals)]
        normalized_signals[np.isnan(normalized_signals)] = 0

        return normalized_signals, zero_mask



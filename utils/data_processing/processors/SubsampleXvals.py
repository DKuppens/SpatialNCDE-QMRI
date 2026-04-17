import torch
import numpy as np
import torchio as tio
from torchio.transforms import Transform


class SubsampleXvals(Transform):

    def __init__(self, xvals, **kwargs):
        self.xvals = np.array(xvals)# * 0.01
        super().__init__(**kwargs)

    def apply_transform(self, subject):
        """

        Subsamples the xvalues of the acquisition

        Args:
            subject:

        Returns:

        """

        images_dict = subject.get_images_dict()
        signals = images_dict["signals"].numpy()
        xvals = np.squeeze(images_dict["xvals"].numpy())
        subset_xvals = self.xvals

        xvals, signals = self.subsample_xvals(signals, xvals, subset_xvals)

        subject.add_image(tio.Image(tensor=torch.Tensor(signals)), "signals")
        subject.add_image(tio.Image(tensor=torch.Tensor(np.reshape(xvals, (xvals.shape[0], 1, 1, 1)))), "xvals")

        return subject


    @staticmethod
    def subsample_xvals(signals, xvals, subset_xvals):

        subset_idxs = np.where(np.in1d(xvals, subset_xvals))

        # print(f"{signals.shape=}")
        # print(f"{xvals.shape=}")

        xvals = xvals[subset_idxs]

        signals = signals[subset_idxs, ...].squeeze()

        # print(f"{xvals.shape=}")
        # print(f"{xvals=}")
        # print(f"{signals.shape=}")
        # exit(1)

        return xvals, signals


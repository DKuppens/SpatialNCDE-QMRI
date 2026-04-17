import numpy as np
import torch
import torchio
from torchio import Subject
from torchio.transforms import Transform

from qmri.forward_model.ivim import ivim_parameters_to_signal

class MedianSignalCuration(Transform):

    def __init__(self, qmri_application, parameter_ranges, xval_norm=0.01, excl_norm=0.25, bound=0.8, **kwargs):

        self.qmri_application = qmri_application
        self.parameter_ranges = parameter_ranges
        self.xval_norm = xval_norm
        self.excl_norm = excl_norm
        self.bound = bound
        super().__init__(**kwargs)

    def apply_transform(self, subject: Subject) -> Subject:

        images_dict = subject.get_images_dict()

        if self.qmri_application.lower() == 'ivim':
            signals = images_dict['signals'].numpy()

            xvals = images_dict["xvals"].data

            # Combine the two masks
            try:
                weak_mask = images_dict["valid_mask"].numpy()
            except KeyError:
                weak_mask = None

            valid_mask = self.median_ivim_selection(
                signals,
                xvals,
                self.parameter_ranges,
                weak_mask=weak_mask,
                xval_norm=self.xval_norm,
                bound=self.bound,
                excl_norm=self.excl_norm
            )

            subject.add_image(torchio.Image(tensor=torch.Tensor(np.expand_dims(valid_mask, 0))), "valid_mask")
            return subject
        else:
            raise NotImplementedError


    @staticmethod
    def median_ivim_selection(signal, xvals, parameter_ranges, weak_mask=None, xval_norm=0.01, excl_norm=0.25, bound=0.8):

        # The D parameters that minimize and maximize the curve respectively
        D_min, D_max = parameter_ranges["D"][1], parameter_ranges["D"][0]
        Dp_min, Dp_max = parameter_ranges["Dp"][1], parameter_ranges["Dp"][0]
        f_min, f_max = parameter_ranges["f"][1], parameter_ranges["f"][0]
        S0_min, S0_max = parameter_ranges["S0"][0], parameter_ranges["S0"][1]

        # We want to lower the upper bound with a certain fraction
        min_bound = bound
        # We want to raise the lower bound with a fraction
        max_bound = 1 + (1 - bound)

        # Get the upper bound of the curve
        max_signal = ivim_parameters_to_signal(
            torch.Tensor([D_max])*max_bound,
            torch.Tensor([Dp_max])*max_bound,
            torch.Tensor([f_max])*max_bound,
            torch.Tensor([S0_max]),
            xvals.squeeze() / xval_norm
        ).numpy()[:, None, None, None]# * max_bound

        # Get the lower bound of the curve
        min_signal = ivim_parameters_to_signal(
            torch.Tensor([D_min])*min_bound,
            torch.Tensor([Dp_min])*min_bound,
            torch.Tensor([f_min])*min_bound,
            torch.Tensor([S0_min]),
            xvals.squeeze() / xval_norm
        ).numpy()[:, None, None, None]# * min_bound

        S0 = signal[0, ...]
        S0[S0 == 0] = np.nan
        tmp_signal = signal / signal[0, ...]
        tmp_signal[np.isnan(tmp_signal)] = 0
        signal[np.isnan(signal)] = 0

        # Check where the signal falls inside the curve
        under_upper = np.greater(max_signal, tmp_signal)
        over_lower = np.greater(tmp_signal, min_signal)

        in_bounds = np.logical_and(under_upper, over_lower).mean(axis=0)

        # Only select those curves that fall inside the bounds for the specified norm
        in_bounds_mask = in_bounds > excl_norm

        # Combine with the weaker signal curation map
        if weak_mask is not None:
            in_bounds_mask = np.logical_and(in_bounds_mask, weak_mask[0, ...])

        return in_bounds_mask

import numpy as np
import torch
import torchio
from torchio import Subject
from torchio.transforms import Transform

from qmri.forward_model.ivim import ivim_parameters_to_signal

class StrictSignalCuration(Transform):

    def __init__(self, qmri_application, parameter_ranges, xval_norm=0.01, excl_norm=0.25, bound=0.8, **kwargs):

        self.qmri_application = qmri_application
        self.parameter_ranges = parameter_ranges
        self.xval_norm = xval_norm
        self.excl_norm = excl_norm
        self.bound = bound
        super().__init__(**kwargs)

    def apply_transform(self, subject: Subject) -> Subject:

        images_dict = subject.get_images_dict()

        if "valid_mask" not in images_dict.keys():

            try:
                _ = subject.pop("mask")
            except KeyError:
                pass

            if self.qmri_application.lower() == 'ivim':
                signals = images_dict['signals'].numpy()

                xvals = images_dict["xvals"].data

                # Combine the two masks
                try:
                    weak_mask = images_dict["valid_mask"].numpy()
                except KeyError:
                    weak_mask = None

                valid_mask = self.strict_ivim_selection(
                    signals,
                    xvals,
                    self.parameter_ranges,
                    weak_mask=weak_mask,
                    xval_norm=self.xval_norm,
                    bound=self.bound,
                    excl_norm=self.excl_norm
                )
                valid_mask = torch.Tensor(np.expand_dims(valid_mask, 0))
                # else:
                #     raise NotImplementedError
            subject.add_image(torchio.Image(tensor=valid_mask), "valid_mask")
        return subject


    @staticmethod
    def strict_ivim_selection(signal, xvals, parameter_ranges, weak_mask=None, xval_norm=0.01, excl_norm=0.25, bound=0.8):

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
        ).numpy()[:, None, None, None]

        # Get the lower bound of the curve
        min_signal = ivim_parameters_to_signal(
            torch.Tensor([D_min])*min_bound,
            torch.Tensor([Dp_min])*min_bound,
            torch.Tensor([f_min])*min_bound,
            torch.Tensor([S0_min]),
            xvals.squeeze() / xval_norm
        ).numpy()[:, None, None, None]

        # Check where the signal falls inside the curve
        under_upper = np.greater(max_signal, signal)
        over_lower = np.greater(signal, min_signal)

        in_bounds = np.logical_and(under_upper, over_lower).mean(axis=0)

        # Only select those curves that fall inside the bounds for the specified norm
        in_bounds_mask = in_bounds > excl_norm

        first_half_mean = np.mean(signal[:int(signal.shape[0]/2), ...], axis=0)
        second_half_mean = np.mean(signal[int(signal.shape[0]/2):, ...], axis=0)
        decay_check = np.zeros_like(signal[0, ...])
        decay_check[np.where(first_half_mean > second_half_mean)] = 1
        in_bounds_mask = np.logical_and(in_bounds_mask, decay_check)
        # Combine with the weaker signal curation map
        if weak_mask is not None:
            in_bounds_mask = np.logical_and(in_bounds_mask, weak_mask[0, ...])
        return in_bounds_mask

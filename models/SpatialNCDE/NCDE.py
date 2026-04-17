import torch
import torch.nn as nn
import torchcde
import numpy as np

from models.SpatialNCDE.initial import Initial
from models.SpatialNCDE.readout import LinearReadout, IVIMNetReadOut
from models.SpatialNCDE.CDEfunc import CDEFunc

class NCDE(nn.Module):
    def __init__(self, params):

        super(NCDE, self).__init__()

        self.func = CDEFunc(params["CDE"])
        self.initial = Initial(params["initial"])

        if params["readout"]["type"].lower() == "linear":
            self.readout = LinearReadout(params["readout"])
        elif params["readout"]["type"].lower() == "ivimnet":
            self.readout = IVIMNetReadOut(params["readout"])

        self.interpolation = params["CDE"]["interpolation"]

    def forward(self, x, atol=None, rtol=None):

        input_shape = x.shape
        if len(input_shape) == 5:
            B, C, T, H, W = input_shape
        elif len(input_shape) == 6:
            B, C, T, D, H, W = input_shape

        kwargs = dict()
        x = x.reshape(*x.shape[:3], int(np.prod(x.shape[3:])))
        x = torch.permute(x, (0, 3, 2, 1))
        x = x.reshape((np.prod(x.shape[:2]), *x.shape[2:]))

        coeffs = torchcde.hermite_cubic_coefficients_with_backward_differences(x)

        if self.interpolation == "cubic":
            x = torchcde.CubicSpline(coeffs)
        elif self.interpolation == "linear":
            x = torchcde.LinearInterpolation(coeffs)
        else:
            raise ValueError("Unknown interpolation")

        x0 = x.evaluate(x.interval[0])
        z0 = self.initial(x0)

        if atol is not None:
            kwargs["atol"] = atol

        if rtol is not None:
            kwargs["rtol"] = rtol

        z_t = torchcde.cdeint(
            X=x,
            z0=z0,
            func=self.func,
            t=x.interval,
            **kwargs
        )

        z_t = z_t[:, 1]

        pred_y = self.readout(z_t)

        if len(input_shape) == 5:
            pred_y = pred_y.view(B, H, W, pred_y.shape[-1]).permute(0, 3, 1, 2)
        elif len(input_shape) == 6:
            pred_y = pred_y.view(B, D, H, W, pred_y.shape[-1]).permute(0, 4, 1, 2, 3)

        return pred_y

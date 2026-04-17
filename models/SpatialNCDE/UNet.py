import torch
import torch.nn as nn

from models.SpatialNCDE.precursor import UNetPrecursor, UNetPrecursorSmall, UNetPrecursorTiny, UNetPrecursorBase

class UNetModel(UNetPrecursorBase):
    def __init__(self, params):
        super(UNetModel, self).__init__(params)

        self._params = params

        if params["min_patch_size"] == 4:
            self.layers = UNetPrecursorTiny(params)
        elif params["min_patch_size"] == 8:
            self.layers = UNetPrecursorSmall(params)
        elif params["min_patch_size"] == 16:
            self.layers = UNetPrecursor(params)
        else:
            raise ValueError("Invalid Minimal Patch Size, must be 4, 8 or 16")

        if params["readout_dims"]:
            self.readout = nn.Linear(params["output_channels"], params["readout_dims"])


    def forward(self, x):

        x = x.unsqueeze(1)

        x = x.float()

        T = x.shape[2]

        x = torch.cat([self.layers(x[:, :, i, ...]).unsqueeze(2) for i in range(T)], dim=2)

        if self._params["reduction"] == "max":
            x, _ = torch.max(x, dim=2)
        elif self._params["reduction"] == "mean":
            x = torch.mean(x, dim=2)

        if self._params["readout_dims"]:
            x = torch.movedim(x, 1, -1)
            x = self.readout(x)
            x = torch.movedim(x, -1, 1)

        return x

class UNetModelFixedBvals(UNetPrecursorBase):
    def __init__(self, params):
        super(UNetModelFixedBvals, self).__init__(params)

        self._params = params

        if params["min_patch_size"] == 4:
            self.layers = UNetPrecursorTiny(params)
        elif params["min_patch_size"] == 8:
            self.layers = UNetPrecursorSmall(params)
        elif params["min_patch_size"] == 16:
            self.layers = UNetPrecursor(params)
        else:
            raise ValueError("Invalid Minimal Patch Size, must be 4, 8 or 16")

    def forward(self, x):

        x = x.squeeze(1).float()
        x = self.layers(x)

        return x
import torch
import torch.nn as nn
import torchcde

from models.SpatialNCDE.precursor import UNetPrecursor, UNetPrecursorSmall, UNetPrecursorTiny, UNetPrecursorTinyIntermediate
from models.SpatialNCDE.initial import Initial, ConvInitial, IntermediateInitial
from models.SpatialNCDE.readout import LinearReadout, IVIMNetReadOut
from models.SpatialNCDE.CDEfunc import CDEFunc, ConvCDEFunc, IntermediateCDEFunc
from models.SpatialNCDE.transformer import VisionTransformer

# If run as main script adjust relative imports
# from precursor import UNetPrecursor, UNetPrecursorSmall, UNetPrecursorTiny
# from initial import Initial, ConvInitial
# from readout import LinearReadout, IVIMNetReadOut
# from CDEfunc import CDEFunc, ConvCDEFunc


class SNCDE(nn.Module):
    def __init__(self, params):
        super(SNCDE, self).__init__()

        self._params = params
        self.intermediate_CDE = False
        self.intermediate_precursor = False
        # Set up the CDE Networks
        if params["CDE"]["type"].lower() == "linear":
            self.func = CDEFunc(params["CDE"])
        elif params["CDE"]["type"].lower() == "intermediate":
            self.func = IntermediateCDEFunc(params["CDE"])
            self.intermediate_CDE = True
        elif "unet" in params["CDE"]["type"].lower():
            self.func = ConvCDEFunc(params["CDE"])
        else:
            raise NotImplementedError("Unsupported CDE network")

        if params["initial"]["type"].lower() == "linear":
            # Set up the initial network
            self.initial = Initial(params["initial"])
        elif params["initial"]["type"].lower() == "intermediate":
            self.initial = IntermediateInitial(params["initial"])
        elif "unet" in params["initial"]["type"].lower():
            self.initial = ConvInitial(params["initial"])
        else:
            raise NotImplementedError("Unsupported Initial network")

        # Set up the precursor network
        if params["precursor"] is None:
            self.precursor = None
        elif "vit" in params["precursor"]["type"].lower():
            self.precursor = VisionTransformer(params["precursor"])
        elif "intermediate" in params["precursor"]["type"].lower():
            self.precursor = UNetPrecursorTinyIntermediate(params["precursor"])
            self.intermediate_precursor = True
        elif params["precursor"]["min_patch_size"] == 4:
            self.precursor = UNetPrecursorTiny(params["precursor"])
        elif params["precursor"]["min_patch_size"] == 8:
            self.precursor = UNetPrecursorSmall(params["precursor"])
        elif params["precursor"]["min_patch_size"] == 16:
            self.precursor = UNetPrecursor(params["precursor"])
            self.intermediate_precursor = True
        else:
            raise ValueError("Error in setting up precursor network, make sure your parameters are correct")

        # Set up the readout network
        if params["readout"]["type"].lower() == "linear":
            self.readout = LinearReadout(params["readout"])
        elif params["readout"]["type"].lower() == "ivimnet":
            self.readout = IVIMNetReadOut(params["readout"])
        elif "vit" in params["readout"]["type"].lower():
            self.readout = VisionTransformer(params["readout"])
        elif params["readout"]["min_patch_size"] == 4:
            self.readout = UNetPrecursorTiny(params["readout"])
        elif params["readout"]["min_patch_size"] == 8:
            self.readout = UNetPrecursorSmall(params["readout"])
        elif params["readout"]["min_patch_size"] == 16:
            self.readout = UNetPrecursor(params["readout"])
        else:
            raise ValueError("Error in setting up readout network, make sure your parameters are correct")

    def replace_subnet(self, subnet, subnet_type="precursor"):
        if subnet_type == "precursor":
            subnet.final_upconv = self.precursor.final_upconv
            subnet.forward = self.precursor.forward
            self.precursor = subnet
        else:
            raise NotImplementedError("Other replacements have not yet been implemented")

    def forward(self, x, atol=None, rtol=None, track_time=False):

        # x = [B, C, T, H, W] in 2d
        # x = [B, C, T, H, W, D] in 3d

        if self.precursor is not None:
            T = x.shape[2]

            if self._params["precursor"]["add_channels"]:
                add_channels = x[:, 1:, ...]

            # Put data through precursor network

            if not self.intermediate_precursor:
                x = torch.cat([self.precursor(x[:, :, i, ...]).unsqueeze(2) for i in range(T)], dim=2)
            else:
                encodings = []
                inter_encodings = []
                for i in range(T):
                    x_enc, x_intermediate = self.precursor(x[:, :, i, ...])
                    encodings.append(x_enc.unsqueeze(2))
                    inter_encodings.append(x_intermediate.unsqueeze(2))
                x = torch.cat(encodings, dim=2)
                x_intermediate = torch.max(torch.cat(inter_encodings, dim=2), dim=2)[0]

            if self._params["precursor"]["add_channels"]:
                if self._params["dimensions"] == 2:
                    add_channels = add_channels[..., :x.shape[-2], :x.shape[-1]]
                else:
                    add_channels = add_channels[..., :x.shape[-3], :x.shape[-2], :x.shape[-1]]
                x = torch.cat([x, add_channels], dim=1)


        # Move time (2) and channel (1) dimensions to right positions for interpolation
        # Patch Dimensions can be kept intact, simply treated as additional batch dimensions
        x = torch.moveaxis(x, (1, 2), (-1, -2))

        # Get coefficients of trajectories
        permuted_coeffs = torchcde.hermite_cubic_coefficients_with_backward_differences(x)
        # Get cubic spline for each datapoint
        x = torchcde.CubicSpline(permuted_coeffs)

        adjoint_params = tuple(self.func.parameters()) + (permuted_coeffs,)


        # Initial hidden state should be function of first interval
        x0 = x.evaluate(x.interval[0])

        z0 = self.initial(x0)

        kwargs = {}

        if atol is not None:
            kwargs["atol"] = atol

        if rtol is not None:
            kwargs["rtol"] = rtol

        # Uses solver with adaptive step size, leads to underflow errors when using real data for some reason

        x_t = torchcde.cdeint(X=x,
                              z0=z0,
                              func=self.func,
                              t=x.interval,
                              adjoint_params=adjoint_params,
                              **kwargs)

        x_final = x_t[..., 1, :].squeeze(-2)

        if self.intermediate_CDE:
            x_intermediate = x_final[..., -self._params["CDE"]["n_output"]:]
            x_intermediate = torch.moveaxis(x_intermediate, -1, 1)

            padding = self.readout.get_fw_padding()

            if self._params["dimensions"] == 2:
                x_intermediate = x_intermediate[..., padding:-padding, padding:-padding]
            else:
                x_intermediate = x_intermediate[..., padding:-padding, padding:-padding, padding:-padding]

            x_final = x_final[..., :-self._params["CDE"]["n_output"]]

        # Adjust output shape dependent on dimensionality of the data
        if any(readout_type in self._params["readout"]["type"].lower() for readout_type in ["unet", "vit"]):
            x_final = torch.moveaxis(x_final, -1, 1)

        x = self.readout(x_final)

        if not any(readout_type in self._params["readout"]["type"].lower() for readout_type in ["unet", "vit"]):
            x = torch.moveaxis(x, -1, 1)


        if self.intermediate_CDE or self.intermediate_precursor:
            return x, x_intermediate

        return x
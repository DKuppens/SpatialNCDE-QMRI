import torch
import torch.nn as nn


class UNetPrecursorBase(nn.Module):
    def __init__(self, params):
        super(UNetPrecursorBase, self).__init__()

        self.in_channels = params["input_channels"]
        self.out_channels = params["output_channels"]
        self.fw_padding = params["forward_padding"]

        if "2d" in params["type"].lower():
            self.conv = nn.Conv2d
            self.up_conv = nn.ConvTranspose2d
            self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.batch_norm = nn.BatchNorm2d
            self.dim = 2
        elif "3d" in params["type"].lower():
            self.conv = nn.Conv3d
            self.up_conv = nn.ConvTranspose3d
            self.max_pool = nn.MaxPool3d(kernel_size=2, stride=2)
            self.batch_norm = nn.BatchNorm3d
            self.dim = 3


    def block(self, input_channels, output_channels,
              batch_norm=False, kernel_size=3, padding=1):

        if not batch_norm:
            block = nn.Sequential(
                self.conv(input_channels, output_channels,
                          kernel_size=kernel_size, padding=padding),
                nn.ReLU(),
                self.conv(output_channels, output_channels,
                          kernel_size=kernel_size, padding=padding),
                nn.ReLU()
            )
        else:
            block = nn.Sequential(
                self.conv(input_channels, output_channels,
                          kernel_size=kernel_size, padding=padding),
                nn.ReLU(),
                self.batch_norm(output_channels),
                self.conv(output_channels, output_channels,
                          kernel_size=kernel_size, padding=padding),
                self.batch_norm(output_channels),
                nn.ReLU()
            )

        return block

    def get_fw_padding(self):
        return self.fw_padding

    def forward_padding(self, x):

        """
        Handles the removal of the forward padding of the input
        :param x: input signal
        :return: unpadded x
        """

        fw_padding = self.fw_padding

        if not fw_padding:
            return x

        if self.dim == 2:
            return x[..., fw_padding:-fw_padding, fw_padding: -fw_padding]

        if self.dim == 3:
            return x[..., fw_padding:-fw_padding, fw_padding:-fw_padding, fw_padding:-fw_padding]

class UNetPrecursor(UNetPrecursorBase):
    def __init__(self, params):
        super().__init__(params)

        self.down_block1 = self.block(self.in_channels, 64,
                                      kernel_size=3, padding=1, batch_norm=params["batch_norm"])
        self.down_block2 = self.block(64, 128,
                                      kernel_size=3, padding=1, batch_norm=params["batch_norm"])
        self.down_block3 = self.block(128, 256,
                                      kernel_size=3, padding=1, batch_norm=params["batch_norm"])
        self.down_block4 = self.block(256, 512,
                                      kernel_size=3, padding=1, batch_norm=params["batch_norm"])
        self.down_block5 = self.block(512, 1024,
                                      kernel_size=3, padding=1)

        self.upconv1 = self.up_conv(1024, 512,
                                    kernel_size=2, stride=2)
        self.up_block1 = self.block(1024, 512,
                                    kernel_size=3, padding=1, batch_norm=params["batch_norm"])

        self.upconv2 = self.up_conv(512, 256,
                                    kernel_size=2, stride=2)
        self.up_block2 = self.block(512, 256,
                                    kernel_size=3, padding=1, batch_norm=params["batch_norm"])

        self.upconv3 = self.up_conv(256, 128,
                                    kernel_size=2, stride=2)
        self.up_block3 = self.block(256, 128,
                                    kernel_size=3, padding=1, batch_norm=params["batch_norm"])

        self.upconv4 = self.up_conv(128, 64,
                                    kernel_size=2, stride=2)
        self.up_block4 = self.block(128, 64,
                                    kernel_size=3, padding=1, batch_norm=params["batch_norm"])

        self.final_upconv = self.up_conv(64, self.out_channels,
                                    kernel_size=3, padding=1)

    def forward(self, x):
        intermediate_1 = self.down_block1(x)
        x = self.max_pool(intermediate_1)

        intermediate_2 = self.down_block2(x)
        x = self.max_pool(intermediate_2)

        intermediate_3 = self.down_block3(x)
        x = self.max_pool(intermediate_3)

        intermediate_4 = self.down_block4(x)
        x = self.max_pool(intermediate_4)

        x = self.down_block5(x)

        x = self.upconv1(x)
        x = self.up_block1(torch.cat([intermediate_4, x], dim=1))

        x = self.upconv2(x)
        x = self.up_block2(torch.cat([intermediate_3, x], dim=1))

        x = self.upconv3(x)
        x = self.up_block3(torch.cat([intermediate_2, x], dim=1))

        x = self.upconv4(x)
        x = self.up_block4(torch.cat([intermediate_1, x], dim=1))

        x = self.final_upconv(x)

        x = self.forward_padding(x)

        return x


class UNetPrecursorSmall(UNetPrecursorBase):
    def __init__(self, params):
        super().__init__(params)

        self.down_block1 = self.block(self.in_channels, 64,
                                      kernel_size=3, padding=1, batch_norm=params["batch_norm"])
        self.down_block2 = self.block(64, 128,
                                      kernel_size=3, padding=1, batch_norm=params["batch_norm"])
        self.down_block3 = self.block(128, 256,
                                      kernel_size=3, padding=1, batch_norm=params["batch_norm"])
        self.down_block4 = self.block(256, 512,
                                      kernel_size=3, padding=1, batch_norm=params["batch_norm"])

        self.upconv1 = self.up_conv(512, 256,
                                    kernel_size=2, stride=2)
        self.up_block1 = self.block(512, 256,
                                    kernel_size=3, padding=1, batch_norm=params["batch_norm"])

        self.upconv2 = self.up_conv(256, 128,
                                    kernel_size=2, stride=2)
        self.up_block2 = self.block(256, 128,
                                    kernel_size=3, padding=1, batch_norm=params["batch_norm"])

        self.upconv3 = self.up_conv(128, 64,
                                    kernel_size=2, stride=2)
        self.up_block3 = self.block(128, 64,
                                    kernel_size=3, padding=1, batch_norm=params["batch_norm"])

        self.final_upconv = self.up_conv(64, self.out_channels,
                                    kernel_size=3, padding=1)

    def forward(self, x):
        intermediate_1 = self.down_block1(x)
        x = self.max_pool(intermediate_1)

        intermediate_2 = self.down_block2(x)
        x = self.max_pool(intermediate_2)

        intermediate_3 = self.down_block3(x)
        x = self.max_pool(intermediate_3)

        x = self.down_block4(x)

        x = self.upconv1(x)
        x = self.up_block1(torch.cat([intermediate_3, x], dim=1))

        x = self.upconv2(x)
        x = self.up_block2(torch.cat([intermediate_2, x], dim=1))

        x = self.upconv3(x)
        x = self.up_block3(torch.cat([intermediate_1, x], dim=1))

        x = self.final_upconv(x)

        x = self.forward_padding(x)

        return x

class UNetPrecursorTiny(UNetPrecursorBase):
    def __init__(self, params):
        super().__init__(params)

        self.down_block1 = self.block(self.in_channels, 64,
                                      kernel_size=3, padding=1, batch_norm=params["batch_norm"])
        self.down_block2 = self.block(64, 128,
                                      kernel_size=3, padding=1, batch_norm=params["batch_norm"])
        self.down_block3 = self.block(128, 256,
                                      kernel_size=3, padding=1, batch_norm=params["batch_norm"])

        self.upconv1 = self.up_conv(256, 128,
                                    kernel_size=2, stride=2)
        self.up_block1 = self.block(256, 128,
                                    kernel_size=3, padding=1, batch_norm=params["batch_norm"])
        self.upconv2 = self.up_conv(128, 64,
                                    kernel_size=2, stride=2)
        self.up_block2 = self.block(128, 64,
                                    kernel_size=3, padding=1, batch_norm=params["batch_norm"])
        self.final_upconv = self.up_conv(64, self.out_channels,
                                    kernel_size=3, padding=1)

    def forward(self, x):

        intermediate_1 = self.down_block1(x)
        x = self.max_pool(intermediate_1)

        intermediate_2 = self.down_block2(x)
        x = self.max_pool(intermediate_2)

        x = self.down_block3(x)

        x = self.upconv1(x)
        x = self.up_block1(torch.cat([intermediate_2, x], dim=1))

        x = self.upconv2(x)
        x = self.up_block2(torch.cat([intermediate_1, x], dim=1))

        x = self.final_upconv(x)

        x = self.forward_padding(x)

        return x

class UNetPrecursorTinyIntermediate(UNetPrecursorTiny):
    def __init__(self, params):
        super().__init__(params)

        self.intermediate_head = nn.Linear(self.out_channels, params["n_intermediate_output"])

    def forward(self, x):
        intermediate_1 = self.down_block1(x)
        x = self.max_pool(intermediate_1)

        intermediate_2 = self.down_block2(x)
        x = self.max_pool(intermediate_2)

        x = self.down_block3(x)

        x = self.upconv1(x)
        x = self.up_block1(torch.cat([intermediate_2, x], dim=1))

        x = self.upconv2(x)
        x = self.up_block2(torch.cat([intermediate_1, x], dim=1))

        x_final = self.final_upconv(x)
        x_final = self.forward_padding(x_final)
        x_intermediate = torch.moveaxis(self.intermediate_head(torch.moveaxis(x_final, 1, -1)), -1, 1)

        return x_final, x_intermediate
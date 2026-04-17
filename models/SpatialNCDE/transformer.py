import torch
import torch.nn as nn


def vit_img_to_patch(x, patch_size, flatten_channels=True):
    B, C, H, W = x.shape

    x = x.reshape(B, C, H//patch_size, patch_size, W//patch_size, patch_size) #

    x = x.permute(0, 2, 4, 1, 3, 5)

    x = x.flatten(1, 2)

    if flatten_channels:
        x = x.flatten(2, 4)
    return x

class AttentionBlock(nn.Module):

    def __init__(self, params):
        super().__init__()

        self.layer_norm_1 = nn.LayerNorm(params["embedding_dim"])
        self.attention = nn.MultiheadAttention(params["embedding_dim"], params["num_heads"], dropout=params["dropout"])

        self.layer_norm_2 = nn.LayerNorm(params["embedding_dim"])
        self.linear = nn.Sequential(
            nn.Linear(params["embedding_dim"], params["hidden_dim"]),
            nn.GELU(),
            nn.Dropout(params["dropout"]),
            nn.Linear(params["hidden_dim"], params["embedding_dim"]),
            nn.Dropout(params["dropout"])
        )

    def forward(self, x):

        # Input shape

        inp_x = self.layer_norm_1(x)
        x = x + self.attention(inp_x, inp_x, inp_x)[0]
        x = x + self.linear(self.layer_norm_2(x))

        return x


class VisionTransformer(nn.Module):
    def __init__(self, params):
        super().__init__()

        self.patch_size = params["patch_size"]

        self.output_shape = ()

        self.output_shape = params["patch_size"]*params["patch_size"]*params["num_patches"]*params["num_outputs"]

        self.input_layer = nn.Linear(params["num_channels"]*(params["patch_size"]**2), params["embedding_dim"])
        attention_blocks = [AttentionBlock(params) for _ in range(params["num_layers"])]
        self.transformer = nn.Sequential(*attention_blocks)
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(params["embedding_dim"]),
            nn.Linear(params["embedding_dim"], self.output_shape)
        )

        self.dropout = nn.Dropout(params["dropout"])

        self.cls_token = nn.Parameter(torch.randn(1, 1, params["embedding_dim"]))
        self.pos_embedding = nn.Parameter(torch.randn(1, 1+params["num_patches"], params["embedding_dim"]))

        self._params = params

    def forward(self, x):
        # Patch the input image

        H, W = x.shape[-2:]

        x = vit_img_to_patch(x, self.patch_size)
        # Input shape: B, C, P_trans, P_trans

        B, T, _  = x.shape
        x = self.input_layer(x)

        # Add CLS token and positional encoding
        cls_token = self.cls_token.repeat(B, 1, 1)

        x = torch.cat([cls_token, x], dim=1)

        x = x + self.pos_embedding[:, :T+1]

        # Appy transformer
        x = self.dropout(x)
        x = x.transpose(0, 1)
        x = self.transformer(x)

        # Perform classification prediction
        cls = x[0]
        out = self.mlp_head(cls)

        out = out.reshape((B, self._params["num_outputs"], H, W))

        return out


class VitFull(nn.Module):
    def __init__(self, params):
        super(VitFull, self).__init__()

        self._params = params

        self.layers = VisionTransformer(params)

    def forward(self, x):

        T = x.shape[2]

        x = torch.cat([self.layers(x[:, :, i, ...]).unsqueeze(2) for i in range(T)], dim=2)

        x, _ = torch.max(x, dim=2)

        return x

class ViTFixed(nn.Module):

    def __init__(self, params):
        super(ViTFixed, self).__init__()

        self._params = params

        self.layers = VisionTransformer(params)

    def forward(self, x):

        x = self.layers(x.squeeze())

        return x

if __name__ == "__main__":

    model_params = dict()

    model_params["embedding_dim"] = 256
    model_params["hidden_dim"] = 512
    model_params["num_channels"] = 3
    model_params["num_heads"] = 8
    model_params["num_layers"] = 6
    model_params["patch_size"] = 3
    model_params["num_patches"] = 16
    model_params["num_outputs"] = 4
    model_params["dropout"] = 0.2

    # B, C, H, W
    tmp_batch = torch.randn(4, 3, 12, 12)

    model = VisionTransformer(model_params)

    tmp = model(tmp_batch)
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
from collections.abc import Sequence

import torch
from torch import nn


class SpectrogramNorm(nn.Module):
    """A `torch.nn.Module` that applies 2D batch normalization over spectrogram
    per electrode channel per band. Inputs must be of shape
    (T, N, num_bands, electrode_channels, frequency_bins).

    With left and right bands and 16 electrode channels per band, spectrograms
    corresponding to each of the 2 * 16 = 32 channels are normalized
    independently using `nn.BatchNorm2d` such that stats are computed
    over (N, freq, time) slices.

    Args:
        channels (int): Total number of electrode channels across bands
            such that the normalization statistics are calculated per channel.
            Should be equal to num_bands * electrode_chanels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

        self.batch_norm = nn.BatchNorm2d(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        #inputs = inputs[:, :, :, ::2, :]
        T, N, bands, C, freq = inputs.shape  # (T, N, bands=2, C=16, freq)
        assert self.channels == bands * C

        x = inputs.movedim(0, -1)  # (N, bands=2, C=16, freq, T)
        x = x.reshape(N, bands * C, freq, T)
        x = self.batch_norm(x)
        x = x.reshape(N, bands, C, freq, T)
        return x.movedim(-1, 0)  # (T, N, bands=2, C=16, freq)


class RotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that takes an input tensor of shape
    (T, N, electrode_channels, ...) corresponding to a single band, applies
    an MLP after shifting/rotating the electrodes for each positional offset
    in ``offsets``, and pools over all the outputs.

    Returns a tensor of shape (T, N, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input of
            shape (T, N, C, ...), this should be equal to C * ... (that is,
            the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
    ) -> None:
        super().__init__()

        assert len(mlp_features) > 0
        mlp: list[nn.Module] = []
        for out_features in mlp_features:
            mlp.extend(
                [
                    nn.Linear(in_features, out_features),
                    nn.ReLU(),
                ]
            )
            in_features = out_features
        self.mlp = nn.Sequential(*mlp)

        assert pooling in {"max", "mean"}, f"Unsupported pooling: {pooling}"
        self.pooling = pooling

        self.offsets = offsets if len(offsets) > 0 else (0,)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # (T, N, C, ...)

        # Create a new dim for band rotation augmentation with each entry
        # corresponding to the original tensor with its electrode channels
        # shifted by one of ``offsets``:
        # (T, N, C, ...) -> (T, N, rotation, C, ...)
        x = torch.stack([x.roll(offset, dims=2) for offset in self.offsets], dim=2)

        # Flatten features and pass through MLP:
        # (T, N, rotation, C, ...) -> (T, N, rotation, mlp_features[-1])
        x = self.mlp(x.flatten(start_dim=3))

        # Pool over rotations:
        # (T, N, rotation, mlp_features[-1]) -> (T, N, mlp_features[-1])
        if self.pooling == "max":
            return x.max(dim=2).values
        else:
            return x.mean(dim=2)


class MultiBandRotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that applies a separate instance of
    `RotationInvariantMLP` per band for inputs of shape
    (T, N, num_bands, electrode_channels, ...).

    Returns a tensor of shape (T, N, num_bands, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input
            of shape (T, N, num_bands, C, ...), this should be equal to
            C * ... (that is, the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
        num_bands (int): ``num_bands`` for an input of shape
            (T, N, num_bands, C, ...). (default: 2)
        stack_dim (int): The dimension along which the left and right data
            are stacked. (default: 2)
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
        num_bands: int = 2,
        stack_dim: int = 2,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.stack_dim = stack_dim

        # One MLP per band
        self.mlps = nn.ModuleList(
            [
                RotationInvariantMLP(
                    in_features=in_features,
                    mlp_features=mlp_features,
                    pooling=pooling,
                    offsets=offsets,
                )
                for _ in range(num_bands)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        assert inputs.shape[self.stack_dim] == self.num_bands

        inputs_per_band = inputs.unbind(self.stack_dim)
        outputs_per_band = [
            mlp(_input) for mlp, _input in zip(self.mlps, inputs_per_band)
        ]
        return torch.stack(outputs_per_band, dim=self.stack_dim)


class TDSConv2dBlock(nn.Module):
    """A 2D temporal convolution block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        channels (int): Number of input and output channels. For an input of
            shape (T, N, num_features), the invariant we want is
            channels * width = num_features.
        width (int): Input width. For an input of shape (T, N, num_features),
            the invariant we want is channels * width = num_features.
        kernel_width (int): The kernel size of the temporal convolution.
    """

    def __init__(self, channels: int, width: int, kernel_width: int) -> None:
        super().__init__()
        self.channels = channels
        self.width = width

        self.conv2d = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(1, kernel_width),
        )
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(channels * width)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T_in, N, C = inputs.shape  # TNC

        # TNC -> NCT -> NcwT
        x = inputs.movedim(0, -1).reshape(N, self.channels, self.width, T_in)
        x = self.conv2d(x)
        x = self.relu(x)
        x = x.reshape(N, C, -1).movedim(-1, 0)  # NcwT -> NCT -> TNC

        # Skip connection after downsampling
        T_out = x.shape[0]
        x = x + inputs[-T_out:]

        # Layer norm over C
        return self.layer_norm(x)  # TNC


class TDSFullyConnectedBlock(nn.Module):
    """A fully connected block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
    """

    def __init__(self, num_features: int) -> None:
        super().__init__()

        self.fc_block = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.ReLU(),
            nn.Linear(num_features, num_features),
        )
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # TNC
        x = self.fc_block(x)
        x = x + inputs
        return self.layer_norm(x)  # TNC


class TDSConvEncoder(nn.Module):
    """A time depth-separable convolutional encoder composing a sequence
    of `TDSConv2dBlock` and `TDSFullyConnectedBlock` as per
    "Sequence-to-Sequence Speech Recognition with Time-Depth Separable
    Convolutions, Hannun et al" (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        block_channels (list): A list of integers indicating the number
            of channels per `TDSConv2dBlock`.
        kernel_width (int): The kernel size of the temporal convolutions.
    """

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24, 24, 24),
        kernel_width: int = 32,
    ) -> None:
        super().__init__()

        assert len(block_channels) > 0
        tds_conv_blocks: list[nn.Module] = []
        for channels in block_channels:
            assert (
                num_features % channels == 0
            ), "block_channels must evenly divide num_features"
            tds_conv_blocks.extend(
                [
                    TDSConv2dBlock(channels, num_features // channels, kernel_width),
                    TDSFullyConnectedBlock(num_features),
                ]
            )
        self.tds_conv_blocks = nn.Sequential(*tds_conv_blocks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.tds_conv_blocks(inputs)  # (T, N, num_features)

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(p=dropout)
        self._pe_cache: torch.Tensor | None = None

    def _get_pe(self, seq_len: int, device: torch.device) -> torch.Tensor:
        if (
            self._pe_cache is None
            or self._pe_cache.size(0) < seq_len
            or self._pe_cache.device != device
        ):
            position = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, self.d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / self.d_model))
            pe = torch.zeros(seq_len, 1, self.d_model, device=device, dtype=torch.float32)
            pe[:, 0, 0::2] = torch.sin(position * div_term)
            pe[:, 0, 1::2] = torch.cos(position * div_term[: self.d_model // 2])
            self._pe_cache = pe
        return self._pe_cache[:seq_len]

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        pe = self._get_pe(inputs.size(0), inputs.device).to(dtype=inputs.dtype)
        return self.dropout(inputs + pe)

class TransformerEncoder(nn.Module):
    def __init__(self,
                 num_features: int,
                 d_model: int = 256,
                 nhead: int = 4,
                 num_layers: int = 4,
                 dim_feedforward: int = 1024,
                 dropout: float = 0.1,
                 activation: str = "gelu",
                 eval_chunk_size: int | None= 500,
                 eval_chunk_context: int = 64,
                #  max_len=20000
    ) -> None:
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        if eval_chunk_size is not None:
            assert eval_chunk_size > 0, "eval_chunk_size must be positive"
            # assert eval_chunk_context < eval_chunk_size, "eval_chunk_context must be less than eval_chunk_size"
        assert eval_chunk_context >= 0, "eval_chunk_context must be non-negative"

        self.d_model = d_model
        self.eval_chunk_size = eval_chunk_size
        self.eval_chunk_context = eval_chunk_context

        self.in_proj = nn.Linear(num_features, d_model)
        self.pos_encoder = SinusoidalPositionalEncoding(d_model, dropout=dropout) # or nn.Parameter(torch.zeros(max_len, 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model,
                                                   nhead=nhead,
                                                   dim_feedforward=dim_feedforward,
                                                   dropout=dropout,
                                                   activation=activation,
                                                   batch_first=False,
                                                   norm_first=True
        ) # (T, N, C) input
        self.encoder = nn.TransformerEncoder(encoder_layer,
                                             num_layers=num_layers,
                                             norm=nn.LayerNorm(d_model),
                                             enable_nested_tensor=False
        )

    def _encode_sequence(self, x: torch.Tensor, src_key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.pos_encoder(x)
        if src_key_padding_mask is None or not src_key_padding_mask.any():
            return self.encoder(x)

        all_masked = src_key_padding_mask.all(dim=1)
        if all_masked.any():
            safe_mask = src_key_padding_mask.clone()
            safe_mask[all_masked, 0] = False
            out = self.encoder(x, src_key_padding_mask=safe_mask)
            return out.masked_fill(all_masked.view(1, -1, 1), 0.0)

        return self.encoder(x, src_key_padding_mask=src_key_padding_mask)

    def forward(self, inputs: torch.Tensor, src_key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.in_proj(inputs)
        T = x.size(0)
        
        if (not self.training and self.eval_chunk_size is not None and T > self.eval_chunk_size):
            chunks: list[torch.Tensor] = []
            for start in range(0, T, self.eval_chunk_size):
                end = min(start + self.eval_chunk_size, T)
                in_start = max(0, start - self.eval_chunk_context)
                in_end = min(T, end + self.eval_chunk_context)

                chunk_x = x[in_start:in_end]
                chunk_mask = (
                    src_key_padding_mask[:, in_start:in_end]
                    if src_key_padding_mask is not None
                    else None
                )
                chunk_out = self._encode_sequence(chunk_x, src_key_padding_mask=chunk_mask)
                chunks.append(chunk_out[start - in_start:end - in_start])
            return torch.cat(chunks, dim=0)
        return self._encode_sequence(x, src_key_padding_mask=src_key_padding_mask)

class MyoTextConv1dBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 128, kernel_width: int = 5, use_maxpool: bool = False) -> None:
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(kernel_width,),
            bias=True,
        )
        self.batchnorm = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.use_maxpool = use_maxpool
        if self.use_maxpool:
            self.maxpool = nn.MaxPool1d(kernel_size=2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T_in, N, C = inputs.shape

        # TNC -> NCT
        x = inputs.movedim(0, -1)
        conv_out = self.conv1d(x)
        batchnorm_out = self.batchnorm(conv_out)
        relu_out = self.relu(batchnorm_out)
        if self.use_maxpool:
            out = self.maxpool(relu_out)
        else:
            out = relu_out
        return out.movedim(-1, 0) # NCT -> TNC

class MyoTextBiLSTMBlock(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 128, num_layers: int = 2, batch_first: bool = False, dropout: float = 0.2, bidirectional: bool = True) -> None:
        super().__init__()
        self.bilstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=batch_first, dropout=dropout, bidirectional=bidirectional)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output, _ = self.bilstm(inputs)
        return output # TNC

class MyoTextAttentionBlock(nn.Module):
    def __init__(self, hidden_dim: int = 256, attn_dim: int = 128, use_vanilla: bool = False) -> None:
        super().__init__()
        self.rel_score = nn.Sequential(
            nn.Linear(hidden_dim, attn_dim),
            nn.Tanh(),
            nn.Linear(attn_dim, 1, bias=False),
        )
        self.use_vanilla = use_vanilla
        if self.use_vanilla:
            self.softmax = nn.Softmax(dim=0)
        else:
            # change added to break 89 Val/CER
            self.sigmoid = nn.Sigmoid()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        rel_scores = self.rel_score(inputs)
        weights = None
        if self.use_vanilla:
            weights = self.softmax(rel_scores)
        else:
            weights = self.sigmoid(rel_scores)
        context_vec = inputs * weights
        if self.use_vanilla:
            return context_vec
        else:
            # added residual pass to maintain gradient flow, fixed vanishing gradient
            return inputs + context_vec # (T, N, hidden_dim)

class MyoTextFullyConnectedBlock(nn.Module):
    def __init__(self, input_dim: int = 256, hidden_dim: int = 128, num_classes: int = 26, dropout: float = 0.2, use_vanilla: bool = False) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim, bias=True)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)
        self.use_vanilla = use_vanilla
        if self.use_vanilla:
            self.batchnorm = nn.BatchNorm1d(hidden_dim)
        else:
            # modified to improve Val/CER
            self.layernorm = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes, bias=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        fc1_out = self.fc1(inputs)
        relu_out = self.relu(fc1_out)
        z = self.dropout(relu_out)
        # TNC -> NCT
        if self.use_vanilla:
            z = self.batchnorm(z.movedim(0, -1)).movedim(-1, 0)
        else:
            z = self.layernorm(z)
        return self.fc2(z) # (T, N, hidden_dim)
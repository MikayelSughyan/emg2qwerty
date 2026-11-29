# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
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

class ConvTransformerEncoder(nn.Module):
    """Hybrid TDS-Conv + Transformer encoder for time-first EMG features
    of shape (T, N, num_features).

    Applies a local TDS convolutional stem to extract shift-invariant local
    EMG features and absorb contextual window padding, optionally downsamples
    in time via a strided 1D convolution, and models longer-range context with
    a pre-norm Transformer encoder (with overlap-chunked full-session eval).

    Args:
        num_features (int): Input feature dimension (e.g., 2 * mlp_features[-1]).
        block_channels (Sequence[int]): Channel counts for each TDS conv block.
            Each entry must evenly divide ``num_features``.
        kernel_width (int): Temporal kernel width for the TDS conv blocks.
        d_model (int): Transformer model dimension. (default: 384)
        nhead (int): Number of attention heads. (default: 6)
        num_layers (int): Number of Transformer encoder layers. (default: 4)
        dim_feedforward (int): Hidden dimension of the Transformer FFN.
            (default: 1536)
        dropout (float): Dropout probability. (default: 0.1)
        activation (str): Transformer FFN activation ("relu" or "gelu").
            (default: "gelu")
        downsample_stride (int): Temporal stride of the Conv1d projection
            between the TDS stem and Transformer. (default: 2)
        downsample_kernel_size (int): Kernel size of the Conv1d projection
            (must be odd). (default: 3)
        use_pos_encoding (bool): Whether to add sinusoidal positional encoding
            after the conv stem. (default: False)
        eval_chunk_size (int | None): Core chunk length (in post-subsampling
            frames) for overlap-chunked evaluation. Set None to disable.
            (default: 250)
        eval_chunk_context (int): Context frames on each side of each eval
            chunk, discarded after encoding. (default: 32)
    """

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24),
        kernel_width: int = 32,
        d_model: int = 384,
        nhead: int = 6,
        num_layers: int = 4,
        dim_feedforward: int = 1536,
        dropout: float = 0.1,
        activation: str = "gelu",
        downsample_stride: int = 2,
        downsample_kernel_size: int = 3,
        use_pos_encoding: bool = False,
        eval_chunk_size: int | None = 250,
        eval_chunk_context: int = 32,
    ) -> None:
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        assert downsample_stride >= 1, "downsample_stride must be >= 1"
        assert (
            downsample_kernel_size >= 1 and downsample_kernel_size % 2 == 1
        ), "downsample_kernel_size must be a positive odd integer"
        if eval_chunk_size is not None:
            assert eval_chunk_size > 0, "eval_chunk_size must be positive"
        assert eval_chunk_context >= 0, "eval_chunk_context must be non-negative"

        self.d_model = d_model
        self.tds_shrink = len(block_channels) * (kernel_width - 1)
        self.downsample_stride = downsample_stride
        self.downsample_kernel_size = downsample_kernel_size
        self.downsample_padding = downsample_kernel_size // 2
        self.eval_chunk_size = eval_chunk_size
        self.eval_chunk_context = eval_chunk_context

        self.conv_stem = TDSConvEncoder(
            num_features=num_features,
            block_channels=block_channels,
            kernel_width=kernel_width,
        )
        self.subsample = nn.Conv1d(
            in_channels=num_features,
            out_channels=d_model,
            kernel_size=downsample_kernel_size,
            stride=downsample_stride,
            padding=self.downsample_padding,
        )
        self.subsample_act = nn.GELU()
        self.subsample_norm = nn.LayerNorm(d_model)
        self.subsample_dropout = nn.Dropout(dropout)

        self.pos_encoder = (
            SinusoidalPositionalEncoding(d_model, dropout=dropout)
            if use_pos_encoding
            else None
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=False,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

    def output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """Compute exact post-TDS and post-subsampling sequence lengths."""
        tds_lengths = input_lengths - self.tds_shrink
        return (
            torch.div(
                tds_lengths
                + 2 * self.downsample_padding
                - self.downsample_kernel_size,
                self.downsample_stride,
                rounding_mode="floor",
            )
            + 1
        )

    def _encode_sequence(
        self,
        x: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.pos_encoder is not None:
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

    def forward(
        self,
        inputs: torch.Tensor,
        input_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Local TDS conv stem: (T, N, num_features) -> (T_tds, N, num_features)
        x = self.conv_stem(inputs)

        if input_lengths is not None:
            tds_lengths = (input_lengths - self.tds_shrink).clamp(min=0)
            tds_mask = (
                torch.arange(x.size(0), device=x.device).unsqueeze(1)
                >= tds_lengths.to(device=x.device).unsqueeze(0)
            )
            x = x.masked_fill(tds_mask.unsqueeze(-1), 0.0)

        # Temporal subsampling projection: (T_tds, N, C) -> (T_out, N, d_model)
        x = self.subsample(x.permute(1, 2, 0)).permute(2, 0, 1)
        x = self.subsample_dropout(self.subsample_norm(self.subsample_act(x)))

        T_out = x.size(0)
        src_key_padding_mask: torch.Tensor | None = None
        if input_lengths is not None:
            out_lengths = self.output_lengths(input_lengths).to(device=x.device)
            src_key_padding_mask = (
                torch.arange(T_out, device=x.device).unsqueeze(0)
                >= out_lengths.unsqueeze(1)
            )

        if (
            not self.training
            and self.eval_chunk_size is not None
            and T_out > self.eval_chunk_size
        ):
            chunks: list[torch.Tensor] = []
            for start in range(0, T_out, self.eval_chunk_size):
                end = min(start + self.eval_chunk_size, T_out)
                in_start = max(0, start - self.eval_chunk_context)
                in_end = min(T_out, end + self.eval_chunk_context)

                chunk_x = x[in_start:in_end]
                chunk_mask = (
                    src_key_padding_mask[:, in_start:in_end]
                    if src_key_padding_mask is not None
                    else None
                )
                chunk_out = self._encode_sequence(chunk_x, chunk_mask)
                chunks.append(chunk_out[start - in_start : end - in_start])
            return torch.cat(chunks, dim=0)

        return self._encode_sequence(x, src_key_padding_mask)


def _apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary positional embeddings to a (N, H, T, head_dim) tensor."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


class RotaryMultiheadSelfAttention(nn.Module):
    """Multi-head self-attention with Rotary Positional Embeddings (RoPE)
    using PyTorch's fused ``scaled_dot_product_attention``.

    Operates on batch-first tensors of shape (N, T, d_model).

    Args:
        d_model (int): Model embedding dimension.
        nhead (int): Number of attention heads. ``d_model // nhead`` must be
            even for rotary embeddings.
        dropout (float): Attention and output projection dropout probability.
            (default: 0.1)
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        head_dim = d_model // nhead
        assert head_dim % 2 == 0, "head_dim (d_model // nhead) must be even for RoPE"

        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = head_dim
        self.attn_dropout_p = dropout

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.out_dropout = nn.Dropout(dropout)

        self._cos_cache: torch.Tensor | None = None
        self._sin_cache: torch.Tensor | None = None

    def _get_rotary_cache(
        self, seq_len: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._cos_cache is None
            or self._sin_cache is None
            or self._cos_cache.size(2) < seq_len
            or self._cos_cache.device != device
        ):
            inv_freq = 1.0 / (
                10000.0
                ** (
                    torch.arange(
                        0, self.head_dim, 2, device=device, dtype=torch.float32
                    )
                    / self.head_dim
                )
            )
            positions = torch.arange(seq_len, device=device, dtype=torch.float32)
            freqs = torch.outer(positions, inv_freq)
            self._cos_cache = freqs.cos().unsqueeze(0).unsqueeze(0)
            self._sin_cache = freqs.sin().unsqueeze(0).unsqueeze(0)
        return self._cos_cache[:, :, :seq_len, :], self._sin_cache[:, :, :seq_len, :]

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        N, T, D = x.shape
        qkv = self.qkv(x).reshape(N, T, 3, self.nhead, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # (N, H, T, head_dim)

        cos, sin = self._get_rotary_cache(T, x.device)
        cos = cos.to(dtype=q.dtype)
        sin = sin.to(dtype=q.dtype)
        q = _apply_rotary_emb(q, cos, sin)
        k = _apply_rotary_emb(k, cos, sin)

        attn_mask: torch.Tensor | None = None
        all_masked: torch.Tensor | None = None
        if key_padding_mask is not None and key_padding_mask.any():
            all_masked = key_padding_mask.all(dim=1)
            valid_mask = ~key_padding_mask  # SDPA expects True = attend
            if all_masked.any():
                valid_mask = valid_mask.clone()
                valid_mask[all_masked, 0] = True
            attn_mask = valid_mask[:, None, None, :]

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
        )
        if all_masked is not None and all_masked.any():
            out = out.masked_fill(all_masked.view(N, 1, 1, 1), 0.0)

        out = out.transpose(1, 2).reshape(N, T, D)
        return self.out_dropout(self.out_proj(out))


class ConformerFeedForward(nn.Module):
    """Pre-norm SiLU feed-forward sublayer for Conformer Macaron blocks."""

    def __init__(
        self,
        d_model: int,
        dim_feedforward: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dim_feedforward),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConformerConvModule(nn.Module):
    """Conformer depthwise-separable temporal convolution module.

    Operates on batch-first tensors of shape (N, T, d_model).
    """

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 31,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert (
            kernel_size >= 1 and kernel_size % 2 == 1
        ), "conv_kernel_size must be a positive odd integer"

        self.layer_norm = nn.LayerNorm(d_model)
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.depthwise_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.activation = nn.SiLU()
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.layer_norm(x).transpose(1, 2)  # (N, D, T)
        x = self.glu(self.pointwise_conv1(x))
        if key_padding_mask is not None and key_padding_mask.any():
            x = x.masked_fill(key_padding_mask.unsqueeze(1), 0.0)
        x = self.depthwise_conv(x)
        x = self.batch_norm(x)
        x = self.activation(x)
        x = self.dropout(self.pointwise_conv2(x))
        if key_padding_mask is not None and key_padding_mask.any():
            x = x.masked_fill(key_padding_mask.unsqueeze(1), 0.0)
        return x.transpose(1, 2)  # (N, T, D)


class ConformerBlock(nn.Module):
    """A single Conformer block (Gulati et al., 2020) using RoPE SDPA:
    0.5*FFN -> MHSA (RoPE) -> ConvModule -> 0.5*FFN -> LayerNorm.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ffn1 = ConformerFeedForward(d_model, dim_feedforward, dropout)
        self.attn_norm = nn.LayerNorm(d_model)
        self.self_attn = RotaryMultiheadSelfAttention(d_model, nhead, dropout)
        self.conv_module = ConformerConvModule(d_model, conv_kernel_size, dropout)
        self.ffn2 = ConformerFeedForward(d_model, dim_feedforward, dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        x = x + self.self_attn(self.attn_norm(x), key_padding_mask=key_padding_mask)
        x = x + self.conv_module(x, key_padding_mask=key_padding_mask)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)


class ConformerEncoder(nn.Module):
    """Conformer encoder for time-first EMG feature sequences of shape
    (T, N, num_features), with a 2-layer Conv1d temporal subsampling stem
    and overlap-chunked evaluation for whole-session test recordings.

    Args:
        num_features (int): Input feature dimension (e.g., 2 * mlp_features[-1]).
        d_model (int): Conformer model dimension. (default: 256)
        nhead (int): Number of attention heads. (default: 4)
        num_layers (int): Number of Conformer blocks. (default: 4)
        dim_feedforward (int): Hidden dimension of each Macaron FFN.
            (default: 1024)
        conv_kernel_size (int): Kernel size of the depthwise conv module
            (must be odd). (default: 31)
        dropout (float): Dropout probability. (default: 0.1)
        downsample_stride (int): Temporal stride of the second Conv1d layer
            in the subsampling stem. (default: 2)
        stem_kernel_size (int): Kernel size of the Conv1d subsampling stem
            (must be odd). (default: 5)
        eval_chunk_size (int | None): Core chunk length (in post-subsampling
            frames) for overlap-chunked evaluation. Set None to disable.
            (default: 250)
        eval_chunk_context (int): Extra context frames on each side of each
            eval chunk, discarded after encoding. (default: 32)
    """

    def __init__(
        self,
        num_features: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
        downsample_stride: int = 2,
        stem_kernel_size: int = 5,
        eval_chunk_size: int | None = 250,
        eval_chunk_context: int = 32,
    ) -> None:
        super().__init__()
        assert downsample_stride >= 1, "downsample_stride must be >= 1"
        assert (
            stem_kernel_size >= 1 and stem_kernel_size % 2 == 1
        ), "stem_kernel_size must be a positive odd integer"
        if eval_chunk_size is not None:
            assert eval_chunk_size > 0, "eval_chunk_size must be positive"
        assert eval_chunk_context >= 0, "eval_chunk_context must be non-negative"

        self.d_model = d_model
        self.downsample_stride = downsample_stride
        self.stem_kernel_size = stem_kernel_size
        self.stem_padding = stem_kernel_size // 2
        self.eval_chunk_size = eval_chunk_size
        self.eval_chunk_context = eval_chunk_context

        self.stem_conv1 = nn.Conv1d(
            in_channels=num_features,
            out_channels=d_model,
            kernel_size=stem_kernel_size,
            stride=1,
            padding=self.stem_padding,
        )
        self.stem_conv2 = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=stem_kernel_size,
            stride=downsample_stride,
            padding=self.stem_padding,
        )
        self.stem_act = nn.GELU()
        self.stem_norm = nn.LayerNorm(d_model)
        self.stem_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            [
                ConformerBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    conv_kernel_size=conv_kernel_size,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """Compute exact post-subsampling sequence lengths."""
        return (
            torch.div(
                input_lengths + 2 * self.stem_padding - self.stem_kernel_size,
                self.downsample_stride,
                rounding_mode="floor",
            )
            + 1
        )

    def _encode_sequence(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask)
        return x

    def forward(
        self,
        inputs: torch.Tensor,
        input_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # (T, N, num_features) -> (N, num_features, T)
        x = inputs.permute(1, 2, 0)

        in_mask: torch.Tensor | None = None
        if input_lengths is not None:
            T_in = x.size(2)
            in_mask = (
                torch.arange(T_in, device=x.device).unsqueeze(0)
                >= input_lengths.to(device=x.device).unsqueeze(1)
            )
            if in_mask.any():
                x = x.masked_fill(in_mask.unsqueeze(1), 0.0)

        x = self.stem_act(self.stem_conv1(x))
        if in_mask is not None and in_mask.any():
            x = x.masked_fill(in_mask.unsqueeze(1), 0.0)

        x = self.stem_act(self.stem_conv2(x))
        x = x.transpose(1, 2)  # (N, T_out, d_model)
        x = self.stem_dropout(self.stem_norm(x))

        T_out = x.size(1)
        key_padding_mask: torch.Tensor | None = None
        if input_lengths is not None:
            out_lengths = self.output_lengths(input_lengths).to(device=x.device)
            key_padding_mask = (
                torch.arange(T_out, device=x.device).unsqueeze(0)
                >= out_lengths.unsqueeze(1)
            )

        if (
            not self.training
            and self.eval_chunk_size is not None
            and T_out > self.eval_chunk_size
        ):
            chunks: list[torch.Tensor] = []
            for start in range(0, T_out, self.eval_chunk_size):
                end = min(start + self.eval_chunk_size, T_out)
                in_start = max(0, start - self.eval_chunk_context)
                in_end = min(T_out, end + self.eval_chunk_context)

                chunk_x = x[:, in_start:in_end, :]
                chunk_mask = (
                    key_padding_mask[:, in_start:in_end]
                    if key_padding_mask is not None
                    else None
                )
                chunk_out = self._encode_sequence(chunk_x, chunk_mask)
                chunks.append(chunk_out[:, start - in_start : end - in_start, :])
            x = torch.cat(chunks, dim=1)
        else:
            x = self._encode_sequence(x, key_padding_mask)

        return x.transpose(0, 1)  # (T_out, N, d_model)

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio


TTransformIn = TypeVar("TTransformIn")
TTransformOut = TypeVar("TTransformOut")
Transform = Callable[[TTransformIn], TTransformOut]


@dataclass
class ToTensor:
    """Extracts the specified ``fields`` from a numpy structured array
    and stacks them into a ``torch.Tensor``.

    Following TNC convention as a default, the returned tensor is of shape
    (time, field/batch, electrode_channel).

    Args:
        fields (list): List of field names to be extracted from the passed in
            structured numpy ndarray.
        stack_dim (int): The new dimension to insert while stacking
            ``fields``. (default: 1)
    """

    fields: Sequence[str] = ("emg_left", "emg_right")
    stack_dim: int = 1

    def __call__(self, data: np.ndarray) -> torch.Tensor:
        return torch.stack(
            [torch.as_tensor(data[f]) for f in self.fields], dim=self.stack_dim
        )


@dataclass
class Lambda:
    """Applies a custom lambda function as a transform.

    Args:
        lambd (lambda): Lambda to wrap within.
    """

    lambd: Transform[Any, Any]

    def __call__(self, data: Any) -> Any:
        return self.lambd(data)


@dataclass
class ForEach:
    """Applies the provided ``transform`` over each item of a batch
    independently. By default, assumes the input is of shape (T, N, ...).

    Args:
        transform (Callable): The transform to apply to each batch item of
            the input tensor.
        batch_dim (int): The bach dimension, i.e., the dim along which to
            unstack/unbind the input tensor prior to mapping over
            ``transform`` and restacking. (default: 1)
    """

    transform: Transform[torch.Tensor, torch.Tensor]
    batch_dim: int = 1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [self.transform(t) for t in tensor.unbind(self.batch_dim)],
            dim=self.batch_dim,
        )


@dataclass
class Compose:
    """Compose a chain of transforms.

    Args:
        transforms (list): List of transforms to compose.
    """

    transforms: Sequence[Transform[Any, Any]]

    def __call__(self, data: Any) -> Any:
        for transform in self.transforms:
            data = transform(data)
        return data


@dataclass
class RandomBandRotation:
    """Applies band rotation augmentation by shifting the electrode channels
    by an offset value randomly chosen from ``offsets``. By default, assumes
    the input is of shape (..., C).

    NOTE: If the input is 3D with batch dim (TNC), then this transform
    applies band rotation for all items in the batch with the same offset.
    To apply different rotations each batch item, use the ``ForEach`` wrapper.

    Args:
        offsets (list): List of integers denoting the offsets by which the
            electrodes are allowed to be shift. A random offset from this
            list is chosen for each application of the transform.
        channel_dim (int): The electrode channel dimension. (default: -1)
    """

    offsets: Sequence[int] = (-1, 0, 1)
    channel_dim: int = -1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        offset = np.random.choice(self.offsets) if len(self.offsets) > 0 else 0
        return tensor.roll(offset, dims=self.channel_dim)


@dataclass
class TemporalAlignmentJitter:
    """Applies a temporal jittering augmentation that randomly jitters the
    alignment of left and right EMG data by up to ``max_offset`` timesteps.
    The input must be of shape (T, ...).

    Args:
        max_offset (int): The maximum amount of alignment jittering in terms
            of number of timesteps.
        stack_dim (int): The dimension along which the left and right data
            are stacked. See ``ToTensor()``. (default: 1)
    """

    max_offset: int
    stack_dim: int = 1

    def __post_init__(self) -> None:
        assert self.max_offset >= 0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        assert tensor.shape[self.stack_dim] == 2
        left, right = tensor.unbind(self.stack_dim)

        offset = np.random.randint(-self.max_offset, self.max_offset + 1)
        if offset > 0:
            left = left[offset:]
            right = right[:-offset]
        if offset < 0:
            left = left[:offset]
            right = right[-offset:]

        return torch.stack([left, right], dim=self.stack_dim)


@dataclass
class LogSpectrogram:
    """Creates log10-scaled spectrogram from an EMG signal. In the case of
    multi-channeled signal, the channels are treated independently.
    The input must be of shape (T, ...) and the returned spectrogram
    is of shape (T, ..., freq).

    Args:
        n_fft (int): Size of FFT, creates n_fft // 2 + 1 frequency bins.
            (default: 64)
        hop_length (int): Number of samples to stride between consecutive
            STFT windows. (default: 16)
    """

    n_fft: int = 64
    hop_length: int = 16

    def __post_init__(self) -> None:
        self.spectrogram = torchaudio.transforms.Spectrogram(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            normalized=True,
            # Disable centering of FFT windows to avoid padding inconsistencies
            # between train and test (due to differing window lengths), as well
            # as to be more faithful to real-time/streaming execution.
            center=False,
        )

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.movedim(0, -1)  # (T, ..., C) -> (..., C, T)
        spec = self.spectrogram(x)  # (..., C, freq, T)
        logspec = torch.log10(spec + 1e-6)  # (..., C, freq, T)
        return logspec.movedim(-1, 0)  # (T, ..., C, freq)


@dataclass
class SpecAugment:
    """Applies time and frequency masking as per the paper
    "SpecAugment: A Simple Data Augmentation Method for Automatic Speech
    Recognition, Park et al" (https://arxiv.org/abs/1904.08779).

    Args:
        n_time_masks (int): Maximum number of time masks to apply,
            uniformly sampled from 0. (default: 0)
        time_mask_param (int): Maximum length of each time mask,
            uniformly sampled from 0. (default: 0)
        iid_time_masks (int): Whether to apply different time masks to
            each band/channel (default: True)
        n_freq_masks (int): Maximum number of frequency masks to apply,
            uniformly sampled from 0. (default: 0)
        freq_mask_param (int): Maximum length of each frequency mask,
            uniformly sampled from 0. (default: 0)
        iid_freq_masks (int): Whether to apply different frequency masks to
            each band/channel (default: True)
        mask_value (float | None): Value to assign to the masked columns.
            If None, fills masked regions with the per-sample spectrogram mean.
            (default: 0.)
    """

    n_time_masks: int = 0
    time_mask_param: int = 0
    iid_time_masks: bool = True
    n_freq_masks: int = 0
    freq_mask_param: int = 0
    iid_freq_masks: bool = True
    mask_value: float | None = 0.0

    def __post_init__(self) -> None:
        self.time_mask = torchaudio.transforms.TimeMasking(
            self.time_mask_param, iid_masks=self.iid_time_masks
        )
        self.freq_mask = torchaudio.transforms.FrequencyMasking(
            self.freq_mask_param, iid_masks=self.iid_freq_masks
        )

    def __call__(self, specgram: torch.Tensor) -> torch.Tensor:
        # (T, ..., C, freq) -> (..., C, freq, T)
        x = specgram.movedim(0, -1)
        fill_value = (
            float(x.mean().item()) if self.mask_value is None else self.mask_value
        )

        # Time masks
        n_t_masks = np.random.randint(self.n_time_masks + 1)
        for _ in range(n_t_masks):
            x = self.time_mask(x, mask_value=fill_value)

        # Frequency masks
        n_f_masks = np.random.randint(self.n_freq_masks + 1)
        for _ in range(n_f_masks):
            x = self.freq_mask(x, mask_value=fill_value)

        # (..., C, freq, T) -> (T, ..., C, freq)
        return x.movedim(-1, 0)


@dataclass
class FractionalBandRotation:
    """Applies continuous circular band rotation by linearly interpolating
    adjacent electrode channels. Intended to be wrapped with ``ForEach`` so
    left and right wristbands rotate independently.

    Args:
        max_shift (float): Maximum absolute rotation in electrode units
            (e.g., 1.0 corresponds to +/-22.5 deg for a 16-electrode band).
            (default: 1.0)
        channel_dim (int): The electrode channel dimension. (default: -1)
        p (float): Probability of applying the rotation. (default: 1.0)
    """

    max_shift: float = 1.0
    channel_dim: int = -1
    p: float = 1.0

    def __post_init__(self) -> None:
        assert self.max_shift >= 0.0
        assert 0.0 <= self.p <= 1.0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.max_shift == 0.0 or torch.rand(1).item() > self.p:
            return tensor
        shift = float(torch.empty(1).uniform_(-self.max_shift, self.max_shift).item())
        lo = math.floor(shift)
        alpha = shift - lo
        return (1.0 - alpha) * tensor.roll(lo, dims=self.channel_dim) + (
            alpha * tensor.roll(lo + 1, dims=self.channel_dim)
        )


@dataclass
class RandomAmplitudeScaling:
    """Applies random per-band and per-channel gain jitter to time-domain EMG
    signals of shape (T, bands, channels), simulating cross-session skin-electrode
    impedance and strap tension changes.

    Args:
        band_scale_range (Sequence[float]): (min, max) multiplicative gain per band.
            (default: (0.8, 1.2))
        channel_scale_range (Sequence[float]): (min, max) multiplicative gain per
            electrode channel. (default: (0.9, 1.1))
        p (float): Probability of applying scaling. (default: 0.8)
    """

    band_scale_range: Sequence[float] = (0.8, 1.2)
    channel_scale_range: Sequence[float] = (0.9, 1.1)
    p: float = 0.8

    def __post_init__(self) -> None:
        assert len(self.band_scale_range) == 2
        assert 0.0 < self.band_scale_range[0] <= self.band_scale_range[1]
        assert len(self.channel_scale_range) == 2
        assert 0.0 < self.channel_scale_range[0] <= self.channel_scale_range[1]
        assert 0.0 <= self.p <= 1.0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return tensor
        _, B, C = tensor.shape
        b_lo, b_hi = self.band_scale_range
        c_lo, c_hi = self.channel_scale_range
        band_gain = torch.empty(
            (1, B, 1), device=tensor.device, dtype=tensor.dtype
        ).uniform_(b_lo, b_hi)
        chan_gain = torch.empty(
            (1, B, C), device=tensor.device, dtype=tensor.dtype
        ).uniform_(c_lo, c_hi)
        return tensor * band_gain * chan_gain


@dataclass
class AdditiveGaussianNoise:
    """Adds per-channel Gaussian noise scaled to each channel's standard
    deviation for time-domain EMG signals of shape (T, ...).

    Args:
        noise_level_range (Sequence[float]): (min, max) noise standard deviation
            relative to each channel's standard deviation. (default: (0.01, 0.08))
        p (float): Probability of applying noise. (default: 0.5)
    """

    noise_level_range: Sequence[float] = (0.01, 0.08)
    p: float = 0.5

    def __post_init__(self) -> None:
        assert len(self.noise_level_range) == 2
        assert 0.0 <= self.noise_level_range[0] <= self.noise_level_range[1]
        assert 0.0 <= self.p <= 1.0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return tensor
        lo, hi = self.noise_level_range
        scale = float(torch.empty(1).uniform_(lo, hi).item())
        ch_std = tensor.std(dim=0, keepdim=True).clamp(min=1e-6)
        return tensor + torch.randn_like(tensor) * (scale * ch_std)


@dataclass
class RandomChannelDropout:
    """Randomly zeroes up to ``max_channels`` electrode channels per band
    for time-domain EMG signals of shape (T, bands, channels), simulating
    loose or dry electrodes.

    Args:
        max_channels (int): Maximum number of channels to drop per band.
            (default: 2)
        p (float): Probability of applying channel dropout. (default: 0.5)
    """

    max_channels: int = 2
    p: float = 0.5

    def __post_init__(self) -> None:
        assert self.max_channels >= 0
        assert 0.0 <= self.p <= 1.0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.max_channels == 0 or torch.rand(1).item() > self.p:
            return tensor
        out = tensor.clone()
        _, B, C = out.shape
        max_drop = min(self.max_channels, C)
        for b in range(B):
            n_drop = int(torch.randint(0, max_drop + 1, (1,)).item())
            if n_drop > 0:
                idx = torch.randperm(C, device=out.device)[:n_drop]
                out[:, b, idx] = 0.0
        return out


@dataclass
class SpectrogramTimeStretch:
    """Randomly stretches or compresses a spectrogram along the time axis
    via linear interpolation (CTC-safe typing speed perturbation).

    Args:
        rate_range (Sequence[float]): (min, max) time-length multiplier.
            (default: (0.9, 1.1))
        p (float): Probability of applying time stretching. (default: 0.5)
    """

    rate_range: Sequence[float] = (0.9, 1.1)
    p: float = 0.5

    def __post_init__(self) -> None:
        assert len(self.rate_range) == 2
        assert 0.0 < self.rate_range[0] <= self.rate_range[1]
        assert 0.0 <= self.p <= 1.0

    def __call__(self, specgram: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return specgram
        T = specgram.shape[0]
        trailing_shape = specgram.shape[1:]
        lo, hi = self.rate_range
        rate = float(torch.empty(1).uniform_(lo, hi).item())
        new_T = max(1, int(round(T * rate)))
        if new_T == T:
            return specgram
        x = specgram.reshape(T, -1).transpose(0, 1).unsqueeze(0)  # (1, D, T)
        x = F.interpolate(x, size=new_T, mode="linear", align_corners=False)
        return x.squeeze(0).transpose(0, 1).reshape(new_T, *trailing_shape)


@dataclass
class SpectralTilt:
    """Applies a random linear tilt across log-spectrogram frequency bins,
    simulating muscle fatigue and electrode-skin impedance spectral shifts.

    Args:
        max_tilt (float): Maximum absolute tilt in log10 units from DC to Nyquist.
            (default: 0.25)
        p (float): Probability of applying spectral tilt. (default: 0.5)
    """

    max_tilt: float = 0.25
    p: float = 0.5

    def __post_init__(self) -> None:
        assert self.max_tilt >= 0.0
        assert 0.0 <= self.p <= 1.0

    def __call__(self, specgram: torch.Tensor) -> torch.Tensor:
        if self.max_tilt == 0.0 or torch.rand(1).item() > self.p:
            return specgram
        F_bins = specgram.shape[-1]
        slope = float(torch.empty(1).uniform_(-self.max_tilt, self.max_tilt).item())
        ramp = (
            torch.linspace(
                -0.5, 0.5, F_bins, device=specgram.device, dtype=specgram.dtype
            )
            * slope
        )
        return specgram + ramp

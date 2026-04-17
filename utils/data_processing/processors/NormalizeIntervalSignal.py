import numpy as np
import torch
import torchio
from torchio.transforms import Transform


class NormalizeIntervalSignal(Transform):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def apply_transform(self, subject):
        images_dict = subject.get_images_dict()
        signals = images_dict["signals"].numpy()
        signals = self.normalize_signals(signals)
        subject.add_image(torchio.Image(tensor=torch.Tensor(signals)), "signals")
        return subject

    @staticmethod
    def normalize_signals(signals):

        max_signal = np.max(signals)
        min_signal = np.min(signals)

        signal_norm = (signals - min_signal)/(max_signal - min_signal)

        return signal_norm

import numpy as np
import torch
import torchio
from torchio.transforms import Transform


class ClipSignals(Transform):

    def __init__(self, clip_min, clip_max, **kwargs):
        self.clip_min = clip_min
        self.clip_max = clip_max
        super().__init__(**kwargs)

    def apply_transform(self, subject):
        """
        clip signals Image of subject
        Args:
            subject: Subject

        Returns:
            subject: Subject
        """
        images_dict = subject.get_images_dict()
        signals = images_dict['signals'].numpy()
        signals = self.clip_signals(signals, self.clip_min, self.clip_max)
        subject.add_image(torchio.Image(tensor=torch.Tensor(signals)), 'signals')

        return subject

    @staticmethod
    def clip_signals(signals, clip_min, clip_max):
        """
         clip signals
         Args:
             signals: signals array to normalize
             clip_min: threshold below which signals are clipped
             clip_max: threshold above which signals are clipped

         Returns:
             clipped_signals: clipped signals array

         """

        return np.clip(signals, clip_min, clip_max)



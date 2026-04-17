import torch
import torchio
import numpy as np

from torchio.transforms import Transform


class SignalToConc(Transform):

    def __init__(self, TR, flip_angle, relaxivity, R1=None, S0_timepoints=2, **kwargs):
        self.S0_timepoints = S0_timepoints
        self.TR = TR
        self.R1 = R1
        self.flip_angle = flip_angle
        self.relaxivity = relaxivity
        super().__init__(**kwargs)

    def apply_transform(self, subject):
        """
        Args:
            subject: Subject

        Returns:
            subject: Subject
        """
        images_dict = subject.get_images_dict()
        signals = images_dict['signals'].numpy()
        try:
            t1_map = images_dict['t1_map'].numpy()
            conc = self.signals_to_conc_withT1map(signals, t1_map)
        except KeyError:
            conc = self.signals_to_conc_withoutT1map(signals)
        subject.add_image(torchio.Image(tensor=torch.Tensor(conc)), 'signals')
        return subject

    def signals_to_conc_withT1map(self, signals, t1_map):
        """
         Args:
             signals:

         Returns:
             :

         """
        S0 = np.average(signals[0:self.S0_timepoints, ...], axis=0)
        r1eff = dce_to_r1eff_OGC(signals, S0, t1_map, self.TR, self.flip_angle)
        conc = r1eff_to_conc(r1eff, t1_map, self.relaxivity)
        return conc

    def signals_to_conc_withoutT1map(self, signals):
        """
         Args:
             signals:

         Returns:
             :

         """
        S0 = np.average(signals[0:self.S0_timepoints, ...], axis=0)
        r1eff = dce_to_r1eff_OGC(signals, S0, self.R1, self.TR, self.flip_angle)
        conc = r1eff_to_conc(r1eff, self.R1, self.relaxivity)
        return conc



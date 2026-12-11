from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


class HybridizationKinetics:
    """DNA-DNA association rate constants from FRET kinetics traces.

    With the acceptor strand in excess, the unhybridized fraction decays as
    1 / (1 + k * [acceptor] * t), so for the normalized fluorescence f = I_t / I_eq

        k_t = f / ((1 - f) * t * [acceptor]).

    The traces are denoised with a Savitzky-Golay filter first, and the rate constant
    is the weighted mean of k_t, assuming a 10 % relative error on I_t and on I_eq.
    """

    SAVGOL_WINDOW = 37
    SAVGOL_POLYORDER = 2
    RELATIVE_INTENSITY_ERROR = 0.1

    def __init__(self, folder_path):

        self.folder_path = Path(folder_path)
        self.conditions = pd.read_csv(self.folder_path / 'conditions.csv')

        self.traces = {}
        rates = []
        for _, row in self.conditions.iterrows():
            trace = self.read_trace(row['file'])
            k, k_err = self.calculate_rate_constant(trace, row['acceptor [nM]'] * 1e-9)
            trace['fit'] = self.model(trace['t [s]'], k, row['acceptor [nM]'] * 1e-9)
            self.traces[row['crowder']] = trace
            rates.append({'crowder': row['crowder'], 'k [1/(M s)]': k, 'k_err [1/(M s)]': k_err})

        self.rate_constants = self.conditions.merge(pd.DataFrame(rates), on='crowder')

    def read_trace(self, file_name):

        # utf-8-sig drops the byte-order mark the instrument export starts with
        df = pd.read_csv(self.folder_path / file_name, names=['t [s]', 'I'], encoding='utf-8-sig')
        df['I_denoised'] = savgol_filter(df['I'], window_length=self.SAVGOL_WINDOW,
                                         polyorder=self.SAVGOL_POLYORDER)
        return df

    @staticmethod
    def model(t, k, c_acceptor, I_eq=1):

        x = k * c_acceptor * t
        return I_eq * x / (1 + x)

    def calculate_rate_constant(self, trace, c_acceptor, I_eq=1):

        # t = 0 carries no information on k and would divide by zero
        trace = trace[trace['t [s]'] > 0]
        I, t = trace['I_denoised'], trace['t [s]']

        k_t = I / (I_eq * (I_eq - I) * t * c_acceptor)

        dk_dI = 1 / (t * c_acceptor * (I_eq - I) ** 2)
        dk_dIeq = I * (I - 2 * I_eq) / (I_eq ** 2 * t * c_acceptor * (I_eq - I) ** 2)
        k_t_err = np.sqrt((dk_dI * self.RELATIVE_INTENSITY_ERROR * I) ** 2
                          + (dk_dIeq * self.RELATIVE_INTENSITY_ERROR * I_eq) ** 2)

        weights = 1 / k_t_err ** 2
        k = np.sum(k_t * weights) / np.sum(weights)
        k_err = np.sqrt(1 / np.sum(weights))

        return k, k_err


if '__main__' == __name__:

    kinetics = HybridizationKinetics('../source_data/HybridizationKinetics')
    print(kinetics.rate_constants)

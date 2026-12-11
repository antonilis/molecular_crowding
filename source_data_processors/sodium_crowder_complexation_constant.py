import os
import sys
from pathlib import Path
import pandas as pd
import uncertainties as unc
from scipy.optimize import least_squares

try:
    import utils as uts
except ModuleNotFoundError:
    # Allow running this file directly by adding the project root to sys.path.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import utils as uts
import numpy as np



class SodiumComplexation:

    # Smallest crowder whose fitted n*beta enters the kappa fit (see fit_n_complexation_slope).
    KAPPA_MIN_MW = 400
    # Sensitivity variant of the free-Na+ friction (see analyze_raw_data).
    REFERENCE_CROWDER = 'PEG200'
    REFERENCE_FREE_COLUMN = 'D_Na_[um2/s] ref PEG200'
    REFERENCE_BETA_COLUMN = 'n Beta ref PEG200 [1/M]'

    def __init__(self, path, calculate=True):

        self.path = path
        self.raw_data = None
        self.D_Na0 = None
        self.analyzed_data = None
        self.n_complexation = None

        self.n_complexation_reference = None

        if calculate:
            self.read_data()
            self.analyze_raw_data()
            self.n_complexation = self.fit_n_complexation_slope()
            self.n_complexation_reference = self.fit_n_complexation_slope(self.REFERENCE_BETA_COLUMN)

    def read_data(self):

        combined_list = []
        files = [f for f in os.listdir(self.path) if f.endswith('.csv')]

        for file in files:
            file_path = os.path.join(self.path, file)
            var_name = os.path.splitext(file)[0]
            df = pd.read_csv(file_path)
            df['crowder'] = var_name
            combined_list.append(df)

        raw_data = pd.concat(combined_list, ignore_index=True)

        raw_data = uts.combine_to_ufloat(raw_data, 'D_Na_[um2/s]', 'D_Na_err_[um2/s]', 'D_Na_uf_[um2/s]')

        self.D_Na0 = raw_data[raw_data['wt_%'] == 0]['D_Na_[um2/s]'].mean()

        raw_data.dropna(ignore_index=True, inplace=True)

        self.raw_data = uts.combine_to_ufloat(raw_data, 'D_crowder_[um2/s]', 'D_crowder_err_[um2/s]',
                                              'D_crowder_uf_[um2/s]')

        return self.raw_data

    @staticmethod
    def calculate_solution_properties(df):

        df = pd.merge(df, uts.crowders_properties(), left_on='crowder', right_index=True)

        df['density'] = 0.997 + 0.0017441 * df['wt_%']

        mass_conc = df['wt_%'] * df['density'] / 100  # g/cm3
        molar_conc = mass_conc * 1000 / df['MW_[g/mol]']  # mol/L (M)

        df['mass concentration [g/cm3]'] = mass_conc
        df['concentration [M]'] = molar_conc
        df['monomers concentration [M]'] = molar_conc * df['No_mono']

        return df



    def calculate_viscosity_correction(self, df):

        # Nanoviscosity of Wisniewska et al., Polymer 55, 4651 (2014),
        # doi:10.1016/j.polymer.2014.07.029: eta/eta0 = exp[b (R_eff/xi)^a],
        # with a = 1.29 below and a = 0.78 above the entanglement onset R_eff = xi.

        # hydrodynamic radius of free sodium, from its diffusivity in buffer
        rh = uts.calculate_hydrodynamic_radius(self.D_Na0)

        b = 1.75

        df['ksi'] = uts.correlation_length(
            df['Rg_[nm]'], df['mass concentration [g/cm3]'] / df['c*_[g/cm3]']
        )
        df['Reff'] = np.sqrt(df['Rh_[nm]'] ** 2 * rh ** 2 / (df['Rh_[nm]'] ** 2 + rh ** 2))

        ratio = df['Reff'] / df['ksi']
        a = np.where(ratio < 1, 1.29, 0.78)

        df['D_Na_[um2/s] corr'] = self.D_Na0 / np.exp(b * ratio ** a)

        return df

    @staticmethod
    def model_for_fit(x, D_Na, D_crowder, alpha):
        return (D_Na + D_crowder * alpha * x) / (1 + alpha * x)

    def residual(self, alpha, x, y, D_Na, D_crowder, y_err):
        model = self.model_for_fit(x, D_Na, D_crowder, alpha[0])
        return (model - y) / y_err

    def equillibrium_constant_fit(self, df, free_column='D_Na_[um2/s] corr', out_column='n Beta [1/M]'):
        """Fit n*beta of every crowder, with the free-Na+ diffusivity taken from free_column."""
        fit_results = {}

        for crowder in df['crowder'].unique():
            data = df[df['crowder'] == crowder]

            # The buffer row contains no crowder, so it constrains nothing in the
            # complexation model and is left out of the fit.
            data = data[
                (data['concentration [M]'].astype(float) > 0)
                & (data['wt_%'].astype(float) > 0)
            ]

            if len(data) < 2:
                continue

            x_data = data['concentration [M]'].values
            y_data, y_err = uts.get_float_uncertainty(data['D_Na_uf_[um2/s]'])

            # Free sodium is already slowed down by the nanoviscosity of the crowder
            # solution, so the concentration-dependent corrected diffusivity is used
            # here rather than the single value measured in buffer. Using the buffer
            # value instead attributes the viscous slowdown to complexation and
            # overestimates n*beta.
            D_Na = data[free_column].values
            D_crowder, _ = uts.get_float_uncertainty(data['D_crowder_uf_[um2/s]'])

            res = least_squares(
                self.residual,
                x0=[0.1],
                args=(x_data, y_data, D_Na, D_crowder, y_err)
            )

            alpha_fit = res.x[0]

            # obliczanie bledu
            chi2 = 2 * res.cost
            dof = len(y_data) - len(res.x)
            sigma2 = chi2 / dof
            cov = np.linalg.inv(res.jac.T @ res.jac) * sigma2
            alpha_err = np.sqrt(cov[0, 0])

            # ufloat
            alpha_uf = unc.ufloat(alpha_fit, alpha_err)

            y_model = self.model_for_fit(x_data, D_Na, D_crowder, alpha_fit)

            ss_res = np.sum((y_data - y_model) ** 2)
            ss_tot = np.sum((y_data - np.mean(y_data)) ** 2)
            r2 = 1 - ss_res / ss_tot
            redchi2 = chi2 / dof

            fit_results[crowder] = (alpha_uf, chi2, redchi2, r2)

        # The fitted value of a crowder is attached to all of its rows, including the
        # buffer row that was excluded from the fit itself.
        columns = ['n Beta [1/M]', 'chi2', 'redchi2', 'R^2']
        if out_column != 'n Beta [1/M]':
            columns = [out_column] + [f'{c} {out_column}' for c in columns[1:]]

        for position, column in enumerate(columns):
            df[column] = df['crowder'].map(
                lambda name: fit_results[name][position]
                if name in fit_results else np.nan
            )

        return df


    def analyze_raw_data(self):

        df = self.calculate_solution_properties(self.raw_data)

        df = self.calculate_viscosity_correction(df)

        df = self.equillibrium_constant_fit(df)

        # Sensitivity variant, used only for the uncertainty band of the electrostatic
        # term: free Na+ feels the friction it feels in PEG 200 at the same wt%
        # (PEG 200 does not bind Na+: it slows down exactly like the crowder itself).
        df[self.REFERENCE_FREE_COLUMN] = self.reference_free_diffusivity(df, self.REFERENCE_CROWDER)
        df = self.equillibrium_constant_fit(df, self.REFERENCE_FREE_COLUMN, self.REFERENCE_BETA_COLUMN)

        self.analyzed_data = df

        return self.analyzed_data

    def reference_free_diffusivity(self, df, reference):
        """Measured D_Na in the reference crowder, interpolated to the wt% of every row."""
        ref = df[df['crowder'] == reference].sort_values('wt_%')
        wt_ref = np.concatenate([[0.0], ref['wt_%'].to_numpy(dtype=float)])
        D_ref = np.concatenate([[self.D_Na0], ref['D_Na_[um2/s]'].to_numpy(dtype=float)])
        return np.interp(df['wt_%'].to_numpy(dtype=float), wt_ref, D_ref)


    def fit_points_and_curve(self, crowder, n_points=500):
        """Points used in the n*beta fit of one crowder and the smooth model curve.

        Returns (wt, D_Na_measured, D_Na_err, wt_curve, D_curve, n_beta). The curve uses
        the fitted n*beta of the processor; between the measured points the corrected
        free-Na+ diffusivity is interpolated and the crowder diffusivity is described by
        an exponential in wt%.
        """
        data = self.analyzed_data[self.analyzed_data['crowder'] == crowder]
        data = data[
            (data['concentration [M]'].astype(float) > 0)
            & (data['wt_%'].astype(float) > 0)
        ].sort_values('wt_%')

        wt = data['wt_%'].to_numpy(dtype=float)
        c = data['concentration [M]'].to_numpy(dtype=float)
        y, y_err = uts.get_float_uncertainty(data['D_Na_uf_[um2/s]'])
        D_crowder, _ = uts.get_float_uncertainty(data['D_crowder_uf_[um2/s]'])
        n_beta = data['n Beta [1/M]'].iloc[0]

        a, b, k, _ = uts.exponential_fit_with_r_squared(wt, D_crowder)
        wt_curve = np.linspace(wt.min(), wt.max(), n_points)
        c_curve = wt_curve / np.mean(wt / c)
        D_Na_free = np.interp(wt_curve, wt, data['D_Na_[um2/s] corr'].to_numpy(dtype=float))
        D_curve = self.model_for_fit(c_curve, D_Na_free, uts.exponential_model(wt_curve, a, b, k),
                                     n_beta.nominal_value)

        return wt, np.asarray(y), np.asarray(y_err), wt_curve, D_curve, n_beta

    def fit_n_complexation_slope(self, beta_column='n Beta [1/M]'):
        """Coupling per monomer kappa from n*beta = kappa * N, a line through zero.

        Only PEG with M >= KAPPA_MIN_MW enter the fit. For EG and PEG 200 the
        nanoviscosity formula underestimates the friction felt by free Na+ (Na+ slows
        down exactly like the crowder itself, which gives n*beta close to zero), so
        their fitted n*beta is a remnant of the correction, not coupling. Their
        coupling is taken from the line, kappa * N, like that of every other crowder.
        """

        per_crowder = (
            self.analyzed_data
            .drop_duplicates('crowder')
            .loc[lambda d: d['MW_[g/mol]'] >= self.KAPPA_MIN_MW]
            .dropna(subset=[beta_column])
        )

        x = per_crowder['No_mono'].to_numpy(dtype=float)
        y, y_err = uts.get_float_uncertainty(per_crowder[beta_column])

        # weighted least squares through zero
        weights = 1 / y_err ** 2
        a = np.sum(weights * x * y) / np.sum(weights * x ** 2)
        a_err = np.sqrt(1 / np.sum(weights * x ** 2))

        return unc.ufloat(a, a_err)

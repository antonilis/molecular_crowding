from source_data_processors.reacting_probes_equillibrium_constants import EquillibriumConstants
from source_data_processors.sodium_crowder_complexation_constant import SodiumComplexation
from source_data_processors.sodium_dependency import SodiumDependency
from source_data_processors import effective_volume as ev
from ssDNA_parameters import ssDNAParameters
from uncertainties import umath
import numpy as np
import utils as uts


class Data:

    def __init__(self, source_equillbrium_constants_path, source_complexation_data_path, source_sodium_dep):


        # Physical constants, useful mostly in jupyter
        self.eps = 8.8541878188e-12 * 81
        self.Na = 6.02214076e23
        self.qe = 1.60217663e-19
        self.kb = 1.380649e-23
        self.R = 8.31446261815324

        self.EquillbriumConstantsObj = EquillibriumConstants(source_equillbrium_constants_path)  # Here are done all the calculation for derivation of the ssDNA hybrydyzation reaction
        self.SodiumCrowderComplexationObj = SodiumComplexation(source_complexation_data_path) # Here are calculation regarding the sodium complexation
        self.ssDNA_dimensions = ssDNAParameters(13)  # Here are ssDNA WCM size parameters, for 13 bp
        self.SodiumDependencyObj = SodiumDependency(source_sodium_dep) # Here we read how the ssDNA eq. const. depends on the sodium concentration
        self.Hermans = ev.HermansExcludedVolume(13)  # depletion (excluded volume) model for the 13-bp duplex

        self.data = self.process_data()

    def calculate_free_ions(self, df, nBeta_col, col_c_Na, col_c_peg):
        Bn = df[nBeta_col]
        c_free = df[col_c_Na] / 1000 / (Bn * df[col_c_peg] + 1)  # Na+ in mM concentration

        return c_free * 1000

    def process_data(self):

        eq_data = self.EquillbriumConstantsObj.analyzed_data.copy()
        eq_data['nBeta_[1/M]'] = eq_data['No_mono'] * self.SodiumCrowderComplexationObj.n_complexation

        eq_data['Na_free_[mM]'] = self.calculate_free_ions(eq_data, 'nBeta_[1/M]', 'Na conc. [mM]', 'concentration [M]')
        eq_data['dG_Na_[kJ/mol]'] = self.SodiumDependencyObj.calculate_sodium_dG(eq_data['Na_free_[mM]'])

        eq_data['dG_exp_[kJ/mol]'] = - self.R * eq_data['T [K]'] * eq_data['K_uf [M]'].apply(
            lambda x: umath.log(x)) / 1000

        eq_data = self.calculate_electrostatic_terms(eq_data)
        eq_data = self.calculate_volume_terms(eq_data)

        return eq_data

    def calculate_electrostatic_terms(self, df):
        """Free energies relative to the buffer of the same series (crowder wt% = 0).

        ddG_elec = dG_Na(c_Na,eff) - dG_Na(c_Na,0) is split into the volume dilution of
        the buffer, dG_Na(c_Na) - dG_Na(c_Na,0), and the PEG-Na+ binding,
        dG_Na(c_Na,eff) - dG_Na(c_Na). The same term with kappa of the reference-friction
        variant (SodiumComplexation.n_complexation_reference) gives the sensitivity band.
        """
        buffer = df['crowder wt. [%]'] == 0
        dG_exp0 = df.loc[buffer].groupby('crowder')['dG_exp_[kJ/mol]'].first()
        c_Na0 = df.loc[buffer].groupby('crowder')['Na conc. [mM]'].first()

        dG_Na = self.SodiumDependencyObj.calculate_sodium_dG
        dG_Na0 = df['crowder'].map(c_Na0).apply(lambda c: dG_Na([c])[0])

        df['ddG_exp_[kJ/mol]'] = df['dG_exp_[kJ/mol]'] - df['crowder'].map(dG_exp0)
        df['c_EO_[M]'] = df['concentration [M]'] * df['No_mono']

        df['ddG_elec_[kJ/mol]'] = df['dG_Na_[kJ/mol]'] - dG_Na0
        df['ddG_elec_dilution_[kJ/mol]'] = dG_Na(df['Na conc. [mM]'].astype(float)) - dG_Na0
        df['ddG_elec_binding_[kJ/mol]'] = df['ddG_elec_[kJ/mol]'] - df['ddG_elec_dilution_[kJ/mol]']

        kappa_ref = self.SodiumCrowderComplexationObj.n_complexation_reference
        df['nBeta_ref_[1/M]'] = df['No_mono'] * kappa_ref
        df['Na_free_ref_[mM]'] = self.calculate_free_ions(df, 'nBeta_ref_[1/M]', 'Na conc. [mM]', 'concentration [M]')
        df['ddG_elec_ref_[kJ/mol]'] = dG_Na(df['Na_free_ref_[mM]']) - dG_Na0

        return df

    def calculate_volume_terms(self, df):
        """Residual free energy, net interaction volume and the Hermans depletion line."""

        wt = df['crowder wt. [%]'].astype(float)
        n_mono = df['No_mono'].astype(float)

        # mol EO per kg water
        df['monomolal_[mol/kg]'] = wt / (100 - wt) * 1000 / df['MW_[g/mol]'] * n_mono

        df['xi_[nm]'] = uts.correlation_length(df['Rg_[nm]'], df['c/c*'])

        # what is left after subtracting the electrostatic (Na+) term, relative to buffer
        df['rest_dG_[kJ/mol]'] = df['ddG_exp_[kJ/mol]'] - df['ddG_elec_[kJ/mol]']

        # osmotic pressure, only where Cohen's equation of state is applied
        pi = ev.cohen_osmotic_pressure(df['mass_concentration_[g/mL]'], n_mono, df['T [K]'].astype(float))
        df['pi_[Pa]'] = np.where(
            (df['MW_[g/mol]'] >= ev.OSMOTIC_MIN_MW) & (wt > 0), pi, np.nan
        )

        df['Veff_[nm3]'] = ev.effective_interaction_volume(df['rest_dG_[kJ/mol]'], df['pi_[Pa]'], self.Na)
        df['V_eff/(Rg xi RgssDNA)_[nm]'] = df['Veff_[nm3]'] / (
            df['Rg_[nm]'] * df['xi_[nm]'] * self.ssDNA_dimensions.ssDNA_parameters['Rg_nm']
        )

        # depletion (excluded volume) of Hermans: linear in monomolal, independent of M
        df['dG_Hermans_[kJ/mol]'] = self.Hermans.dG(df['monomolal_[mol/kg]'], df['T [K]'].astype(float), self.Na)

        # what neither electrostatics nor depletion accounts for (PEG-DNA contact)
        df['ddG_contact_[kJ/mol]'] = df['rest_dG_[kJ/mol]'] - df['dG_Hermans_[kJ/mol]']

        return df


if __name__ == '__main__':
    equillibrium_constans_path = 'source_data/MacromoleculeEquilibria_Crowding'
    complexation_data_path = 'source_data/IonCrowderComplexation/raw_data'
    sodium_path = 'source_data/IonStrengthDependency/Na_FRET.csv'

    data = Data(equillibrium_constans_path, complexation_data_path, sodium_path)

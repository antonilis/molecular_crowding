"""Osmotic pressure of PEG solutions, net PEG-DNA interaction volume and the
Hermans excluded-volume (depletion) prediction for the 13-bp duplex.

Sign convention: free energies of ASSOCIATION, negative = duplex stabilized.
"""
import numpy as np

# --------------------------------------------------------------------------------------
# Osmotic pressure: equation of state of Cohen, Podgornik, Hansen, Parsegian,
# J. Phys. Chem. B 113, 3709 (2009), doi:10.1021/jp806893a
# --------------------------------------------------------------------------------------
COHEN_V = 0.825  # mL/g
COHEN_ALPHA = 0.49
EO_MASS = 44  # g/mol, as in Cohen et al.
R_GAS = 8.31446261815324  # J/(mol K)

# Cohen's equation of state is used only for PEG in the semidilute-capable range.
OSMOTIC_MIN_MW = 3000


def cohen_osmotic_pressure(mass_concentration, n_monomers, temperature):
    """Osmotic pressure [Pa] of a PEG solution.

    mass_concentration in g/mL, n_monomers = degree of polymerization N,
    temperature in K. Reduced concentration x = c / c*_N with c*_N = N^(-4/5) / V.
    """
    n = np.asarray(n_monomers, dtype=float)
    x = np.asarray(mass_concentration, dtype=float) * COHEN_V / n ** (-4 / 5)
    return (R_GAS * temperature / (EO_MASS * COHEN_V)
            * (x + COHEN_ALPHA * x ** (9 / 4)) / n ** (9 / 5) * 1e6)


def effective_interaction_volume(dG_residual_kJ, osmotic_pressure_Pa, avogadro):
    """Net PEG-DNA interaction volume per duplex [nm^3], V_eff = -dG_res / Pi.

    Positive: PEG depleted more around the strands than around the duplex
    (depletion stabilizes). Negative: net excess of PEG at the strands.
    """
    return -dG_residual_kJ * 1000 / osmotic_pressure_Pa * 1e27 / avogadro


# --------------------------------------------------------------------------------------
# Hermans excluded volume, J. Chem. Phys. 77, 2193 (1982), in the form used by
# Knowles et al., PNAS 108, 12699 (2011), Eq. 12 and SI Eqs. S8-S10 and Table S2.
# Dilute limit: linear in the monomolal EO concentration, independent of M.
# --------------------------------------------------------------------------------------
HERMANS_KUHN_LENGTH_A = 11.9  # PEG Kuhn length l_k [A], Knowles et al. global fit
HERMANS_RISE_A = 3.4  # rise per base pair [A]
HERMANS_R_DUPLEX_A = 10.0  # duplex radius [A]
HERMANS_R_STRAND_A = 5.0  # single-strand radius [A]
WATER_DENSITY = 0.997  # kg/L, 25 C


def _hermans_C(p):
    s = np.sqrt(1 + p * p)
    return s ** 3 / (3 * p) - p * p / 3 + 2 / (3 * p) - s / p + np.log(p + s)


def _hermans_k(length, radius):
    p = length / radius
    return np.pi * p * radius / (6 * _hermans_C(p))


class HermansExcludedVolume:
    """Excluded volume of one EO segment at the duplex and at the two strands."""

    def __init__(self, n_bp, kuhn_length=HERMANS_KUHN_LENGTH_A):
        length = n_bp * HERMANS_RISE_A
        self.v_duplex = kuhn_length ** 2 * _hermans_k(length, HERMANS_R_DUPLEX_A)  # A^3
        self.v_strand = kuhn_length ** 2 * _hermans_k(length, HERMANS_R_STRAND_A)  # A^3
        # volume released on association, per EO segment [A^3]
        self.delta_V = 2 * self.v_strand - self.v_duplex

    def m_value(self, temperature, avogadro):
        """d(dG_assoc)/d(monomolal) [kJ/mol per mol EO/kg water], negative."""
        return (-R_GAS * temperature * WATER_DENSITY
                * self.delta_V * 1e-27 * avogadro / 1000)

    def dG(self, monomolal, temperature, avogadro):
        """Depletion contribution to the association free energy [kJ/mol]."""
        return self.m_value(temperature, avogadro) * np.asarray(monomolal, dtype=float)

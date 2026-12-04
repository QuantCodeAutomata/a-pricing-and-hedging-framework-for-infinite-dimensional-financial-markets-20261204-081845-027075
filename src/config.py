"""All experiment parameters as module-level variables.

Each variable has a comment with its meaning, unit and source. For parameters that were
reduced for run time, ``*_PAPER`` holds the value of the paper-scale configuration and
``*_RUN`` the executed one; ``--full`` of an experiment selects the paper-scale value.
The paper (Liu, "A Pricing and Hedging Framework for Infinite-Dimensional Financial
Markets") gives no numerical values for the synthetic instances; every value below is
an instantiation of the paper's abstract objects ("not specified in the paper").
"""

# ---------------------------------------------------------------- global
SEED = 20240601  # base seed of every experiment (not specified in the paper)
RESULTS_DIR = "results"  # output directory for aggregate tables and static figures
MC_Z = 4.0  # half-width in standard errors of a Monte Carlo acceptance band (not specified in the paper)
T_MATURITY = 1.0  # maturity T in years (Section 2; T = 1 in the experiment designs)

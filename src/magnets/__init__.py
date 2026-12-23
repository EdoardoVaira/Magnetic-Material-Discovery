"""Magnetic materials screening with periodic graph neural networks."""
import warnings

warnings.filterwarnings(
    "ignore",
    message=r"No data available for .*",
    module=r"pymatgen\.core\.periodic_table",
)
warnings.filterwarnings(
    "ignore",
    message=r"No Pauling electronegativity for .*",
    module=r"pymatgen\.core\.periodic_table",
)

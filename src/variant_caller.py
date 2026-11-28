"""
Placeholder variant calling and annotation.

Nothing is aligned or looked up: the five variants and their consequence labels
are fixed example rows that show the table shape a real caller would produce.
"""

import pandas as pd

EXAMPLE_VARIANTS = {
    'CHROM': ['chr1', 'chr1', 'chr2', 'chr3', 'chr4'],
    'POS': [1000, 2000, 3000, 4000, 5000],
    'REF': ['A', 'C', 'G', 'T', 'G'],
    'ALT': ['T', 'G', 'T', 'C', 'A'],
    'ANNOTATION': ['missense', 'synonymous', 'nonsense', 'intronic', 'splice_site'],
}


def example_annotated_variants() -> pd.DataFrame:
    """Fixed illustrative rows. Not derived from any reads or reference genome."""
    return pd.DataFrame(EXAMPLE_VARIANTS)

"""
Read filtering demo.

Applies length and quality thresholds to reads held in memory. It does NOT parse
FASTQ files: with no reads given it uses five built-in example reads.
"""

from typing import List, Optional

import pandas as pd

EXAMPLE_READS = ['ATCGGCTA', 'GCTATGCA', 'TGCAATCG', 'ATCG', 'GC']
EXAMPLE_QUALITIES = [34, 28, 38, 18, 12]


class DataPreprocessor:
    """Filters reads by length and mean quality."""

    def __init__(self, min_quality_score: int = 20, min_length: int = 4):
        self.min_quality_score = min_quality_score
        self.min_length = min_length

    def preprocess(self, sequences: Optional[List[str]] = None,
                   qualities: Optional[List[int]] = None) -> pd.DataFrame:
        if sequences is None and qualities is None:
            sequences, qualities = EXAMPLE_READS, EXAMPLE_QUALITIES
        if sequences is None or qualities is None or len(sequences) != len(qualities):
            raise ValueError("Give one quality score for every read.")

        records = [
            {'sequence': seq, 'quality_score': qual, 'length': len(seq)}
            for seq, qual in zip(sequences, qualities)
            if len(seq) >= self.min_length and qual >= self.min_quality_score
        ]
        print(f"[+] Retained {len(records)} / {len(sequences)} reads (Q >= {self.min_quality_score}).")
        return pd.DataFrame(records, columns=['sequence', 'quality_score', 'length'])

"""Run explicitly with RUN_GPU_TESTS=1; missing CUDA is a failure in that mode."""
import os
import numpy as np
import pytest

from aghmatrix_fast.reference import dense_vanraden
from aghmatrix_fast.pipeline import compute
from aghmatrix_fast.cli import main

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(
    os.environ.get("RUN_GPU_TESTS") != "1", reason="set RUN_GPU_TESTS=1 on CUDA hardware")]


def record(pos, gts, fmt="GT:GQ", alt="G"):
    return f"chr1\t{pos}\t.\tA\t{alt}\t.\tPASS\t.\t{fmt}\t" + "\t".join(gts)


ROWS = [
    record(1, ["0/0/0/0:20", "0/0/0/1:31", "0/0/1/1:42", "1/1/1/1:60"]),
    record(2, ["./././.:.", "0/0/0/1:40", "0/1/1/1:30", "1/1/1/1:55"]),
    record(3, ["./0/1/1", ".", "1/1/0/0", "0/0/0/0"], fmt="GT"),
    record(4, [".", ".", ".", "."], fmt="GT"),
    record(5, ["0/0/0/0"] * 4, fmt="GT"),
    record(6, ["0/1/1/1", "0/1/1/1", "./././.", "."], fmt="GT"),
]
DOSAGES = [[0, 1, 2, 4], [np.nan, 1, 3, 4], [np.nan, np.nan, 2, 0],
           [np.nan]*4, [0]*4, [3, 3, np.nan, np.nan]]


@pytest.mark.parametrize("batch_blocks,chunk_size,newline", [(1, 61, True),
                                                            (3, 89, False),
                                                            (2048, 127, True)])
def test_streaming_gpu_matches_reference(make_vcf, batch_blocks, chunk_size, newline):
    path = make_vcf(ROWS, chunk_size=chunk_size, newline=newline)
    names, actual, stats = compute(path, device=0, batch_blocks=batch_blocks)
    assert names == ["S3", "S1", "S2", "S4"]
    assert stats["markers"] == len(ROWS)
    assert stats["all_missing_markers"] == 1
    assert stats["missing_calls_nonempty_markers"] == 5
    assert stats["application_cpu_threads"] == 2
    np.testing.assert_allclose(actual, dense_vanraden(DOSAGES), rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(actual, actual.T)
    np.testing.assert_allclose(np.trace(actual), 3, atol=1e-12)


@pytest.mark.parametrize("bad_record,expected", [
    (record(7, ["0/0/0/2", "0/0/0/0", ".", "."], fmt="GT"), "tetraploid"),
    (record(7, ["0/0", "0/0/0/0", ".", "."], fmt="GT"), "tetraploid"),
    (record(7, ["0|0|0|0", "0/0/0/0", ".", "."], fmt="GT"), "tetraploid"),
    (record(7, ["1/1/1/1", ".", ".", "."], fmt="GT", alt="G,T"), "biallelic"),
    (record(7, ["0", "1", "2", "3"], fmt="DS"), "FORMAT"),
    (record(7, ["0/0/0/0", ".", "."], fmt="GT"), "column count"),
])
def test_unsupported_records_fail(make_vcf, bad_record, expected):
    path = make_vcf(ROWS + [bad_record], chunk_size=89)
    with pytest.raises(ValueError, match=expected):
        compute(path, batch_blocks=2)


def test_zero_variance_no_output(make_vcf, tmp_path):
    path = make_vcf([ROWS[3], ROWS[4]])
    out = tmp_path / "G.csv"
    assert main(["--vcf", str(path), "--gpu", "0", "--batch-blocks", "2",
                 "--output", str(out)]) == 1
    assert not out.exists()

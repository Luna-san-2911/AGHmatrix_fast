import csv
import numpy as np
import pytest
from aghmatrix_fast.reference import dense_vanraden, normalize
from aghmatrix_fast.cli import main, write_matrix


def test_formula_matches_explicit_sample_variances():
    x = np.array([[0, 1, 2, 4], [np.nan, 1, 3, 4], [0, 0, 0, 0],
                  [np.nan, np.nan, np.nan, np.nan], [3, np.nan, np.nan, np.nan]])
    # Explicitly impute each nonempty row, independent of the trace shortcut.
    rows = x[~np.isnan(x).all(axis=1)].copy()
    for row in rows:
        row[np.isnan(row)] = np.nanmean(row)
    centered = rows - rows.mean(axis=1, keepdims=True)
    expected = centered.T @ centered / np.var(rows, axis=1, ddof=1).sum()
    np.testing.assert_allclose(dense_vanraden(x), expected, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.trace(expected), 3)


def test_global_normalization_not_chromosome_average():
    x = np.array([[0, 4, 0], [0, 1, 2], [3, 3, 4]])
    z = x - x.mean(axis=1, keepdims=True)
    result = normalize(z[:1].T @ z[:1] + z[1:].T @ z[1:])
    np.testing.assert_allclose(result, dense_vanraden(x), atol=1e-14)


def test_zero_variance():
    with pytest.raises(ValueError, match="variance"):
        dense_vanraden(np.ones((5, 4)))


def test_output_labels_and_roundtrip(tmp_path):
    path = tmp_path / "G.csv"
    matrix = np.array([[0.12345678901234567, -0.5], [-0.5, 1.2]])
    write_matrix(path, ["sample-B", "sample-A"], matrix)
    with path.open() as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["", "sample-B", "sample-A"]
    assert [r[0] for r in rows[1:]] == ["sample-B", "sample-A"]
    np.testing.assert_array_equal(np.array([r[1:] for r in rows[1:]], float), matrix)
    assert list(tmp_path.iterdir()) == [path]


def test_cli_protects_input(tmp_path):
    path = tmp_path / "input.vcf.gz"
    path.write_bytes(b"original")
    assert main(["--vcf", str(path), "--gpu", "0", "--output", str(path)]) == 1
    assert path.read_bytes() == b"original"

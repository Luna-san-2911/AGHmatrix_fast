# AGHmatrix_fast

**One BGZIP VCF. One GPU. One genomic relationship matrix.**

GPU-native, streaming VanRaden for biallelic, unphased tetraploid GT calls.
The original GPL-3 AGHmatrix R/C++ package remains in this repository as a
scientific reference; see [the original README](UPSTREAM_README.md) and
[DESCRIPTION](DESCRIPTION) for authorship and citations.

## Install

Use a Python 3.10–3.13 environment with an NVIDIA CUDA 12-compatible driver,
CUDA 12 runtime/toolkit (including NVRTC and cuBLAS), and an NVIDIA GPU.
The target is an RTX 4090 (24 GB). nvCOMP is installed from NVIDIA's separately
distributed wheel, not vendored in this repository.

```bash
git clone https://github.com/Luna-san-2911/AGHmatrix_fast.git
cd AGHmatrix_fast
python -m pip install ".[gpu]"
```

The decompressor uses nvCOMP 6's RAW batched Gzip API (including
`BatchArray`). If the driver, CUDA runtime, or nvCOMP is unavailable,
the command fails explicitly; there is no hidden CPU decompression fallback.

## Run

```bash
aghmatrix-fast \
    --vcf population.vcf.gz \
    --gpu 0 \
    --output Gmatrix.csv
```

| Flag | Description |
|---|---|
| --vcf | BGZIP-compressed VCF with a valid BGZF EOF marker |
| --gpu | CUDA device index (as exposed by CUDA_VISIBLE_DEVICES) |
| --output | Labelled square CSV matrix |
| --batch-blocks | Optional BGZF members per batch; default 2048 (1–8192) |

No R or GWASpoly is needed to run the new application. No dosage files are
written. The output uses the input VCF sample order in both rows and columns.
JSON timing and marker counters are printed to stderr.

## Method

Two application CPU threads (one reader and one CUDA coordinator) and three
reusable pinned host buffers read/pack BGZF members. A separate CUDA copy stream
transfers compressed members while the GPU processes the preceding batch.
nvCOMP decompresses members on-device; CUDA compacts them and carries incomplete
VCF records across batch boundaries. CuPy finds record and field delimiters on
the GPU; a CUDA kernel fuses GT decoding, per-marker mean and centering. cuBLAS
accumulates FP64 cross-products. Only the sample header, small control/statistic
metadata and final G matrix return to the host.

For each marker j, observed dosage is the number of ALT alleles (0–4).
Missing and partially missing calls are marker-mean imputed, so they become
zero after centering. Entirely missing and constant markers contribute zero.
No additional marker filters or weights are applied. For n samples:

    C = sum over batches of (Z_b transpose times Z_b)
    G = (n - 1) C / trace(C)

Here Z_b is markers × individuals. This equals AGHmatrix's tetraploid,
unweighted, ploidy.correction=FALSE normalization after marker-mean imputation,
up to floating-point roundoff. Normalization occurs once globally.

Unsupported genotypes, multiallelic variants, missing GT-first FORMAT,
inconsistent field counts, missing EOF and zero total variance fail explicitly.
The input must be a valid, trusted BGZF VCF. Structural checks and decompressed
member sizes are validated; this is not a complete independent gzip CRC
validator. The current implementation rejects records larger than 64 MiB.
No VCF index is required. Ordinary gzip, BCF, DS, phased or mixed-ploidy
nonmissing calls are out of scope.

## Validation and benchmark

```bash
python -m pip install ".[gpu,test]"
python -m pytest -m "not gpu"
RUN_GPU_TESTS=1 python -m pytest -m gpu -v
```

The GPU integration tests are opt-in and fail if the required GPU stack is
unavailable. CPU tests cover BGZF framing, normalization and labelled output.
The GPU tests exercise real nvCOMP decompression, headers and records split
across batches, missingness, malformed calls and comparison with a dense FP64
oracle. Standard hosted CI has no GPU; a successful CPU test run alone is not
GPU validation.

Compare the original pipeline and the GPU pipeline on the same already-filtered
population VCF, using identical samples and effective marker selection:

```bash
/usr/bin/time -v Rscript benchmarks/legacy_vcf.R population.vcf.gz dosage.csv reference.csv
/usr/bin/time -v aghmatrix-fast --vcf population.vcf.gz --gpu 0 --output Gmatrix.csv
python benchmarks/compare.py reference.csv Gmatrix.csv
```

The R benchmark requires the original AGHmatrix, GWASpoly and data.table.
GWASpoly's min.minor=1 excludes fixed homozygous markers (zero contribution);
all-missing sites are removed before legacy Mcheck. Use the actual production
R settings if they differ and ensure that no additional variable sites are
filtered before comparing matrices. On datasets with ~45–49 million markers
and 259 individuals the reference needs substantial RAM and disk space.
Record CPU/GPU hardware, VCF size, end-to-end time, peak RSS and GPU memory.
The comparator enforces sample order and FP64 absolute/relative error targets.

Performance is not yet established. The nvCOMP Python RAW API and CuPy dynamic
delimiter scans have metadata synchronization points, so full overlap of
decompression, parsing and matrix multiplication is not assumed. Profile
before optimizing further; the JSON stage times include related overhead and
can overlap with file reading/transfer. GPU memory also includes library
workspace and cached allocations.

## License and provenance

GPL-3.0-only, consistent with the imported AGHmatrix package. Original author
attribution and citation information are preserved in DESCRIPTION, inst/CITATION
and the upstream source. GPU dependencies retain their respective licenses.

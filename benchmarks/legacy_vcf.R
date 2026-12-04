# Reference only: run with original AGHmatrix and GWASpoly installed.
# Rscript benchmarks/legacy_vcf.R population.vcf.gz dosage.csv reference.csv
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 3) stop("Usage: legacy_vcf.R input.vcf.gz dosage.csv reference.csv")
if (file.exists(args[2]) || file.exists(args[3])) stop("Refusing to overwrite benchmark files")
t0 <- proc.time()[3]
GWASpoly::VCF2dosage(VCF.file=args[1], dosage.file=args[2],
                    geno.code="GT", ploidy=4, min.DP=1,
                    max.missing=1, min.minor=1)
t1 <- proc.time()[3]
d <- data.table::fread(args[2], na.strings="NA", check.names=FALSE)
ids <- names(d)[-(1:5)]
X <- t(as.matrix(d[, -(1:5), with=FALSE]))
rownames(X) <- ids
rm(d)
gc()
# All-missing sites have zero contribution; remove before legacy Mcheck.
X <- X[, colSums(!is.na(X)) > 0, drop=FALSE]
t2 <- proc.time()[3]
G <- AGHmatrix::Gmatrix(SNPmatrix=X, method="VanRaden", ploidy=4,
                        ratio=FALSE, maf=0, thresh.missing=1,
                        rmv.mono=FALSE, thresh.htzy=0, impute.method="mean",
                        ploidy.correction=FALSE, ASV=FALSE)
write.csv(G, args[3])
t3 <- proc.time()[3]
cat("GWASpoly conversion seconds:", t1-t0, "\n")
cat("Dosage load/transpose seconds:", t2-t1, "\n")
cat("AGHmatrix and output seconds:", t3-t2, "\n")
cat("End-to-end seconds:", t3-t0, "\n")

"""Compute ancestry coordinates (principal components) for all ancient samples in and around Europe."""
import csv
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import zarr

DATA = "../adna_retrieval_conversion"
ZARR_FILE = f"{DATA}/zarr/aadr_v66.p1_1240K_ind_chunked.zarr.zip"
ANNO_FILE = f"{DATA}/ancestrymap/v66.p1_1240K.aadr.PUB.anno"
SNP_FILE = f"{DATA}/ancestrymap/v66.p1_1240K.aadr.patch.PUB.snp"
OUTPUT = "data/ancestry.npz"

NO_READ = 3
COMPONENTS = 6
MIN_SNPS = 100_000
MIN_SNPS_PCA = 575_000  # half of the autosomal SNPs, only these samples define the components
SNP_STEP = 5  # use every fifth SNP, neighbours are mostly redundant


def load_samples():
    """One row per person: the best covered sample, without the ones flagged as critical."""
    anno = pd.read_csv(ANNO_FILE, sep="\t", quoting=csv.QUOTE_NONE, na_values="..", low_memory=False)

    def column(text):
        return next(anno[c] for c in anno.columns if text in c)

    samples = pd.DataFrame({
        "id": anno.iloc[:, 0],
        "person": anno["Individual ID"],
        "group": anno["Group ID"].astype(str),
        "age": pd.to_numeric(column("Date mean in BP"), errors="coerce"),
        "lat": pd.to_numeric(anno["Latitude"], errors="coerce"),
        "lon": pd.to_numeric(anno["Longitude"], errors="coerce"),
        "snps": pd.to_numeric(column("easystats on 1240k snpset"), errors="coerce"),
        "assessment": anno["ASSESSMENT"].astype(str),
    })
    print(samples["assessment"].str.split().str[0].value_counts().to_dict())
    # A margin around the map and the time range of the movie, so that the edges are also averaged from all sides
    keep = (samples["age"].between(100, 12000) & samples["lat"].between(25, 75) & samples["lon"].between(-20, 55)
            & (samples["snps"] >= MIN_SNPS) & ~samples["assessment"].str.upper().str.contains("CRITICAL"))
    samples = samples[keep].sort_values("snps", ascending=False).drop_duplicates("person").sort_index()
    print(f"{len(samples)} people")
    return samples


def init_worker(snps):
    global genotypes, snp_index
    genotypes, snp_index = zarr.open(ZARR_FILE, mode="r")["calldata/GT"], snps


def read_sample(i):
    return genotypes[i][snp_index]


def project(sample, frequency, scale, loadings):
    """Least squares fit of the components, using only the SNPs that have a read."""
    read = sample != NO_READ
    y = (sample[read] - 2 * frequency[read]) / scale[read]
    x = loadings[read]
    return np.linalg.solve(x.T @ x, x.T @ y)


def main():
    samples = load_samples()
    chromosomes = np.loadtxt(SNP_FILE, usecols=1, dtype=int)
    snps = np.flatnonzero(chromosomes <= 22)[::SNP_STEP]
    with Pool(6, initializer=init_worker, initargs=(snps,)) as pool:
        gt = np.array(pool.map(read_sample, samples.index, chunksize=50))

    # Principal components of the well covered samples
    good = gt[(samples["snps"] >= MIN_SNPS_PCA).values].astype(np.float32)
    good[good == NO_READ] = np.nan
    frequency = np.nanmean(good, axis=0) / 2
    use = (np.isnan(good).mean(axis=0) < 0.4) & (frequency > 0.05) & (frequency < 0.95)
    frequency = frequency[use].astype(np.float32)
    scale = np.sqrt(2 * frequency * (1 - frequency))
    good = np.nan_to_num((good[:, use] - 2 * frequency) / scale)
    print(f"Components from {good.shape[0]} people and {good.shape[1]} SNPs")
    values, vectors = np.linalg.eigh(good @ good.T)
    values, vectors = values[::-1], vectors[:, ::-1][:, :COMPONENTS]
    print("Share of variance", np.round(values[:COMPONENTS] / values.sum(), 4))
    loadings = good.T @ vectors / np.sqrt(values[:COMPONENTS])

    gt = gt[:, use]
    components = np.array([project(s, frequency, scale, loadings) for s in gt])
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    np.savez(OUTPUT, components=components, **{c: samples[c].values.astype(str if samples[c].dtype == object else float)
                                               for c in ("id", "group", "age", "lat", "lon", "snps")})
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()

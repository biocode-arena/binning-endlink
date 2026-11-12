# EndLink

Bins contigs by 4-mer and 5-mer composition, per-sample depth, and contig-end links, using graph community detection, merging, and recruitment.

| Fact | Value |
| --- | --- |
| Category | binning |
| Built by | Gemini 4 Argon (high) |
| Source | C++; 1567 lines of code |

Rank 4 of 24 in the binning Software Ranking, feed of 2026-11-11.

| Score | This tool | SOTA baseline |
| --- | --- | --- |
| Combined | 64.5 | 62.0 |
| Quality | 75.2 | 72.4 |
| Speed | 35.7 | 28.8 |

## How it works

![EndLink, binning, 12 stages: Read and encode contigs; Link overlapping ends; Add read-pair links; Encode sample depth; Select the core contigs; Score contig pairs; Build the neighbour graph; Propagate community labels; Estimate depth uncertainty; Merge and retain core bins; Recruit linked contigs; Assign remaining contigs](docs/flow.svg)

*Figure 1. How EndLink works. Steps of the default run in the benchmark, summarised by an LLM from the benchmarked source, each anchored to code lines. Tags name the ontology slot. ◆ step uses a method outside the reference library (figure 2).*

It builds a 920-dimension composition vector per contig from canonical 4-mers (centered raw, CLR, and dataset Z-scored CLR) and canonical 5-mers (CLR), weighted 0.8, 1.0, 1.0, and 0.7, plus GC.
Coverage comes from the depth.tsv mean columns as log(depth + 0.3), a zero-sum log shape, and an L1 profile, and the variance columns set the depth standard errors in cluster merging; the BAM files are not used for depth.
The BAMs give contig-end links: the .bai linear index locates the first and last 1500 bp of each contig, at most 6 BGZF blocks are read per window through a dlopen-loaded libz, and read pairs with mapq 15 or higher whose mate lies within 1500 bp of another contig end count as links; two or more pairs make an edge of weight min(1, 0.4 + 0.1 n).
Exact suffix-prefix overlaps of 30 to 160 bp, found with a 16-mer seed table, add edges of weight 1.0 (50 bp or longer) or 0.6.
Contigs of 2500 bp or longer (1000 bp if fewer than 10 qualify) form a k-nearest-neighbour graph (top 25, composition plus abundance distance below 0.72 with two or more samples and 0.62 with one, restricted to a GC window of 0.16 when more than 2000 core contigs exist), which a length-ordered label propagation of up to 15 iterations partitions under GC, depth, and 4-mer centroid guards.
Up to 6 passes then merge clusters by GC, abundance, composition, depth z-score, and graph-link thresholds, clusters below 50 kb are dropped, and shorter contigs are recruited to the remaining bins in three graph-guided passes followed by a parallel composition-plus-abundance pass (distance below 0.90 or a margin rule).

## Design compared with established tools

![EndLink ranks 4 of 24 in binning (Combined 64.5, SOTA baseline 62.0). It uses 13 ontology methods; 3 are outside the reference library (2 related in field, 1 textbook).](docs/ontology.svg)

*Figure 2. EndLink beside the established binning tools. Top: rank and the three scores (0–100); a dark tick on each bar marks the SOTA baseline (Leading SOTA tools). Below: the ontology methods each tool uses, mapped by an LLM onto a draft ontology, and S, their method-level similarity to EndLink. Shared methods show design resemblance, not copying, quality or novelty; a method outside the reference library can still be published or textbook.*

The evidence for each mapped component is in [docs/design_card.md](docs/design_card.md).

## Build and run

`tool/build.sh` builds the tool. `tool/run.sh` runs the tool. The tool follows the biocode-arena contract for binning.

### Run it on your own data

You need the contigs of a metagenome assembly and the reads of at least one sample of that community.
Work in the directory that holds them, and clone this repository into it.
The steps below prepare the input files that the biocode-arena benchmark gave the tool, and run the tool with the command of the benchmark.

The benchmark built and ran the tool on x86-64 Linux with gcc and g++, cmake, make, ninja, Rust, and Python 3.12 with numpy and scipy.
The tool needs no other compiler or library.
If the description above says that the tool runs on a GPU, it also needs an NVIDIA GPU and the CUDA 12.9 toolkit.

The tool reads three files:

| File | Content |
| --- | --- |
| `contigs.fna` | The contigs as FASTA text, not compressed. Each header line holds only the contig name. |
| `depth.tsv` | A depth table in the MetaBAT2 format. Its columns are `contigName`, `contigLen` and `totalAvgDepth`, then two columns for each sample: the mean depth and the depth variance. |
| `bams` | A text file that lists one BAM file per line, as a path relative to the directory of `bams`. Each BAM file is sorted by coordinate and has its `.bai` index beside it. |

If the headers of your assembly carry a description after the contig name, remove it:

```bash
sed '/^>/ s/[[:space:]].*//' assembly.fa > contigs.fna
```

Make `depth.tsv` and `bams` from your reads with minimap2, samtools and `jgi_summarize_bam_contig_depths` (Bioconda packages `minimap2`, `samtools` and `metabat2`), the programs that made the benchmark data.
The tool accepts one sample or several; the benchmark tested it with one sample and with four to six samples.
The example maps the paired reads of one sample, `S1`.
For more samples, repeat the second and third command with the reads of each sample before you compute the depth table.

```bash
mkdir bam
minimap2 -ax sr -t 8 contigs.fna S1_R1.fq.gz S1_R2.fq.gz | samtools sort -o bam/S1.bam -
samtools index bam/S1.bam
jgi_summarize_bam_contig_depths --outputDepth depth.tsv bam/*.bam
ls bam/*.bam > bams
```

Build the tool once:

```bash
(cd binning-endlink/tool && bash build.sh)
```

Run the tool with five arguments: the contigs, the depth table, the BAM list, the output file and the number of threads.

```bash
bash binning-endlink/tool/run.sh contigs.fna depth.tsv bams bins.tsv 8
```

`bins.tsv` holds one row for each binned contig: the contig name, a tab, and the name that the tool gave to the bin.
A contig that the tool left unbinned has no row.
To write one FASTA file for each bin into `bins/`, without the unbinned contigs:

```bash
mkdir bins
awk 'NR == FNR { bin[$1] = $2; next }
     /^>/ { if (out) close(out)
            split(substr($0, 2), id, /[ \t]/)
            out = (id[1] in bin) ? "bins/" bin[id[1]] ".fa" : "" }
     out { print >> out }' bins.tsv contigs.fna
```

## Provenance

The `tool/` directory is the benchmarked source, unmodified. Its tree hash equals the artifact hash of the published run records.

Artifact SHA-256 of the source tree: `5ff25e284b5daebb2613dbcfc0755546b81e0e3fc444ffdd07c660c0916078c3`.
Catalog key: `binning/agent/gemini-4-argon-high/5ff25e284b5daebb2613dbcfc0755546b81e0e3fc444ffdd07c660c0916078c3`.

Code overlap with established packages: 0.0%.


## License

See [LICENSE](LICENSE).

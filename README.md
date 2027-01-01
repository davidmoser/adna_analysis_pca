# Ancient DNA movie, PCA version

A movie of how ancestry in Europe changed over the last 10,000 years, based on the
[Allen Ancient DNA Resource](https://reich.hms.harvard.edu/allen-ancient-dna-resource-aadr-downloadable-genotypes-present-day-and-ancient-dna-data)
v66.p1. It is a successor of [adna_analysis](https://github.com/davidmoser/adna_analysis), with principal components
and local averages instead of neural networks. The scripts, the movie and this README were made by Claude (Opus 5.6),
Anthropic's AI model, at the request of David Moser.

[![Europe 4,500 years ago](results/ancestry_movie_europe_thumb.png)](results/ancestry_movie_europe.mp4)

## How it works

1. `scripts/compute_ancestry.py` computes principal components from every fifth SNP of the well covered samples and
   places all other samples on them, using only the SNPs that have a read.
2. `scripts/create_movie.py` averages the first three components over about 150 km and 200 years, counting each site once
   per period, and maps them to colours. Areas without samples nearby are grey.
3. `scripts/validate.py` predicts each person from people at other sites. This explains about 67% of the differences
   between people: about 70 to 80% for more than 2,000 years ago, 30 to 40% after that.

The colours show similarity to the groups in the legend, not exact proportions. Different mixtures can have the same
colour, for example farmers with steppe herders look similar to early Iran.

As a check, we also searched for the extreme corners of the PCA cloud without using any group labels (archetypal analysis,
not included here). Four corners gave early farmers, western hunter-gatherers, steppe people and East Asians, and a nearly
identical movie. This is not entirely free of previous knowledge either, since many samples are dated by their
archaeological context. So we kept the named groups, where the assumption is visible.

## Running it

The data is expected in `../adna_retrieval_conversion`, see
[adna_retrieval_conversion](https://github.com/davidmoser/adna_retrieval_conversion). Needs Python 3.12 and ffmpeg.

```bash
pip install -r requirements.txt
python scripts/compute_ancestry.py
python scripts/create_movie.py
```

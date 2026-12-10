# thesis-semantic-similarity-assessment-for-vaa
This project explores the use of natural language processing (NLP) to generate relevant statement suggestions for Voting Advice Applications (VAAs).

## Overview

The research investigates semantic similarity between political statements, news articles, and political party manifestos to support the recommendation of relevant statements to the designers for further usage.

## Research Objectives

Explore semantic similarity assessment for political statements.

Investigate NLP models for statement suggestion generation.

Evaluate the relevance of generated suggestions.

Develop an application to demonstrate the research.


## Dataset
News articles 206,319 articles

VAA statements 162 statements

Party Manifestos 982 sentences

Methodology

1. Data collection and preprocessing using BeautifulSoup and Pandas.

2. News Extraction using T5-base-Indonesian-summarization-cased.

3. Semantic similarity assessment using IndoBERT between news summary and party manifesto.

3.1. Similarity threshold evaluation.

4. Semantic similarity assessment using IndoBERT between news summary and previous VAA statements.

4.1. Similarity threshold evaluation.

4.2 News Recommendation

## Technologies

- Python
- Pandas
- BeautifulSoup
- Hugging Face Transformers
- T5-base-indonesian-summarization-cased
- IndoBERT

## References
1. Pretrained Models

T5-base Indonesian Summarization

Akadol, P. L. J. "Panggi/T5-base-Indonesian-summarization-cased." Hugging Face.
https://huggingface.co/panggi/t5-base-indonesian-summarization-cased

Accessed January 24, 2024.

IndoBERT

Koto, F., Rahimi, A., Lau, J. H., and Baldwin, T. (2020). "IndoLEM and IndoBERT: A Benchmark Dataset and Pre-trained Language Model for Indonesian NLP." Proceedings of the 28th International Conference on Computational Linguistics.

https://doi.org/10.18653/v1/2020.coling-main.66

Implementation checkpoint: indobenchmark/indobert-base-p2

2. News Sources

TEMPO.co. https://www.tempo.co/ (Accessed May 31, 2023).

detikcom. https://www.detik.com/ (Accessed May 31, 2023).

3. Political Party Documents

Labor Party (Partai Buruh)

"Matriks 13 Program Perjuangan Partai Buruh."
https://partaiburuh.or.id/dokumen_download/27
Accessed May 31, 2023.

"Visi Misi dan Program Partai Buruh."
https://partaiburuh.or.id/dokumen_download/34
Accessed January 23, 2024.

National Mandate Party (PAN)

"Prinsip Dasar."
https://pan.or.id/prinsip-dasar/
Accessed May 31, 2023.

National Awakening Party (PKB)

"Buku Manifesto PKB."
https://pkb.id/files/download/buku-manifesto.pdf
Accessed May 31, 2023.

Gerindra Party

"Manifesto Perjuangan Partai Gerindra."
https://gerindra.id/manifesto-perjuangan-partai-gerindra/
Accessed May 31, 2023.

## Research Background

Graduation research conducted at Ritsumeikan University, e-Society Lab (September 2022 – February 2024).

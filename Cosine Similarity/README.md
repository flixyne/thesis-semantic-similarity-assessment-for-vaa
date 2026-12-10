# Cosine Similarity Analysis

## Overview

This directory contains the scripts used to measure semantic similarity between Indonesian news summaries, Voting Advice Application (VAA) statements, and political party manifesto sentences.

The project uses IndoBERT to generate contextual text representations and cosine similarity to measure the semantic relationship between texts.

## Research Pipeline

The analysis consists of two main stages:

### 1. News-to-VAA Similarity (`news_to_vaa.py`)

This script measures the semantic similarity between summarized news articles and individual VAA statements.

**Process:**
1. Load summarized news articles.
2. Load and tokenize VAA statements into individual sentences.
3. Generate contextual representations using IndoBERT.
4. Apply attention-mask-based mean pooling to obtain sentence representations.
5. Calculate cosine similarity between each news summary and each VAA statement.
6. Save the similarity scores for subsequent analysis.

**Output:**

A similarity score matrix in which:
- Each row represents a summarized news article.
- Each statement column represents its similarity score with the corresponding VAA statement.

### 2. News-to-Manifesto Similarity (`news_to_manifesto.py`)

This script compares selected news summaries with sentences from political party manifestos.

**Process:**
1. Load the News-to-VAA similarity results.
2. Rank news articles according to their similarity scores for each VAA statement.
3. Select the top two news articles for each VAA statement.
4. Load and tokenize political party manifestos into individual sentences.
5. Calculate cosine similarity between the selected news summaries and manifesto sentences.
6. Save the results by political party and analysis period.

**Top-2 Selection**

The initial approach considered selecting the top five news articles for each VAA statement. However, because the dataset contained over 100,000 news articles, processing five articles per statement resulted in a considerable computational workload.

The selection was therefore reduced to the top two articles per statement to make the downstream manifesto comparison more manageable.

The analysis included the following political parties:
- Gerindra
- PAN
- PKB
- Buruh (Labor Party)

## Model and Parameters

| Component | Configuration |
|---|---|
| Pre-trained model | `indobenchmark/indobert-base-p2` |
| Maximum sequence length | 512 tokens |
| Tokenization | IndoBERT tokenizer |
| Pooling | Attention-mask-based mean pooling |
| Similarity metric | Cosine similarity |
| Truncation | Enabled |
| Padding | `max_length` |

## Dependencies

- Python
- PyTorch
- Transformers
- IndoBERT
- Pandas
- scikit-learn
- NLTK

## Notes

- The two scripts represent consecutive stages of the similarity analysis.
- The News-to-VAA results are used as input for selecting representative news articles in the News-to-Manifesto stage.
- The top-two selection was introduced to reduce computational workload.
- The scripts were originally developed for a specific dataset and directory structure. Input and output paths may need to be adjusted before execution.
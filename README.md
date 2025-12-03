# LSTM Poem Generation

Fine-tune an LSTM model on poems to generate poetic text continuations.

## Overview

This project implements an LSTM (Long Short-Term Memory) neural network to learn from a dataset of poems and generate poetic text continuations based on seed phrases.

## Features

- LSTM-based text generation model
- Trained on poem datasets
- Generates poetic continuations from seed text
- Temperature-controlled sampling for diverse outputs

## Requirements

- Python 3.x
- TensorFlow/Keras
- NumPy
- Pandas

## Usage

1. Upload the notebook to Google Colab
2. Upload your `all.csv` file (containing poem data with a `content` column)
3. Run all cells in the notebook

The model will:
- Load and preprocess the poem data
- Train an LSTM model
- Generate example outputs from seed phrases

## Model Architecture

- Embedding layer (128 dimensions)
- LSTM layer (512 units)
- Dense output layer with softmax activation

## Example Outputs

The model generates continuations for seed phrases like:
- "Love is a thing that"
- "Upon the silent night"
- "My heart remembers"

## Dataset Format

The CSV file should contain at least a `content` column with poem text.


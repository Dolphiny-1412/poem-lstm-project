# LSTM poem generator

A word-level LSTM that continues a poem from a seed phrase. Given the last 20 words, it predicts the next word and samples from that prediction, one word at a time.

**What it is, honestly:** a small learning project. With only ~100k words of training text, it picks up poetic vocabulary and line breaks, but the output is not coherent poetry. See the real samples below.

## Results (PyTorch run, `poem_lstm.py`)

| Item | Value |
|---|---|
| Data | 573 poems from the free Poetry Foundation dataset (~99k words), https://huggingface.co/datasets/merve/poetry |
| Split | by poem: 459 train, 57 validation, 57 test (no poem appears in two sets) |
| Model | embedding 128, LSTM 256, dropout 0.4, 6,000-word vocabulary, 2.7M parameters |
| Best epoch | 2 (chosen on validation loss, test set used once at the end) |
| Test perplexity | **145** |
| Unigram baseline perplexity (same test words, no context) | 235 |
| Test next-word accuracy | 21.9% |

The model beats the no-context baseline, so it does learn something, but not much. Training loss keeps falling while validation loss stops improving after epoch 2: it memorises the training poems quickly.

![loss curve](loss_curve.png)

### Real generated samples (temperature 0.8, unedited, one try per seed)

```
Seed: 'Love is a thing that'
love is a thing that from whose
and is the water of his brow,
and passing, when that at,
who archer my scream

Seed: 'Upon the silent night'
upon the silent night by around,
and eagle the tide lover of thee,
what, at whut which and learn
her tyranny that

Seed: 'My heart remembers'
my heart remembers,

 when to in your love in the wall of,
for so, her spirit in sucked fire most
```

Full file: [samples.txt](samples.txt). Numbers: [results.json](results.json).

## Run it

```bash
pip install -r requirements.txt
python poem_lstm.py --epochs 12     # downloads the dataset if all.csv is missing; about 5 minutes on one CPU core
```

It writes `results.json`, `samples.txt` and `loss_curve.png`. The run can resume from `ckpt.pt` if interrupted. The dataset is not stored in this repo.

## History

`lstm_poems_colab.ipynb` is the first attempt (TensorFlow/Keras on Colab, LSTM 512). It was never finished: the saved run stops at epoch 10 of 30, with no generated text. Its log shows the same overfitting (training accuracy 54%, validation loss rising after epoch 8, validation accuracy about 20%). `poem_lstm.py` completes the project: split by poem instead of by position in the text, dropout, early stopping, a held-out test set and a baseline.

## Limits
- Small dataset, so the text is not coherent. A word-level model also cannot spell or rhyme on purpose.
- One run, one seed. The perplexity numbers are from a single training run.
- Poems come from the Poetry Foundation collection (Renaissance and modern periods), so the style follows that mix.

# LSTM poem generator

A word-level LSTM that continues a poem from a seed phrase. Given the previous 20 words it predicts the next one, samples from that prediction, and repeats.

**What it is, honestly:** a small learning project, 2.7M parameters, trained on public-domain poetry from Project Gutenberg. It picks up poetic vocabulary, line breaks and some grammar, but the output is not coherent poetry. Real unedited samples are below.

## Data

Project Gutenberg poetry, from the free [biglam/gutenberg-poetry-corpus](https://huggingface.co/datasets/biglam/gutenberg-poetry-corpus) dataset (CC0-1.0 dataset card; the underlying texts are public domain). The corpus holds 1,191 poetry books; this project uses 320 of them, chosen at random with seed 0, which comes to 6.0M words of training text. The split is by book, so no book appears in two sets: 256 books to train, 32 to validate, 32 held out for the test. The vocabulary is the 6,000 most frequent words in the training books; rarer words become `<unk>`.

The text is downloaded on the first run and is not stored in this repository. No trained weights are stored here either: every number below comes from the script in this repo and can be reproduced by rerunning it.

## Results

Both rows use the same 2,705,264-parameter model, the same split, the same vocabulary and the same held-out test books. The only difference is the training recipe. The first version's recipe is still in the script as `--legacy`, so both rows run on the same data pipeline and can be compared directly.

| Recipe | Test perplexity | Next-word accuracy |
|---|---|---|
| First version: constant learning rate, one prediction per window (the last word only) | 156.9 | 21.9% |
| This version: loss at every position, AdamW, warmup then cosine decay, dropout 0.45, early stopping on validation loss | **119.9** | **23.3%** |

No-context baseline (the unigram distribution of the training words, scored on the same test words): perplexity 242.9. The model is about twice as good as guessing from word frequency alone.

The recipe change is the whole story here. Loss at every position means each 20-word window teaches 20 predictions instead of one, so the same amount of compute produces twenty times more learning signal; the schedule and the dropout then let it keep improving instead of memorising the training books after two epochs.

![loss curve](loss_curve.png)

### Samples

Temperature 0.8, one unedited sample per seed, best checkpoint of each run. Full file: [samples.txt](samples.txt).

This version's recipe:

```
Seed: 'Love is a thing that'
love is a thing that he came
to the time and in the sword,
and heav'n, not as he a most chief?
no

Seed: 'Upon the silent night'
upon the silent night;
the day and watched the children bird,
and long far, or monument in the brook
to buy the
```

The first version's recipe, same seeds and temperature:

```
Seed: 'Love is a thing that'
love is a thing that,

 a night,
to me.
she that men, a dream and the sun.
to mother
```

## Run it

```bash
pip install -r requirements.txt

# this version's recipe, about 15 minutes on one CPU core
python poem_lstm.py --corpus gutenberg --max-books 320 --vocab 6000 --drop 0.45 --epochs 8 --steps-per-epoch 250

# the first version's recipe, about 10 minutes
python poem_lstm.py --corpus gutenberg --max-books 320 --vocab 6000 --drop 0.4 --epochs 5 --steps-per-epoch 250 --legacy
```

It writes `results.json`, `samples.txt` and `loss_curve.png` (add `--tag NAME` to write `results_NAME.json` etc. and keep several runs side by side). A run checkpoints after every epoch and resumes if you rerun the same command; `--max-seconds` lets it stop early and exit cleanly so it can be resumed in a loop on a slow machine.

Training detail: 250 steps per epoch, 128 windows of 20 words per step, so 640k words per epoch. The first-version recipe ran 5 epochs (best epoch 3, 3.2M words seen); this one ran 8 (best epoch 7, 5.1M words seen). Seed 0 fixes the book sample, the split, the vocabulary and the batch order.

## Limits

- 2.7M parameters and one CPU core's worth of training: the text is grammatical in places and meaningless in most.
- A word-level model cannot spell, rhyme on purpose, or hold a subject across a whole poem.
- Perplexity depends on the corpus and the vocabulary, so these numbers are only comparable inside this table, not with other models or other datasets.
- One seed per row. The gap between the two recipes is far larger than seed noise, but the exact decimals would move a little with another seed.
- The poetry is pre-1930 Gutenberg text, so the style is old-fashioned and the model's vocabulary follows it.
- 6,000-word vocabulary means roughly one word in ten in the test books is `<unk>`; a larger vocabulary would help, but it costs proportionally more compute at the output layer.

## History

`lstm_poems_colab.ipynb` is the first attempt (TensorFlow/Keras on Colab, LSTM 512). It was never finished: the saved run stops at epoch 10 of 30 and generates no text. `poem_lstm.py` completes the project.

The first published version of `poem_lstm.py` trained on a 573-poem subset of a Poetry Foundation collection. That collection's terms do not clearly allow redistribution, so the corpus was replaced with public-domain Project Gutenberg poetry and the numbers were measured again here. The old numbers came from a different corpus and a different vocabulary, so they are not comparable with the table above and are not repeated.

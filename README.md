# Zero to Hero: character language models

Five notebooks that build a character-level language model one idea at a time, in PyTorch. I wrote them while following Andrej Karpathy's course. Each folder has its notebook, a browser explorer and notes on what the result does and does not show.

**[Open the explorers](https://sharanpreetham.github.io/zero-to-hero/)** in your browser. Nothing to install.

## The steps

| Step | What it adds | Sees | Validation loss |
| --- | --- | --- | ---: |
| [1. Bigram](1-bigram) | Counts of adjacent characters, then the same model as a one-layer network | 1 character | 2.453 |
| [2. MLP](2-mlp) | Learned embeddings, hidden layers and batch normalisation | 3 characters | 2.085 |
| [3. Backprop by hand](3-backprop) | Every gradient of the MLP derived and compared with autograd | 3 characters | not a trained model |
| [4. Hierarchical context](4-wavenet) | Neighbours merged in pairs, in the style of WaveNet | 8 characters | 1.985 |
| [5. Position embeddings](5-embeddings) | A vector for each position, on a different dataset | 1 character and its position | 2.513 on Shakespeare |

Losses are mean cross-entropy in nats per character, so lower is better. Guessing evenly among the 27 symbols in the names data would score 3.296.

## Reading the numbers

- Steps 1, 2 and 4 use the same list of 32,033 names, split 80/10/10. Steps 1 and 2 share one split. Step 4 shuffles twice, so its validation names differ. That matters little: the bigram scores 2.4533 on one split and 2.4538 on the other.
- The list repeats some names, so about 400 of the 3,203 validation names also appear in training. Every score on names is optimistic for that reason.
- Steps 2 and 4 differ in depth and size as well as context, so the gap between them is not the effect of context alone.
- Each result is one run with one seed. No test score is reported.
- Step 5 stops before self-attention. It is not a transformer.

## Run it

Use Python 3.12 in a virtual environment. Each folder is independent and its README has the exact commands. For example:

```shell
cd 2-mlp
python -m pip install -r requirements.txt
python prepare_data.py
python -m jupyterlab MoreMakeMore.ipynb
```

## Related

[Nothing to Network](https://github.com/Sharanpreetham/nothing-to-network) is the autograd engine that comes before step 1. [Nano BPE Tokenizer](https://github.com/Sharanpreetham/Nano-BPE-Tokenizer) covers tokenization.

## Credits and license

The progression follows [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) and [makemore](https://github.com/karpathy/makemore). My code is under the [MIT license](LICENSE). The datasets are downloaded separately and keep their own terms.

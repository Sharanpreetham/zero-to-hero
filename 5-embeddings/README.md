# Before Attention

![The same token combines with different position embeddings before projection to logits](docs/cover.png)

A character-language-model baseline with token embeddings, learned positional embeddings and a vocabulary projection. The notebook begins with a pure bigram lookup table.

**[Open the browser explorer](https://sharanpreetham.github.io/zero-to-hero/5-embeddings/docs/)** · **[Read the notebook](tinygpt.ipynb)** · **[All five steps](../README.md)**

The explorer uses small examples you can change and replay. Nothing to install.

## What is implemented

`training.py` adds 32-dimensional embeddings and an eight-token context window. Its command-line interface supports a seed, a custom text corpus, a bounded training run and text generation longer than the context window.

## Run it

Use Python 3.12 in a virtual environment. From this folder:

```shell
python -m pip install -r requirements.txt
python training.py --download --steps 3000 --sample-tokens 300
python -m unittest -v
```

The dataset is downloaded only by the explicit setup command. It is not bundled in this repository.

## Evidence and limits

With the default seed, 3,000 steps give a validation cross-entropy of 2.513 on Tiny Shakespeare, averaged over 20 sampled batches. No completed Transformer result is claimed. Tests cover backward propagation and generation beyond the positional embedding limit.

Self-attention, multi-head attention and Transformer blocks are not implemented. Each output position sees its own token and position; adding positional embeddings does not make earlier tokens communicate.

<details>
<summary>Compare the same character at two positions</summary>

The position vectors can change the logits for that character. The baseline projects each position separately, so the surrounding text cannot affect its output.

</details>

## Learning context

This is a learning implementation in the progression covered by Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) and [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html). The repository demonstrates implementation practice and investigation; it is not presented as a novel architecture. External datasets and dependencies retain their own terms.

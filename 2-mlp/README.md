# Beyond the Bigram

![Three-character context dot e m predicts the next character m](docs/cover.png)

Character-level MLP experiments with learned embeddings, a three-character context, custom layers and batch normalization. The notebook exposes both activations and gradients.

**[Open the browser explorer](https://sharanpreetham.github.io/zero-to-hero/2-mlp/docs/)** · **[Read the notebook](MoreMakeMore.ipynb)** · **[All five steps](../README.md)**

The explorer uses small examples you can change and replay. Nothing to install.

## What is implemented

The main runnable path uses 10-dimensional embeddings and a deep stack of 100-unit hidden layers. An independent 2D embedding experiment produces the plot below. Earlier scratch experiments are preserved as non-executing notes.

## Run it

Use Python 3.12 in a virtual environment. From this folder:

```shell
python -m pip install -r requirements.txt
python prepare_data.py
python -m jupyterlab MoreMakeMore.ipynb
```

The dataset is downloaded only by the explicit setup command. It is not bundled in this repository.

## Evidence and limits

No verified held-out score is advertised. The previous loss comparison was removed because its evaluation cell used the full-data tensors instead of the selected split. The repaired cell uses the requested split and freezes BatchNorm statistics.

The 2D plot is from a separate visualization model, not a projection of the primary model. Training is configured for 200,001 updates; lower `max_steps` for a smoke run, without treating that result as a benchmark.

![Character embeddings from the separate 2D experiment](embeddings_plot.png)

<details>
<summary>Put two characters in front of the same letter</summary>

Step through the three-character training windows. The same last character can give different inputs when the earlier context changes.

</details>

## Learning context

This is a learning implementation in the progression covered by Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) and [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html). The repository demonstrates implementation practice and investigation; it is not presented as a novel architecture. External datasets and dependencies retain their own terms.

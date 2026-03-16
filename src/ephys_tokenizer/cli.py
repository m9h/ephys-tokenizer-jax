"""Standalone CLI for EphysTokenizer.

Provides `tokenize` and `evaluate-tokenizer` commands using MNE directly
for data loading, without requiring neurojax for basic operation.
"""

import click
import jax
import jax.numpy as jnp
import equinox as eqx
import time
from pathlib import Path


@click.group()
def main():
    """EphysTokenizer: JAX-native electrophysiology tokenization."""
    pass


@main.command()
@click.argument("input_file", type=click.Path(exists=True))
@click.option("--n-tokens", default=64, help="Number of tokens in codebook.")
@click.option("--hidden-size", default=64, help="GRU hidden state dimension.")
@click.option("--token-dim", default=10, help="Decoder kernel length.")
@click.option("--n-layers", default=1, help="Number of GRU layers.")
@click.option(
    "--quantizer",
    default="temperature",
    type=click.Choice(["temperature", "vq", "fsq"]),
    help="Quantization backend.",
)
@click.option("--n-epochs", default=100, help="Training epochs.")
@click.option("--batch-size", default=32, help="Batch size.")
@click.option("--lr", default=1e-3, type=float, help="Learning rate.")
@click.option("--segment-length", default=200, type=int, help="Segment length in samples.")
@click.option("--output", "-o", required=True, help="Output model path (.eqx).")
@click.option("--seed", default=0, type=int, help="Random seed.")
def tokenize(input_file, n_tokens, hidden_size, token_dim, n_layers, quantizer,
             n_epochs, batch_size, lr, segment_length, output, seed):
    """Train an electrophysiology tokenizer on MEG/EEG data."""
    import mne
    from ephys_tokenizer import EphysTokenizer, fit, pve

    click.echo(f"Running on {jax.devices()}")
    start_time = time.time()

    # Load with MNE directly
    click.echo(f"Loading {input_file}...")
    raw = mne.io.read_raw(input_file, preload=True)
    data = jnp.array(raw.get_data().astype("float32"))
    sfreq = raw.info["sfreq"]
    click.echo(f"Loaded {data.shape[0]} channels, {data.shape[1]} samples @ {sfreq} Hz")

    # Segment into (N, L, C) format: data is (C, T) -> segments of (L, C)
    C, T = data.shape
    n_segments = T // segment_length
    if n_segments == 0:
        click.echo("Error: data shorter than segment-length.", err=True)
        return
    data_segmented = data[:, :n_segments * segment_length]
    data_segmented = data_segmented.reshape(C, n_segments, segment_length)
    data_segmented = jnp.transpose(data_segmented, (1, 2, 0))  # (N, L, C)
    click.echo(f"Segmented into {n_segments} segments of length {segment_length}")

    # Build model
    key = jax.random.PRNGKey(seed)
    key, model_key = jax.random.split(key)
    model = EphysTokenizer(
        n_tokens=n_tokens,
        hidden_size=hidden_size,
        token_dim=token_dim,
        n_layers=n_layers,
        quantizer_type=quantizer,
        key=model_key,
    )
    click.echo(f"Built EphysTokenizer: {quantizer} quantizer, {n_tokens} tokens")

    # Train
    click.echo(f"Training for {n_epochs} epochs...")
    model, history = fit(
        model, data_segmented,
        n_epochs=n_epochs, batch_size=batch_size, lr=lr, key=key,
    )
    click.echo(f"Final loss: {history['loss'][-1]:.6f}")

    # Evaluate
    out = model(data_segmented[:min(batch_size, n_segments)], temperature=jnp.array(0.01))
    score = pve(data_segmented[:min(batch_size, n_segments)], out.reconstruction)
    click.echo(f"PVE: {float(score):.1f}%")

    # Save
    eqx.tree_serialise_leaves(output, model)
    click.echo(f"Saved to {output}")
    click.echo(f"Done in {time.time() - start_time:.2f}s")


@main.command("evaluate-tokenizer")
@click.argument("model_file", type=click.Path(exists=True))
@click.argument("input_file", type=click.Path(exists=True))
@click.option("--n-tokens", default=64, help="Number of tokens (must match model).")
@click.option("--hidden-size", default=64, help="Hidden size (must match model).")
@click.option("--token-dim", default=10, help="Token dim (must match model).")
@click.option("--quantizer", default="temperature",
              type=click.Choice(["temperature", "vq", "fsq"]))
@click.option("--segment-length", default=200, type=int)
@click.option("--seed", default=0, type=int)
def evaluate_tokenizer_cmd(model_file, input_file, n_tokens, hidden_size, token_dim,
                           quantizer, segment_length, seed):
    """Evaluate a trained tokenizer on data."""
    import mne
    from ephys_tokenizer import EphysTokenizer, pve, pve_per_channel, token_utilization

    key = jax.random.PRNGKey(seed)

    # Rebuild model skeleton and load weights
    model = EphysTokenizer(
        n_tokens=n_tokens, hidden_size=hidden_size, token_dim=token_dim,
        quantizer_type=quantizer, key=key,
    )
    model = eqx.tree_deserialise_leaves(model_file, model)

    # Load with MNE directly
    raw = mne.io.read_raw(input_file, preload=True)
    data = jnp.array(raw.get_data().astype("float32"))
    C, T = data.shape
    n_segments = T // segment_length
    data_seg = data[:, :n_segments * segment_length].reshape(C, n_segments, segment_length)
    data_seg = jnp.transpose(data_seg, (1, 2, 0))

    # Evaluate
    out = model(data_seg, temperature=jnp.array(0.01))
    click.echo(f"PVE (global): {float(pve(data_seg, out.reconstruction)):.1f}%")
    ch_pve = pve_per_channel(data_seg, out.reconstruction)
    click.echo(f"PVE (per-ch): min={float(jnp.min(ch_pve)):.1f}%, max={float(jnp.max(ch_pve)):.1f}%")
    util = token_utilization(out.token_ids, n_tokens)
    click.echo(f"Token utilization: {float(util)*100:.1f}%")

"""Electrophysiology tokenization for JAX/Equinox.

Ports EphysTokenizer (OHBA, Oxford) to JAX and extends it with
VQ-VAE/FSQ quantization and neurojax-native extension tokenizers.
"""

from ephys_tokenizer._tokenizer import EphysTokenizer, TokenizerOutput
from ephys_tokenizer._encoder import RNNEncoder
from ephys_tokenizer._quantizer import (
    TemperatureQuantizer,
    VQQuantizer,
    FSQQuantizer,
)
from ephys_tokenizer._decoder import Conv1dDecoder
from ephys_tokenizer._baselines import (
    mu_law_tokenize,
    mu_law_detokenize,
    quantile_tokenize,
)
from ephys_tokenizer._metrics import pve, pve_per_channel, token_utilization
from ephys_tokenizer._vocab import refactor_vocabulary
from ephys_tokenizer._train import fit
from ephys_tokenizer._extensions import (
    SignatureTokenizer,
    RiemannianTokenizer,
    TFRTokenizer,
)
from ephys_tokenizer._dynamics_reg import KoopmanRegularizer
from ephys_tokenizer._consumer import TokenConsumer, evaluate_tokenizer

__all__ = [
    "EphysTokenizer",
    "TokenizerOutput",
    "RNNEncoder",
    "TemperatureQuantizer",
    "VQQuantizer",
    "FSQQuantizer",
    "Conv1dDecoder",
    "mu_law_tokenize",
    "mu_law_detokenize",
    "quantile_tokenize",
    "pve",
    "pve_per_channel",
    "token_utilization",
    "refactor_vocabulary",
    "fit",
    "SignatureTokenizer",
    "RiemannianTokenizer",
    "TFRTokenizer",
    "KoopmanRegularizer",
    "TokenConsumer",
    "evaluate_tokenizer",
]

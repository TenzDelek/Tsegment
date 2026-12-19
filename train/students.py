"""The small models that distill.py trains, and how each one starts.

    bert-3l     the teacher's embeddings and first 3 layers, copied (width 768)
    bert-small  4 layers, width 256, new
    bilstm      1 BiLSTM layer, 128 units each way, new
    bilstm-2l   2 BiLSTM layers, 256 units each way, new

The new models don't start from nothing: their syllable embeddings are the
teacher's, projected down to the smaller width (PCA).
"""
from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import (
    AutoModelForTokenClassification,
    BertConfig,
    BertForTokenClassification,
    PretrainedConfig,
    PreTrainedModel,
)
from transformers.modeling_outputs import TokenClassifierOutput

# The large model that the students copy: the `large` revision, because the main one is now a student itself.
TEACHER = "tenzdelek/tsegment"
TEACHER_REVISION = "large"

# Learning rate per student: a copied model needs small steps, a new one needs large ones.
STUDENTS = {"bert-3l": 5e-5, "bert-small": 5e-4, "bilstm": 1e-3, "bilstm-2l": 1e-3}


class BiLSTMConfig(PretrainedConfig):
    model_type = "tsegment-bilstm"

    def __init__(self, vocab_size: int = 30000, embedding_size: int = 128, hidden_size: int = 128, num_layers: int = 1,
                 dropout: float = 0.1, **kwargs) -> None:
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout


class BiLSTMForTokenClassification(PreTrainedModel):
    config_class = BiLSTMConfig

    def __init__(self, config: BiLSTMConfig) -> None:
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab_size, config.embedding_size)
        self.dropout = nn.Dropout(config.dropout)
        self.lstm = nn.LSTM(config.embedding_size, config.hidden_size, config.num_layers, batch_first=True,
                            bidirectional=True, dropout=config.dropout if config.num_layers > 1 else 0.0)
        self.classifier = nn.Linear(2 * config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids, attention_mask, **_) -> TokenClassifierOutput:
        x = self.dropout(self.embeddings(input_ids))
        x = pack_padded_sequence(x, attention_mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        # On a Mac, PyTorch's oneDNN backend fails on an LSTM ("could not create a primitive"), so it is off here.
        with torch.backends.mkldnn.flags(enabled=False) if input_ids.device.type == "cpu" else nullcontext():
            x, _ = self.lstm(x)
        x, _ = pad_packed_sequence(x, batch_first=True, total_length=input_ids.shape[1])
        return TokenClassifierOutput(logits=self.classifier(self.dropout(x)))


def source(model: str) -> dict:
    """Arguments for from_pretrained: the default teacher comes from its own revision."""
    return {"pretrained_model_name_or_path": str(model), **({"revision": TEACHER_REVISION} if model == TEACHER else {})}


def project(table: torch.Tensor, width: int, std: float) -> torch.Tensor:
    """The embedding table reduced to its `width` main directions, scaled to a standard deviation of `std`."""
    table = table.detach().float().cpu()
    table = table - table.mean(0)
    _, directions = torch.linalg.eigh(table.T @ table)  # smallest first
    small = table @ directions[:, -width:].flip(1)
    return small * (std / small.std())


def build(name: str, teacher) -> PreTrainedModel:
    """A new student. `teacher` is the trained BERT tagger."""
    cfg = teacher.config
    labels = {"id2label": cfg.id2label, "label2id": cfg.label2id}
    table = teacher.get_input_embeddings().weight
    vocab = table.shape[0]
    if name == "bert-3l":
        small = BertConfig.from_dict({**cfg.to_dict(), "num_hidden_layers": 3, "dtype": "float32"})
        model = BertForTokenClassification(small)
        wanted = model.state_dict()
        kept = {k: v.float() for k, v in teacher.state_dict().items() if k in wanted}
        model.load_state_dict(kept)  # strict: every weight comes from the teacher
        return model
    if name == "bert-small":
        model = BertForTokenClassification(BertConfig(
            vocab_size=vocab, hidden_size=256, num_hidden_layers=4, num_attention_heads=4, intermediate_size=1024,
            max_position_embeddings=cfg.max_position_embeddings, pad_token_id=cfg.pad_token_id, **labels))
        std = 0.02
    elif name in ("bilstm", "bilstm-2l"):
        size = {"hidden_size": 128, "num_layers": 1} if name == "bilstm" else {"hidden_size": 256, "num_layers": 2}
        model = BiLSTMForTokenClassification(BiLSTMConfig(vocab_size=vocab, embedding_size=128, **size, **labels))
        std = 0.1
    else:
        raise ValueError(f"unknown student {name!r}; choose from {', '.join(STUDENTS)}")
    emb = model.embeddings if name.startswith("bilstm") else model.get_input_embeddings()
    with torch.no_grad():
        emb.weight.copy_(project(table, emb.weight.shape[1], std))
    return model


def load_student(folder):
    """Load a saved student of either kind."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    if BiLSTMConfig.model_type not in CONFIG_MAPPING:
        from transformers import AutoConfig

        AutoConfig.register(BiLSTMConfig.model_type, BiLSTMConfig)
        AutoModelForTokenClassification.register(BiLSTMConfig, BiLSTMForTokenClassification)
    return AutoModelForTokenClassification.from_pretrained(**source(folder), dtype=torch.float32)

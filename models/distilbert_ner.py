"""
DistilBERT for Token Classification (NER).

Architecture:
    DistilBERT encoder → Dropout → Linear → num_tags
    
Handles subword token alignment: only the first subword of each
original word receives a label; subsequent subwords are masked (-100).
"""
import torch
import torch.nn as nn
import transformers


class DistilBertNER(nn.Module):
    def __init__(self, model_name: str, num_tags: int, dropout: float = 0.2):
        super().__init__()
        self.distilbert = transformers.DistilBertModel.from_pretrained(model_name)
        hidden_size = self.distilbert.config.hidden_size  # 768
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_tags)

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = self.dropout(outputs.last_hidden_state)
        logits = self.classifier(sequence_output)  # (batch, seq_len, num_tags)

        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))

        return {"loss": loss, "logits": logits}

    def predict(self, input_ids, attention_mask):
        """Return predicted tag indices."""
        with torch.no_grad():
            out = self.forward(input_ids, attention_mask)
            return torch.argmax(out["logits"], dim=-1)

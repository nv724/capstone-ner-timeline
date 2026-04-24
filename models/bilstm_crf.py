"""
BiLSTM-CRF for Named Entity Recognition.

Architecture:
    Word Embedding (+ optional pretrained) ─┐
    Character CNN Embedding ────────────────┤→ Concat → BiLSTM → Linear → CRF
    
The CRF layer enforces valid BIO transitions at decode time.
"""
import torch
import torch.nn as nn
from typing import List, Tuple, Optional


class CharCNN(nn.Module):
    """Character-level CNN to produce word representations from characters."""
    def __init__(self, num_chars: int, char_emb_dim: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.char_embedding = nn.Embedding(num_chars, char_emb_dim, padding_idx=0)
        self.conv = nn.Conv1d(char_emb_dim, out_channels, kernel_size, padding=kernel_size // 2)

    def forward(self, char_ids):
        # char_ids: (batch, seq_len, max_word_len)
        batch, seq_len, word_len = char_ids.size()
        x = char_ids.view(batch * seq_len, word_len)
        x = self.char_embedding(x)  # (B*S, W, char_emb)
        x = x.transpose(1, 2)       # (B*S, char_emb, W)
        x = self.conv(x)            # (B*S, out_channels, W)
        x = torch.max(x, dim=2)[0]  # (B*S, out_channels)
        return x.view(batch, seq_len, -1)


class CRF(nn.Module):
    """
    Linear-chain Conditional Random Field.
    Computes the partition function and Viterbi decoding.
    """
    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        # transitions[i][j] = score of transitioning from tag j to tag i
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.randn(num_tags))
        self.end_transitions = nn.Parameter(torch.randn(num_tags))

    def forward(self, emissions, tags, mask):
        """Compute negative log-likelihood."""
        # emissions: (batch, seq_len, num_tags)
        # tags: (batch, seq_len)
        # mask: (batch, seq_len)  float
        nll = -self._compute_log_likelihood(emissions, tags, mask)
        return nll.mean()

    def _compute_log_likelihood(self, emissions, tags, mask):
        batch_size, seq_len, _ = emissions.size()
        score = self._compute_score(emissions, tags, mask)
        partition = self._compute_partition(emissions, mask)
        return score - partition

    def _compute_score(self, emissions, tags, mask):
        batch_size, seq_len, _ = emissions.size()
        score = self.start_transitions[tags[:, 0]]
        score += emissions[:, 0].gather(1, tags[:, 0].unsqueeze(1)).squeeze(1)

        for i in range(1, seq_len):
            score += self.transitions[tags[:, i], tags[:, i - 1]] * mask[:, i]
            score += emissions[:, i].gather(1, tags[:, i].unsqueeze(1)).squeeze(1) * mask[:, i]

        # End transition
        last_tag_idx = mask.long().sum(dim=1) - 1
        last_tags = tags.gather(1, last_tag_idx.unsqueeze(1)).squeeze(1)
        score += self.end_transitions[last_tags]
        return score

    def _compute_partition(self, emissions, mask):
        batch_size, seq_len, num_tags = emissions.size()
        alpha = self.start_transitions.unsqueeze(0) + emissions[:, 0]  # (batch, num_tags)

        for i in range(1, seq_len):
            emit_score = emissions[:, i].unsqueeze(1)  # (batch, 1, num_tags)
            trans_score = self.transitions.unsqueeze(0)  # (1, num_tags, num_tags)
            alpha_expand = alpha.unsqueeze(2)  # (batch, num_tags, 1)
            scores = alpha_expand + trans_score + emit_score  # (batch, num_tags, num_tags)
            new_alpha = torch.logsumexp(scores, dim=1)  # (batch, num_tags)
            m = mask[:, i].unsqueeze(1)
            alpha = new_alpha * m + alpha * (1 - m)

        alpha = alpha + self.end_transitions.unsqueeze(0)
        return torch.logsumexp(alpha, dim=1)

    def decode(self, emissions, mask):
        """Viterbi decoding."""
        batch_size, seq_len, num_tags = emissions.size()
        viterbi = self.start_transitions.unsqueeze(0) + emissions[:, 0]
        backpointers = []

        for i in range(1, seq_len):
            emit = emissions[:, i].unsqueeze(1)
            trans = self.transitions.unsqueeze(0)
            scores = viterbi.unsqueeze(2) + trans + emit
            max_scores, bp = scores.max(dim=1)
            m = mask[:, i].unsqueeze(1)
            viterbi = max_scores * m + viterbi * (1 - m)
            backpointers.append(bp)

        viterbi += self.end_transitions.unsqueeze(0)

        # Backtrace
        best_paths = []
        _, best_last = viterbi.max(dim=1)
        for b in range(batch_size):
            path = [best_last[b].item()]
            length = int(mask[b].sum().item())
            for i in range(length - 2, -1, -1):
                path.append(backpointers[i][b][path[-1]].item())
            path.reverse()
            best_paths.append(path)

        return best_paths


class BiLSTMCRF(nn.Module):
    """
    BiLSTM-CRF model for sequence labeling.
    """
    def __init__(
        self,
        vocab_size: int,
        num_chars: int,
        num_tags: int,
        word_emb_dim: int = 100,
        char_emb_dim: int = 30,
        char_hidden_dim: int = 50,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.word_embedding = nn.Embedding(vocab_size, word_emb_dim, padding_idx=0)
        self.char_cnn = CharCNN(num_chars, char_emb_dim, char_hidden_dim)
        self.dropout = nn.Dropout(dropout)

        lstm_input_dim = word_emb_dim + char_hidden_dim
        self.lstm = nn.LSTM(
            lstm_input_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0,
        )
        self.hidden2tag = nn.Linear(hidden_dim * 2, num_tags)
        self.crf = CRF(num_tags)

    def _get_emissions(self, word_ids, char_ids):
        word_emb = self.word_embedding(word_ids)
        char_emb = self.char_cnn(char_ids)
        x = torch.cat([word_emb, char_emb], dim=-1)
        x = self.dropout(x)
        lstm_out, _ = self.lstm(x)
        lstm_out = self.dropout(lstm_out)
        emissions = self.hidden2tag(lstm_out)
        return emissions

    def forward(self, word_ids, char_ids, tag_ids, lengths):
        """Compute CRF loss."""
        emissions = self._get_emissions(word_ids, char_ids)
        # Build mask from lengths
        batch_size, max_len = word_ids.size()
        mask = torch.arange(max_len, device=word_ids.device).unsqueeze(0) < lengths.unsqueeze(1)
        mask = mask.float()
        loss = self.crf(emissions, tag_ids, mask)
        return loss

    def predict(self, word_ids, char_ids, lengths):
        """Viterbi decode."""
        emissions = self._get_emissions(word_ids, char_ids)
        batch_size, max_len = word_ids.size()
        mask = torch.arange(max_len, device=word_ids.device).unsqueeze(0) < lengths.unsqueeze(1)
        mask = mask.float()
        return self.crf.decode(emissions, mask)

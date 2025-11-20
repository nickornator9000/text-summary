import torch
from torch import nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.5):
        """
        NT-Xent (Contrastive) Loss, as described in Zheng et al, "Enhanced Seq2Seq Autoencoder via Contrastive Learning
        for Abstractive Text Summarization".

        Computes contrastive loss for a batch of embedding pairs. The inputs z_i and z_j are views of the embeddings:
        one is original and the other is augmented. NT-Xent loss encourages the model to bring positive pairs closer
        while pushing apart negative pairs in the embedding space.

        Positive pairs are those which are from the same document, or from a source document and a faithful summary
        of that document. Negative pairs are those from different documents, or a source document and a non-faithful
        summary.

        Args:
            temperature (float): Scales similarities.
        """
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature

    def forward(self, z_i, z_j):
        """
        Args:
            z_i (torch.Tensor): Embeddings from first augmented view (or original document)
            z_j (torch.Tensor): Embeddings from second augmented view (or summary)

        Returns:
            torch.Tensor: Scalar loss value
        """
        batch_size = z_i.shape[0]

        # Normalize for cosine similarity
        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)

        z = torch.cat([z_i, z_j], dim=0)
        similarity_matrix = torch.mm(z, z.t()) / self.temperature # Value at [i, j] is similarity between z_i and z_j

        # Create boolean mask to avoid self-similarity. All true values get replaced with -1e9. This works like an
        # identity matrix except values along the diagonal are True, and get replaced with the very small negative value.
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
        similarity_matrix = similarity_matrix.masked_fill(mask, -1e9)

        # Labels identify which column is the positive pair for each row
        labels = torch.cat([torch.arange(batch_size, 2 * batch_size), torch.arange(0, batch_size)], dim=0)
        labels = labels.to(z.device)

        loss = F.cross_entropy(similarity_matrix, labels)

        return loss

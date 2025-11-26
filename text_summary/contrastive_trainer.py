from text_summary.losses.contrastive_loss import ContrastiveLoss
from text_summary.summary_trainer import SummaryTransformerTrainer
import torch

class ContrastiveTrainer(SummaryTransformerTrainer):
    def __init__(self, temperature=0.5, contrastive_weight=0.1, max_gen_length=128,
                 min_gen_length=10, num_beams=1, *args, **kwargs):
        """
        Fine-tuning trainer that combines cross-entropy loss with contrastive loss between
        model-generated summaries and ground-truth summaries.

        Process flow:
        1. Compute CE Loss from model outputs
        2. Generate summary from document
        3. Encode generated summary to get embeddings
        4. Encode ground-truth summary to get embeddings
        5. Compute contrastive loss between generated and ground-truth summary embeddings
        6. Total Loss = CE Loss + contrastive_weight × Contrastive Loss

        # TODO: Can we optimize summary generation? It's the most expensive part of this training run

        Args:
            temperature: Temperature parameter for contrastive loss
            contrastive_weight: Weight for contrastive loss component
            max_gen_length: Max length for generated summaries
            min_gen_length: Minimum length for generated summaries
            num_beams: Number of beams for generation
        """
        super().__init__(*args, **kwargs)
        self.contrastive_loss = ContrastiveLoss(temperature=temperature)
        self.contrastive_weight = contrastive_weight
        self.max_gen_length = max_gen_length
        self.min_gen_length = min_gen_length
        self.num_beams = num_beams
        self._step_count = 0

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute combined cross-entropy + contrastive loss.
        """
        # CE loss
        outputs = model(**inputs)
        ce_loss = outputs.loss

        # Generate summaries from the documents
        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=self.max_gen_length,
                min_length=self.min_gen_length,
                num_beams=self.num_beams,
                do_sample=False,
                use_cache=True,
            )

        # Get embeddings for generated summaries
        generated_attention_mask = (generated_ids != self.processing_class.pad_token_id).long()

        generated_outputs = model.encoder(
            input_ids=generated_ids,
            attention_mask=generated_attention_mask,
            return_dict=True
        )
        generated_embeddings = self._mean_pool(
            generated_outputs.last_hidden_state,
            generated_attention_mask.float()
        )

        # Get embeddings for ground-truth summaries
        # Replace -100 with pad token for encoding
        labels = inputs.get("labels")
        gt_summary_ids = torch.where(labels != -100, labels, self.processing_class.pad_token_id)
        gt_attention_mask = (gt_summary_ids != self.processing_class.pad_token_id).float()

        gt_outputs = model.encoder(
            input_ids=gt_summary_ids,
            attention_mask=gt_attention_mask.long(),
            return_dict=True
        )
        gt_embeddings = self._mean_pool(
            gt_outputs.last_hidden_state,
            gt_attention_mask
        )

        # Compute contrastive loss
        contrastive_loss_value = self.contrastive_loss(generated_embeddings, gt_embeddings)

        # Combine losses
        total_loss = ce_loss + self.contrastive_weight * contrastive_loss_value

        return (total_loss, outputs) if return_outputs else total_loss

    def _mean_pool(self, hidden_states, mask):
        mask_expanded = mask.unsqueeze(-1)
        sum_hidden = (hidden_states * mask_expanded).sum(dim=1)
        sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
        return sum_hidden / sum_mask

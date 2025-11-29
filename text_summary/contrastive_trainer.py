from text_summary.losses.contrastive_loss import ContrastiveLoss
from text_summary.summary_trainer import SummaryTransformerTrainer
import torch
import torch.nn as nn
import torch.nn.functional as F

class ContrastiveTrainer(SummaryTransformerTrainer):
    def __init__(self, hidden_size,temperature=0.5, contrastive_weight=0.1,momentum_rate=0.999, 
                 max_gen_length=128,min_gen_length=10, num_beams=1, projection_dim=256, *args, **kwargs):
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
        self.momentum_rate = momentum_rate
        self.contrastive_weight = contrastive_weight
        self.max_gen_length = max_gen_length
        self.min_gen_length = min_gen_length
        self.num_beams = num_beams
        self._step_count = 0

        # Projection head for stability
        self.decoder_proj = nn.Linear(hidden_size, projection_dim).to(self.model.device)
        self.momentum_proj = nn.Linear(hidden_size, projection_dim).to(self.model.device)
        self.non_linear = nn.ReLU()

        # Initialize target head with same weights as online head:
        self.momentum_proj.load_state_dict(self.decoder_proj.state_dict())

    @torch.no_grad()
    def _update_momentum_projection(self):
        """
        Updates the momentum projection head (target view) using a moving average
        of the online projection head.
        """
        m = self.momentum_rate
        for param_online, param_momentum in zip(
            self.decoder_proj.parameters(), 
            self.momentum_proj.parameters()
        ):
            # Formula: target = m * target + (1 - m) * online
            param_momentum.data = param_momentum.data * m + param_online.data * (1. - m)

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        self._update_momentum_projection()


    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute combined cross-entropy + contrastive loss.
        """

        # CE loss
        outputs = model(**inputs,output_hidden_states=True,use_cache=False)
        ce_loss = outputs.loss
        generated_ids = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=self.max_gen_length,
            min_length=self.min_gen_length,
            num_beams=self.num_beams,
            use_cache=True,
        )
        gen_mask = (generated_ids != self.processing_class.pad_token_id).long()
        with torch.no_grad():
            gen_outputs = model.encoder(
                input_ids=generated_ids,
                attention_mask=gen_mask,
                return_dict=True
            )
        gen_hidden = gen_outputs.last_hidden_state
        generated_embeddings_raw = self._mean_pool(gen_hidden, gen_mask)
        generated_embeddings =  F.normalize(self.non_linear(self.decoder_proj(generated_embeddings_raw)), dim=-1)

        labels = inputs["labels"]
        target_ids = torch.where(labels!=-100,labels,self.processing_class.pad_token_id)
        target_mask = (target_ids != self.processing_class.pad_token_id).long()
        with torch.no_grad():
            target_outputs = model.encoder(
                input_ids=target_ids,
                attention_mask=target_mask,
                return_dict=True
            )
        target_hidden = target_outputs.last_hidden_state
        target_embeddings_raw = self._mean_pool(target_hidden,target_mask)
        target_embeddings = F.normalize(self.non_linear(self.momentum_proj(target_embeddings_raw)),dim=-1)
        # Compute contrastive loss
        contrastive_loss_value = self.contrastive_loss(generated_embeddings, target_embeddings)

        # Combine losses
        total_loss = ce_loss + self.contrastive_weight * contrastive_loss_value

        return (total_loss, outputs) if return_outputs else total_loss

    def _mean_pool(self, hidden_states, mask):
        mask_expanded = mask.unsqueeze(-1)
        sum_hidden = (hidden_states * mask_expanded).sum(dim=1)
        sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
        return sum_hidden / sum_mask

# Generate summaries from the documents
# with torch.no_grad():
#     generated_ids = model.generate(
#         input_ids=inputs["input_ids"],
#         attention_mask=inputs["attention_mask"],
#         max_length=self.max_gen_length,
#         min_length=self.min_gen_length,
#         num_beams=self.num_beams,
#         do_sample=False,
#         use_cache=True,
#     )

# # Get embeddings for generated summaries
# generated_attention_mask = (generated_ids != self.processing_class.pad_token_id).long()

# generated_outputs = model.encoder(
#     input_ids=generated_ids,
#     attention_mask=generated_attention_mask,
#     return_dict=True
# )
# generated_embeddings = self._mean_pool(
#     generated_outputs.last_hidden_state,
#     generated_attention_mask.float()
# )

# Get embeddings for ground-truth summaries
# Replace -100 with pad token for encoding
# labels = inputs.get("labels")

# gt_outputs = model.encoder(
#     input_ids=gt_summary_ids,
#     attention_mask=gt_attention_mask.long(),
#     return_dict=True
# )
# gt_embeddings_raw = self._mean_pool(
#     gt_outputs.last_hidden_state,
#     gt_attention_mask
# )
# gt_embeddings = self.non_linear(self.encoder_proj(gt_embeddings_raw))
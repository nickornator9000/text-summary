from transformers import AutoModelForSeq2SeqLM
from transformers import AutoTokenizer
import torch.nn as nn
import torch

class SummarizationTransformer(nn.Module):
    def __init__(
        self,
        model_name_or_path: str,
        device: str | None = None,
        max_input_length: int = 512,
        **model_kwargs
    ):
        super().__init__()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name_or_path,
            **model_kwargs
        ).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        
        self.model.eval()
        self.model_name = model_name_or_path
        self.max_input_length = max_input_length

        self.default_generation_config = {
            'max_length': 300,
            'min_length': 30,
            'num_beams': 4,
            'early_stopping': True,
            'no_repeat_ngram_size': 3,
        }

    def summarize(
            self,
            texts: list[str],
            batch_size: int = 8, 
            **kwargs):
        generation_config = {**self.default_generation_config, **kwargs}
        batched_summaries = []
        if len(texts)==1: single_text=True
        for i in range(0,len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_input_length,
                padding=True,
                pad_to_multiple_of=8
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                    **generation_config
                )

                summaries = self.tokenizer.batch_decode(
                    outputs,
                    skip_special_tokens=True
                )
                batched_summaries.extend(summaries)

        return batched_summaries[0] if single_text else batched_summaries


    def train(self, mode: bool = True):
        self.model.train(mode)
        return self
    
    def eval(self):
        self.model.eval()
        return self
    
    def __call__(self, *args, **kwargs):
        return self.summarize(*args,**kwargs)

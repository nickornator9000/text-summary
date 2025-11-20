from torch.utils.data import Dataset

class DenoisingSeq2SeqDataset(Dataset):
    def __init__(
        self,
        texts,
        tokenizer,
        noise_fn,
        max_length=256
    ):
        self.texts = texts
        self.tokenizer = tokenizer
        self.noise_fn = noise_fn
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, index):
        clean = self.texts[index]
        noisy = self.noise_fn(clean)

        model_inputs = self.tokenizer(
            noisy,
            max_length=self.max_length,
            truncation=True,
            pading="max_length",
            return_tensors="pt"
        )

        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                clean,
                max_length=self.max_length,
                truncation=True,
                pading="max_length",
                return_tensors="pt"
            )
        
        return {
            "input_ids": model_inputs["input_ids"].squeeze(),
            "attention_mask": model_inputs["attention_mask"].squeeze(),
            "labels": labels["input_ids"].squeeze()
        }
from torch.utils.data import Dataset

class DenoisingSeq2SeqDataset(Dataset):
    def __init__(
        self,
        texts,
        tokenizer,
        noise_fn,
        max_length=256,
        fixed_noise=False
    ):
        self.texts = texts
        self.tokenizer = tokenizer
        self.noise_fn = noise_fn
        self.max_length = max_length
        self.fixed_noise = fixed_noise

        if fixed_noise:
            self.noisy_text = [self.noise_fn(t["text"]) for t in texts]

    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, index):
        clean = self.texts[index]["text"]
        
        if self.fixed_noise:
            noisy = self.noisy_text[index]
        else: 
            noisy = self.noise_fn(clean)

        model_inputs = self.tokenizer(
            noisy,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors=None
        )

        labels = self.tokenizer(
            text_target=clean,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors=None
        )["input_ids"]
        
        return {
            "input_ids": model_inputs["input_ids"],
            "attention_mask": model_inputs["attention_mask"],
            "labels": labels
        }
from torch.utils.data import Dataset


class ContrastiveLossDataset(Dataset):
    def __init__(
        self,
        dataset,
        tokenizer,
        max_source_length=512,
        max_target_length=128,
        prefix="summarize: ",
        article_column="article",
        summary_column="highlights"
    ):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        self.prefix = prefix
        self.article_column = article_column
        self.summary_column = summary_column

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        article = self.dataset[index][self.article_column]
        summary = self.dataset[index][self.summary_column]

        # Add task prefix for T5
        input_text = self.prefix + article

        # Tokenize input (article)
        model_inputs = self.tokenizer(
            input_text,
            max_length=self.max_source_length,
            truncation=True,
            padding="max_length",
            return_tensors=None
        )

        # Tokenize target (summary)
        labels = self.tokenizer(
            text_target=summary,
            max_length=self.max_target_length,
            truncation=True,
            padding="max_length",
            return_tensors=None
        )["input_ids"]

        return {
            "input_ids": model_inputs["input_ids"],
            "attention_mask": model_inputs["attention_mask"],
            "labels": labels
        }

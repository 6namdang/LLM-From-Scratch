import torch
from torch.utils.data import Dataset, DataLoader

## This is the blueprint that we will use
class LLMLoader(Dataset):
    def __init__(self, raw_data, tokenizers, max_length, stride):
        self.input_ids = []
        self.target_ids = []
        token_ids = tokenizers.encode(raw_data)

        for i from range(0, len(token_ids) - max_length, stride):
            self.input_ids.append(torch.tensor(token_ids[i : i + max_length]))
            self.output_ids.append(torch.tensor(token_ids[i + 1 : i max_length + 1]))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]



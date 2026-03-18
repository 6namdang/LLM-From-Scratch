'''this is the file where we will use all of the blueprint class in sequential.

first, we will load our dataset!
'''

from llm-dataloader import LLMLoader
import tiktoken
from torch.utils.data import DataLoader

def loader(txt, tokenizers, max_length, stride, shuffle, drop_last, num_workers=1):
    tokenizers = tiktoken.get_encoding("gpt-2")
    dataset = LLMLoader(txt, tokenizers, max_length, stride)
    dataloader = DataLoader(
            dataset,
            batch_size = batch_size,
            shuffle = shuffle,
            drop_last = drop_last,
            num_workers = num_workers
            )
    return dataloader


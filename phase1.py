with open("the-verdict.txt", "r") as f:
    text = f.read()
#this line is just bullshit line for testing
print(f"The number of unique characters are: {len(set(text))} ")


print(text[:100])

import re
#this line split every single characters into an array element
preprocessed = re.split(r"([.,:;?_!\"()']|--|\s)", text)

#this line remove all the whitespace element
preprocessed = [item for item in preprocessed if item.strip()]
print(preprocessed[:30])
print(len(preprocessed))

#now it's time to turn these array of words into tokens.

str_to_num = {ch : i for i, ch in enumerate(preprocessed)}
num_to_str = {i : ch for i, ch in enumerate(preprocessed)}

#str_to_num dict also needs to use <|unk|> token, <|endoftext|> token
str_to_num['<|unk|>'] = len(str_to_num) + 2
str_to_num['<|endoftext|>'] = len(str_to_num) + 1

print(str_to_num['<|unk|>'])

encode = lambda x : [str_to_num[ch] for ch in x]
decode = lambda y : ["".join(num_to_str[i] for i in y)]



print(encode("I"))

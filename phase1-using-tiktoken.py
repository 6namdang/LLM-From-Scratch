import tiktoken

with open("the-verdict.txt", "r", encoding='utf-8') as f:
    text = f.read()

tokenizers = tiktoken.get_encoding("gpt2")

integers = tokenizers.encode(text)
print(f" the length of this encoded text is: {len(integers)}")

enc_sample = integers[50:]

context_size = 10
x = enc_sample[:context_size]
y = enc_sample[1:context_size+1]

print(f"x : {x}")
print(f"y : {y}")

for i in range(1, context_size + 1):
    print(f"{enc_sample[:i]} --> {enc_sample[i]}")

print("I am testing on unknown words")
unkn = tokenizers.encode("Akwirw ier", allowed_special={"<|unknown|>"})
print(f"the word that i chose to test is \n{unkn}")
print(f"does it match? {tokenizers.decode(unkn)}")



    

# import urduhack

# print("UrduHack version:", urduhack.__version__ if hasattr(urduhack, "__version__") else "unknown")

# print("\nAvailable attributes:")
# for item in dir(urduhack):
#     if not item.startswith("_"):
#         print(item)

# import urduhack

# print("UrduHack version:", urduhack.__version__)

# print("\nTokenization module:")
# for item in dir(urduhack.tokenization):
#     if not item.startswith("_"):
#         print(item)

import urduhack
urduhack.download()

text = "پاکستان کا دارالحکومت اسلام آباد ہے۔ یہ ایک خوبصورت شہر ہے۔"

sentences = urduhack.tokenization.word_tokenizer(text)

print("--- Sentence Tokenization ---")

for sentence in sentences:
    print(sentence)
import urduhack
import re

data = open("dataset.txt" , 'r' , encoding = 'utf-8')
# print(data.read())
data = data.read()
urduhack.download()

# normalized_text = urduhack.normalization.normalize(data)

# print(normalized_text[:500])

# # saving the normalized text 
# with open("normalized_dataset.txt" , 'w' , encoding = 'utf-8') as file:
#     file.write(normalized_text)


# # tokenizing the normalized data 
# tokens = urduhack.tokenization.word_tokenizer(normalized_text)
# print(tokens)

# loading the normalized text
data = open("normalized_dataset.txt" , "r" , encoding = 'utf-8').read()


print("="*7,"normalized dataset","="*7)
print(data[:500])


print("-"*20)
# running the code for sentence tokenizer 
# sentences = urduhack.word_tokenizer(data)
# sentences = urduhack.tokenization.sentence_tokenizer(data)

# for sentence in sentences:
#     words = urduhack.tokenization.word_tokenizer(sentence)
#     print(" Words :- ",words)

# import re
print("tokens")

words = re.findall(r'[\u0600-\u06FF]+|[۔،؟!]', data[:100])

print(words)
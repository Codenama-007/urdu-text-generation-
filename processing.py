import urduhack
from urduhack import Pipeline
from urduhack.normalization import normalize_characters
from urduhack.preprocessing import normalize_whitespace, remove_punctuation

# Sample Urdu text with irregular spaces, punctuation, and mixed entities
raw_text = "پاکستان کا دارالحکومت   اسلام آباد ہے؟ جی ہاں!"

# 1. Text Preprocessing & Character Normalization
# Fixes character encodings, removes extra spaces, and strips punctuation
normalized_chars = normalize_characters(raw_text)
clean_text = remove_punctuation(normalize_whitespace(normalized_chars))
print("--- Preprocessed & Normalized Text ---")
print(clean_text)


# 2. Word and Sentence Tokenization
# splits text into individual sentences and words
print("\n--- Tokenization ---")
sentences = urduhack.sentence_tokenizer(clean_text)
for i, sentence in enumerate(sentences, 1):
    words = urduhack.word_tokenizer(sentence)
    print(f"Sentence {i}: {sentence}")
    print(f"Words: {words}")


# 3. Pipeline Module: POS Tagging & NER
# Processes text through the full pipeline to extract grammatical and entity data
nlp = Pipeline()
doc = nlp(clean_text)

print("\n--- POS Tagging & NER Results ---")
for sentence in doc.sentences:
    for word in sentence.words:
        # word.text = Token, word.pos = Part of Speech, word.ner = Named Entity
        print(f"Word: {word.text:12} | POS: {word.pos:5} | NER: {word.ner}")

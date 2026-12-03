import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer

# ---------------------------------
# LOAD WORDS
# ---------------------------------

with open('dataset/words.txt', 'r') as file:
    words = file.read().splitlines()

# ---------------------------------
# CREATE CHARACTER SEQUENCES
# ---------------------------------

input_sequences = []

for word in words:

    # Generate sequences
    for i in range(1, len(word)):

        sequence = word[:i+1]

        input_sequences.append(sequence)

# ---------------------------------
# DISPLAY GENERATED SEQUENCES
# ---------------------------------

print("Generated Sequences:\n")

for seq in input_sequences:
    print(seq)
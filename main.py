# This file contains all the code regarding the text processing and vectorization of the text data. The code reads the dataset, prints the length of characters, and displays the first 250 characters. It also identifies unique characters in the dataset and sets up a StringLookup layer to convert characters into numeric IDs for further processing.
import tensorflow as tf
import os
import time 


# Functions part 
def text_from_ids(ids):
  return tf.strings.reduce_join(chars_from_ids(ids), axis=-1)

# This function part will basically basically split the datset content
def split_input_target(sequence):
    input_text = sequence[:-1]
    target_text = sequence[1:]
    return input_text , target_text




data = open('dataset.txt' , 'rb').read().decode(encoding = 'utf-8')
# The unique characters in the file
vocab = sorted(set(data))

# This is the first part 
example_urdu_text = example_urdu_text = ["ہندوستان", "سلام"]

chars = tf.strings.unicode_split(example_urdu_text , input_encoding = 'UTF-8')

# Breaks each Urdu word into separate characters for TensorFlow processing.
print(chars)

# this is the second part 
# creating a layer that converts tokens to characters ids
ids_from_chars = tf.keras.layers.StringLookup(vocabulary = list(vocab) , mask_token = None)

# Converts each Unicode character into its corresponding numeric ID.
ids = ids_from_chars(chars)
print(ids)


# This will be the third part 
# This part will be about inverting the representation and recover human readable strings 

chars_from_ids = tf.keras.layers.StringLookup(
    vocabulary = ids_from_chars.get_vocabulary() , mask_token = None , invert = True
)
chars = chars_from_ids(ids)
# This layer recovers the characters from the vectors of IDs, and returns them as a tf.RaggedTensor of characters:

print(chars)
# actual_text = text_from_ids(ids)
# print(actual_text)


# This is the fourth part 
# This will be the prediction task 

"""
Given a character, or a sequence of characters, what is the most probable next character? This is the task you're training the model to perform. The input to the model will be a sequence of characters, and you train the model to predict the output—the following character at each time step.

Since RNNs maintain an internal state that depends on the previously seen elements, given all the characters computed until this moment, what is the next character?
"""

# Creating the training exmaples and targets
"""
Next divide the text into example sequences. Each input sequence will contain seq_length characters from the text.

For each input sequence, the corresponding targets contain the same length of text, except shifted one character to the right.

So break the text into chunks of seq_length+1. For example, say seq_length is 4 and our text is "Hello". The input sequence would be "Hell", and the target sequence "ello".

To do this first use the tf.data.Dataset.from_tensor_slices function to convert the text vector into a stream of character indices.
"""

all_ids = ids_from_chars(tf.strings.unicode_split(data , 'UTF-8'))
print(all_ids)

ids_dataset = tf.data.Dataset.from_tensor_slices(all_ids)

for ids in ids_dataset.take(10):
    print(chars_from_ids(ids).numpy().decode('utf-8'))
    
seq_length = 100

# The batch method lets you easily convert these individual characters to sequences of the desired size.
sequences = ids_dataset.batch(seq_length + 1 , drop_remainder = True)

for seq in sequences.take(1):
    print(chars_from_ids(seq))
    
# Just taking a peek on what is happening here  
# for seq in sequences.take(5):
#   print(text_from_ids(seq).numpy().decode('utf-8'))

# testing the split_sequence functions 
# string = split_input_target(list("Tensorflow"))
# print(string)

dataset = sequences.map(split_input_target)
# print(dataset.decode("utf-8"))

for input_text , sample_text in dataset.take(1):
    print(f"Input Text :- {text_from_ids(input_text).numpy().decode('utf-8')}")
    print(f"Sample Text :- {text_from_ids(sample_text).numpy().decode('utf-8')}")
    
    
    
# This is the Fifth part of the process
"""
#Create training batches
You used tf.data to split the text into manageable sequences. But before feeding this data into the model, you need to shuffle the data and pack it into batches.
"""

# Batch Size 
BATCH_SIZE = 64

# Buffer size to shuffle the dataset 
"""
TF data is designed to work with possibly infinite sequences , so it doesnt attempt to shuffle the entire sequence in memory . Instead it maintains a buffer in which it shuffles the elements 
"""
BUFFER_SIZE = 1000


dataset = (dataset.shuffle(BUFFER_SIZE).batch(BATCH_SIZE , drop_remainder = True).prefetch(tf.data.experimental.AUTOTUNE))

# print(dataset)


# This is the sixth part and its time to build model around it 
"""
Steps on how to build the Model around it 
this Model will be having three layers :- 

tf.keras.layers.Embedding: The input layer. A trainable lookup table that will map each character-ID to a vector with embedding_dim dimensions;

tf.keras.layers.GRU: A type of RNN with size units=rnn_units (You can also use an LSTM layer here.)

tf.keras.layers.Dense: The output layer, with vocab_size outputs. It outputs one logit for each character in the vocabulary. These are the log-likelihood of each character according to the model.

"""

# Length of the Vocabulary in the String Lookup
vocab_size = len(ids_from_chars.get_vocabulary())

# The Embedding Dimensions 
EMBEDDINGS_DIM = 256

# RNN units 
NUMBER_OF_RNN_UNITS = 1024


class MyModel(tf.keras.Model):
    def __init__(self, vocab_size , EMBEDDINGS_DIM , NUMBER_OF_RNN_UNITS):
        super().__init__()
        self.embedding = tf.keras.layers.Embedding(vocab_size , EMBEDDINGS_DIM)
        self.gru = tf.keras.layers.GRU(NUMBER_OF_RNN_UNITS , return_sequences = True , return_state = True)
        self.dense = tf.keras.layers.Dense(vocab_size)
        
    def call(self, inputs, states=None, return_state=False, training=False):
        x = inputs 
        x = self.embedding(x , training = training)
        
        # This part below was error causing so i generated it using chatgpt 
        if states is None:
            batch_size = tf.shape(x)[0]
            states = tf.zeros((batch_size, self.gru.units))
            
        x , states = self.gru(x , initial_state = states , training = training)
        x = self.dense(x , training = training)
        
        if return_state :
            return x , states
        else:
            return x
        
        
model = MyModel(
    vocab_size = vocab_size ,
    EMBEDDINGS_DIM = EMBEDDINGS_DIM ,
    NUMBER_OF_RNN_UNITS = NUMBER_OF_RNN_UNITS
)

# Running the model to see that it behaves as expected 
for input_example_batch , target_example_batch in dataset.take(1):
    example_batch_predictions = model(input_example_batch)
    # print(example_batch_predictions.shape)
    
    # Trying it for the first example of the batch 
    sampled_indices = tf.random.categorical(example_batch_predictions[0] , num_samples = 1)
    sampled_indices = tf.squeeze(sampled_indices , axis = -1).numpy()
    
    # This gives us a timestamp , a prediction of the next character in the index
    
    print(sampled_indices)
    
    # Decoding them to see the text predicted by the untrained model 
    print(f" Input :- {text_from_ids(input_example_batch[0]).numpy().decode('utf-8')}")
    print("\n"*3)
    print(f" Predicted Outcomes :- {text_from_ids(sampled_indices).numpy().decode('utf-8')}")
    
model.summary()

"""
    #Training this Model
    By considering it as Cateogory Classification Problem that can help me in predicting the next character 
"""

loss = tf.losses.SparseCategoricalCrossentropy(from_logits = True)
example_batch_mean_loss = loss(target_example_batch, example_batch_predictions)
print("Prediction shape: ", example_batch_predictions.shape, " # (batch_size,sequence_length, vocab_size)")
print("Mean loss:        ", example_batch_mean_loss)
    
print(tf.exp(example_batch_mean_loss).numpy())
model.compile(optimizer='adam', loss=loss)

# Given below are the procedure for saving the model 

# configuring the checkpoints 

# directory where all the checkpoints will be saved 
checkpoint_dir = './checkpoint_directory'

# naming the checkpoint files 
checkpoint_prefix = os.path.join(checkpoint_dir , "checkpoint_{epoch}.weights.h5")


# Checkpoint callback
checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
    filepath = checkpoint_prefix ,
    save_weights_only = True
)


# Executing the Training 
EPOCHS = 20 
history = model.fit(
    dataset , 
    epochs = EPOCHS ,
    callbacks = checkpoint_callback
)


# Made the one step model
class OneStep(tf.keras.Model):
  def __init__(self, model, chars_from_ids, ids_from_chars, temperature=1.0):
    super().__init__()
    self.temperature = temperature
    self.model = model
    self.chars_from_ids = chars_from_ids
    self.ids_from_chars = ids_from_chars

    # Create a mask to prevent "[UNK]" from being generated.
    skip_ids = self.ids_from_chars(['[UNK]'])[:, None]
    sparse_mask = tf.SparseTensor(
        # Put a -inf at each bad index.
        values=[-float('inf')]*len(skip_ids),
        indices=skip_ids,
        # Match the shape to the vocabulary
        dense_shape=[len(ids_from_chars.get_vocabulary())])
    self.prediction_mask = tf.sparse.to_dense(sparse_mask)

  @tf.function
  def generate_one_step(self, inputs, states=None):
    # Convert strings to token IDs.
    input_chars = tf.strings.unicode_split(inputs, 'UTF-8')
    input_ids = self.ids_from_chars(input_chars).to_tensor()

    # Run the model.
    # predicted_logits.shape is [batch, char, next_char_logits]
    predicted_logits, states = self.model(inputs=input_ids, states=states,
                                          return_state=True)
    # Only use the last prediction.
    predicted_logits = predicted_logits[:, -1, :]
    predicted_logits = predicted_logits/self.temperature
    # Apply the prediction mask: prevent "[UNK]" from being generated.
    predicted_logits = predicted_logits + self.prediction_mask

    # Sample the output logits to generate token IDs.
    predicted_ids = tf.random.categorical(predicted_logits, num_samples=1)
    predicted_ids = tf.squeeze(predicted_ids, axis=-1)

    # Convert from token ids to characters
    predicted_chars = self.chars_from_ids(predicted_ids)

    # Return the characters and model state.
    return predicted_chars, states


one_step_model = OneStep(model , chars_from_ids , ids_from_chars)


# Records the start time to measure text generation time.
start = time.time()

# Initializes the GRU's hidden state.
states = None

# Starting prompt for the Urdu text generation.
next_char = tf.constant(["ہندوستان"])

# Stores the generated text, beginning with the prompt.
result = [next_char]

# Generates the next character 1000 times.
for n in range(1000):
    next_char, states = one_step_model.generate_one_step(
        next_char,
        states=states
    )
    result.append(next_char)

# Combines all generated characters into a single string.
result = tf.strings.join(result)

# Records the end time.
end = time.time()

# Prints the generated Urdu text.
print(result[0].numpy().decode("utf-8"))

# Prints the total generation time.
print(f"\nRun Time: {end - start:.2f} seconds")


# Exporting the generator 
tf.saved_model.save(one_step_model, 'one_step')
one_step_reloaded = tf.saved_model.load('one_step')
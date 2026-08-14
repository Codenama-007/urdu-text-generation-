import tensorflow as tf
import time

# Load the saved OneStep model
generator = tf.saved_model.load("one_step")

# Starting Urdu text
next_char = tf.constant(["ہندوستان"])

# Initial GRU state
states = None

# Store generated characters
result = [next_char]

# Number of characters to generate
num_generate = 500

# Start timer
start = time.time()

for _ in range(num_generate):

    next_char, states = generator.generate_one_step(
        next_char,
        states=states
    )

    result.append(next_char)

# Join generated characters
result = tf.strings.join(result)

# Stop timer
end = time.time()

print("\n--- Generated Urdu Text ---\n")

print(result[0].numpy().decode("utf-8"))

print("\n----------------------------")
print(f"Generation Time: {end - start:.2f} seconds")
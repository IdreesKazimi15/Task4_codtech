import tensorflow as tf
from transformers import pipeline, set_seed
# Import the specific TF model and tokenizer
from transformers import TFGPT2LMHeadModel, GPT2Tokenizer

# --- 1. Set up the text generation pipeline ---
try:
    print("Loading TensorFlow GPT-2 model...")
    # Explicitly load the TensorFlow (TF) model and tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    
    # --- THIS IS THE FIXED LINE ---
    model = TFGPT2LMHeadModel.from_pretrained('gpt2', use_safetensors=False)
    
    # Pass the loaded model and tokenizer to the pipeline
    generator = pipeline('text-generation', model=model, tokenizer=tokenizer)
    print("GPT-2 model loaded successfully.")
    
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please ensure you have an internet connection and 'transformers' is installed.")
    exit()

# --- 2. Get user prompt ---
prompt = input("Enter your prompt to start the text: ")

# --- 3. Generate the text ---
print("\nGenerating text...")

# Set a seed for reproducible results
set_seed(42) 

try:
    results = generator(
        prompt, 
        max_length=150,  # You can make this longer
        num_return_sequences=1,
        no_repeat_ngram_size=2, # Helps prevent repeating phrases
        early_stopping=True
    )

    # --- 4. Print the result ---
    print("\n--- GENERATED TEXT ---")
    generated_text = results[0]['generated_text']
    print(generated_text)

except Exception as e:
    print(f"An error occurred during generation: {e}")
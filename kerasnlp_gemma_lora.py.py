
"""
Gemma + LoRA Fine-tuning Example (KerasNLP)
==========================================

This file combines the notebook cells into a single Python script.
Comments explain each section in simple language.

Before running:
1. pip install -U keras-nlp keras==3
2. Set these environment variables:
   KAGGLE_USERNAME
   KAGGLE_KEY
"""
from dotenv import load_dotenv
load_dotenv()
# 1. Import libraries
import os
import json
import keras
import keras_nlp

# 2. Kaggle credentials
# Keras downloads Gemma weights from Kaggle.
# 3. Select backend
# Choose one backend: "jax", "torch", or "tensorflow".
# Helps JAX use GPU memory more smoothly.
os.environ["KAGGLE_USERNAME"] = os.getenv("KAGGLE_USERNAME")
os.environ["KAGGLE_KEY"] = os.getenv("KAGGLE_KEY")
os.environ["KERAS_BACKEND"] = os.getenv("KERAS_BACKEND", "jax")
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = os.getenv(
    "XLA_PYTHON_CLIENT_MEM_FRACTION", "1.00"
)

# 4. Download dataset
# Run this once in your terminal:
# wget -O databricks-dolly-15k.jsonl https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl

# 5. Read and prepare dataset
data = []

with open("databricks-dolly-15k.jsonl", "r", encoding="utf-8") as file:
    for line in file:
        features = json.loads(line)

        # Skip examples that contain extra context.
        if features["context"]:
            continue

        # Convert each example into one training string.
        template = (
            "Instruction:\n{instruction}\n\n"
            "Response:\n{response}"
        )

        data.append(template.format(**features))

# Use only the first 1000 examples to make training faster.
data = data[:1000]

# 6. Load Gemma model
gemma_lm = keras_nlp.models.GemmaCausalLM.from_preset("gemma_2b_en")

# Print model summary.
gemma_lm.summary()

# 7. Test before fine-tuning
prompt = template.format(
    instruction="What should I do on a trip to Europe?",
    response=""
)

sampler = keras_nlp.samplers.TopKSampler(k=5, seed=2)

gemma_lm.compile(sampler=sampler)

print("\n=== Before Fine-tuning ===")
print(gemma_lm.generate(prompt, max_length=256))

# 8. Enable LoRA
# Only a small number of parameters will be trained.
gemma_lm.backbone.enable_lora(rank=4)

gemma_lm.summary()

# 9. Configure training
# Reduce maximum input length to save memory.
gemma_lm.preprocessor.sequence_length = 512

# AdamW optimizer.
optimizer = keras.optimizers.AdamW(
    learning_rate=5e-5,
    weight_decay=0.01,
)

# Don't apply weight decay to bias and normalization layers.
optimizer.exclude_from_weight_decay(
    var_names=["bias", "scale"]
)

# Prepare model for training.
gemma_lm.compile(
    loss=keras.losses.SparseCategoricalCrossentropy(
        from_logits=True
    ),
    optimizer=optimizer,
    weighted_metrics=[
        keras.metrics.SparseCategoricalAccuracy()
    ],
)

# 10. Fine-tune the model
# Train for one epoch.
gemma_lm.fit(
    data,
    epochs=1,
    batch_size=1,
)

# 11. Test after fine-tuning
prompt = template.format(
    instruction="What should I do on a trip to Europe?",
    response=""
)

sampler = keras_nlp.samplers.TopKSampler(
    k=5,
    seed=2,
)

gemma_lm.compile(sampler=sampler)

print("\n=== After Fine-tuning ===")
print(gemma_lm.generate(prompt, max_length=256))

# Better results usually come from:
# 1. More training data.
# 2. More epochs.
# 3. Higher LoRA rank.
# 4. Better hyperparameters (learning rate, weight decay, etc.).

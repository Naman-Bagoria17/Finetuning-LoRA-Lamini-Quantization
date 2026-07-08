# Fine-Tuning Large Language Models (LLMs)

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg?style=for-the-badge&logo=python)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Keras](https://img.shields.io/badge/Keras-%23D00000.svg?style=for-the-badge&logo=Keras&logoColor=white)](https://keras.io/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A5%97-Hugging%20Face-yellow.svg?style=for-the-badge)](https://huggingface.co/)
[![License](https://img.shields.io/badge/license-MIT-green.svg?style=for-the-badge)](LICENSE)

A comprehensive guide and practical implementation repository demonstrating various techniques for fine-tuning Large Language Models (LLMs). This project covers **Full Fine-Tuning**, **LoRA (Low-Rank Adaptation)**, **QLoRA (Quantized LoRA)**, **PEFT (Parameter-Efficient Fine-Tuning)**, and **Quantization** methods. It includes practical examples using Google's **Gemma** models implemented in both PyTorch (via Hugging Face Transformers) and JAX/TensorFlow/PyTorch (via KerasNLP).

---

## 📖 Table of Contents
1. [What is LLM Fine-Tuning?](#-what-is-llm-fine-tuning)
2. [Fine-Tuning Strategies Explained](#-fine-tuning-strategies-explained)
   * [Supported Fine-Tuning Approaches](#-supported-fine-tuning-approaches)
3. [Quantization & Efficiency](#-quantization--efficiency)
4. [Why LoRA & QLoRA are Dominate](#-why-lora--qlora-are-dominate)
5. [Project Features](#-project-features)
6. [Repository Structure](#-repository-structure)
7. [Implementation Workflow](#-implementation-workflow)
   * [Lamini Fine-Tuning Workflow](#-lamini-fine-tuning-workflow)
8. [Comparison Table](#-comparison-table)
9. [Technologies Used](#-technologies-used)
10. [Installation & Setup](#-installation--setup)
11. [Configuration (`.env`)](#-configuration-env)
12. [How to Run](#-how-to-run)
13. [Example Usage](#-example-usage)
    * [Lamini Fine-Tuning Example](#-lamini-fine-tuning-example)
    * [Lamini Hyperparameters](#-lamini-hyperparameters)
14. [Future Improvements](#-future-improvements)
15. [Contributing](#-contributing)
16. [License](#-license)

---

## 🧠 What is LLM Fine-Tuning?

**LLM Fine-Tuning** is the process of taking a pre-trained large language model (already trained on massive amounts of raw text data) and training it further on a smaller, domain-specific or task-specific dataset. 

While pre-training gives the model general grammar, logic, and broad knowledge, fine-tuning aligns the model's behavior, style, and domain familiarity to perform specific tasks—such as instruction following, code generation, sentiment analysis, or medical diagnosis.

---

## 🛠️ Fine-Tuning Strategies Explained

### 1. Full Fine-Tuning (FFT)
In Full Fine-Tuning, all parameters of the pre-trained neural network are updated during training. 
* **Mechanism**: Every weight matrix is updated using backpropagation.
* **Limitations**: Highly resource-intensive. It requires massive VRAM to store optimizer states (e.g., AdamW needs 8 bytes per parameter), gradients, and weights. Additionally, FFT is prone to *catastrophic forgetting*, where the model loses its general knowledge while adapting to the new dataset.

### 2. Parameter-Efficient Fine-Tuning (PEFT)
PEFT methods keep the majority of the pre-trained model parameters frozen, updating or adding only a very small fraction of parameters (often $<1\%$). This dramatically reduces memory and storage costs while maintaining performance comparable to full fine-tuning.

### 3. LoRA (Low-Rank Adaptation)
LoRA freezes the pre-trained model weights and inserts trainable rank-decomposition matrices into each layer of the Transformer architecture.
* **Mechanism**: For any weight update $\Delta W$, instead of training a full matrix of size $d \times d$, LoRA decomposes the update into two low-rank matrices $A$ and $B$, such that $\Delta W = B \times A$ (where $A$ has dimension $r \times d$ and $B$ has $d \times r$, with rank $r \ll d$).
* **Benefit**: Reduces the number of trainable parameters by up to 99%, allowing models to fit into consumer-grade GPU memory.

### 4. QLoRA (Quantized Low-Rank Adaptation)
An extension of LoRA that enables fine-tuning of extremely large models on a single GPU.
* **Mechanism**: The pre-trained base model weights are quantized into a specialized 4-bit NormalFloat (`NF4`) format and frozen. Only the LoRA adapter matrices ($A$ and $B$) are trained in 16-bit precision (`FP16` or `BF16`).
* **Benefit**: Reduces base model VRAM usage by $\approx 75\%$ while preserving nearly the same accuracy as standard LoRA.

### Supported Fine-Tuning Approaches
The table and details below summarize when each of the supported approaches in this project is most appropriate:

* **Full Fine-Tuning (FFT)**: Best when you have access to extensive high-end GPU resources (e.g., A100 clusters) and need the model to learn complex, non-trivial new behaviors or deep syntax adjustments that cannot be captured by adapters alone.
* **LoRA**: Best for standard domain adaptation on mid-range GPUs. It keeps base weights frozen and inserts small trainable adapters, preventing catastrophic forgetting and allowing easy adapter swapping.
* **QLoRA**: Best when GPU VRAM is highly constrained (e.g., training a 7B/8B model on a single 16GB VRAM GPU). It quantizes the base model to 4-bit NF4 to fit in memory while training the adapters in higher precision.
* **Lamini Fine-Tuning**: Best for developers and teams seeking rapid development and deployment without managing GPU infrastructure, drivers, or software environments. It provides a cloud-managed platform that simplifies and speeds up supervised fine-tuning.

---

## 📉 Quantization & Efficiency

**Quantization** reduces the numerical precision of a model's weights and activations (e.g., converting 32-bit floating-point numbers `FP32` or 16-bit `FP16` to 8-bit `INT8` or 4-bit `INT4` integers). This significantly lowers the VRAM footprint and speeds up inference, allowing models to run on resource-constrained hardware.

### Key Quantization Concepts in this Project:
* **Calibration**: Using sample data to find the optimal dynamic range of weights before quantization. This ensures values map accurately to the low-precision scale.
* **Symmetric Quantization**: Maps floating-point values to low-precision integers using a scale factor only. It assumes data is symmetric around zero.
* **Asymmetric Quantization**: Uses both a scale factor and a zero-point offset to map data that is skewed or non-symmetric.
* **Post-Training Quantization (PTQ)**: Quantizing a pre-trained model directly without retraining. It is quick but can cause minor accuracy loss.
* **Quantization-Aware Training (QAT)**: Simulates quantization during training so the model learns to compensate for precision loss, preserving accuracy.
* **NF4 (4-bit NormalFloat)**: An information-theoretically optimal quantization type for normally distributed data, utilized in this project for the Gemma base model.

---

## ⚡ Why LoRA & QLoRA are Dominate

LoRA and QLoRA have become the industry standard for LLM adaptation because:
1. **Unparalleled Memory Savings**: Fine-tuning a 7B model under FFT requires multiple high-end GPUs. With QLoRA, it can be done on a single consumer GPU (like an RTX 3090/4090 or Google Colab T4).
2. **No Inference Latency**: During deployment, the adapter weights can be merged directly back into the base model weights ($\Delta W$ is added to $W_0$). This results in zero additional latency compared to the original model.
3. **Modular Adapters**: You can save space by keeping a single copy of a large base model (e.g., 20 GB) and storing multiple tiny task-specific adapters (e.g., 20 MB each) that can be swapped dynamically depending on the request.
4. **Resilience to Catastrophic Forgetting**: By freezing the base model, its general reasoning skills remain fully intact.

---

## ✨ Project Features

- **Double Implementation**:
  - **Hugging Face PEFT + TRL (`SFTTrainer`)** version in PyTorch.
  - **KerasNLP + Keras 3** version supporting JAX, PyTorch, and TensorFlow backends.
- **Quantized Training**: 4-bit `NF4` quantization using `BitsAndBytesConfig` inside the Hugging Face pipeline.
- **Low-Rank Adaptation**: Implementation of LoRA configurations targeting query, value, key, and projection layers.
- **Custom Formatting**: Dataset preprocessors that prepare raw instruction-response and quote formats.
- **In-Depth Theory**: Includes a dedicated [theory.txt](theory.txt) file explaining quantization mathematics, calibration, symmetric vs asymmetric mapping, and LoRA math.

---

## 📁 Repository Structure

```text
├── GemmaFInetuning.ipynb       # Jupyter Notebook using PyTorch + Hugging Face Transformers & PEFT
├── kerasnlp_gemma_lora.py.py   # Python Script using KerasNLP with JAX/PyTorch/TF backend
├── Lamini_Finetune.py          # Python Script demonstrating supervised fine-tuning via Lamini
├── Quanbtization (1).pdf       # Educational PDF document covering quantization concepts
├── theory.txt                  # Comprehensive theory notes on precision, calibration, and LoRA
├── requirements.txt            # Python dependencies
├── .env                        # Environment variables template (API keys and backend setup)
├── LICENSE                     # MIT License details
│
│   # Educational Architecture & Concept Diagrams:
├── ChallengesInFFT.png         # Diagrams illustrating the challenges and limitations of Full Fine-Tuning
├── FullFineTuning.png          # Flow diagram showing full backpropagation through all model weights
├── LoRA1.png                   # Architectural schematic of frozen weight matrix parallel to low-rank A & B
├── LoRA2.png                   # Low-rank decomposition dimension mapping diagram
├── LoRAAdvantage.png           # Graphic outlining VRAM and optimizer footprint reductions
└── LoRAAdvantage2.png          # Visualizing modular adapter hot-swapping under a single base model
```

*Note: Please refer directly to the relative links above to view the files or inspect the diagrams in your workspace.*

### Project Structure Details
* **`Lamini_Finetune.py`**: Demonstrates supervised fine-tuning of `meta-llama/Meta-Llama-3-8B-Instruct` using the Lamini platform. It programmatically generates a small custom Question-Answer dataset, loads authentication credentials using a Lamini API key from the environment, and launches a fine-tuning job with configurable hyperparameters (such as learning rate).

## 🔄 Implementation Workflow

The implementation follows a structured lifecycle to adjust pre-trained weights safely:

```mermaid
graph TD
    subgraph Local Fine-Tuning (LoRA/QLoRA)
        A[Load Pre-trained Model] --> B[Prepare & Tokenize Dataset]
        B --> C[Configure & Apply LoRA]
        C --> D[Train / Fine-Tune Model]
        D --> E[Save Model Checkpoints/Weights]
        E --> F[Evaluate / Run Inference]
    end

    subgraph Lamini Cloud Fine-Tuning
        G[Prepare Supervised Q&A Dataset] --> H[Authenticate with Lamini API]
        H --> I[Launch Fine-Tuning via Lamini.tune]
        I --> J[Monitor Tuning Job on Cloud]
        J --> K[Obtain & Use Fine-Tuned Model]
    end
```

### Local Fine-Tuning Workflow
1. **Load the Pre-trained Model**:
   - In PyTorch: Load `google/gemma-2b` in 4-bit quantization using Hugging Face `BitsAndBytesConfig` and `AutoModelForCausalLM`.
   - In KerasNLP: Load `gemma_2b_en` preset using Keras's `GemmaCausalLM.from_preset`.
2. **Prepare the Dataset**:
   - In PyTorch: Load `Abirate/english_quotes` and apply a prompt template: `Quote: {quote}\nAuthor: {author}`.
   - In KerasNLP: Parse Dolly-15k JSONL files, filter examples to instruction/response templates, and slice to the target batch.
3. **Configure & Apply LoRA**:
   - In PyTorch: Initialize `LoraConfig` targeting `q_proj`, `v_proj`, `k_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj` with rank $r=8$.
   - In KerasNLP: Execute `gemma_lm.backbone.enable_lora(rank=4)`.
4. **Train the Model**:
   - In PyTorch: Train via TRL `SFTTrainer` with `paged_adamw_8bit` optimizer and gradient accumulation.
   - In KerasNLP: Train using Keras `fit` with an AdamW optimizer and sequence length of 512.
5. **Save the Fine-tuned Model**:
   - Checkpoints are saved under the specified `output_dir` (configured as `outputs/`).
6. **Evaluate the Model**:
   - Run sample generation tests using `model.generate` before and after training to compare response quality.

### Lamini Fine-Tuning Workflow
1. **Prepare Supervised Q&A Dataset**: Create a list of question-and-answer dictionaries with custom-structured `"input"` and `"output"` fields.
2. **Authenticate with Lamini**: Read `LAMINI_API_KEY` from the local environment and assign it to `lamini.api_key`.
3. **Launch Fine-Tuning**: Initialize the `Lamini` module with the base model `meta-llama/Meta-Llama-3-8B-Instruct` and call `.tune(data_or_dataset_id, finetune_args)` to submit the training data and parameters.
4. **Monitor the Tuning Job**: The execution is offloaded to the Lamini managed cloud infrastructure where you can monitor progress logs.
5. **Obtain the Fine-Tuned Model**: Once training concludes, the customized model is hosted and queryable directly via Lamini APIs.

---

## 📊 Comparison Table

| Feature | Full Fine-Tuning | LoRA | QLoRA |
| :--- | :--- | :--- | :--- |
| **Memory Usage** | 🔴 **Very High** (Weights, grads, & optimizer states are updated) | 🟡 **Low** (Base model weights frozen; small active adapters) | 🟢 **Very Low** (Base model quantized to 4-bit; active adapters) |
| **Trainable Parameters** | 100% of weights | `< 1.0%` of weights (typically) | `< 1.0%` of weights (typically) |
| **GPU Requirements** | High-end Multi-GPU (e.g., A100 / H100) | Mid-range GPU (e.g., RTX 3090, T4) | Consumer GPU / Colab (e.g., 1x T4) |
| **Training Speed** | Fast (per iteration) but scaling-limited | ⚡ Fast (small optimizer overhead) | Moderate (dequantization overhead) |
| **Performance** | Maximum learning potential | Near-equivalent to FFT | Near-equivalent to FFT |
| **Typical Use Cases** | Domain pre-training, small models | Task-specific adaptation | VRAM-constrained large models |

---

## 🛠️ Technologies Used

- **Programming Language**: [Python](https://www.python.org/)
- **Deep Learning Frameworks**: [PyTorch](https://pytorch.org/), [TensorFlow](https://www.tensorflow.org/), [JAX](https://jax.readthedocs.io/)
- **Model Orchestration**: [Keras](https://keras.io/) & [KerasNLP](https://keras.io/keras_nlp/)
- **Managed Fine-Tuning Platform**: [Lamini](https://www.lamini.ai/)
- **Large Language Models**:
  - Google Gemma 2B (Local training)
  - [Meta Llama 3](https://meta.ai/) (`meta-llama/Meta-Llama-3-8B-Instruct` via Lamini)
- **Hugging Face Ecosystem**:
  - `transformers` (Model loading & tokenization)
  - `peft` (Parameter-Efficient Fine-Tuning engine)
  - `trl` (Supervised Fine-Tuning trainer `SFTTrainer`)
  - `datasets` (Data fetching & processing)
- **Quantization Backend**: `bitsandbytes` (4-bit / 8-bit dynamic quantization kernels)
- **Environment Management**: `python-dotenv`

---

## 🚀 Installation & Setup

### 1. Clone the Repository
```bash
git clone <repository_url>
cd FineTuningLLM
```

### 2. Set Up a Virtual Environment
Using Python's built-in virtual environment manager:
```bash
python -m venv venv
# Activate on Windows:
venv\Scripts\activate
# Activate on macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
Install core dependencies using `requirements.txt`:
```bash
pip install -r requirements.txt
```

*Note: For the KerasNLP implementation, you must also install Keras 3 and KerasNLP:*
```bash
pip install -U keras-nlp keras==3
```

*Note: For the Lamini implementation, you must also install the `lamini` Python package:*
```bash
pip install lamini
```

> [!NOTE]
> Lamini is a cloud-based managed fine-tuning platform. Running `Lamini_Finetune.py` requires active internet connectivity and a valid API key to authenticate and submit tuning jobs to their cloud infrastructure.

---

## ⚙️ Configuration (`.env`)

Create a `.env` file in the root of the repository matching the following configuration:

```env
# Kaggle credentials (required by KerasNLP to download Gemma weights)
KAGGLE_USERNAME=your_kaggle_username
KAGGLE_KEY=your_kaggle_api_key

# Hugging Face token (required by Hugging Face code to download Gemma weights)
HF_TOKEN=your_huggingface_write_token

# Lamini credentials (required by Lamini_Finetune.py)
LAMINI_API_KEY=your_api_key

# Keras backend selection ("jax", "torch", or "tensorflow")
KERAS_BACKEND=jax

# JAX GPU memory client allocation fraction
XLA_PYTHON_CLIENT_MEM_FRACTION=1.00
```

---

## 🏃 How to Run

### Option A: Run PyTorch + Hugging Face Notebook
1. Ensure your `.env` contains your `HF_TOKEN`.
2. Launch Jupyter Notebook or Jupyter Lab:
   ```bash
   jupyter notebook
   ```
3. Open [GemmaFInetuning.ipynb](GemmaFInetuning.ipynb) and run all cells sequentially.

### Option B: Run KerasNLP Script
1. Ensure your `.env` contains your `KAGGLE_USERNAME` and `KAGGLE_KEY`.
2. Download the Dolly dataset in the root folder:
   ```bash
   # Using curl:
   curl -L -o databricks-dolly-15k.jsonl https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl
   
   # Or using wget:
   wget -O databricks-dolly-15k.jsonl https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl
   ```
3. Run the script:
   ```bash
   python kerasnlp_gemma_lora.py.py
   ```

### Option C: Run Lamini Fine-Tuning Script
1. Ensure your `.env` contains your `LAMINI_API_KEY`.
2. Run the script:
   ```bash
   python Lamini_Finetune.py
   ```

---

## 💡 Example Usage

### LoRA Fine-Tuning Example (Local PyTorch)
Below is a snippet demonstrating how standard LoRA adapters are set up and applied to model layers in PyTorch using this project's implementation details:

```python
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

# 1. Base model initialization (4-bit NF4 quantized)
base_model = AutoModelForCausalLM.from_pretrained(
    "google/gemma-2b",
    quantization_config=bnb_config,
    device_map="auto"
)

# 2. Configure the LoRA Adapter targeting self-attention & projection modules
lora_config = LoraConfig(
    r=8,
    target_modules=["q_proj", "o_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM"
)

# 3. Apply the adapters
peft_model = get_peft_model(base_model, lora_config)
peft_model.print_trainable_parameters()
```

### Lamini Fine-Tuning Example

**Lamini** is a cloud-based, fully-managed fine-tuning platform that enables rapid customization of Large Language Models (LLMs) with minimal operational overhead. It automatically handles hardware allocation, software environment setup, training queues, and optimization backends, allowing you to transition from data preparation to a running fine-tuning job in just a few lines of code.

This project includes a practical script, `Lamini_Finetune.py`, which showcases how to perform supervised fine-tuning of `meta-llama/Meta-Llama-3-8B-Instruct` using the Lamini platform.

#### Key Code Structure & Workflow

1. **Dataset Creation**: The script programmatically defines a supervised Question-and-Answer (Q&A) dataset as a list of dictionary items:
   ```python
   data = [
       {
           "input": "Is the Lamini type system similar to a python type system?",
           "output": "Yes, the Lamini type system is built using Pydantic BaseModel."
       },
       # ... additional Q&A pairs
   ]
   ```
   Each pair maps a user query (`input`) to a desired gold response (`output`).
2. **API Key Loading**: Authentication credentials are loaded from a `.env` file using the `dotenv` package:
   ```python
   import lamini
   from dotenv import load_dotenv
   import os

   load_dotenv()
   lamini.api_key = os.getenv("LAMINI_API_KEY")
   ```
3. **Model Initialization**: The `Lamini` client is instantiated targeting the model `meta-llama/Meta-Llama-3-8B-Instruct`:
   ```python
   from lamini import Lamini
   llm = Lamini(model_name="meta-llama/Meta-Llama-3-8B-Instruct")
   ```
4. **Fine-Tuning Execution**: The training job is launched on the cloud by calling the `.tune()` method on the client instance, specifying the dataset and target hyperparameters:
   ```python
   llm.tune(
       data_or_dataset_id=data,
       finetune_args={'learning_rate': 1.0e-4}
   )
   ```

### Lamini Hyperparameters

When fine-tuning via Lamini, key training parameters can be passed through the `finetune_args` dictionary to control model behavior and training dynamics:

* **`learning_rate`** (float): Controls the step size during optimizer weight updates. A default such as `1.0e-4` or `2.0e-5` balances adaptation speed and stability.
* **`early_stopping`** (bool): Dictates whether training should terminate early if validation performance plateaus, helping prevent overfitting.
* **`max_steps`** (int): Sets an upper limit on the number of training steps (iterations) the model executes.
* **`optim`** (str): The optimizer algorithm used during backpropagation (e.g., `"adam"`, `"sgd"`), corresponding to standard Hugging Face optimizer options.

---

## 🔮 Future Improvements

- [ ] Add support for instruction-tuning models using **DeepSpeed ZeRO-3** multi-node execution.
- [ ] Implement **DPO (Direct Preference Optimization)** for human alignment after supervised fine-tuning.
- [ ] Add scripts to merge LoRA adapter weights directly back into the base Gemma model and export to Hugging Face Hub / ONNX.
- [ ] Benchmark performance improvements using FlashAttention-2.

---

## 🤝 Contributing

Contributions are welcome! Please follow these guidelines:
1. Fork the project repository.
2. Create your feature branch (`git checkout -b feature/AmazingFeature`).
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`).
4. Push to the branch (`git push origin feature/AmazingFeature`).
5. Open a Pull Request.

---

## 📄 License

Distributed under the MIT License. See [LICENSE](LICENSE) for more information.

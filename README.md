# Task 05: Empathetic AI Chatbot for Emotional Wellness

## 📌 Project Overview
The objective of this task is to fine-tune a small-scale Large Language Model (LLM) to provide supportive and empathetic responses. Unlike general-purpose bots, this model is trained specifically on human-to-human dialogues centered around emotional support.

## 🛠️ Technical Decisions & Comparisons

| Component | Choice | Why? (Comparison) |
| :--- | :--- | :--- |
| **Model Base** | **DistilGPT2** | Chosen over Mistral-7B or GPT-Neo to ensure the model can be fine-tuned on a local CPU (HP EliteBook) without crashing RAM. |
| **Dataset** | **EmpatheticDialogues** | Selected over generic chat datasets because it includes 32 specific emotion labels, allowing the model to learn "nuance" (e.g., the difference between 'sad' and 'devastated'). |
| **Framework** | **PyTorch (CPU)** | Used the `+cpu` distribution instead of CUDA to maintain environment stability on hardware without a dedicated NVIDIA GPU. |
| **Interface** | **Streamlit / CLI** | Provides a user-friendly way to test "real-time" empathy compared to just running code cells in a Notebook. |

## 🚀 Environment Setup
To ensure reproducibility, this project uses a strictly isolated virtual environment.

1. **Virtual Environment:** `python3 -m venv venv`
2. **Key Dependencies:** `transformers`, `datasets`, `torch (cpu)`, `accelerate`.
3. **Hardware Optimization:** Installed via `--index-url https://download.pytorch.org/whl/cpu` to reduce installation size by ~80%.

## 🧠 Training Strategy
- **Format:** Data is converted into a "Causal Chain": `Emotion -> Situation -> Empathetic Response`.
- **Constraint:** Max sequence length set to 128 tokens to optimize training speed on an Intel i5/i7 processor.

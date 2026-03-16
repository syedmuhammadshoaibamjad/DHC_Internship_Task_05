# Task 05: Empathetic AI Chatbot for Emotional Wellness

## 📌 Project Overview
The objective of this task is to fine-tune a small-scale Large Language Model (LLM) to provide supportive and empathetic responses. Unlike general-purpose bots, this model is trained specifically on human-to-human dialogues centered around emotional support, shifting the model's objective from "fact-finding" to "emotional validation."

## 🛠️ Technical Decisions & Comparisons

| Component | Choice | Why? (Comparison) |
| :--- | :--- | :--- |
| **Model Base** | **DistilGPT2** | Chosen over Mistral-7B or GPT-Neo to ensure the model can be fine-tuned on a local CPU (**HP EliteBook 840 G4**) without crashing the 8GB RAM. |
| **Dataset** | **Estwld/empathetic_dialogues_llm** | Used a **Parquet Mirror** optimized for LLMs. This provided a role-assigned structure (`User` vs `Assistant`) and faster I/O through columnar storage compared to raw CSVs. |
| **Framework** | **PyTorch (CPU)** | Specifically used the `+cpu` distribution to maintain environment stability on hardware without a dedicated NVIDIA GPU. |
| **Interface** | **Streamlit / CLI** | Provides a user-friendly way to test "real-time" empathy compared to just running code cells in a Notebook. |

## 🧠 Training Strategy & Methodology
- **Attention Calibration:** Through fine-tuning, the model's **Self-Attention weights** ($W_Q, W_K, W_V$) were calibrated to prioritize emotional cues. This allows the model to mathematically "judge" the emotional weight of a sentence (e.g., *uncertain*) and link it to the subject (e.g., *career*).
- **Data Format:** Data was structured into "Causal Chains": `Emotion -> Situation -> Empathetic Response`.
- **Hardware Optimization:** Set a `max_seq_length` of 128 and used the **AdamW optimizer** to balance convergence speed with limited CPU resources.
- **Final Result:** Achieved a training loss of **0.66**, successfully shifting the model's output probability distribution toward a more empathetic vocabulary.

## 🚀 Environment Setup
To ensure reproducibility on local hardware:

1. **Virtual Environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
2. **Install Optimized Dependencies:**
    ```bash
    pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
    pip install -r requirements.txt
3. **Run the Application:**
    ```bash
    streamlit run app.py
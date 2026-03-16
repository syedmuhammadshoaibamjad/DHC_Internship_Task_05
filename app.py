import os
import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# --- PAGE CONFIG ---
st.set_page_config(page_title="Empathetic AI", page_icon="🤝")
st.title("🤝 Your Empathetic AI Companion")
st.markdown("I've been trained to listen and support you. How are you feeling?")

# --- MODEL LOADING ---
@st.cache_resource
def load_model():
    base_path = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_path, "empathy-chatbot-model")
    
    if not os.path.exists(model_path):
        st.error(f"❌ Model not found at: {model_path}")
        return None, None

    try:
        # local_files_only=True ensures we use your fine-tuned weights
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        return model, tokenizer
    except Exception as e:
        st.error(f"⚠️ Error loading model: {e}")
        return None, None

model, tokenizer = load_model()

if model is None:
    st.stop()

# --- CHAT HISTORY ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- USER INPUT & GENERATION ---
if user_input := st.chat_input("Talk to me..."):
    # 1. Display User Message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. Generate Assistant Response
    with st.chat_message("assistant"):
        # --- THE REFINEMENT ---
        # We wrap the input in the template the model learned during training.
        # This acts as a "trigger" for the empathetic behavior.
        templated_input = f"Instruction: Provide a supportive and gentle response. | Context: {user_input} | Response:"
        
        inputs = tokenizer(templated_input, return_tensors="pt", padding=True)
        
        with torch.no_grad():
                output_ids = model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=40,
                    do_sample=True,
                    temperature=0.8,       # 1. INCREASE: Makes the bot less "predictable"
                    top_p=0.95,            # 2. INCREASE: Gives it more word choices
                    repetition_penalty=4.0, # 3. AGGRESSIVE: Basically screams "Don't repeat the dataset!"
                    no_repeat_ngram_size=2, # 4. NEW: Prevents any 2-word phrase from repeating
                    pad_token_id=tokenizer.eos_token_id
                )
        
        # 3. Post-Processing
        full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        
        # Extract only the text after our "Response:" trigger
        if "Response:" in full_text:
            bot_res = full_text.split("Response:")[-1].strip()
        else:
            bot_res = full_text.replace(templated_input, "").strip()
        
        # FINAL STRIKE against dictionary artifacts/labels
        for artifact in ["{'content':", "'role':", "user", "assistant", "}", "{", "|"]:
            bot_res = bot_res.replace(artifact, "")
        
        bot_res = bot_res.strip("': ,\"")
        
        # Fallback if the generation is empty or nonsensical
        if not bot_res or len(bot_res) < 3:
            bot_res = "I'm listening. Can you tell me more about how that makes you feel?"

        st.markdown(bot_res)
        st.session_state.messages.append({"role": "assistant", "content": bot_res})
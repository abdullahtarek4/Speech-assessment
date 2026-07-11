import streamlit as st
import whisper
import difflib
import os

# Set up the page layout and title
st.set_page_config(page_title="MindBuzz Prototype", page_icon="🎮")

# ==========================================
# 0. INITIALIZE SESSION STATE (For tracking attempts)
# ==========================================
# This fulfills the requirement: "Implement a session state to track the user's attempts and feedback history."
if 'attempt_history' not in st.session_state:
    st.session_state.attempt_history = []

# ==========================================
# 1. CACHE THE AI MODEL
# ==========================================
@st.cache_resource
def load_ai_model():
    return whisper.load_model("base.en")

# ==========================================
# 2. UI HEADER
# ==========================================
st.title("🎮 MindBuzz Pronunciation")
st.write("Welcome to the MindBuzz AI Prototype! Enter a target word and record your attempt directly.")

with st.spinner("⏳ Loading AI Model into memory..."):
    whisper_model = load_ai_model()

# ==========================================
# 3. USER INPUTS
# ==========================================
target_word = st.text_input("Target Word (e.g., Snake):", value="Snake")
audio_file = st.audio_input("Record Audio Attempt")

if st.button("Evaluate Pronunciation", type="primary"):
    
    if audio_file is not None:
        temp_path = f"temp_record.wav"
        with open(temp_path, "wb") as f:
            f.write(audio_file.getbuffer())
        
        with st.spinner("🤖 AI is listening and evaluating..."):
            vocab_prompt = f"{target_word}, take, make, bake, snack, snuck, fake."
            
            result = whisper_model.transcribe(
                temp_path, 
                fp16=False, 
                language="en",
                initial_prompt=vocab_prompt,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
                logprob_threshold=-1.0
            )
            
            recognized_word = result["text"].strip().lower().replace(".", "").replace("!", "").replace("?", "")
            
            # --- NEW: Extract Confidence Score for Pronunciation Assessment ---
            # Whisper returns logprobs (negative numbers). We convert it to a rough percentage.
            confidence_score = 0.0
            if len(result["segments"]) > 0:
                import math
                logprob = result["segments"][0]["avg_logprob"]
                # Convert log probability to a percentage (0 to 100%)
                confidence_score = round(math.exp(logprob) * 100, 1)
            # ----------------------------------------------------------------

            if "child will say" in recognized_word or recognized_word == "":
                recognized_word = "[Unclear Audio]"
                confidence_score = 0.0
                
            # ==========================================
            # 4. EVALUATION & FEEDBACK LOGIC
            # ==========================================
            expected_clean = target_word.strip().lower()
            similarity = difflib.SequenceMatcher(None, expected_clean, recognized_word).ratio()
            
            st.divider()
            st.subheader("📊 Results")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.info(f"**Expected:**\n\n{target_word}")
            with col2:
                st.warning(f"**Recognized:**\n\n{recognized_word.capitalize()}")
            with col3:
                # NEW: Display the Pronunciation Assessment Quality
                st.success(f"**Clarity Score:**\n\n{confidence_score}%")
            
            # Determine success and feedback
            is_success = False
            if expected_clean == recognized_word:
                feedback = "🎉 Excellent! You pronounced it correctly."
                st.success(feedback)
                st.balloons()
                is_success = True
            elif recognized_word == "[Unclear Audio]":
                feedback = "🔊 I didn't hear anything. Let's try saying it out loud!"
                st.error(feedback)
            elif similarity >= 0.6:
                feedback = f"💪 Almost there! You said '{recognized_word}'. Let’s stretch out that '{expected_clean[0].upper()}' sound."
                st.warning(feedback)
            else:
                feedback = f"🧠 Not quite! Listen closely to the word '{target_word}' and try again."
                st.error(feedback)
                
            # --- SAVE TO SESSION HISTORY ---
            st.session_state.attempt_history.append({
                "target": target_word,
                "recognized": recognized_word.capitalize(),
                "success": is_success,
                "feedback": feedback
            })
                
        if os.path.exists(temp_path):
            os.remove(temp_path)
    else:
        st.error("Please record an audio attempt first using the microphone!")

# ==========================================
# 5. DISPLAY SESSION HISTORY
# ==========================================
if len(st.session_state.attempt_history) > 0:
    st.divider()
    st.subheader("📝 Session History")
    
    # Display attempts in reverse order (newest first)
    for i, attempt in enumerate(reversed(st.session_state.attempt_history)):
        attempt_num = len(st.session_state.attempt_history) - i
        icon = "✅" if attempt["success"] else "❌"
        with st.expander(f"Attempt {attempt_num}: {attempt['recognized']} {icon}"):
            st.write(f"**Target:** {attempt['target']}")
            st.write(f"**Feedback Given:** {attempt['feedback']}")
            
    # Add a button to clear history
    if st.button("Clear History"):
        st.session_state.attempt_history = []
        st.rerun()

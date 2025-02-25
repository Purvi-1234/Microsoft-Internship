
import streamlit as st
from transformers import pipeline


@st.cache_resource
def load_textgen_model():
    return pipeline("text2text-generation", model="google/flan-t5-large")

textgen_pipeline = load_textgen_model()


def healthcare_chatbot(user_input):
    response = textgen_pipeline(user_input, max_length=300, num_return_sequences=1)
    return response[0]["generated_text"]

def main():
    st.title("Healthcare Assistant Chatbot 🏥")
    st.write("Ask any health-related query, and I'll provide detailed responses!")

    user_input = st.text_input("How can I assist you today?")
    
    if st.button("Submit"):
        if user_input.strip():
            response = healthcare_chatbot(user_input)
            st.write("**Healthcare Assistant:**", response)
        else:
            st.warning("Please enter a valid query.")

if __name__ == "__main__":
    main()

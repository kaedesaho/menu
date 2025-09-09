from langchain_community.document_loaders import UnstructuredPDFLoader, UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama
import re
from datetime import datetime
import streamlit as st







DOC_PATH = "data/menu.pdf"
PERSIST_DICTIONARY = "./chroma_db"

model = 'llama3.1'

def load_documents(doc):
    loader = UnstructuredPDFLoader(doc, strategy="hi_res")
    data = loader.load()
    return data

def split_documents(data):
    raw_text = data[0].page_content
    sections = re.split(
        r"(?m)^(BREAKFAST\s*GRIDDLE|LUNCH\s*GRILLE|DINNER\s*GRILLE)\s*$", 
        raw_text, 
        flags=re.IGNORECASE
    )
    docs = []
    for i in range(1, len(sections), 2):
        meal = sections[i].replace("\n", " ").strip().lower()
        if "breakfast" in meal:
            key = "Breakfast"
        elif "lunch" in meal:
            key = "Lunch"
        else: 
            key = "Dinner"
        
        content = sections[i+1].strip()
        docs.append(Document(page_content=content, metadata={"meal": key}))
    return docs

@st.cache_resource
def load_embedding():
    return OllamaEmbeddings(model='all-minilm')

def add_to_chroma(chunks):
    embedding = load_embedding()
    vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embedding,
            persist_directory=PERSIST_DICTIONARY
        )
    return vector_db

def getTime():
    current_time = datetime.now().time()
    if current_time.hour <= 9 or current_time.hour >= 20:
        return "Breakfast"
    elif current_time.hour > 9 and current_time.hour <= 13:
        return "Lunch"
    else:
        return "Dinner"

def create_retriever(vector_db, meal):
    template = """
    You are a nutritionist. Consider the following dining hall menu and the user's profile.
    Menu:
    {context}

    User profile:
    {question}
    ---
    Task: Create a personalized menu plan for {meal}.
    Rules:
    - Only select from the given dining hall menu.  
    - Avoid foods conflicting with health conditions or preferences.  
    - Explanations should be 1–2 sentences maximum.  
    - Keep the response under 250 words.  

    Output format(Use emojis to make it friendly):
    1. Recommended Menu Items (list items with short explanation)  
    2. Overall Summary (1-2 sentences explaining why this plan)
    3. Macro-Nutrient Breakdown (Calories, Protein, Fat, Carbs, Fiber) 
    """

    prompt = PromptTemplate(
        template=template,
        input_variables=["context", "question"],
        partial_variables={"meal": meal}
    )

    retriever = vector_db.as_retriever(
        search_kwargs={"k": 2, "filter": {"meal": meal}}
        )  # retrieve 2 most similar chunks

    return retriever, prompt

def create_chain(retriever, prompt):
    qa_chain = RetrievalQA.from_chain_type(
        llm=Ollama(model="llama3.1"), 
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=False,
        chain_type_kwargs={"prompt": prompt}
    )
    return qa_chain


def main():
    st.title("AI Nutritionist 🧑🏻‍🍳")

    user_input = st.text_input("Enter your preference:", "")

    if user_input:
        with st.spinner("Creating a meal plan..."):
            try:
                data = load_documents(DOC_PATH)
                doc_chunks = split_documents(data)
                vector_db = add_to_chroma(doc_chunks)
                meal = getTime()
                retriever, prompt = create_retriever(vector_db, meal)
                chain = create_chain(retriever, prompt)
                response = chain.invoke(input=user_input)

                st.markdown("**Asistant:**")
                st.markdown(response["result"])
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")
    else:
        st.info("Please enter your preference to make a plan.")

if __name__ == "__main__":
    main()
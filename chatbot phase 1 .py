import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Get API key securely
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Please set your GOOGLE_API_KEY environment variable.")

# Initialize Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key
)

# Create prompt template
template = "Answer the following question briefly in 2-3 sentences: {question}"

prompt_template = PromptTemplate.from_template(template)

# Initialize output parser
parser = StrOutputParser()

# Create LangChain chain
chain = prompt_template | llm | parser

# Chatbot loop
while True:
    question = input("\nEnter your question (type exit to stop): ")

    if question.strip().lower() == "exit":
        print("Thank you!")
        break

    if not question.strip():
        print("Please enter a question.")
        continue

    try:
        response = chain.invoke({"question": question})

        print("\nGemini Response:")
        print(response)

    except Exception as e:
        print("Error:", e)
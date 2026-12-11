from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
api_key = "enter api key here"
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key
)
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant. Answer in 2-3 sentences."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])
parser = StrOutputParser()
chain = prompt_template | llm | parser
store = {}
def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]
chatbot = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history"
)
print("\n===== GEMINI AI CHATBOT =====")
print("Type 'exit' to stop the conversation.\n")
while True:
    question = input("You: ")
    if question.lower().strip() == "exit":
        print("Gemini: Goodbye!")
        break
    if not question.strip():
        print("Please enter a question.")
        continue
    try:
        response = chatbot.invoke(
            {"question": question},
            config={
                "configurable": {
                    "session_id": "user1"
                }
            }
        )
        print("Gemini:", response)
        print()
    except Exception as e:
        print("Error:", e)
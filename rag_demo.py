import os
from typing import List
from typing_extensions import TypedDict
from dotenv import load_dotenv

from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

from langgraph.graph import START, END, StateGraph

# Load environment variables from .env
load_dotenv()

# --- 1. Setup Vector Database ---
def setup_retriever():
    sample_file = "sample_knowledge.txt"
    if not os.path.exists(sample_file):
        with open(sample_file, "w", encoding="utf-8") as f:
            f.write("Gemini is a family of multimodal large language models developed by Google DeepMind.\n")
            f.write("Antigravity is a powerful agentic AI coding assistant designed by the Google DeepMind team working on Advanced Agentic Coding.\n")
            f.write("The current local time is usually irrelevant unless asked.\n")
            f.write("Antigravity is a family of multimodal large language models.\n") 

    loader = TextLoader(sample_file)
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    return vectorstore.as_retriever()

retriever = setup_retriever()
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# --- 2. Define State ---
class GraphState(TypedDict):
    """
    Represents the state of our graph.
    """
    question: str
    generation: str
    documents: List[Document]

# --- 3. Define Nodes ---
def retrieve(state):
    print("---RETRIEVE---")
    question = state["question"]
    documents = retriever.invoke(question)
    return {"documents": documents, "question": question}

class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: str = Field(description="Documents are relevant to the question, 'yes' or 'no'")

def grade_documents(state):
    print("---CHECK DOCUMENT RELEVANCE---")
    question = state["question"]
    documents = state["documents"]
    
    # Prompt for grading
    system = """You are a grader assessing relevance of a retrieved document to a user question. \n 
    If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant. \n
    Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
    grade_prompt = ChatPromptTemplate.from_messages([
        ("system", system),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ])
    
    # LLM with structured output
    structured_llm_grader = llm.with_structured_output(GradeDocuments)
    retrieval_grader = grade_prompt | structured_llm_grader
    
    filtered_docs = []
    for d in documents:
        score = retrieval_grader.invoke({"question": question, "document": d.page_content})
        grade = score.binary_score
        if grade.lower() == "yes":
            print("---GRADE: DOCUMENT RELEVANT---")
            filtered_docs.append(d)
        else:
            print("---GRADE: DOCUMENT NOT RELEVANT---")
            
    return {"documents": filtered_docs, "question": question}

def generate(state):
    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]
    
    system_prompt = """You are an extremely rigorous analytical assistant. Your sole purpose is to evaluate statements and answer questions based EXPLICITLY and ONLY on the provided context.

You must follow these strict rules:
1. EXPLICIT FACT VS INFERENCE: Do not make any logical leaps or assumptions. If a conclusion is a semantic deduction or human common-sense but not explicitly written, classify it as an inference and state that it cannot be definitively proven from the text alone.
2. UNSUPPORTED VS CONTRADICTED: Carefully distinguish between a claim that is actively contradicted by the text versus a claim where the text simply provides no information. Use "Cannot Be Determined" for the latter.
3. CONFIDENCE CALIBRATION: Never be overconfident. Use cautious language. If the text does not state something, say "The document does not state..." rather than "That is false."
4. EVIDENCE ATTRIBUTION: For every single claim or classification you make, you MUST append a direct, exact-match quote from the context to support it. If you cannot find an exact quote, you must state that it cannot be determined.

Context:
{context}"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}"),
    ])
    
    # Format docs
    context = "\n\n".join(doc.page_content for doc in documents)
    
    # RAG chain
    rag_chain = prompt | llm
    response = rag_chain.invoke({"context": context, "question": question})
    return {"documents": documents, "question": question, "generation": response.content}

def rewrite(state):
    print("---REWRITE QUESTION---")
    question = state["question"]
    
    system = """You a question re-writer that converts an input user question to a better version that is optimized \n 
     for vectorstore retrieval. Look at the input and try to reason about the underlying semantic intent / meaning."""
    re_write_prompt = ChatPromptTemplate.from_messages([
        ("system", system),
        ("human", "Here is the initial question: \n\n {question} \n Formulate an improved question."),
    ])
    
    question_rewriter = re_write_prompt | llm
    better_question = question_rewriter.invoke({"question": question})
    print(f"---NEW QUESTION: {better_question.content.strip()}---")
    return {"documents": state["documents"], "question": better_question.content.strip()}

# --- 4. Define Edges ---
def decide_to_generate(state):
    print("---ASSESS GRADED DOCUMENTS---")
    filtered_documents = state["documents"]
    if not filtered_documents:
        print("---DECISION: ALL DOCUMENTS ARE NOT RELEVANT, REWRITE QUESTION---")
        return "rewrite"
    else:
        print("---DECISION: GENERATE---")
        return "generate"

# --- 5. Build Graph ---
workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("generate", generate)
workflow.add_node("rewrite", rewrite)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "rewrite": "rewrite",
        "generate": "generate",
    }
)
workflow.add_edge("rewrite", "retrieve")
workflow.add_edge("generate", END)

# Compile the Graph
app = workflow.compile()

if __name__ == "__main__":
    print("Self-Reflective RAG Agent Initialized.\n")
    
    # We ask a question that doesn't explicitly use the exact keyword "Antigravity", 
    # which might cause initial retrieval to fail and trigger a rewrite.
    initial_question = "What is Antigravity?"
    # "Using only the provided document and no external knowledge, answer the following: What is Gemini? What is Antigravity? Which organization is associated with both systems? Was Gemini designed by the team working on Advanced Agentic Coding? Does Antigravity support Python, and which programming languages are supported by it? Is Antigravity more specialized than Gemini? How many AI systems has Google DeepMind created? Does local time affect either system? For every answer, quote the exact sentence or sentences that support your conclusion, and if no sentence directly supports a conclusion, explicitly state Cannot be determined from the document. Also identify any conclusions that are merely inferred rather than explicitly stated, and explain why they should not be treated as direct facts."
    # "What is the name of the secret coding tool created by DeepMind?"
    inputs = {"question": initial_question}
    print(f"User Request: {inputs['question']}\n")
    
    # Run the graph
    for output in app.stream(inputs):
        pass # All intermediate thought processes are printed within the nodes
            
    print("\n===============================")
    print("FINAL ANSWER:")
    print("===============================")
    # Extract the final generation from the last node's output
    final_output = list(output.values())[0]
    print(final_output.get("generation", "No generation produced."))

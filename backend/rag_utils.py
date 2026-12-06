
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 5, vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context.
# The rules are IDENTICAL to the ones evaluated in the notebook, so the deployed
# system behaves the same way as the system we measured.
def generate(query, retrieved_chunks, model) -> str:

    rules = """
    1. Use ONLY the retrieved policy information. Do not use outside knowledge or make assumptions.
    2. Answer the question directly in the first sentence, then give the supporting details.
    3. Include the exact amounts, times, limits, and any conditions or exceptions that apply.
    4. Property-specific values (fees, check-in times, parking, pets, breakfast) apply only to the property
       they are listed for. Never transfer a value from one property to another.
    5. If the guest names a property that does not appear in the retrieved information, say its details are
       not in the policy documents and advise checking the live property profile or contacting the property.
    6. If the question has several parts, answer every part.
    7. Where the policy tells staff to verify the confirmation or live profile, or to escalate to a manager,
       include that step briefly.
    8. Do not promise refunds, exceptions, or outcomes that the policy does not guarantee.
    9. If the retrieved information is insufficient, say exactly:
       "The available policy documents do not contain enough information to answer this question."
    10. If retrieved passages conflict, state the conflict instead of choosing one.
    11. Write for hotel staff in plain language, at most about 120 words. Use short bullet points for multi-part answers.
    12. End with one line, "Source:", naming the policy document(s) used.
    """

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 5,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 400,
    vectorstore=None
):
    # Create the generator model (credentials come from Codespace secrets via environment variables)
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks

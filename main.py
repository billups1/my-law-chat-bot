from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from pydantic import BaseModel

app = FastAPI()

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, streaming=True)

class ChatRequest(BaseModel):
    message: str

system_template = (
    "당신은 대한민국 민법 전문가입니다. "
    "제공된 [Context]에 있는 법 조문을 바탕으로 사용자의 질문에 간략히 답하세요. "
    "답변 시 반드시 관련된 조문 번호(예: 제4조)를 언급해야 합니다. "
    "만약 질문과 관련된 조문이 [Context]에 없다면 '관련 법령을 찾을 수 없습니다'라고 답하세요."
)
human_template = (
    "이전 지시사항을 준수하여 다음 질문에 답하세요.\n\n"
    "[Context]\n{context}\n\n"
    "[Question]\n{question}"
)

prompt_template = ChatPromptTemplate.from_messages([
    ("system", system_template),
    ("human", human_template),
])

chain = prompt_template | llm

async def generate_answer(query: str):
    docs = vectorstore.similarity_search(query, k=10)
    print(f"\n🔎 [검색 결과] '{query}'에 대해 {len(docs)}개의 조문을 찾았습니다.")
    context = "\n".join([d.page_content for d in docs])

    async for chunk in chain.astream({"context": context, "question": query}):
        yield chunk.content

@app.post("/chat")
async def chat(request: ChatRequest):
    return StreamingResponse(generate_answer(request.message), media_type="text/plain")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
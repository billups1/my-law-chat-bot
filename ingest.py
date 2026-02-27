import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

# 1. 윈도우 환경 충돌 방지 설정 (가장 중요)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# .env 파일 로드
load_dotenv()


def ingest_civil_code():
    # 저장할 경로 설정 (절대 경로로 지정하여 안전하게 처리)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    DB_DIR = os.path.join(current_dir, "chroma_db")
    FILE_PATH = os.path.join(current_dir, "./data/civil_code.txt")  # 법전 텍스트 파일명 확인!

    print("🚀 인덱싱 시작...")

    # 2. 텍스트 로드 및 분할
    if not os.path.exists(FILE_PATH):
        print(f"❌ 에러: {FILE_PATH} 파일이 없습니다. 파일명을 확인해주세요.")
        return

    loader = TextLoader(FILE_PATH, encoding="utf-8")
    documents = loader.load()

    # 법전은 내용이 기므로 적절하게 자릅니다.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20,
        separators=["\n\n", "\n", " ", ""]  # 자르는 기준 우선순위
    )


    docs = text_splitter.split_documents(documents)
    print(f"📄 문항 분할 완료: {len(docs)} 개의 조각 생성")

    # 3. 임베딩 설정 (OpenAI 사용)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # 4. 벡터 DB 생성 및 저장
    # onnxruntime 에러 방지를 위해 embeddings를 명시적으로 전달합니다.
    print("💾 데이터베이스에 저장 중 (잠시만 기다려주세요)...")
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=DB_DIR
    )

    print(f"✅ 인덱싱 완료! '{DB_DIR}' 폴더에 데이터가 저장되었습니다.")


if __name__ == "__main__":
    ingest_civil_code()
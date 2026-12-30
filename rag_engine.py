from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import ConversationalRetrievalChain


def create_rag_chain(file_path):

    loader = PyPDFLoader(file_path)
    documents = loader.load()

    text_splitter = CharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    docs = text_splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings()
    db = FAISS.from_documents(docs, embeddings)

    qa = ConversationalRetrievalChain.from_llm(
        llm=ChatOpenAI(model="gpt-4o-mini"),
        retriever=db.as_retriever(search_kwargs={"k": 2}),
        return_source_documents=True
    )

    return qa
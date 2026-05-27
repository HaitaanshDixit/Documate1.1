import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

VECTORSTORE_DIR = Path("faiss_index")


class RAGPipeline:

    def __init__(self):

        self.llm = ChatGroq(
            model_name="llama-3.3-70b-versatile",
            temperature=0.7
        )

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"}
        )

        self.vectorstore = None
        self.qa_chain = None

        # Load existing vectorstore if available
        if VECTORSTORE_DIR.exists():

            try:

                self.vectorstore = FAISS.load_local(
                    str(VECTORSTORE_DIR),
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )

                retriever = self.vectorstore.as_retriever(
                    search_kwargs={"k": 8}
                )

                self.qa_chain = RetrievalQA.from_chain_type(
                    llm=self.llm,
                    retriever=retriever
                )

            except Exception as e:

                print(f"[WARNING] Failed to load FAISS index: {e}")

                self.vectorstore = None
                self.qa_chain = None

    def get_chunks(
        self,
        documents,
        chunk_size=1000,
        chunk_overlap=200
    ):

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ]
        )

        return splitter.split_documents(documents)

    def add_documents(self, documents):

        chunks = self.get_chunks(documents)

        # Remove empty chunks
        chunks = [
            chunk for chunk in chunks
            if chunk.page_content.strip()
        ]

        # Safety check
        if len(chunks) == 0:
            raise ValueError(
                "No readable text found in document."
            )

        if VECTORSTORE_DIR.exists():

            shutil.rmtree(VECTORSTORE_DIR)

        self.vectorstore = FAISS.from_documents(
            chunks,
            self.embeddings
        )

        self.vectorstore.save_local(
            str(VECTORSTORE_DIR)
        )

        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 8}
        )

        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=retriever
        )

    def get_answer(self, query):

        if self.qa_chain is None:

            return "No documents uploaded yet."

        try:

            response = self.qa_chain.run(query)

            if not response or response.strip() == "":

                return (
                    "I could not find relevant information "
                    "in the uploaded document."
                )

            return response

        except Exception as e:

            return f"Error while generating answer: {str(e)}"
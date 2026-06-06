from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, HTMLResponse
from pathlib import Path

from src.loader import load_document
from src.rag_pipeline import RAGPipeline

app = FastAPI()

# Global pipeline instance created at the startup
rag_pipeline = None

@app.on_event("startup")
def startup_event():
    global rag_pipeline
    try:
        rag_pipeline = RAGPipeline()
        print("[INFO] RAG pipeline initialized successfully")
    except Exception as e:
        print(f"[ERROR] Failed to initialize RAG pipeline: {e}")
        raise
    
#frontend 
@app.get("/", response_class=HTMLResponse)
def index():

    return """
    <!DOCTYPE html>
    <html lang="en">

    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">

        <title>Documate AI</title>

        <style>

            body{
                margin:0;
                padding:0;
                font-family:Arial, sans-serif;
                background:#0f172a;
                color:white;
            }

            .container{
                width:65%;
                margin:auto;
                margin-top:50px;
                background:#1e293b;
                padding:40px;
                border-radius:20px;
                box-shadow:0px 0px 20px rgba(0,0,0,0.4);
            }

            h1{
                text-align:center;
                font-size:42px;
                margin-bottom:10px;
            }

            .subtitle{
                text-align:center;
                color:#cbd5e1;
                margin-bottom:30px;
            }

            form{
                display:flex;
                flex-direction:column;
                gap:20px;
            }

            input[type="file"],
            input[type="text"]{
                padding:15px;
                border:none;
                border-radius:10px;
                font-size:16px;
            }

            button{
                padding:15px;
                border:none;
                border-radius:10px;
                background:#3b82f6;
                color:white;
                font-size:18px;
                cursor:pointer;
                transition:0.3s;
            }

            button:hover{
                background:#2563eb;
            }

            #loading{
                display:none;
                margin-top:20px;
                text-align:center;
                color:#facc15;
                font-size:18px;
            }

            #result{
                margin-top:30px;
                background:#334155;
                padding:25px;
                border-radius:15px;
                display:none;
            }

            #result h2{
                margin-top:0;
                color:#60a5fa;
            }

            #answer{
                line-height:1.7;
                color:#e2e8f0;
                white-space:pre-wrap;
            }

            .footer{
                text-align:center;
                margin-top:30px;
                color:#94a3b8;
                font-size:14px;
            }

        </style>

    </head>

    <body>

        <div class="container">

            <h1>📄 Documate AI</h1>

            <p class="subtitle">
                Upload your document and ask your questions!
            </p>

            <form id="uploadForm">

                <input
                    name="file"
                    id="file"
                    type="file"
                    required
                >

                <input
                    name="query"
                    id="query"
                    type="text"
                    placeholder="Ask something about the document..."
                    required
                >

                <button type="submit">
                    Upload & Ask
                </button>

            </form>

            <div id="loading">
                ⏳ Processing document...
            </div>

            <div id="result">

                <h2>Answer</h2>

                <div id="answer"></div>

            </div>

            <div class="footer">
                Powered by FastAPI + LangChain + Groq
            </div>

        </div>

        <script>

            const form = document.getElementById("uploadForm");

            form.addEventListener("submit", async (e) => {

                e.preventDefault();

                const fileInput = document.getElementById("file");
                const queryInput = document.getElementById("query");

                const formData = new FormData();

                formData.append("file", fileInput.files[0]);
                formData.append("query", queryInput.value);

                document.getElementById("loading").style.display = "block";
                document.getElementById("result").style.display = "none";

                try{

                    const response = await fetch("/upload/", {
                        method:"POST",
                        body:formData
                    });

                    const data = await response.json();

                    document.getElementById("loading").style.display = "none";

                    document.getElementById("result").style.display = "block";

                    if(data.answer){

                        document.getElementById("answer").innerText = data.answer;

                    }else{

                        document.getElementById("answer").innerText =
                            "Error: " + data.error;
                    }

                }catch(error){

                    document.getElementById("loading").style.display = "none";

                    document.getElementById("result").style.display = "block";

                    document.getElementById("answer").innerText =
                        "Something went wrong.";

                }

            });

        </script>

    </body>

    </html>
    """

@app.post("/upload/")
async def upload(file: UploadFile = File(...), query: str = Form(...)):
    if rag_pipeline is None:
        return JSONResponse(status_code=503, content={"error": "RAG pipeline not initialized"})

    # Save file temporarily
    temp_path = Path(f"temp_files/{file.filename}")
    temp_path.parent.mkdir(exist_ok=True)
    with open(temp_path, "wb") as f:
        f.write(await file.read())

    # Load documents
    try:
        docs = load_document(temp_path)
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

    # Add documents to vectorstore
    rag_pipeline.add_documents(docs)

    # Get answer from query
    try:
        response = rag_pipeline.get_answer(query)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

    return JSONResponse(content={"answer": response})



"""
from pyngrok import ngrok
ngrok.kill()
ngrok.set_auth_token("YOUR_NGROK_TOKEN")  # if needed
public_url = ngrok.connect(8000)
print(public_url)
"""

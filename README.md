<div align="center">
  
  <h1>🔮 ExegesisAI</h1>
  
  <p><b>Advanced Retrieval-Augmented Generation Engine with a Native Custom Vector Database</b></p>

  <!-- Badges -->
  <a href="https://github.com/ahmad3305/ExegesisAI/stargazers"><img src="https://img.shields.io/github/stars/ahmad3305/ExegesisAI?style=for-the-badge&color=6366f1" alt="Stars"></a>
  <a href="https://github.com/ahmad3305/ExegesisAI/network/members"><img src="https://img.shields.io/github/forks/ahmad3305/ExegesisAI?style=for-the-badge&color=6366f1" alt="Forks"></a>
  <a href="https://github.com/ahmad3305/ExegesisAI/issues"><img src="https://img.shields.io/github/issues/ahmad3305/ExegesisAI?style=for-the-badge&color=6366f1" alt="Issues"></a>
  <a href="https://github.com/ahmad3305/ExegesisAI/blob/main/LICENSE"><img src="https://img.shields.io/github/license/ahmad3305/ExegesisAI?style=for-the-badge&color=6366f1" alt="License"></a>
  <br><br>
</div>

ExegesisAI is a high-performance LLM agent framework built for deep textual interpretation and semantic search. Bypassing off-the-shelf solutions, it utilizes a ground-up custom vector database to deliver ultra-low latency contextual retrieval, wrapped in a high-throughput API.

---

## ✨ Core Features

- 🧠 **Native RAG Architecture:** Intelligent document parsing, chunking, and semantic context retrieval for highly accurate LLM generation.
- ⚡ **Custom Vector Database:** Engineered from scratch using C/C++ and NumPy for optimized, bare-metal similarity search and indexing without third-party bloat.
- 🚀 **High-Throughput Inference:** Backend powered by FastAPI to serve PyTorch deep learning models with sub-millisecond routing.
- 🛠️ **Seamless Integration:** Built to be instantly deployed as a standalone microservice or integrated into larger data pipelines.

## 🏗️ Architecture

```mermaid
graph LR
    A[User Query] --> B(FastAPI Endpoint)
    B --> C{Custom Vector DB}
    C -->|Retrieves Context| D[PyTorch Embedding Engine]
    D --> E[LLM RAG Agent]
    E --> F[Contextual Response]
```
*(Note: GitHub natively renders Mermaid charts to make your architecture look incredible.)*

## 💻 Tech Stack

- **Core Engine:** Python, C, C++
- **Deep Learning:** PyTorch, NumPy
- **API & Routing:** FastAPI
- **Development Harness:** Optimized for Antigravity

## 🚀 Quick Start

### Prerequisites
Ensure you have Python 3.10+ and a C++ compiler (GCC/Clang) installed for the custom vector database bindings.

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ahmad3305/ExegesisAI.git
   cd ExegesisAI
   ```

2. **Set up a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Compile the Vector DB Engine:**
   ```bash
   make build-db
   ```

### Running the API

Start the FastAPI server to initialize the RAG agent and Vector DB:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
Navigate to `http://localhost:8000/docs` to interact with the API via the Swagger UI.

## 🧠 Usage Example

```python
from exegesis.agent import RAGAgent
from exegesis.db import CustomVectorDB

# Initialize the native vector database
vector_store = CustomVectorDB(dimension=768)

# Load the RAG Agent
agent = RAGAgent(vector_store=vector_store, model="your-base-model")

# Ingest knowledge
agent.ingest("data/source_documents.txt")

# Generate contextual response
response = agent.query("Provide an exegesis of the primary themes in the provided text.")
print(response)
```

## 📈 Roadmap

- [x] Initial Vector DB scaffolding (C/C++ & NumPy)
- [x] PyTorch model integration
- [ ] Implement mini-batch gradient descent optimizations for active fine-tuning
- [ ] Expand ingestion formats (PDF, Markdown, raw HTML)

## 🤝 Contributing

Contributions make the open-source community an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

Distributed under the MIT License. See `LICENSE` for more information.

---
<div align="center">
  <b>Built with passion by <a href="https://github.com/ahmad3305">ahmad3305</a></b>
</div>

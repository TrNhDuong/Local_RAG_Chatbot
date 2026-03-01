# Local Chatbot RAG 🤖

Một hệ thống RAG (Retrieval-Augmented Generation) Chatbot chạy hoàn toàn trên máy tính cá nhân (Local), cho phép tải tài liệu lên và xây dựng cơ sở dữ liệu vector để phục vụ cho việc trả lời câu hỏi dựa trên nội dung tài liệu.

## Kiến trúc hệ thống (Architecture)

Dự án được thiết kế theo hướng module hóa (Modular Design), áp dụng **Singleton Pattern** để tối ưu hóa bộ nhớ khi tải các Model AI nặng.

Các thành phần chính:
1. **API Layer (`api/api.py`)**: 
   - Xây dựng bằng **FastAPI** cho tốc độ phản hồi cao và dễ dàng tích hợp Swagger UI.
   - Cung cấp các endpoint để kiểm tra sức khỏe hệ thống (`/health`) và tải tài liệu lên (`/doc/add`).
   - Hỗ trợ xử lý các định dạng file: `.pdf`, `.txt`, `.md`.
2. **Text Splitter (`service/semantic_split.py`)**:
   - Sử dụng **SemanticChunker** của Langchain để cắt văn bản một cách thông minh, hoạt động dựa trên "Ngữ nghĩa" (Cosine Similarity của các câu) thay vì cắt theo độ dài ký tự cố định. Điều này giúp giữ trọn vẹn bối cảnh của câu văn cho RAG.
3. **Vector Database (`service/chromadb.py`)**:
   - Máy chủ lưu trữ cục bộ tại thư mục `./vector_db` thông qua **ChromaDB**.
   - **Embedding Model**: Cắm vào thư viện `fastembed` với model **`intfloat/multilingual-e5-large`**. Đây là model trích xuất đặc trưng văn bản cực kì nhẹ, tính toán danh nghĩa và hỗ trợ đa ngôn ngữ (bao gồm Tiếng Việt) rất tốt mà không cần đến GPU.

## Cấu trúc thư mục

```text
Local Chatbot RAG/
├── api/
│   ├── __init__.py
│   └── api.py                 # Định tuyến các API endpoints (CORS, upload file)
├── service/
│   ├── chromadb.py            # Dịch vụ giao tiếp với Vector DB (add_documents, query)
│   └── semantic_split.py      # Dịch vụ chia nhỏ văn bản (Semantic Chunker)
├── vector_db/                 # Nơi lưu trữ database thực tế (Tự động tạo ra)
├── main.py                    # File khởi chạy server Uvicorn
├── requirements.txt           # Danh sách các thư viện Python (Dependencies)
└── README.md                  # Tài liệu hướng dẫn bạn đang đọc
```

## Yêu cầu hệ thống (Prerequisites)
- Hệ điều hành: Windows, macOS, hoặc Linux.
- **Python**: Phiên bản ổn định 3.12.
- (Chỉ dành cho Windows) Bạn cần cài đặt [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) trước do thư viện hnswlib của Chroma yêu cầu biên dịch C++ nội bộ.

## Hướng dẫn cài đặt

**Bước 1: Tạo môi trường ảo (Virtual Environment)**
Sử dụng miniconda để tránh xung đột cấu hình thư viện trên máy:
```bash
conda create -n local_chatbot_rag python=3.12
**Bước 2: Chuẩn bị Ollama (Local LLM)**
Hệ thống này hoàn toàn chạy Local (không cần API Key của OpenAI hay Google). Bạn cần cài đặt Ollama:
1. Tải và cài đặt [Ollama](https://ollama.com/download) cho hệ điều hành của bạn.
2. Mở Terminal (Command Prompt) lên và chạy lệnh sau để tải model ngôn ngữ:
   ```bash
   ollama run llama3.2
   ```
   *(Đợi Ollama tải model về máy tính. Bạn có thể thu nhỏ cửa sổ này xuống để Ollama chạy ngầm)*

**Bước 3: Cài đặt các thư viện**
Di chuyển path terminal vào file code và chạy install pip:
```bash
pip install -r requirements.txt
```
*Lưu ý: Nếu thấy lỗi đỏ chữ lúc chạy lệnh tải, nguyên nhân thường do thiếu Microsoft C++ Build Tools.*

## Hướng dẫn khởi chạy

Bạn có thể chạy server FastAPI bằng script chính của hệ thống:
```bash
python main.py
```

Sau khi terminal hiển thị thông báo "Application startup complete.", Server đã chạy mặc định tại: **`http://127.0.0.1:8000`**

## Cách sử dụng API (Swagger UI)

FastAPI hỗ trợ tài liệu giao diện Auto-generated cực kỳ tiện lợi. Để tương tác với ứng dụng:

1. Mở trình duyệt và truy cập vào: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
2. Tại giao diện Swagger UI, ấn nút **"Try it out"** trên các thẻ API:
   - `GET /health`: Kiểm tra trạng thái rảnh/bận của hoạt động API.
   - `POST /doc/add`: Bấm "Choose File" để upload (PDF/TXT/MD) -> Chọn "Execute" để gửi file đi. Hệ thống tự động phân tách ý nghĩa văn bản của bạn và lưu vào ChromaDB. Trả về kết quả status/success.
   - `POST /doc/ask`: Nhập câu hỏi của bạn vào ô "question" -> Chọn "Execute". Hệ thống sẽ tìm kiếm thông tin liên quan trong tài liệu đã upload và trả về câu trả lời chính xác.
3. Nếu muốn dùng qua các phần mềm khác, bạn có thể gọi API dạng REST theo endpoint trên Postman/cURL.

*Lưu ý:*    
- Quá trình phân tích file ở API `/doc/add` có thể mất một chút thời gian tùy thuộc vào độ dài của tài liệu, do hệ thống sử dụng thuật toán tính toán ngữ nghĩa tốn tài nguyên (`Semantic Chunker`).
- Trong lần chạy (startup) đầu tiên hoặc lần upload tài liệu đầu tiên, ứng dụng sẽ tự động tải Model `intfloat/multilingual-e5-large` về cache lưu đệm vào máy, nên bạn hãy kiên nhẫn và đảm bảo máy có kết nối Internet. Từ lần 2 trở đi tốc độ sẽ nhanh hơn rất nhiều.

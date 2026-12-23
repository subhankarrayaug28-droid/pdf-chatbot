# PDF Q&A Chatbot

Upload a PDF, ask a question, and get an answer grounded in the document with page citations. The app uses OpenAI for embeddings and answers, and FAISS for local vector search.

## Features

- Extracts selectable text from uploaded PDFs
- Splits text into overlapping, page-aware chunks
- Retrieves relevant passages with FAISS
- Answers questions using retrieved document context
- Shows the source pages for each answer

## Requirements

- Python 3.10 or newer
- An OpenAI API key

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Add your API key to `.env`:

```dotenv
OPENAI_API_KEY=your-openai-api-key
```

Then start the app:

```bash
streamlit run app.py
```

You can also enter the API key in the app's sidebar instead of using a `.env` file. Never commit your real key.

## Notes

- PDFs are limited to 25 MB. Scanned/image-only PDFs need OCR before they can be used.
- PDF text and questions are sent to OpenAI to create embeddings and answers; usage may incur API charges.
- The app asks the model to answer only from retrieved passages. Always verify important answers against the cited pages.

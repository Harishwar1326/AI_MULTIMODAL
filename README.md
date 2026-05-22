# Multimodal Document Analyzer

A beginner-friendly Streamlit app for analyzing PDFs, scanned documents, and images.

## What it does

- Extracts text from PDFs and images
- Preserves reading order as much as possible with document parsing tools
- Detects tables in PDFs
- Extracts simple form-like label/value pairs
- Describes embedded visual elements using OCR and image metadata
- Groups content into logical sections with a Smart Section Navigator

## Local setup

1. Install Python 3.10 or newer.
2. Install Tesseract OCR on your machine.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the app:

```bash
streamlit run app.py
```

5. Add your Groq API key in a `.env` file if you want multimodal AI summaries:

```bash
GROQ_API_KEY=your_key_here
GROQ_VISION_MODEL=llama-3.2-90b-vision-preview
```

## Notes

- The app only analyzes actual uploaded content.
- Table extraction works best on text-based PDFs.
- OCR quality depends on image clarity and the local Tesseract installation.

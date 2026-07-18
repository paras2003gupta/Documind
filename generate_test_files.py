import os
import shutil
import docx

def create_test_files():
    print("[INFO] Creating test files directory...")
    os.makedirs("test_files", exist_ok=True)

    # 1. Create sample.txt
    print("[INFO] Creating test_files/sample.txt...")
    with open("test_files/sample.txt", "w", encoding="utf-8") as f:
        f.write(
            "DocuMind System Overview\n"
            "========================\n\n"
            "DocuMind is an intelligent document Q&A assistant designed for portfolio presentation.\n"
            "It utilizes a hybrid search strategy consisting of dense semantic vector search (via ChromaDB)\n"
            "and sparse keyword retrieval (via BM25 okapi).\n"
            "Additionally, it supports structural GraphRAG via NetworkX to map connections between text chunks."
        )

    # 2. Create sample.docx
    print("[INFO] Creating test_files/sample.docx...")
    doc = docx.Document()
    doc.add_heading("DocuMind Developer Guide", level=1)
    doc.add_paragraph(
        "To run the E2E test suite locally, execute the test_e2e.py script in the root directory.\n"
        "This script verifies loaders, chunkers, graph traversal, and response generation."
    )
    doc.add_heading("System Components", level=2)
    
    # Add a table
    table = doc.add_table(rows=1, cols=2)
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = 'Component Name'
    hdr_cells[1].text = 'Purpose'
    
    row1 = table.add_row().cells
    row1[0].text = 'Document Loader'
    row1[1].text = 'Parses PDF, DOCX, TXT into structured LangChain Documents'
    
    row2 = table.add_row().cells
    row2[0].text = 'Graph Store'
    row2[1].text = 'Constructs an in-memory NetworkX concept graph for GraphRAG'

    doc.save("test_files/sample.docx")

    # 3. Copy sample.pdf from uploads
    print("[INFO] Copying sample PDF...")
    pdf_source = None
    for pdf_name in ["CN syllabus.pdf", "Paras_backend_barclays.pdf", "resume_optum.pdf"]:
        path = os.path.join("uploads", pdf_name)
        if os.path.exists(path):
            pdf_source = path
            break
            
    if pdf_source:
        shutil.copy(pdf_source, "test_files/sample.pdf")
        print(f"[INFO] Copied '{pdf_source}' to 'test_files/sample.pdf'")
    else:
        print("[WARNING] No PDF file found in uploads directory to copy.")

if __name__ == "__main__":
    create_test_files()

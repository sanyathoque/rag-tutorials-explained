from pathlib import Path  # Imports Path, a cleaner way to work with file and folder paths.
from typing import List, Any  # Imports typing helpers used to describe the function return type.
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader  # Imports LangChain loaders for PDF, text, and CSV files.
from langchain_community.document_loaders import Docx2txtLoader  # Imports the LangChain loader for Microsoft Word .docx files.
from langchain_community.document_loaders.excel import UnstructuredExcelLoader  # Imports the LangChain loader for Excel spreadsheets.
from langchain_community.document_loaders import JSONLoader  # Imports the LangChain loader for JSON files.

def load_all_documents(data_dir: str) -> List[Any]:
    # Defines a function that accepts a folder path and returns a list of loaded LangChain documents.
    """
    Load all supported files from the data directory and convert to LangChain document structure.
    Supported: PDF, TXT, CSV, Excel, Word, JSON
    """
    # Use project root data folder
    data_path = Path(data_dir).resolve()
    # Converts the input folder into an absolute Path object so file searches use a clear full path.
    print(f"[DEBUG] Data path: {data_path}")
    # Prints the resolved folder path for debugging.
    documents = []
    # Creates an empty list that will collect every loaded document from every supported file.

    # PDF files
    pdf_files = list(data_path.glob('**/*.pdf'))
    # Finds every PDF file inside data_path, including files in nested subfolders.
    print(f"[DEBUG] Found {len(pdf_files)} PDF files: {[str(f) for f in pdf_files]}")
    # Prints how many PDFs were found and their file paths.
    for pdf_file in pdf_files:
        # Loops through each PDF file one by one.
        print(f"[DEBUG] Loading PDF: {pdf_file}")
        # Prints the current PDF being loaded.
        try:
            # Starts a protected block so one bad PDF does not stop the whole loading process.
            loader = PyPDFLoader(str(pdf_file))
            # Creates a LangChain PDF loader for the current PDF file.
            loaded = loader.load()
            # Loads the PDF into LangChain Document objects.
            print(f"[DEBUG] Loaded {len(loaded)} PDF docs from {pdf_file}")
            # Prints how many document objects came from this PDF.
            documents.extend(loaded)
            # Adds the loaded PDF documents to the shared documents list.
        except Exception as e:
            # Handles any loading error for this PDF.
            print(f"[ERROR] Failed to load PDF {pdf_file}: {e}")
            # Prints the error and keeps the rest of the files loading.

    # TXT files
    txt_files = list(data_path.glob('**/*.txt'))
    # Finds every text file inside data_path and its subfolders.
    print(f"[DEBUG] Found {len(txt_files)} TXT files: {[str(f) for f in txt_files]}")
    # Prints how many text files were found and their paths.
    for txt_file in txt_files:
        # Loops through each text file one by one.
        print(f"[DEBUG] Loading TXT: {txt_file}")
        # Prints the current text file being loaded.
        try:
            # Starts a protected block so one bad text file does not stop the rest.
            loader = TextLoader(str(txt_file))
            # Creates a LangChain text loader for the current file.
            loaded = loader.load()
            # Loads the text file into LangChain Document objects.
            print(f"[DEBUG] Loaded {len(loaded)} TXT docs from {txt_file}")
            # Prints how many document objects came from this text file.
            documents.extend(loaded)
            # Adds the loaded text documents to the shared documents list.
        except Exception as e:
            # Handles any loading error for this text file.
            print(f"[ERROR] Failed to load TXT {txt_file}: {e}")
            # Prints the error and continues loading other files.

    # CSV files
    csv_files = list(data_path.glob('**/*.csv'))
    # Finds every CSV file inside data_path and its subfolders.
    print(f"[DEBUG] Found {len(csv_files)} CSV files: {[str(f) for f in csv_files]}")
    # Prints how many CSV files were found and their paths.
    for csv_file in csv_files:
        # Loops through each CSV file one by one.
        print(f"[DEBUG] Loading CSV: {csv_file}")
        # Prints the current CSV file being loaded.
        try:
            # Starts a protected block so one bad CSV does not stop the rest.
            loader = CSVLoader(str(csv_file))
            # Creates a LangChain CSV loader for the current file.
            loaded = loader.load()
            # Loads the CSV rows into LangChain Document objects.
            print(f"[DEBUG] Loaded {len(loaded)} CSV docs from {csv_file}")
            # Prints how many document objects came from this CSV.
            documents.extend(loaded)
            # Adds the loaded CSV documents to the shared documents list.
        except Exception as e:
            # Handles any loading error for this CSV file.
            print(f"[ERROR] Failed to load CSV {csv_file}: {e}")
            # Prints the error and continues loading other files.

    # Excel files
    xlsx_files = list(data_path.glob('**/*.xlsx'))
    # Finds every Excel .xlsx file inside data_path and its subfolders.
    print(f"[DEBUG] Found {len(xlsx_files)} Excel files: {[str(f) for f in xlsx_files]}")
    # Prints how many Excel files were found and their paths.
    for xlsx_file in xlsx_files:
        # Loops through each Excel file one by one.
        print(f"[DEBUG] Loading Excel: {xlsx_file}")
        # Prints the current Excel file being loaded.
        try:
            # Starts a protected block so one bad Excel file does not stop the rest.
            loader = UnstructuredExcelLoader(str(xlsx_file))
            # Creates a LangChain Excel loader for the current spreadsheet.
            loaded = loader.load()
            # Loads the spreadsheet into LangChain Document objects.
            print(f"[DEBUG] Loaded {len(loaded)} Excel docs from {xlsx_file}")
            # Prints how many document objects came from this Excel file.
            documents.extend(loaded)
            # Adds the loaded Excel documents to the shared documents list.
        except Exception as e:
            # Handles any loading error for this Excel file.
            print(f"[ERROR] Failed to load Excel {xlsx_file}: {e}")
            # Prints the error and continues loading other files.

    # Word files
    docx_files = list(data_path.glob('**/*.docx'))
    # Finds every Word .docx file inside data_path and its subfolders.
    print(f"[DEBUG] Found {len(docx_files)} Word files: {[str(f) for f in docx_files]}")
    # Prints how many Word files were found and their paths.
    for docx_file in docx_files:
        # Loops through each Word file one by one.
        print(f"[DEBUG] Loading Word: {docx_file}")
        # Prints the current Word file being loaded.
        try:
            # Starts a protected block so one bad Word file does not stop the rest.
            loader = Docx2txtLoader(str(docx_file))
            # Creates a LangChain Word loader for the current .docx file.
            loaded = loader.load()
            # Loads the Word document into LangChain Document objects.
            print(f"[DEBUG] Loaded {len(loaded)} Word docs from {docx_file}")
            # Prints how many document objects came from this Word file.
            documents.extend(loaded)
            # Adds the loaded Word documents to the shared documents list.
        except Exception as e:
            # Handles any loading error for this Word file.
            print(f"[ERROR] Failed to load Word {docx_file}: {e}")
            # Prints the error and continues loading other files.

    # JSON files
    json_files = list(data_path.glob('**/*.json'))
    # Finds every JSON file inside data_path and its subfolders.
    print(f"[DEBUG] Found {len(json_files)} JSON files: {[str(f) for f in json_files]}")
    # Prints how many JSON files were found and their paths.
    for json_file in json_files:
        # Loops through each JSON file one by one.
        print(f"[DEBUG] Loading JSON: {json_file}")
        # Prints the current JSON file being loaded.
        try:
            # Starts a protected block so one bad JSON file does not stop the rest.
            loader = JSONLoader(str(json_file))
            # Creates a LangChain JSON loader for the current file.
            loaded = loader.load()
            # Loads the JSON file into LangChain Document objects.
            print(f"[DEBUG] Loaded {len(loaded)} JSON docs from {json_file}")
            # Prints how many document objects came from this JSON file.
            documents.extend(loaded)
            # Adds the loaded JSON documents to the shared documents list.
        except Exception as e:
            # Handles any loading error for this JSON file.
            print(f"[ERROR] Failed to load JSON {json_file}: {e}")
            # Prints the error and continues to the final summary.

    print(f"[DEBUG] Total loaded documents: {len(documents)}")
    # Prints the total number of loaded document objects across all file types.
    return documents
    # Returns the complete list of loaded LangChain documents to the caller.

# Example usage
if __name__ == "__main__":
    # Runs this block only when this file is executed directly, not when it is imported.
    docs = load_all_documents("data")
    # Loads all supported documents from the local data folder.
    print(f"Loaded {len(docs)} documents.")
    # Prints the total number of loaded documents.
    print("Example document:", docs[0] if docs else None)
    # Prints the first loaded document if one exists; otherwise prints None.

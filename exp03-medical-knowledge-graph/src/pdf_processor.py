import os
import json
import glob
from pypdf import PdfReader

def main():
    # Define paths
    input_dir = os.path.join('data', '01_raw', 'pdfs')
    output_dir = os.path.join('data', '02_intermediate')
    output_file = os.path.join(output_dir, 'pdf_converted.jsonl')

    # Check input directory
    if not os.path.exists(input_dir):
        print(f"Error: Input directory '{input_dir}' not found.")
        return

    # Create output directory if needed
    os.makedirs(output_dir, exist_ok=True)

    # Get PDF files
    pdf_files = glob.glob(os.path.join(input_dir, '*.pdf'))
    print(f"Found {len(pdf_files)} PDF files in {input_dir}")

    records = []

    for file_path in pdf_files:
        filename = os.path.basename(file_path)
        print(f"Processing {filename}...")
        
        try:
            reader = PdfReader(file_path)
            text_content = []
            
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    text_content.append(text)
            
            full_text = "\n".join(text_content)
            
            # Basic cleaning (optional, similar to txt processor)
            # Removing excessive blank lines
            lines = full_text.splitlines()
            non_empty_lines = [line for line in lines if line.strip()]
            cleaned_text = '\n'.join(non_empty_lines)

            record = {
                "source": "PDF",
                "filename": filename,
                "text": cleaned_text
            }
            records.append(record)
            print(f"  Successfully extracted {len(cleaned_text)} characters.")

        except Exception as e:
            print(f"  Error processing {filename}: {e}")

    # Write to JSONL
    print(f"Writing {len(records)} records to {output_file}...")
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
        print("Done.")
        print(f"Output saved to: {os.path.abspath(output_file)}")
    except Exception as e:
        print(f"Error writing output file: {e}")

if __name__ == "__main__":
    main()

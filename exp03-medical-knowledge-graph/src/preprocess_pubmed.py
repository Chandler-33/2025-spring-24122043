import os
import json
import glob

def main():
    # Define paths relative to the project root
    # Assuming the script is run from the project root directory
    input_dir = os.path.join('data', '01_raw', 'pubmed_scattered')
    output_dir = os.path.join('data', '02_intermediate')
    output_file = os.path.join(output_dir, 'pubmed_merged.jsonl')

    # Check if input directory exists
    if not os.path.exists(input_dir):
        print(f"Error: Input directory '{input_dir}' not found.")
        print("Please run this script from the project root directory.")
        return

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Get all .txt files
    txt_files = glob.glob(os.path.join(input_dir, '*.txt'))
    print(f"Found {len(txt_files)} text files in {input_dir}")

    records = []
    
    for file_path in txt_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                
            # Clean content: remove extra blank lines
            # Split into lines, filter out lines that are empty or contain only whitespace,
            # then join back with newline. This preserves indentation of non-empty lines.
            lines = content.splitlines()
            non_empty_lines = [line for line in lines if line.strip()]
            cleaned_text = '\n'.join(non_empty_lines)
            
            # Get filename
            filename = os.path.basename(file_path)
            
            # Construct record
            record = {
                "source": "PubMed",
                "filename": filename,
                "text": cleaned_text
            }
            records.append(record)
            
        except Exception as e:
            print(f"Error processing file {file_path}: {e}")

    # Write to JSONL file
    print(f"Writing {len(records)} records to {output_file}...")
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            for record in records:
                # ensure_ascii=False ensures Chinese characters (if any) are written correctly
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
        print("Done.")
        print(f"Output saved to: {os.path.abspath(output_file)}")
    except Exception as e:
        print(f"Error writing to output file: {e}")

if __name__ == "__main__":
    main()

import re
import shutil
from pathlib import Path

def folderize_by_author(directory_path):
    # Set the target directory
    target_dir = Path(directory_path)
    
    # Regex to match "author_title_year.txt"
    # Group 1: Author (everything before the first underscore)
    # Group 2: Title (everything between the underscores)
    # Group 3: Year (4 digits before .txt)
    pattern = re.compile(r"^([^_]+)_(.+)_(\d{4})\.txt$")

    # Iterate through all text files in the folder
    for file_path in target_dir.glob("*.txt"):
        match = pattern.match(file_path.name)
        
        if match:
            author_name = match.group(1)
            
            # Create a folder for the author if it doesn't exist
            author_folder = target_dir / author_name
            author_folder.mkdir(exist_ok=True)
            
            # Move the file into the author's folder
            destination = author_folder / file_path.name
            shutil.move(str(file_path), str(destination))
            print(f"Moved: {file_path.name} -> {author_folder.name}/")

# Example usage:
folderize_by_author("/home/q677724/Ritwik/Others/Master's Thesis PR/coding/dta_corpus/Gebrauchsliteratur")
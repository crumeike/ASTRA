import os
import hashlib
from PIL import Image
import numpy as np
import argparse
from tqdm import tqdm
import logging

def setup_logging():
    """Set up logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler("duplicate_removal.log"),
            logging.StreamHandler()
        ]
    )

def get_image_hash(image_path):
    """
    Compute a hash for an image file based on its content.
    Returns None if the file cannot be opened as an image.
    """
    try:
        img = Image.open(image_path)
        # Resize to small dimensions to ensure similar images get similar hashes
        img = img.resize((8, 8), Image.LANCZOS)
        # Convert to grayscale
        img = img.convert('L')
        # Get pixel data
        pixels = np.array(img).flatten()
        # Calculate the average pixel value
        avg_pixel = pixels.mean()
        # Create a binary hash based on whether pixels are above or below average
        hash_array = pixels > avg_pixel
        # Convert to a binary string and then a hexadecimal hash
        binary_string = ''.join('1' if x else '0' for x in hash_array)
        return hashlib.sha256(binary_string.encode()).hexdigest()
    except Exception as e:
        logging.warning(f"Could not process {image_path}: {e}")
        return None

def find_duplicate_images(root_dir, remove=False, dry_run=True):
    """
    Find duplicate images within a directory and its subdirectories.

    Parameters:
    - root_dir: The root directory to search for duplicate images
    - remove: If True, remove duplicate images
    - dry_run: If True, only report duplicates but don't remove them

    Returns:
    - A dictionary of duplicate files grouped by hash
    """
    hash_dict = {}
    all_files = []

    # First, get all image files
    logging.info(f"Scanning {root_dir} for image files...")
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.gif')):
                file_path = os.path.join(dirpath, filename)
                all_files.append(file_path)

    logging.info(f"Found {len(all_files)} image files. Computing hashes...")

    # Compute hashes for all images with a progress bar
    for file_path in tqdm(all_files, desc="Computing image hashes"):
        img_hash = get_image_hash(file_path)
        if img_hash:
            if img_hash not in hash_dict:
                hash_dict[img_hash] = []
            hash_dict[img_hash].append(file_path)

    # Find duplicates
    duplicates = {h: files for h, files in hash_dict.items() if len(files) > 1}

    if duplicates:
        logging.info(f"Found {len(duplicates)} groups of duplicate images.")

        # Log all duplicate groups
        for hash_val, file_paths in duplicates.items():
            logging.info(f"Duplicate group (hash: {hash_val}): {len(file_paths)} files")
            for path in file_paths:
                logging.info(f"  {path}")

        # Remove duplicates if requested
        if remove and not dry_run:
            files_removed = 0
            for hash_val, file_paths in duplicates.items():
                # Keep the first file, remove the rest
                for path in file_paths[1:]:
                    try:
                        os.remove(path)
                        logging.info(f"Removed duplicate: {path}")
                        files_removed += 1
                    except Exception as e:
                        logging.error(f"Error removing {path}: {e}")

            logging.info(f"Removed {files_removed} duplicate files.")
        elif remove and dry_run:
            logging.info("DRY RUN: No files were actually removed.")
            logging.info(f"Would have removed {sum(len(files) - 1 for files in duplicates.values())} files.")
    else:
        logging.info("No duplicate images found.")

    return duplicates

def main():
    parser = argparse.ArgumentParser(description="Find and remove duplicate images in a directory structure.")
    parser.add_argument("directory", help="The root directory to scan for duplicates")
    parser.add_argument("--remove", action="store_true", help="Remove duplicate files (keeping the first one in each group)")
    parser.add_argument("--no-dry-run", action="store_true", help="Actually perform deletion if --remove is specified")

    args = parser.parse_args()

    setup_logging()
    logging.info("Starting duplicate image detection.")

    # Verify directory exists
    if not os.path.isdir(args.directory):
        logging.error(f"Directory not found: {args.directory}")
        return

    # Run duplicate detection
    find_duplicate_images(args.directory, args.remove, not args.no_dry_run)

    logging.info("Duplicate image detection completed.")

if __name__ == "__main__":
    main()

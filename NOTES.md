# Project Notes

## Implementation Details

- The project extracts Bill of Materials (BOM) data from engineering drawing PDFs.
- PDF text extraction is used for digital PDF pages.
- Tesseract OCR is used to process scanned or image-based pages.
- A specialized parser is used for the Set 5 scanned drawings.
- Extracted information is stored in JSON format.

## Testing

- Generated JSON output files for all five supplied drawing sets.
- Ran the official JSON structure validator.
- All five expected output files passed structural validation.

## Known Limitations

- OCR can misread text in scanned drawings.
- Some part numbers and material values may be missing or incorrectly recognized.
- Set 4 has known extraction accuracy issues that need further improvement.
- Structural validation does not guarantee that every extracted field is correct.

## Future Improvements

- Improve OCR accuracy.
- Improve part number and material extraction.
- Handle different BOM table layouts more reliably.
- Test with unseen engineering drawings.
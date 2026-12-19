Scan to DWG
===========

Turns a PDF drawing (drawn or scanned) into an AutoCAD DWG file.

How to use (Windows)
1. Install Python 3.10 or newer from https://www.python.org/downloads/
   and tick "Add python.exe to PATH" during setup.
2. Double-click "Start Scan to DWG.bat".
   The first start sets itself up (a few minutes, needs internet once).
   After that it starts in seconds and works offline.
3. The page opens in your browser at http://127.0.0.1:8000
   Upload PDF -> Process -> Export as DWG.

Everything runs on your own computer. Nothing is uploaded anywhere.
Close the black window to stop it.

What the DWG contains
- AutoCAD 2004 DWG (opens in AutoCAD 2004 and every later version), millimetres, true scale.
- Layers by type and colour (LINES-RED, FILLS-YELLOW, TEXT-BLACK, SYMBOLS ...),
  objects take their colour ByLayer.
- Straight lines as LINE, curves as ARC / CIRCLE, connected outlines as POLYLINE,
  filled areas as solid HATCH, dashed lines with their own linetypes.
- Text as editable TEXT in Arial / Verdana / Times / Calibri styles.
  Hindi and other non-Latin text is kept as exact letter shapes (filled outlines).
- Symbols that repeat on a page become one BLOCK placed with INSERTs
  (edit the block once and every copy changes).
- Multi-page PDFs: pages are placed side by side, left to right.
- Scanned pages are traced: thick ink becomes filled areas, thin ink becomes lines,
  and printed text is read back as TEXT where it can be read with confidence.

macOS / Linux: run ./start.sh instead of the .bat file.

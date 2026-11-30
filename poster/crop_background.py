"""Crop the reproduced background figure ([4], Fig. 2) out of the first poster draft as a vector PDF.

  python poster/crop_background.py <first draft PDF>

Everything outside the crop box is redacted (removed) before cropping: a plain clip would keep the
whole draft page, every word of it, as hidden content of the figure file.
"""
import pathlib
import sys

import pymupdf

CLIP = pymupdf.Rect(225, 425, 1500, 862)            # PDF points on the 48 x 36 in draft page

src = pymupdf.open(sys.argv[1])
page = src[0]
W, H = page.rect.width, page.rect.height
for r in (pymupdf.Rect(0, 0, W, CLIP.y0), pymupdf.Rect(0, CLIP.y1, W, H),
          pymupdf.Rect(0, CLIP.y0, CLIP.x0, CLIP.y1), pymupdf.Rect(CLIP.x1, CLIP.y0, W, CLIP.y1)):
    page.add_redact_annot(r)
page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_REMOVE,
                      graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED)
doc = pymupdf.open()
out_page = doc.new_page(width=CLIP.width, height=CLIP.height)
out_page.show_pdf_page(out_page.rect, src, 0, clip=CLIP)
out = pathlib.Path(__file__).resolve().parent / "figures" / "bg_flm.pdf"
doc.save(out, garbage=4, deflate=True)
print("wrote", out, f"{out.stat().st_size / 1e6:.2f} MB")
print("text left in the file:", " ".join(pymupdf.open(out)[0].get_text().split())[:300])

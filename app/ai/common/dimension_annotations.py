"""Conservative native PDF dimension-text evidence, not raster OCR or CAD measurement."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import re
import fitz

# Explicit engineering dimension notation only. Bare numbers may be page or part IDs.
_EXPLICIT = re.compile(r'^(?:[⌀ØøΦφ∅RrСC]\s*\d+(?:[.,]\d+)?(?:\s*(?:mm|мм))?|\d+(?:[.,]\d+)?\s*(?:°|±\s*\d+(?:[.,]\d+)?|mm|мм))$',re.I)


def read_dimension_annotations(path: str) -> dict:
    if Path(path).suffix.lower() != '.pdf':
        return {'status':'raster_not_verified','values':[]}
    try:
        with fitz.open(path) as doc:
            page = doc[0]
            values=[]
            for word in page.get_text('words'):
                x,y,X,Y,text = word[:5]
                # Lower right is typically a title block; exclude its contents.
                if x > page.rect.width*.55 and y > page.rect.height*.79:
                    continue
                if _EXPLICIT.fullmatch(text.strip()):
                    values.append(re.sub(r'\s+', '', text.upper()).replace(',', '.').replace('⌀','Ø').replace('∅','Ø').replace('Φ','Ø'))
            return {'status':'native_explicit_text' if values else 'no_explicit_native_text','values':sorted(values),'page':1}
    except (RuntimeError, ValueError, OSError, IndexError):
        return {'status':'unavailable','values':[]}


def compare_dimension_annotations(reference: str, student: str) -> dict:
    ref,stu=read_dimension_annotations(reference),read_dimension_annotations(student)
    comparable=ref['status']==stu['status']=='native_explicit_text'
    a,b=Counter(ref['values']),Counter(stu['values'])
    return {'reference':ref,'student':stu,'comparable':comparable,
            'missing':sorted((a-b).elements()) if comparable else [],
            'extra':sorted((b-a).elements()) if comparable else [],
            'review_required':bool(comparable and a!=b),
            'method':'native_pdf_explicit_tokens_only'}

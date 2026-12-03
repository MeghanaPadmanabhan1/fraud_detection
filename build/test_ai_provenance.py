"""Tests for the IPTC AI-provenance check (detectors/watermark.py `_find_ai_provenance`).

The IPTC DigitalSourceType tag is also used for origins that are not AI (ordinary camera capture and others), so the
check must read the tag's VALUE, not just notice that the tag exists. Also checks that re-saving removes the tag.

    python -I build/test_ai_provenance.py [repo_root]        (needs Pillow and OpenCV; exit code 1 on any failure)
"""
import io
import os
import sys

ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
from PIL import Image  # noqa: E402

from image_authenticity.detectors.watermark import C2PASynthIDDetector, _find_ai_provenance  # noqa: E402
from image_authenticity.workbench import checks  # noqa: E402

BASE = "http://cv.iptc.org/newscodes/digitalsourcetype/"


def jpeg_with_digital_source_type(value: bytes | None) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (400, 300), (120, 130, 140)).save(b, "JPEG", quality=90)
    j = b.getvalue()
    if value is None:
        return j
    xmp = (b'http://ns.adobe.com/xap/1.0/\x00<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           b'<rdf:Description xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" Iptc4xmpExt:DigitalSourceType="'
           + BASE.encode() + value + b'"/></rdf:RDF></x:xmpmeta>')
    return j[:2] + b"\xff\xe1" + (len(xmp) + 2).to_bytes(2, "big") + xmp + j[2:]


CASES = [  # (value written into the file, should the check say "AI-made")
    (b"trainedAlgorithmicMedia", True), (b"compositeWithTrainedAlgorithmicMedia", True),
    (b"digitalCapture", False), (b"computationalCapture", False), (b"negativeFilm", False), (b"humanEdits", False),
    (None, False)]
fails = 0
for value, want in CASES:
    raw = jpeg_with_digital_source_type(value)
    got = checks.read_metadata(raw)["ai_provenance"]
    res = C2PASynthIDDetector().analyze(None, raw, {})
    label_ai = res.label == "ai_generated"
    ok = (got == want) and (label_ai == want)
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  DigitalSourceType = {(value or b'(no tag)').decode():38} -> flagged AI: {got!s:5} (expected {want}) | detector label: {res.label}")
# a re-save drops the tag: build a new file from the pixels only
tagged = jpeg_with_digital_source_type(b"trainedAlgorithmicMedia")
b = io.BytesIO(); Image.open(io.BytesIO(tagged)).convert("RGB").save(b, "JPEG", quality=90)
ok = _find_ai_provenance(tagged) and not _find_ai_provenance(b.getvalue()); fails += not ok
print(f"{'PASS' if ok else 'FAIL'}  a tagged file is flagged; the same pixels re-saved (what a forward does) are not")
print("\nall passed" if not fails else f"\n{fails} FAILED")
sys.exit(1 if fails else 0)
